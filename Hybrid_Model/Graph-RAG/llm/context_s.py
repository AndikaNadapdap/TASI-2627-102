"""
Context builder utilities for semantic Graph-RAG prompt generation.
"""


def _as_list(value):
	if isinstance(value, list):
		return value
	if value is None:
		return []
	return [value]


def _format_list(values):
	if not values:
		return "None"
	return ", ".join(str(v) for v in values)


def _format_weighted_pref(pref_dict):
	if not pref_dict:
		return "None"
	items = sorted(pref_dict.items(), key=lambda x: x[1], reverse=True)
	return ", ".join(f"{k} ({v:.2f})" for k, v in items)


def _clean_category_value(value):
	text = str(value).strip()
	if not text:
		return "None"
	if text.lower().startswith("cat:"):
		return text[4:].strip()
	return text


def extract_profile_strings(user_profile):
	user_profile = user_profile or {}
	preferences = user_profile.get("preferences", {})
	refined = user_profile.get("refined_preferences", {})

	views_str = (
		_format_weighted_pref(refined.get("ex:hasView"))
		if refined.get("ex:hasView")
		else _format_list(preferences.get("ex:hasView"))
	)

	activity_str = (
		_format_weighted_pref(refined.get("ex:hasActivity"))
		if refined.get("ex:hasActivity")
		else _format_list(preferences.get("ex:hasActivity"))
	)

	atmosphere_str = (
		_format_weighted_pref(refined.get("ex:hasAtmosphere"))
		if refined.get("ex:hasAtmosphere")
		else _format_list(preferences.get("ex:hasAtmosphere"))
	)

	category_str = (
		_format_weighted_pref(refined.get("ex:hasCategory"))
		if refined.get("ex:hasCategory")
		else _format_list(preferences.get("ex:hasCategory"))
	)

	facility_str = (
		_format_weighted_pref(refined.get("ex:hasFacility"))
		if refined.get("ex:hasFacility")
		else _format_list(preferences.get("ex:hasFacility"))
	)

	suitable_str = (
		_format_weighted_pref(refined.get("ex:suitableFor"))
		if refined.get("ex:suitableFor")
		else _format_list(preferences.get("ex:suitableFor"))
	)

	region_str = _format_list(user_profile.get("regions", []))
	issues_str = _format_list(user_profile.get("issues_to_avoid", []))

	return {
		"views_str": views_str,
		"activity_str": activity_str,
		"atmosphere_str": atmosphere_str,
		"category_str": category_str,
		"facility_str": facility_str,
		"region_str": region_str,
		"suitable_str": suitable_str,
		"issues_str": issues_str,
	}


def format_candidate_line(index, candidate, facility_context_builder):
	item_id = candidate.get("item_id", "")
	name = candidate.get("name", "") or "None"

	attrs = candidate.get("attributes", {}) or {}
	category_raw = candidate.get("category", []) or []
	category = [_clean_category_value(v) for v in category_raw]
	category = [v for v in category if v]

	activities = attrs.get("ex:hasActivity", [])
	views = attrs.get("ex:hasView", [])
	atmospheres = attrs.get("ex:hasAtmosphere", [])
	facilities = attrs.get("ex:hasFacility", [])
	suitable_for = attrs.get("ex:suitableFor", [])
	issues = attrs.get("ex:hasIssue", [])

	rating = candidate.get("rating", "None")
	count_review = candidate.get("count_review", "None")

	facility_context_str = facility_context_builder(candidate)

	header = (
		f"{index + 1}. [{item_id}] {name} | "
		f"aktivitas: {_format_list(activities)} | "
		f"view: {_format_list(views)} | "
		f"suasana: {_format_list(atmospheres)} | "
		f"kategori: {_format_list(category)} | "
		f"amenitas: {_format_list(facilities)} | "
		f"cocok_untuk: {_format_list(suitable_for)} | "
		f"isu: {_format_list(issues)} | "
		f"rating: {rating} | ulasan: {count_review}"
	)
	return f"{header}\n{facility_context_str}"


def build_candidate_block(candidates, facility_context_builder, max_candidates=50):
	return "\n".join(
		format_candidate_line(i, c, facility_context_builder)
		for i, c in enumerate(candidates[:max_candidates])
	)


def build_prompt_context(
	user_profile,
	candidates,
	facility_context_builder,
	top_k,
	max_candidates=50,
	include_facility_context=True,
):
	profile = extract_profile_strings(user_profile)
	candidate_block = build_candidate_block(candidates, facility_context_builder, max_candidates)

	return {
		"views_str": profile["views_str"],
		"activity_str": profile["activity_str"],
		"atmosphere_str": profile["atmosphere_str"],
		"category_str": profile["category_str"],
		"facility_str": profile["facility_str"],
		"region_str": profile["region_str"],
		"suitable_str": profile["suitable_str"],
		"issues_str": profile["issues_str"],
		"candidate_block": candidate_block,
		"top_k": top_k,
		"include_facility_context": include_facility_context,
	}


def _format_facility_recommendations(item_ids, facility_catalog):
	if not item_ids:
		return "None"

	def _semantic_context_for_facility(fac):
		attrs = fac.get("attributes", {}) or {}
		cats = _as_list(fac.get("category")) or _as_list(attrs.get("ex:hasCategory"))
		acts = _as_list(attrs.get("ex:hasActivity"))
		atms = _as_list(attrs.get("ex:hasAtmosphere"))

		def _normalize_values(values, remove_cat_prefix=False):
			cleaned = []
			for val in values:
				text = str(val).strip()
				if not text:
					continue
				if remove_cat_prefix and text.lower().startswith("cat:"):
					text = text[4:].strip()
				cleaned.append(text.lower())
			return cleaned

		cats_clean = _normalize_values(cats, remove_cat_prefix=True)
		acts_clean = _normalize_values(acts)
		atms_clean = _normalize_values(atms)

		cat_str = ", ".join(cats_clean[:2]) if cats_clean else "None"
		act_str = ", ".join(acts_clean[:2]) if acts_clean else "None"
		atm_str = ", ".join(atms_clean[:2]) if atms_clean else "None"
		return f"kategori: {cat_str}; aktivitas: {act_str}; suasana: {atm_str}"

	formatted = []
	for item_id in item_ids:
		fac = facility_catalog.get(item_id, {})
		name = fac.get("name") or "None"
		semantic_ctx = _semantic_context_for_facility(fac)
		formatted.append(f"[{item_id}] {name} [{semantic_ctx}]")
	return ", ".join(formatted)


def format_facility_context(
	candidate_item,
	facility_context_cache,
	facility_catalog,
	include_facility_context=True,
):
	if not include_facility_context:
		return "Fasilitas disekitar:\na. Restoran : None\nb. Akomodasi : None"

	item_id = str(candidate_item.get("item_id", ""))
	ctx = facility_context_cache.get(item_id, {})

	rest = _format_facility_recommendations(ctx.get("restaurants", []), facility_catalog)
	accom = _format_facility_recommendations(ctx.get("accommodations", []), facility_catalog)

	return (
		"Fasilitas disekitar:\n"
		f"a. Restoran : {rest if rest else 'None'}\n"
		f"b. Akomodasi : {accom if accom else 'None'}"
	)
