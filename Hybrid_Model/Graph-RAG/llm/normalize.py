import re


def normalize_user_key_map_s(raw_map):
	return {str(k): v for k, v in raw_map.items()}


def normalize_user_key_map_ss(raw_map):
	normalized = {}
	for k, v in raw_map.items():
		key = str(k).strip()
		if not key:
			continue
		normalized[key] = v
	return normalized


def canonical_user_id(value):
	return re.sub(r"[^A-Za-z0-9]", "", str(value or "")).upper()


def user_key_variants(value):
	raw = str(value or "")
	if not raw:
		return []

	variants = {
		raw,
		raw.strip(),
		raw.upper(),
		raw.strip().upper(),
		canonical_user_id(raw),
	}

	cleaned = re.sub(r"[\[\](){}]", "", raw)
	parts = re.split(r"[:|/\\,;\s]+", cleaned)
	for part in parts:
		part = part.strip()
		if not part:
			continue
		variants.update({part, part.upper(), canonical_user_id(part)})

	return [v for v in variants if v]


def build_user_profile_index(pref_map):
	index = {}
	for k, v in pref_map.items():
		key_candidates = set(user_key_variants(k))

		payload_uid = ""
		if isinstance(v, dict):
			payload_uid = v.get("user_id", "")
			if payload_uid:
				key_candidates.update(user_key_variants(payload_uid))

		for candidate in key_candidates:
			if candidate:
				index[candidate] = v

	return index


def resolve_user_profile(uid, user_profile_index, user_preferences):
	for key in user_key_variants(uid):
		if key in user_profile_index:
			return user_profile_index[key]

	target = canonical_user_id(uid)
	if target:
		for k, v in user_preferences.items():
			if canonical_user_id(k) == target:
				return v if isinstance(v, dict) else {}
			if isinstance(v, dict):
				payload_uid = v.get("user_id", "")
				if canonical_user_id(payload_uid) == target:
					return v

	return {}


def normalize_raw_candidates_s(raw_map):
	normalized = {}
	for uid, items in normalize_user_key_map_s(raw_map).items():
		normalized[uid] = [str(item_id) for item_id in items]
	return normalized


def normalize_raw_candidates_ss(raw_map):
	normalized = {}
	for uid, items in normalize_user_key_map_ss(raw_map).items():
		normalized[uid] = [str(item_id) for item_id in items]
	return normalized


def normalize_item_catalog_s(raw_data):
	if not isinstance(raw_data, dict):
		return {}

	normalized = {}
	for item_id, item_obj in raw_data.items():
		if isinstance(item_obj, dict):
			obj = dict(item_obj)
			obj["item_id"] = str(obj.get("item_id", item_id))
			obj["name"] = obj.get("name", "")
			normalized[str(item_id)] = obj
	return normalized


def normalize_item_catalog_ss(raw_data):
	return normalize_item_catalog_s(raw_data)


def normalize_facility_catalog_s(raw_data):
	if not isinstance(raw_data, dict):
		return {}

	source_items = raw_data.get("items", raw_data)
	if not isinstance(source_items, dict):
		return {}

	normalized = {}
	for item_id, item_obj in source_items.items():
		if isinstance(item_obj, dict):
			obj = dict(item_obj)
			obj["item_id"] = str(obj.get("item_id", item_id))
			obj["name"] = obj.get("name", "")
			normalized[str(item_id)] = obj

	return normalized


def normalize_facility_catalog_ss(raw_data):
	if not isinstance(raw_data, dict):
		return {}, {}

	source_items = raw_data.get("items", raw_data)
	region_district_index = raw_data.get("region_district_index", {})
	if not isinstance(source_items, dict):
		return {}, {}

	normalized = {}
	for item_id, item_obj in source_items.items():
		if isinstance(item_obj, dict):
			obj = dict(item_obj)
			obj["item_id"] = str(obj.get("item_id", item_id))
			obj["name"] = obj.get("name", "")
			normalized[str(item_id)] = obj

	if not isinstance(region_district_index, dict):
		region_district_index = {}

	return normalized, region_district_index


normalize_user_key_map = normalize_user_key_map_ss
normalize_raw_candidates = normalize_raw_candidates_ss
normalize_item_catalog = normalize_item_catalog_ss
normalize_facility_catalog = normalize_facility_catalog_ss
