import json
import logging
from typing import Dict, List, Optional

from ..graph.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)

_REL_DISTRICT = "hasDistrict"
_REL_REGENCY = "hasRegency"
_REL_CATEGORY = "hasCategory"


class KGEnricherFacility:
	"""Enrich facility items for semantic and semantic-spatial modes."""

	NEGATIVE_ATTRIBUTES = {
		"Rusak", "Kotor", "Sempit", "Berlubang", "Buruk", "Kumuh",
		"Tidak_Nyaman", "Jelek", "Berbahaya", "Kotor_Sekali",
		"Kasar", "Lambat", "Kurang_terawat", "Jorok", "Bau",
		"Licin", "Terbengkalai", "Tidak_Terawat", "Tidak_Ramah",
		"Mahal",
	}

	NEGATIVE_PREFIXES = ("Tidak_", "Kurang_", "Tidak ")

	POLARITY_PAIRS = [
		("Tenang", "Ramai"),
		("Bersih", "Kotor"),
		("Luas", "Sempit"),
		("Baik", "Rusak"),
		("Nyaman", "Tidak_Nyaman"),
		("Indah", "Jelek"),
		("Terawat", "Rusak"),
		("Aman", "Berbahaya"),
		("Ramah", "Kasar"),
		("Ramah", "Tidak_Ramah"),
		("Cepat", "Lambat"),
		("Murah", "Mahal"),
		("Gratis", "Mahal"),
	]

	def __init__(self, neo4j_client: Neo4jClient, config: Dict):
		self.client = neo4j_client
		self.config = config

		if "retrieval" not in config:
			config["retrieval"] = {}
		if "enrichment" not in config["retrieval"]:
			config["retrieval"]["enrichment"] = {}

		self.enrichment_config = config["retrieval"]["enrichment"]
		self.mode = str(config.get("runtime", {}).get("mode", "ss")).strip().lower()
		self.is_semantic_spatial = self.mode == "ss"
		self.include_spatial = bool(self.enrichment_config.get("include_spatial", True)) and self.is_semantic_spatial

	def _is_negative_value(self, value: str) -> bool:
		if value in self.NEGATIVE_ATTRIBUTES:
			return True
		for prefix in self.NEGATIVE_PREFIXES:
			if value.startswith(prefix):
				return True
		return False

	def _clean_item_attributes(self, attributes: Dict[str, List[str]]) -> Dict[str, List[str]]:
		cleaned = {}
		for attr_type, values in attributes.items():
			filtered = [v for v in values if not self._is_negative_value(v)]

			filtered_set = set(filtered)
			remove_set = set()
			for pos, neg in self.POLARITY_PAIRS:
				if pos in filtered_set and neg in filtered_set:
					remove_set.add(neg)

			filtered = [v for v in filtered if v not in remove_set]
			if filtered:
				cleaned[attr_type] = filtered

		return cleaned

	@staticmethod
	def _get_relation_values(attributes: Dict[str, List[str]], relation_name: str) -> List[str]:
		values: List[str] = []
		for rel_key, rel_values in attributes.items():
			key_suffix = rel_key.split(":")[-1] if ":" in rel_key else rel_key
			if rel_key == relation_name or key_suffix == relation_name:
				for value in rel_values:
					if value not in values:
						values.append(value)
		return values

	def fetch_items_bulk(self, item_ids: List[str]) -> Dict[str, Dict]:
		query = """
		MATCH (i:Item)-[:REFERS_TO]->(e:Entity)
		WHERE i.item_id IN $item_ids AND i.domain='facility'

		OPTIONAL MATCH (e)-[r:HAS_ATTRIBUTE]->(attr:Attribute)
		"""

		if self.include_spatial:
			query += """
		OPTIONAL MATCH (e)-[:LOCATED_IN {type: 'hasDistrict'}]->(district:Region)
		OPTIONAL MATCH (e)-[:LOCATED_IN {type: 'hasRegency'}]->(regency:Region)
		OPTIONAL MATCH (e)-[:LOCATED_IN]->(region:Region)
		"""

		region_expr = "region.region_id" if self.include_spatial else "null"
		districts_expr = "collect(DISTINCT district.region_id)" if self.include_spatial else "[]"
		regencies_expr = "collect(DISTINCT regency.region_id)" if self.include_spatial else "[]"

		query += f"""
		RETURN
			i.item_id      AS item_id,
			e.entity_id    AS entity,
			i.rating       AS rating,
			i.count_review AS count_review,
			{region_expr} AS region,
			collect(DISTINCT {{type: r.relation, value: attr.name}}) AS attributes,
			{districts_expr} AS districts,
			{regencies_expr} AS regencies
		"""

		rows = self.client.execute_query(query, {"item_ids": item_ids})
		items: Dict[str, Dict] = {}

		for row in rows:
			item_id = row["item_id"]
			entity = row["entity"]
			name = entity.replace("res:", "").replace("_", " ")

			attr_dict: Dict[str, List[str]] = {}
			for a in row["attributes"]:
				if a["type"] is None:
					continue
				attr_dict.setdefault(a["type"], [])
				if a["value"] not in attr_dict[a["type"]]:
					attr_dict[a["type"]].append(a["value"])

			if self.include_spatial:
				district_from_loc = [v for v in row.get("districts", []) if v]
				regency_from_loc = [v for v in row.get("regencies", []) if v]

				attr_dict.setdefault(_REL_DISTRICT, [])
				for value in district_from_loc:
					if value not in attr_dict[_REL_DISTRICT]:
						attr_dict[_REL_DISTRICT].append(value)

				attr_dict.setdefault(_REL_REGENCY, [])
				for value in regency_from_loc:
					if value not in attr_dict[_REL_REGENCY]:
						attr_dict[_REL_REGENCY].append(value)

			attr_dict = self._clean_item_attributes(attr_dict)

			category_vals = self._get_relation_values(attr_dict, _REL_CATEGORY)
			district_vals = self._get_relation_values(attr_dict, _REL_DISTRICT)
			regency_vals = self._get_relation_values(attr_dict, _REL_REGENCY)

			item = {
				"item_id": item_id,
				"name": name,
				"rating": row["rating"],
				"count_review": row["count_review"],
				"category": category_vals or None,
				"attributes": attr_dict,
			}
			if self.include_spatial:
				item["district"] = district_vals or None
				item["regency"] = regency_vals or None
				item["spatial"] = {"region": row["region"]} if row["region"] else None

			items[item_id] = item

		return items

	@staticmethod
	def _build_item_text_summary(item: Dict) -> str:
		name = item.get("name", item["item_id"])
		rating = item.get("rating")
		n_review = item.get("count_review")

		category_vals = item.get("category") or []
		category_str = ", ".join(category_vals) if category_vals else "None"
		district_vals = item.get("district") or []
		regency_vals = item.get("regency") or []
		rating_str = f"{rating:.1f} ({n_review} reviews)" if rating is not None else "None"

		return (
			f"{name} | Category: {category_str} | "
			f"District: {', '.join(district_vals) if district_vals else 'None'} | "
			f"Regency: {', '.join(regency_vals) if regency_vals else 'None'} | "
			f"Rating: {rating_str}"
		)

	def build_region_district_index(self, items_data: Dict[str, Dict]) -> Dict[str, Dict[str, List[str]]]:
		"""Build Region -> District -> [facility item_id] index for ss mode mapping."""
		index: Dict[str, Dict[str, List[str]]] = {}

		for item_id, item in items_data.items():
			regencies = item.get("regency") or []
			districts = item.get("district") or ["None"]
			spatial = item.get("spatial") or {}
			region = regencies[0] if regencies else (spatial.get("region") or "None")

			if region not in index:
				index[region] = {}

			for district in districts:
				if district not in index[region]:
					index[region][district] = []
				index[region][district].append(item_id)

		for region in index:
			for district in index[region]:
				index[region][district] = sorted(list(dict.fromkeys(index[region][district])))

		return index

	def enrich_candidates(
		self,
		user_candidates: Dict[str, List[str]],
		lane_meta: Optional[Dict[str, Dict[str, str]]] = None,
	) -> Dict:
		all_items: set = set()
		for ids in user_candidates.values():
			all_items.update(ids)
		all_item_ids = list(all_items)

		logger.info("Enriching facility items: %s", len(all_item_ids))
		items_data = self.fetch_items_bulk(all_item_ids)

		flat_lane: Dict[str, str] = {}
		if lane_meta:
			for _, item_lane_map in lane_meta.items():
				for item_id, lane_tag in item_lane_map.items():
					if item_id in flat_lane and flat_lane[item_id] != lane_tag:
						flat_lane[item_id] = "both"
					else:
						flat_lane[item_id] = lane_tag

		for item_id, item in items_data.items():
			item["retrieval_lane"] = flat_lane.get(item_id)
			item["text_summary"] = self._build_item_text_summary(item)

		payload = {
			"items": items_data,
			"user_candidates": user_candidates,
			"lane_meta": lane_meta or {},
		}

		if self.is_semantic_spatial:
			payload["region_district_index"] = self.build_region_district_index(items_data)

		return payload

	def save_enriched_to_json(self, enriched: Dict, output_path: str) -> None:
		with open(output_path, "w", encoding="utf-8") as f:
			json.dump(enriched, f, ensure_ascii=False, indent=2)
		logger.info("Saved enriched facility candidates to %s", output_path)

