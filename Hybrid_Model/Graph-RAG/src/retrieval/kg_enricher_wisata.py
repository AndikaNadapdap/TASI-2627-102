import json
from typing import Dict, List, Optional
import logging

from ..graph.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)

_REL_DISTRICT = "hasDistrict"
_REL_REGENCY  = "hasRegency"
_REL_CATEGORY = "hasCategory"


class KGEnricherWisata:

    NEGATIVE_ATTRIBUTES = {
        'Rusak','Kotor','Sempit','Berlubang','Buruk','Kumuh',
        'Tidak_Nyaman','Jelek','Berbahaya','Kotor_Sekali',
        'Kasar','Lambat','Kurang_terawat','Jorok','Bau',
        'Licin','Terbengkalai','Tidak_Terawat','Tidak_Ramah',
        'Mahal',
    }

    NEGATIVE_PREFIXES = ('Tidak_', 'Kurang_', 'Tidak ')

    POLARITY_PAIRS = [
        ('Tenang',  'Ramai'),
        ('Bersih',  'Kotor'),
        ('Luas',    'Sempit'),
        ('Baik',    'Rusak'),
        ('Nyaman',  'Tidak_Nyaman'),
        ('Indah',   'Jelek'),
        ('Terawat', 'Rusak'),
        ('Aman',    'Berbahaya'),
        ('Ramah',   'Kasar'),
        ('Ramah',   'Tidak_Ramah'),
        ('Cepat',   'Lambat'),
        ('Murah',   'Mahal'),
        ('Gratis',  'Mahal'),
    ]

    def __init__(self, neo4j_client: Neo4jClient, config: Dict):

        self.client = neo4j_client
        self.config = config

        if 'retrieval' not in config:
            config['retrieval'] = {}
        if 'enrichment' not in config['retrieval']:
            config['retrieval']['enrichment'] = {}

        self.enrichment_config = config['retrieval']['enrichment']

        if 'include_spatial' not in self.enrichment_config:
            self.enrichment_config['include_spatial'] = True
        if 'include_nearby' not in self.enrichment_config:
            self.enrichment_config['include_nearby'] = True
        if 'max_nearby_items' not in self.enrichment_config:
            self.enrichment_config['max_nearby_items'] = 10
        if 'max_distance_km' not in self.enrichment_config:
            self.enrichment_config['max_distance_km'] = 25.0

        self.mode = str(config.get('runtime', {}).get('mode', 'ss')).strip().lower()
        self.is_semantic_spatial = self.mode == 'ss'

        self.include_spatial = bool(self.enrichment_config['include_spatial'])
        self.include_nearby  = bool(self.enrichment_config['include_nearby'])

        if not self.is_semantic_spatial:
            self.include_spatial = False
            self.include_nearby = False

        self.max_nearby   = int(self.enrichment_config['max_nearby_items'])
        self.max_distance = float(self.enrichment_config['max_distance_km'])

    def _is_negative_value(self, value: str) -> bool:

        if value in self.NEGATIVE_ATTRIBUTES:
            return True
        for prefix in self.NEGATIVE_PREFIXES:
            if value.startswith(prefix):
                return True
        return False

    def _clean_item_attributes(
        self, attributes: Dict[str, List[str]]
    ) -> Dict[str, List[str]]:

        cleaned = {}
        for attr_type, values in attributes.items():

            filtered = [v for v in values if not self._is_negative_value(v)]

            filtered_set = set(filtered)
            remove_set   = set()
            for pos, neg in self.POLARITY_PAIRS:
                if pos in filtered_set and neg in filtered_set:
                    remove_set.add(neg)

            filtered = [v for v in filtered if v not in remove_set]
            if filtered:
                cleaned[attr_type] = filtered

        return cleaned

    @staticmethod
    def _get_relation_values(attributes: Dict[str, List[str]], relation_name: str) -> List[str]:
        """Return values for relation regardless of prefix (e.g., ex:hasCategory)."""
        values: List[str] = []
        for rel_key, rel_values in attributes.items():
            key_suffix = rel_key.split(':')[-1] if ':' in rel_key else rel_key
            if rel_key == relation_name or key_suffix == relation_name:
                for value in rel_values:
                    if value not in values:
                        values.append(value)
        return values

    def fetch_items_bulk(self, item_ids: List[str]) -> Dict[str, Dict]:
        query = """
        MATCH (i:Item)-[:REFERS_TO]->(e:Entity)
        WHERE i.item_id IN $item_ids AND i.domain='wisata'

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
            i.item_id         AS item_id,
            e.entity_id       AS entity,
            i.rating          AS rating,
            i.count_review    AS count_review,
            {region_expr}  AS region,
            collect(DISTINCT {{type: r.relation, value: attr.name}}) AS attributes,
            {districts_expr} AS districts,
            {regencies_expr} AS regencies
        """

        results = self.client.execute_query(query, {"item_ids": item_ids})

        items: Dict[str, Dict] = {}

        for row in results:
            item_id = row["item_id"]
            entity  = row["entity"]
            name    = entity.replace("res:", "").replace("_", " ")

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

            district_vals: List[str] = self._get_relation_values(attr_dict, _REL_DISTRICT)
            regency_vals:  List[str] = self._get_relation_values(attr_dict, _REL_REGENCY)
            category_vals: List[str] = self._get_relation_values(attr_dict, _REL_CATEGORY)

            items[item_id] = {
                "item_id":      item_id,
                "name":         name,
                "rating":       row["rating"],
                "count_review": row["count_review"],
                "category":     category_vals or None,
                "attributes":   attr_dict,
            }

            if self.include_spatial:
                items[item_id]["district"] = district_vals or None
                items[item_id]["regency"] = regency_vals or None
                items[item_id]["spatial"] = {"region": row["region"]} if row["region"] else None

        return items

    # =====================================================
    # BULK NEARBY FETCH
    # =====================================================

    def fetch_nearby_bulk(self, item_ids: List[str]) -> Dict[str, Dict]:

        query = """
        MATCH (i:Item)-[:REFERS_TO]->(e1:Entity)-[r:NEARBY]->(e2:Entity)
        WHERE i.item_id IN $item_ids
        AND (r.distance_km <= $max_distance OR r.distance_km IS NULL)
        OPTIONAL MATCH (f:Item {domain: 'facility'})-[:REFERS_TO]->(e2)

        RETURN
            i.item_id      AS item_id,
            r.type         AS nearby_type,
            f.item_id      AS nearby_item_id,
            e2.entity_id   AS nearby_entity_id,
            r.distance_km  AS distance
        """

        results = self.client.execute_query(
            query,
            {"item_ids": item_ids, "max_distance": self.max_distance},
        )

        nearby_map: Dict[str, Dict] = {}

        for r in results:
            item_id = r["item_id"]
            if item_id not in nearby_map:
                nearby_map[item_id] = {"restaurants": [], "accommodations": []}

            nearby_item_id = r.get("nearby_item_id")
            if not nearby_item_id:
                continue

            entry = {"item_id": nearby_item_id, "distance_km": r["distance"]}
            t = r["nearby_type"].lower()

            if "restaurant" in t:
                nearby_map[item_id]["restaurants"].append(entry)
            elif "akomod" in t:
                nearby_map[item_id]["accommodations"].append(entry)

        for _, groups in nearby_map.items():
            for key in ("restaurants", "accommodations"):
                groups[key] = sorted(
                    groups[key],
                    key=lambda x: (x.get("distance_km") is None, x.get("distance_km")),
                )[: self.max_nearby]

        return nearby_map

    @staticmethod
    def _build_item_text_summary(item: Dict) -> str:

        name     = item.get("name", item["item_id"])
        rating   = item.get("rating")
        n_review = item.get("count_review")

        category_vals = item.get("category") or []
        category_str = ", ".join(category_vals) if category_vals else "None"

        rating_str = (
            f"{rating:.1f} ({n_review} reviews)"
            if rating is not None
            else "None"
        )

        parts = [
            f"{name}",
            f"Category: {category_str}",
        ]

        district_vals = item.get("district") or []
        regency_vals = item.get("regency") or []
        parts.append(f"District: {', '.join(district_vals) if district_vals else 'None'}")
        parts.append(f"Regency: {', '.join(regency_vals) if regency_vals else 'None'}")

        parts.append(f"Rating: {rating_str}")
        return " | ".join(parts)


    def enrich_candidates(
        self,
        user_candidates: Dict[str, List[str]],
        lane_meta: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> Dict:
        logger.info(f"Enriching candidates for {len(user_candidates)} users")

        all_items: set = set()
        for items in user_candidates.values():
            all_items.update(items)
        all_items_list = list(all_items)

        logger.info(f"Unique items to enrich: {len(all_items_list)}")

        items_data = self.fetch_items_bulk(all_items_list)

        if self.include_nearby:
            nearby_data = self.fetch_nearby_bulk(all_items_list)
            for item_id, nb in nearby_data.items():
                if item_id in items_data:
                    items_data[item_id]["nearby"] = nb

        flat_lane: Dict[str, str] = {}
        if lane_meta:
            for uid, item_lane_map in lane_meta.items():
                for item_id, lane_tag in item_lane_map.items():
                    if item_id in flat_lane:
                        if flat_lane[item_id] != lane_tag:
                            flat_lane[item_id] = "both"
                    else:
                        flat_lane[item_id] = lane_tag

        for item_id, item in items_data.items():
            item["retrieval_lane"] = flat_lane.get(item_id)
            item["text_summary"]   = self._build_item_text_summary(item)

        return {
            "items":           items_data,
            "user_candidates": user_candidates,
            "lane_meta":       lane_meta or {},
        }

    def save_enriched_to_json(self, enriched: Dict, output_path: str) -> None:

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(enriched, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved enriched candidates to {output_path}")