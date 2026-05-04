"""
User Profiler Module

Extracts user preferences from graph based on their interaction history.
Uses both target (wisata train) and source (facility) domains.
"""

import json
from typing import Dict, List, Set
import logging
from collections import Counter

from ..graph.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)


class UserProfiler:
    """
    Extract user preferences from graph interactions.
    Applies Frequency-Based Preference Scoring with conflict resolution.
    """

    NEGATIVE_ATTRIBUTES: Set[str] = {
        'Rusak', 'Kotor', 'Sempit', 'Berlubang', 'Buruk', 'Kumuh',
        'Tidak_Nyaman', 'Jelek', 'Berbahaya', 'Kotor_Sekali',
        'Kasar', 'Lambat', 'Kurang_terawat', 'Jorok', 'Bau',
        'Licin', 'Terbengkalai', 'Tidak_Terawat', 'Tidak_Ramah',
        'Mahal',
    }

    NEGATIVE_PREFIXES: tuple = ('Tidak_', 'Kurang_', 'Tidak ')

    CONTEXTUAL_ATTRIBUTES: Set[str] = {
        'Curam', 'Menanjak', 'Berkelok', 'Jauh', 'Dekat',
        'Panjang', 'Pendek', 'Terjal',
    }

    POLARITY_PAIRS: List[tuple] = [
        ('Tenang',    'Ramai'),
        ('Bersih',    'Kotor'),
        ('Luas',      'Sempit'),
        ('Baik',      'Rusak'),
        ('Nyaman',    'Tidak_Nyaman'),
        ('Indah',     'Jelek'),
        ('Terawat',   'Rusak'),
        ('Aman',      'Berbahaya'),
        ('Ramah',     'Kasar'),
        ('Ramah',     'Tidak_Ramah'),
        ('Murah',     'Mahal'),
        ('Gratis',    'Mahal'),
    ]

    POLARITY_THRESHOLD: float = 0.3
    AMBIGUITY_EPSILON:  float = 0.05
    TOP_K_PER_CATEGORY: int   = 5

    PREFERENCE_ATTR_TYPES: Set[str] = {
        'ex:hasCategory',
        'ex:hasView',
        'ex:hasActivity',
        'ex:hasAtmosphere',
        'hasRegency',
        'ex:suitableFor',
        'ex:roadCondition',
        'dbo:roadCondition',
        'ex:accessibility',
        'ex:hasPhotoSpot',
        'ex:hasFacility',
    }

    ISSUE_ATTR_TYPES: Set[str] = {'ex:hasIssue'}

    def __init__(self, neo4j_client: Neo4jClient, config: Dict):
        self.client           = neo4j_client
        self.config           = config
        self.mode             = str(config.get('runtime', {}).get('mode', 'ss')).strip().lower()
        self.is_semantic_spatial = self.mode == 'ss'
        self.retrieval_config = config.get('retrieval', {}).get(
            'preference_extraction', {}
        )

        self.min_occurrences = int(self.retrieval_config.get('min_occurrences', 1))
        self.top_k           = int(self.retrieval_config.get('top_k_attributes', 5))
        self.polarity_threshold = float(
            self.retrieval_config.get('polarity_threshold', self.POLARITY_THRESHOLD)
        )
        self.ambiguity_epsilon = float(
            self.retrieval_config.get('ambiguity_epsilon', self.AMBIGUITY_EPSILON)
        )
        self.top_k_per_category = int(
            self.retrieval_config.get('top_k_per_category', self.TOP_K_PER_CATEGORY)
        )
        self.negative_rating = float(self.retrieval_config.get('negative_rating', 0.0))

        positive_ratings_cfg = self.retrieval_config.get('positive_ratings', [1.0])
        if isinstance(positive_ratings_cfg, (int, float, str)):
            positive_ratings_cfg = [positive_ratings_cfg]
        self.positive_ratings = [float(v) for v in positive_ratings_cfg]
        if not self.positive_ratings:
            self.positive_ratings = [1.0]

        self.rating_max: float = float(
            config.get('retrieval', {}).get('candidates', {}).get(
                'rating_max',
                config.get('transe', {}).get('rating_max', 5.0),
            )
        )

    def _is_negative_value(self, value: str) -> bool:
        """Return True if a value is negative by set membership or prefix pattern."""
        if value in self.NEGATIVE_ATTRIBUTES:
            return True
        for prefix in self.NEGATIVE_PREFIXES:
            if value.startswith(prefix):
                return True
        return False

    def _build_refined_preferences(
        self,
        all_attrs: Dict[str, List[str]],
        rating_by_item: Dict[str, float] = None,
        item_by_attr_occurrence: Dict[str, List[str]] = None,
    ) -> Dict[str, Dict[str, float]]:

        refined: Dict[str, Dict[str, float]] = {}

        for attr_type, values in all_attrs.items():
            if attr_type not in self.PREFERENCE_ATTR_TYPES:
                continue

            item_ids_for_type = (
                item_by_attr_occurrence.get(attr_type, [])
                if item_by_attr_occurrence else []
            )

            weighted_counter: Dict[str, float] = {}
            for idx, val in enumerate(values):
                if val in self.CONTEXTUAL_ATTRIBUTES:
                    continue
                if rating_by_item and idx < len(item_ids_for_type):
                    item_id = item_ids_for_type[idx]
                    weight  = (rating_by_item.get(item_id, self.rating_max)
                               / self.rating_max)
                else:
                    weight = 1.0
                weighted_counter[val] = weighted_counter.get(val, 0.0) + weight

            # min_occurrences berlaku sebagai threshold bobot minimum
            if self.min_occurrences > 1:
                weighted_counter = {
                    k: v for k, v in weighted_counter.items()
                    if v >= self.min_occurrences
                }

            # Step 2 — Constraint Overwrite
            weighted_counter = {
                k: v for k, v in weighted_counter.items()
                if not self._is_negative_value(k)
            }
            if not weighted_counter:
                continue

            # Step 3 — normalise to [0, 1]
            total = sum(weighted_counter.values())
            scores: Dict[str, float] = {
                k: v / total for k, v in weighted_counter.items()
            }

            # Step 4 — Polarity Filter with ambiguity detection
            for pos_attr, neg_attr in self.POLARITY_PAIRS:
                if pos_attr in scores and neg_attr in scores:
                    diff = abs(scores[pos_attr] - scores[neg_attr])
                    if diff <= self.ambiguity_epsilon:
                        scores.pop(pos_attr, None)
                        scores.pop(neg_attr, None)
                    elif scores[neg_attr] < self.polarity_threshold:
                        scores.pop(neg_attr)
                    elif scores[pos_attr] < self.polarity_threshold:
                        scores.pop(pos_attr)

            if not scores:
                continue

            # Step 5 — Top-K pruning
            top_items = sorted(
                scores.items(), key=lambda x: x[1], reverse=True
            )[: self.top_k_per_category]
            refined[attr_type] = {k: round(v, 4) for k, v in top_items}

        return refined

    def build_all_user_profiles(self) -> Dict[str, Dict]:
        """
        Build user profiles dari semua interaksi di graph.

        Menggabungkan versi terbaik dari dua definisi sebelumnya:
        - Filter user tanpa wisata interaction (dari versi pertama)
        - issues_to_avoid (dari versi kedua)
        - profile_source untuk traceability
        - rating_value dibaca untuk pembobotan atribut (penyesuaian baru)
        - avg_rating disimpan ke profile untuk candidate retrieval

        Returns:
            Dict mapping user_id -> profile dict
        """
        logger.info("Building user profiles (optimized multi-query)...")
        logger.info("Profiler mode: %s", self.mode)

        # --------------------------------------------------
        # QUERY 1: USER INTERACTIONS + RATING
        # Membaca rating_value dari edge INTERACTED.
        # coalesce memastikan backward-compatibility dengan graph lama
        # yang mungkin belum punya properti rating_value.
        # --------------------------------------------------
        query_interactions = """
        MATCH (u:User)-[inter:INTERACTED]->(i:Item)
        WHERE i.domain IN ['wisata', 'facility']
                WITH u, i, toFloat(coalesce(inter.rating_value, inter.rating, 0.0)) AS rating_value
                WHERE rating_value IN $positive_ratings
        RETURN
                        u.user_id   AS user_id,
                        i.item_id   AS item_id,
                        i.domain    AS domain,
                        rating_value AS rating_value
        """
        interactions = self.client.execute_query(
            query_interactions,
            {'positive_ratings': self.positive_ratings},
        )
        logger.info(f"Loaded {len(interactions)} interactions")
        logger.info(
            "Preference extraction uses only positive INTERACTED edges (rating in %s); negative_rating=%s",
            self.positive_ratings,
            self.negative_rating,
        )

        # --------------------------------------------------
        # QUERY 2: ITEM ATTRIBUTES
        # --------------------------------------------------
        query_attrs = """
        MATCH (i:Item)-[:REFERS_TO]->(e:Entity)-[r:HAS_ATTRIBUTE]->(attr:Attribute)
        WHERE NOT r.relation IN ['hasDistrict', 'hasRegency']
          AND NOT attr.name STARTS WITH 'dis:'
          AND NOT attr.name STARTS WITH 'reg:'
        RETURN
            i.item_id  AS item_id,
            r.relation AS attr_type,
            attr.name  AS attr_value
        """
        attr_rows = self.client.execute_query(query_attrs)
        logger.info(f"Loaded {len(attr_rows)} item attributes")

        region_rows = []
        if self.is_semantic_spatial:
            # --------------------------------------------------
            # QUERY 3: ITEM REGIONS (spatial enrichment, SS mode only)
            # --------------------------------------------------
            query_regions = """
            MATCH (i:Item)-[:REFERS_TO]->(e:Entity)-[:LOCATED_IN]->(r:Region)
            RETURN
                i.item_id  AS item_id,
                r.region_id AS region
            """
            region_rows = self.client.execute_query(query_regions)
            logger.info(f"Loaded {len(region_rows)} item regions")
        else:
            logger.info("Mode s: skip region enrichment (semantic-only profile)")

        # --------------------------------------------------
        # BUILD ITEM LOOKUP TABLES
        # --------------------------------------------------
        item_attrs: Dict[str, Dict[str, List[str]]] = {}
        for r in attr_rows:
            item_attrs.setdefault(r["item_id"], {}).setdefault(
                r["attr_type"], []
            ).append(r["attr_value"])

        item_regions: Dict[str, List[str]] = {}
        for r in region_rows:
            item_regions.setdefault(r["item_id"], []).append(r["region"])

        # --------------------------------------------------
        # BUILD USER INTERACTION STRUCTURE
        # Menyimpan rating_value per item agar dapat dipakai
        # saat pembobotan atribut di _build_refined_preferences.
        # --------------------------------------------------
        user_items:          Dict[str, Dict[str, List[str]]]   = {}
        user_attrs:          Dict[str, Dict[str, List[str]]]   = {}
        user_regions:        Dict[str, List[str]]               = {}
        # {user_id: {attr_type: [item_id, ...]}} — sejajar dengan user_attrs
        user_attr_item_ids:  Dict[str, Dict[str, List[str]]]   = {}
        # {user_id: {item_id: rating_value}}
        user_rating_by_item: Dict[str, Dict[str, float]]       = {}
        # Untuk menghitung avg rating per domain
        user_ratings_wisata:   Dict[str, List[float]] = {}
        user_ratings_facility: Dict[str, List[float]] = {}

        for r in interactions:
            user       = r["user_id"]
            item       = r["item_id"]
            domain     = r["domain"]
            rating_val = float(r.get("rating_value") or 1.0)

            user_items.setdefault(user, {"wisata": [], "facility": []})
            user_attrs.setdefault(user, {})
            user_attr_item_ids.setdefault(user, {})
            user_regions.setdefault(user, [])
            user_rating_by_item.setdefault(user, {})

            user_items[user][domain].append(item)
            user_rating_by_item[user][item] = rating_val

            # Kumpulkan rating per domain untuk avg_rating di profile
            if domain == "wisata":
                user_ratings_wisata.setdefault(user, []).append(rating_val)
            else:
                user_ratings_facility.setdefault(user, []).append(rating_val)

            # Attribute enrichment — sejajarkan item_id dengan nilai atribut
            if item in item_attrs:
                for attr_type, vals in item_attrs[item].items():
                    user_attrs[user].setdefault(attr_type, []).extend(vals)
                    # Simpan item_id sebanyak len(vals) agar sejajar dengan vals
                    user_attr_item_ids[user].setdefault(
                        attr_type, []
                    ).extend([item] * len(vals))

            # Region enrichment
            if item in item_regions:
                user_regions[user].extend(item_regions[item])

        profiles:       Dict[str, Dict] = {}
        skipped_users:  int = 0

        for user in user_items:
            wisata_items   = user_items[user]["wisata"]
            facility_items = user_items[user]["facility"]

            # Lewati user yang tidak punya interaksi wisata sama sekali
            # (tidak ada sinyal untuk membuat rekomendasi wisata)
            if len(wisata_items) == 0:
                skipped_users += 1
                continue

            # Bangun preferensi dengan pembobotan rating
            refined = self._build_refined_preferences(
                all_attrs           = user_attrs[user],
                rating_by_item      = user_rating_by_item.get(user, {}),
                item_by_attr_occurrence = user_attr_item_ids.get(user, {}),
            )

            prefs = {k: list(v.keys()) for k, v in refined.items()}

            region_counter = Counter(user_regions[user])
            top_regions    = [k for k, _ in region_counter.most_common(self.top_k)]
            if not self.is_semantic_spatial:
                top_regions = []

            # Issues dari item yang pernah dikunjungi
            issues_to_avoid: List[str] = sorted({
                v
                for attr_type, vals in user_attrs[user].items()
                if attr_type in self.ISSUE_ATTR_TYPES
                for v in vals
            })

            # Rata-rata rating per domain — berguna untuk retrieval lanjutan
            avg_rating_wisata = (
                round(sum(user_ratings_wisata[user]) / len(user_ratings_wisata[user]), 3)
                if user_ratings_wisata.get(user) else None
            )
            avg_rating_facility = (
                round(sum(user_ratings_facility[user]) / len(user_ratings_facility[user]), 3)
                if user_ratings_facility.get(user) else None
            )

            profiles[user] = {
                "user_id":               user,
                "preferences":           prefs,
                "refined_preferences":   refined,
                "issues_to_avoid":       issues_to_avoid,
                "visited_wisata_train":  wisata_items,
                "visited_facility":      facility_items,
                "num_wisata_train":      len(wisata_items),
                "num_facility":          len(facility_items),
                # Rating summary — opsional, dipakai retrieval lanjutan
                "avg_rating_wisata":     avg_rating_wisata,
                "avg_rating_facility":   avg_rating_facility,
                "profile_source":        f"graph_interactions_{self.mode}",
            }

            if self.is_semantic_spatial:
                profiles[user]["regions"] = top_regions

        logger.info(f"Skipped {skipped_users} users without wisata interactions")
        logger.info(f"Built {len(profiles)} user profiles")
        return profiles


    def save_profiles_to_json(self, profiles: Dict[str, Dict], output_path: str):
        """
        Save user profiles to JSON file.

        Args:
            profiles    : Dictionary of user profiles
            output_path : Path to output JSON file
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(profiles, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(profiles)} user profiles to {output_path}")