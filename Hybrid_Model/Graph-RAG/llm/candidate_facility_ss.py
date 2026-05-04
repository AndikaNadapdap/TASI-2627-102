"""
Spatial-only facility candidate selection utilities (mode ss).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

try:
    from llm import context_ss
except ImportError:
    import context_ss


def _as_list(value):
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]


def _item_type(facility_item) -> str:
    item_id = str(facility_item.get("item_id", "")).upper()
    categories = [str(c).lower() for c in _as_list(facility_item.get("category"))]

    if "REST" in item_id or any(
        k in c for c in categories for k in ["restoran", "cafe", "kedai", "makan"]
    ):
        return "restaurant"
    if "HOTL" in item_id or any(
        k in c for c in categories for k in ["hotel", "penginapan", "homestay", "villa", "resort"]
    ):
        return "accommodation"
    return "other"

def _select_facility_nearby_only(
    wisata_item: dict,
    facility_type: str,
    limit: int,
    facility_catalog: dict,
) -> Tuple[List[str], str]:

    nearby_key = "restaurants" if facility_type == "restaurant" else "accommodations"
    nearby_list = (wisata_item.get("nearby", {}) or {}).get(nearby_key, []) or []

    selected = []
    seen = set()

    nearby_sorted = sorted(
        nearby_list,
        key=lambda e: float((e or {}).get("distance_km") or 999999.0)
    )

    for entry in nearby_sorted:
        item_id = str((entry or {}).get("item_id", ""))
        if not item_id:
            continue

        fac = facility_catalog.get(item_id)
        if not fac or _item_type(fac) != facility_type:
            continue

        if item_id in seen:
            continue

        seen.add(item_id)
        selected.append(item_id)

        if len(selected) >= limit:
            break

    source = "nearby" if selected else "none"
    return selected, source


def _candidate_ids_for_cache(raw_candidates: dict) -> set:
    unique_item_ids = set()
    for items in raw_candidates.values():
        for item_id in items or []:
            unique_item_ids.add(str(item_id))
    return unique_item_ids


def build_facility_context_cache_for_spatial_semantic(
    raw_candidates: dict,
    item_catalog: dict,
    facility_catalog: dict,
    max_facility_items: int = 3,
    include_facility_context: bool = True,
) -> dict:
    cache = {}
    if not include_facility_context:
        return cache

    unique_item_ids = _candidate_ids_for_cache(raw_candidates)
    total = len(unique_item_ids)

    print(f"[CACHE] Nearby-only mode: processing {total} wisata items...", flush=True)

    for idx, item_id in enumerate(unique_item_ids, 1):
        wisata_item = item_catalog.get(item_id)
        if wisata_item is None:
            cache[item_id] = {
                "restaurants":    [],
                "accommodations": [],
                "source": {
                    "restaurants":    "none",
                    "accommodations": "none",
                },
            }
            continue

        rest_items, rest_source = _select_facility_nearby_only(
            wisata_item=wisata_item,
            facility_type="restaurant",
            limit=max_facility_items,
            facility_catalog=facility_catalog,
        )
        accom_items, accom_source = _select_facility_nearby_only(
            wisata_item=wisata_item,
            facility_type="accommodation",
            limit=max_facility_items,
            facility_catalog=facility_catalog,
        )

        cache[item_id] = {
            "restaurants":    rest_items,
            "accommodations": accom_items,
            "source": {
                "restaurants":    rest_source,
                "accommodations": accom_source,
            },
        }

        if idx % 100 == 0 or idx == total:
            print(f"  [{idx}/{total}] items cached", flush=True)

    print(f"[CACHE] Done. Total cache entries: {len(cache)}", flush=True)
    return cache