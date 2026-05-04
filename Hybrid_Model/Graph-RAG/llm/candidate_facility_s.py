"""
Semantic-only facility candidate selection (mode s) — Item-to-Item Cosine Similarity.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Set, Tuple

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize as sk_normalize
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# UTILITAS DASAR
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# LANGKAH 1 — TEXT REPRESENTATION & HYBRID ITEM VECTORS (TF-IDF + SVD)
# ─────────────────────────────────────────────────────────────────────────────

def _build_text_repr(item: dict) -> str:
    """Konversi field semantik item menjadi string teks untuk TF-IDF."""
    attrs = item.get("attributes", {}) or {}
    parts: List[str] = []

    cats = _as_list(item.get("category")) + _as_list(attrs.get("ex:hasCategory"))
    parts.extend(str(c).lower().strip() for c in cats if c)

    for a in _as_list(attrs.get("ex:hasActivity")):
        if a:
            parts.append(str(a).lower().strip())

    for a in _as_list(attrs.get("ex:hasAtmosphere")):
        if a:
            parts.append(str(a).lower().strip())

    for s in _as_list(attrs.get("ex:suitableFor")):
        if s:
            parts.append(str(s).lower().strip())

    name = item.get("name") or ""
    if name:
        parts.append(str(name).lower().strip())

    summary = item.get("text_summary") or ""
    if summary:
        parts.append(str(summary).lower().strip())

    return " ".join(parts) if parts else "unknown"


def build_item_vectors(
    item_catalog: dict,
    facility_catalog: dict,
    n_components: int = 100,
) -> Dict[str, np.ndarray]:
    """Build vektor hybrid d=100 (TF-IDF + SVD) untuk semua item."""
    if not _SKLEARN_AVAILABLE:
        raise ImportError("scikit-learn diperlukan. Install: pip install scikit-learn")

    all_ids: List[str] = []
    all_texts: List[str] = []
    seen: Set[str] = set()

    for iid, item in item_catalog.items():
        sid = str(iid)
        if sid not in seen:
            seen.add(sid)
            all_ids.append(sid)
            all_texts.append(_build_text_repr(item))

    for fid, fac in facility_catalog.items():
        sid = str(fid)
        if sid not in seen:
            seen.add(sid)
            all_ids.append(sid)
            all_texts.append(_build_text_repr(fac))

    if not all_texts:
        return {}

    vectorizer = TfidfVectorizer(
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    n_comp = min(n_components, tfidf_matrix.shape[1] - 1, tfidf_matrix.shape[0] - 1)
    if n_comp < 2:
        dense = tfidf_matrix.toarray()[:, :n_components]
    else:
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense = svd.fit_transform(tfidf_matrix)

    dense = sk_normalize(dense, norm="l2")
    return {iid: dense[i] for i, iid in enumerate(all_ids)}


# ─────────────────────────────────────────────────────────────────────────────
# LANGKAH 2 — ITEM-TO-ITEM COSINE SIMILARITY MATRIX (Wisata x Facility)
# ─────────────────────────────────────────────────────────────────────────────

def _cosine_sim_vec(v1: Optional[np.ndarray], v2: Optional[np.ndarray]) -> float:
    if v1 is None or v2 is None:
        return 0.0
    return float(max(-1.0, min(1.0, np.dot(v1, v2))))


def build_similarity_matrix(
    item_vectors: Dict[str, np.ndarray],
    wisata_ids: Optional[Set[str]] = None,
    facility_ids: Optional[Set[str]] = None,
) -> Dict[Tuple[str, str], float]:
    """Bangun Matriks M: {(wisata_id, facility_id): cosine_sim}."""
    if wisata_ids is None:
        wisata_ids = {iid for iid in item_vectors if "WISA" in str(iid).upper()}
    if facility_ids is None:
        facility_ids = {
            iid for iid in item_vectors
            if "REST" in str(iid).upper() or "HOTL" in str(iid).upper()
        }

    similarity_matrix: Dict[Tuple[str, str], float] = {}
    for wid in wisata_ids:
        vw = item_vectors.get(wid)
        if vw is None:
            continue
        for fid in facility_ids:
            vf = item_vectors.get(fid)
            if vf is None:
                continue
            similarity_matrix[(wid, fid)] = _cosine_sim_vec(vw, vf)

    return similarity_matrix


# ─────────────────────────────────────────────────────────────────────────────
# LANGKAH 3 — TOP-3 FACILITY PER WISATA (Semantic Pruning)
# ─────────────────────────────────────────────────────────────────────────────

def _select_top_k_by_similarity(
    wisata_id: str,
    facility_ids: List[str],
    similarity_matrix: Dict[Tuple[str, str], float],
    sem_threshold: float,
    top_k: int,
) -> Tuple[List[str], str]:
    """Pilih top-k facility berdasarkan cosine similarity dari Matriks M.

    1. Filter dengan sem_threshold.
    2. Jika tidak ada yang lolos → fallback ambil top-k tanpa filter.
    3. Ambil top-k berdasarkan skor tertinggi.
    """
    scored = [
        (similarity_matrix.get((wisata_id, fid), 0.0), fid)
        for fid in facility_ids
    ]
    scored.sort(key=lambda x: x[0], reverse=True)

    # Filter dengan threshold
    passed = [(score, fid) for score, fid in scored if score >= sem_threshold]

    if passed:
        selected = [fid for _, fid in passed[:top_k]]
        source = "semantic"
    else:
        # Fallback: ambil top-k tanpa filter
        selected = [fid for _, fid in scored[:top_k]]
        source = "semantic_fallback"

    return selected, source


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CACHE BUILDER (PUBLIC API)
# ─────────────────────────────────────────────────────────────────────────────

def build_facility_context_cache_for_semantic(
    raw_candidates: dict,
    item_catalog: dict,
    facility_catalog: dict,
    max_facility_items: int = 3,
    include_facility_context: bool = True,
    sem_threshold: float = 0.5,
    vector_dim: int = 100,
) -> dict:
    """Pipeline Semantic-Only: Top-3 facility per wisata via Cosine Similarity Matrix.

    Cache key: item_id (per-item, tidak bergantung user).
    """
    cache: dict = {}
    if not include_facility_context:
        return cache

    # Langkah 1: Build Hybrid Item Vectors
    print(
        f"[CACHE] Langkah 1: Building hybrid item vectors (TF-IDF + SVD d={vector_dim})...",
        flush=True,
    )
    item_vectors = build_item_vectors(item_catalog, facility_catalog, n_components=vector_dim)
    print(f"[CACHE] Item vectors built: {len(item_vectors)} items.", flush=True)

    # Langkah 2: Build Similarity Matrix M
    print("[CACHE] Langkah 2: Building Item-to-Item Similarity Matrix M...", flush=True)
    wisata_ids   = set(str(iid) for iid in item_catalog.keys())
    facility_ids = set(str(fid) for fid in facility_catalog.keys())
    similarity_matrix = build_similarity_matrix(item_vectors, wisata_ids, facility_ids)
    print(
        f"[CACHE] Similarity Matrix M: {len(similarity_matrix)} pairs "
        f"({len(wisata_ids)} wisata x {len(facility_ids)} facility).",
        flush=True,
    )

    # Pre-group facility by type (efisiensi)
    rest_fac_ids  = [fid for fid, fac in facility_catalog.items() if _item_type(fac) == "restaurant"]
    accom_fac_ids = [fid for fid, fac in facility_catalog.items() if _item_type(fac) == "accommodation"]
    print(
        f"[CACHE] Facility grouped: {len(rest_fac_ids)} restaurant, "
        f"{len(accom_fac_ids)} accommodation.",
        flush=True,
    )

    # Langkah 3: Per wisata → Top-3 facility via cosine similarity
    print("[CACHE] Langkah 3: Selecting Top-3 facility per wisata...", flush=True)
    total = len(wisata_ids)

    for idx, item_id in enumerate(wisata_ids, 1):
        rest_selected, rest_source = _select_top_k_by_similarity(
            wisata_id=item_id,
            facility_ids=rest_fac_ids,
            similarity_matrix=similarity_matrix,
            sem_threshold=sem_threshold,
            top_k=max_facility_items,
        )
        accom_selected, accom_source = _select_top_k_by_similarity(
            wisata_id=item_id,
            facility_ids=accom_fac_ids,
            similarity_matrix=similarity_matrix,
            sem_threshold=sem_threshold,
            top_k=max_facility_items,
        )

        cache[item_id] = {
            "restaurants":    rest_selected,
            "accommodations": accom_selected,
            "source": {
                "restaurants":    rest_source,
                "accommodations": accom_source,
            },
        }

        if idx % 100 == 0 or idx == total:
            print(f"  [{idx}/{total}] wisata cached", flush=True)

    print(f"[CACHE] Done. Total cache entries: {len(cache)}", flush=True)
    return cache