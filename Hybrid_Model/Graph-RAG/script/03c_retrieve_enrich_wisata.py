"""
Script 03c: Enrich Candidates with Knowledge Graph

Loads all target items from domains.target.item_file, queries Neo4j for full item
attributes, ratings, spatial data, and nearby POIs, then saves
enrich_item.json (item index only) ready for LLM re-ranking.

Run order: 03a → 03b → 03c

Output: data/retrieval_results/enrich_item.json
"""

import os
import sys
import argparse
import json
import yaml
import logging
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.graph.neo4j_client import Neo4jClient
from src.retrieval.kg_enricher_wisata import KGEnricherWisata

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _load_config() -> dict:
    """Load Graph-RAG config with compatibility fallback."""
    primary = project_root / 'config' / 'Graph-RAG.yaml'
    legacy = project_root / 'config' / 'config.yaml'
    config_path = primary if primary.exists() else legacy

    with open(config_path, encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Ensure neo4j map exists even if Graph-RAG.yaml omits it.
    config.setdefault('neo4j', {})
    config['neo4j'].setdefault('uri', '')
    config['neo4j'].setdefault('user', '')
    config['neo4j'].setdefault('password', '')
    config['neo4j'].setdefault('database', 'neo4j')

    return config


def _resolve_config_path(config_arg: str) -> Path:
    """Resolve config path from common locations."""
    raw_path = Path(config_arg)
    candidates = [
        raw_path,
        project_root / raw_path,
        project_root / 'config' / raw_path.name,
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Config file not found: '{config_arg}'. "
        f"Try '--config config/{raw_path.name}' or an absolute path."
    )


def _apply_mode(config: dict, mode: Optional[str]) -> dict:
    """Apply runtime mode and resolve active dataset/profile."""
    effective_mode = (mode or str(config.get('runtime', {}).get('mode', 'ss'))).strip().lower()
    if effective_mode not in {'s', 'ss'}:
        raise ValueError(f"Invalid mode '{effective_mode}'. Use 's' or 'ss'.")

    data_cfg = config.setdefault('data', {})
    dataset_key = 'dataset_s' if effective_mode == 's' else 'dataset_ss'
    dataset_name = data_cfg.get(dataset_key) or data_cfg.get('dataset')
    if not dataset_name:
        raise ValueError(
            f"Dataset for mode '{effective_mode}' is missing. Set data.{dataset_key} or data.dataset."
        )

    data_cfg['dataset'] = dataset_name
    config.setdefault('runtime', {})['mode'] = effective_mode
    config.setdefault('neo4j', {}).setdefault('active_profile', effective_mode)
    return config


def _apply_neo4j_env_override(config: dict) -> None:
    """Apply Neo4j env overrides with mode suffix priority (SS/S)."""
    mode = str(config.get('runtime', {}).get('mode', '')).strip().lower()
    suffix = '_SS' if mode == 'ss' else ('_S' if mode == 's' else '')

    neo4j = config.setdefault('neo4j', {})
    uri = os.getenv(f'NEO4J_URI{suffix}') or os.getenv('NEO4J_URI')
    user = (
        os.getenv(f'NEO4J_USERNAME{suffix}')
        or os.getenv(f'NEO4J_USER{suffix}')
        or os.getenv('NEO4J_USERNAME')
        or os.getenv('NEO4J_USER')
    )
    password = os.getenv(f'NEO4J_PASSWORD{suffix}') or os.getenv('NEO4J_PASSWORD')
    database = os.getenv(f'NEO4J_DATABASE{suffix}') or os.getenv('NEO4J_DATABASE')

    if uri:
        neo4j['uri'] = uri
    if user:
        neo4j['user'] = user
    if password:
        neo4j['password'] = password
    if database:
        neo4j['database'] = database


def _load_all_target_item_ids(config: dict) -> list[str]:
    """Load all target item IDs from configured target item file."""
    splits_dir = project_root / config['data']['splits_dir']
    target_item_file = config['domains']['target']['item_file']
    item_path = splits_dir / target_item_file

    if not item_path.exists():
        raise FileNotFoundError(
            f"Target item file not found: {item_path}. "
            "Please run splitting/preparation step first."
        )

    with open(item_path, encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        raise ValueError(f"Target item file is empty: {item_path}")

    header_cols = lines[0].split('\t')
    item_col_idx = -1
    for idx, col in enumerate(header_cols):
        if col.split(':')[0] == 'item_id':
            item_col_idx = idx
            break

    if item_col_idx < 0:
        raise ValueError(
            f"Column 'item_id' not found in {item_path}. Header: {header_cols}"
        )

    item_ids: list[str] = []
    for line in lines[1:]:
        parts = line.split('\t')
        if item_col_idx < len(parts):
            item_id = parts[item_col_idx].strip()
            if item_id:
                item_ids.append(item_id)

    # Preserve order and remove duplicates.
    item_ids = list(dict.fromkeys(item_ids))
    if not item_ids:
        raise ValueError(f"No target item IDs found in {item_path}")

    logger.info("Loaded %s target items from %s", len(item_ids), item_path)
    return item_ids


def _ensure_spatial_relations(enriched: dict) -> None:
    """Guarantee hasDistrict/hasRegency keys exist in enriched item attributes."""
    items = enriched.get('items') if isinstance(enriched, dict) else None
    if not isinstance(items, dict):
        return

    for item in items.values():
        if not isinstance(item, dict):
            continue

        attrs = item.setdefault('attributes', {})
        if not isinstance(attrs, dict):
            continue

        district_values = item.get('district') or []
        regency_values = item.get('regency') or []

        attrs.setdefault('hasDistrict', [])
        attrs.setdefault('hasRegency', [])

        for value in district_values:
            if value not in attrs['hasDistrict']:
                attrs['hasDistrict'].append(value)

        for value in regency_values:
            if value not in attrs['hasRegency']:
                attrs['hasRegency'].append(value)


def _drop_spatial_fields_semantic_mode(enriched: dict) -> None:
    """Remove spatial fields when running semantic-only mode."""
    items = enriched.get('items') if isinstance(enriched, dict) else None
    if not isinstance(items, dict):
        return

    for item in items.values():
        if not isinstance(item, dict):
            continue

        item.pop('district', None)
        item.pop('regency', None)
        item.pop('spatial', None)
        item.pop('nearby', None)

        attrs = item.get('attributes')
        if isinstance(attrs, dict):
            attrs.pop('hasDistrict', None)
            attrs.pop('hasRegency', None)


def main():
    parser = argparse.ArgumentParser(description='Enrich candidate items with mode-aware config.')
    parser.add_argument(
        '--config',
        default=str(project_root / 'config' / 'Graph-RAG.yaml'),
        help='Path ke file YAML config',
    )
    parser.add_argument(
        '--mode',
        choices=['s', 'ss'],
        default=None,
        help='Mode dataset/profile Neo4j. Jika kosong, pakai runtime.mode di config.',
    )
    args = parser.parse_args()

    # ── Config ────────────────────────────────────────────────────────────
    config_path = _resolve_config_path(args.config)
    with open(config_path, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    config = _apply_mode(config, args.mode)

    config['data']['base_dir'] = str(project_root)
    _apply_neo4j_env_override(config)

    logger.info("Runtime mode : %s", config['runtime']['mode'])
    logger.info("Dataset      : %s", config['data']['dataset'])

    output_dir = project_root / config['data']['retrieval_dir']
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load all target items as enrichment source ───────────────────────
    target_item_ids = _load_all_target_item_ids(config)
    # KGEnricher expects user->candidate mapping; use one synthetic bucket.
    candidates = {'__all_target_items__': target_item_ids}

    # ── Connect ───────────────────────────────────────────────────────────
    logger.info("Connecting to Neo4j...")
    client = Neo4jClient(config)
    client.connect()

    try:
        logger.info("=" * 70)
        logger.info("STEP 03c — Enriching Candidates with Knowledge Graph")
        logger.info("=" * 70)

        enricher = KGEnricherWisata(client, config)
        enriched  = enricher.enrich_candidates(candidates)
        if config['runtime']['mode'] == 'ss':
            _ensure_spatial_relations(enriched)
        else:
            _drop_spatial_fields_semantic_mode(enriched)

        if isinstance(enriched, dict) and isinstance(enriched.get('items'), dict):
            enrich_items = enriched['items']
            source_count = len(enriched.get('user_candidates', {}))
        else:
            # Fallback for legacy shape where enriched already maps item_id -> item data.
            enrich_items = enriched
            source_count = 1

        mode = str(config.get('runtime', {}).get('mode', 'ss')).strip().lower()
        mode_suffix = '-s' if mode == 's' else '-ss'
        out_path = output_dir / f'enrich_item_wisata{mode_suffix}.json'
        enricher.save_enriched_to_json(enrich_items, str(out_path))

        total_items = len(enrich_items)
        coverage = (total_items / len(target_item_ids)) * 100.0
        logger.info(
            f"Saved enrich item index from {source_count} source bucket "
            f"({total_items}/{len(target_item_ids)} items, {coverage:.2f}% coverage) → {out_path}"
        )
        logger.info("Enrichment profile mode '%s' applied", config['runtime']['mode'])
        logger.info(
            "Next: LLM stage loads user_preferences-<mode>.json, candidates.json, "
            "and enrich_item_wisata-<mode>.json, then maps candidate item_id -> enrich item context."
        )

    finally:
        client.close()


if __name__ == '__main__':
    main()
