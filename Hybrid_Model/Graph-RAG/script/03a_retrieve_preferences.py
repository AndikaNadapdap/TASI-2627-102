"""
Script 03a: Extract and Save User Preferences

Connects to Neo4j, runs UserProfiler, and saves user_preferences.json.
Run this script FIRST before 03b (candidates depend on the preference profiles).

Output: data/retrieval_results/user_preferences.json
"""

import os
import sys
import argparse
import yaml
import logging
import pandas as pd
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.graph.neo4j_client import Neo4jClient
from src.retrieval.user_profiler import UserProfiler

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _resolve_config_path(config_arg: str) -> Path:
    """Resolve config path from common locations, same behavior as other mode-aware scripts."""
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


def _load_config(config_arg: str) -> dict:
    """Load Graph-RAG config with compatibility fallback."""
    config_path = _resolve_config_path(config_arg)

    with open(config_path, encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Ensure neo4j map exists even if Graph-RAG.yaml omits it.
    config.setdefault('neo4j', {})
    config['neo4j'].setdefault('uri', '')
    config['neo4j'].setdefault('user', '')
    config['neo4j'].setdefault('password', '')
    config['neo4j'].setdefault('database', 'neo4j')

    return config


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


def _load_target_test_users(config: dict) -> set:
    splits_dir = project_root / config['data']['splits_dir']
    test_file  = splits_dir / f"{config['domains']['target']['name']}.test.inter"
    if not test_file.exists():
        return set()

    test_df = pd.read_csv(test_file, sep='\t')
    test_df.columns = [col.split(':')[0] for col in test_df.columns]
    return set(test_df['user_id'].unique())


def _make_empty_profile(user_id: str, mode: str) -> dict:
    """Cold-start fallback profile untuk user yang tidak ada di graph."""
    profile = {
        'user_id':              user_id,
        'preferences':          {},
        'refined_preferences':  {},
        'issues_to_avoid':      [],
        'visited_wisata_train': [],
        'visited_facility':     [],
        'num_wisata_train':     0,
        'num_facility':         0,
        'avg_rating_wisata':    None,
        'avg_rating_facility':  None,
        'profile_source':       'cold_start_fallback',
    }
    if mode == 'ss':
        profile['regions'] = []
    return profile


def _augment_missing_test_users(user_profiles: dict, config: dict) -> dict:
    """
    Pastikan semua user di test set punya profile.
    User yang tidak ada di graph (tidak ada interaksi training)
    mendapat cold-start profile kosong.
    """
    test_users = _load_target_test_users(config)
    if not test_users:
        return user_profiles

    mode = str(config.get('runtime', {}).get('mode', 'ss')).strip().lower()
    missing_users = sorted(test_users - set(user_profiles.keys()))
    for user_id in missing_users:
        user_profiles[user_id] = _make_empty_profile(user_id, mode)

    logger.info(
        "Target-test coverage: %s/%s users "
        "(missing added as cold-start fallback: %s)",
        len(test_users & set(user_profiles.keys())),
        len(test_users),
        len(missing_users),
    )
    return user_profiles


def _log_profile_stats(user_profiles: dict) -> None:
    """Log ringkasan statistik profile yang dihasilkan."""
    total           = len(user_profiles)
    cold_start      = sum(
        1 for p in user_profiles.values()
        if p.get('profile_source') == 'cold_start_fallback'
    )
    has_prefs       = sum(
        1 for p in user_profiles.values()
        if p.get('refined_preferences')
    )
    has_regions     = sum(
        1 for p in user_profiles.values()
        if p.get('regions')
    )
    avg_ratings = [
        p['avg_rating_wisata']
        for p in user_profiles.values()
        if p.get('avg_rating_wisata') is not None
    ]
    avg_rating_str = (
        f"{sum(avg_ratings)/len(avg_ratings):.3f}"
        if avg_ratings else "N/A"
    )

    logger.info("-" * 60)
    logger.info(f"  Total profiles    : {total}")
    logger.info(f"  Graph interactions: {total - cold_start}")
    logger.info(f"  Cold-start        : {cold_start}")
    logger.info(f"  Has preferences   : {has_prefs}")
    logger.info(f"  Has regions       : {has_regions}")
    logger.info(f"  Avg wisata rating : {avg_rating_str}")
    logger.info("-" * 60)


def main():
    parser = argparse.ArgumentParser(description='Extract user preferences with mode-aware config.')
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
    config = _load_config(args.config)
    config = _apply_mode(config, args.mode)

    config['data']['base_dir'] = str(project_root)
    _apply_neo4j_env_override(config)

    logger.info("Runtime mode : %s", config['runtime']['mode'])
    logger.info("Dataset      : %s", config['data']['dataset'])

    output_dir = project_root / config['data']['retrieval_dir']
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Connect ───────────────────────────────────────────────────────────
    logger.info("Connecting to Neo4j...")
    client = Neo4jClient(config)
    client.connect()

    try:
        logger.info("=" * 70)
        logger.info("STEP 03a — Extracting User Preferences")
        logger.info("=" * 70)
        logger.info(f"  dataset   : {config['data'].get('dataset', '?')}")
        rating_max = config.get('retrieval', {}).get('candidates', {}).get(
            'rating_max',
            config.get('transe', {}).get('rating_max', 5.0),
        )
        logger.info(f"  rating_max: {rating_max}")
        logger.info("-" * 70)

        profiler      = UserProfiler(client, config)
        user_profiles = profiler.build_all_user_profiles()
        user_profiles = _augment_missing_test_users(user_profiles, config)

        _log_profile_stats(user_profiles)

        mode = str(config.get('runtime', {}).get('mode', 'ss')).strip().lower()
        mode_suffix = '-s' if mode == 's' else '-ss'
        out_path = output_dir / f'user_preferences{mode_suffix}.json'
        profiler.save_profiles_to_json(user_profiles, str(out_path))

        logger.info(f"Saved {len(user_profiles)} user profiles -> {out_path}")
        logger.info("Next: run 03b_retrieve_candidates.py")

    finally:
        client.close()


if __name__ == '__main__':
    main()