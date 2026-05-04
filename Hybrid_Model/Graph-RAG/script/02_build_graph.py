"""
Graph Builder Script - Python Loader Version
"""

import sys
import argparse
import logging
from pathlib import Path
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.graph.neo4j_client import Neo4jClient
from src.graph.graph_builder import GraphBuilder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _apply_mode(config: dict, mode: str) -> dict:
    mode = (mode or "ss").strip().lower()
    if mode not in {"s", "ss"}:
        raise ValueError(f"Invalid mode '{mode}'. Use 's' or 'ss'.")

    data_cfg = config.setdefault("data", {})
    dataset_key = "dataset_s" if mode == "s" else "dataset_ss"
    dataset_name = data_cfg.get(dataset_key) or data_cfg.get("dataset")
    if not dataset_name:
        raise ValueError(
            f"Dataset for mode '{mode}' is missing. Set data.{dataset_key} or data.dataset."
        )

    data_cfg["dataset"] = dataset_name
    config.setdefault("runtime", {})["mode"] = mode

    neo4j_cfg = config.setdefault("neo4j", {})
    neo4j_cfg.setdefault("active_profile", mode)
    return config


def _resolve_config_path(config_arg: str) -> Path:
    raw_path = Path(config_arg)
    candidates = [
        raw_path,
        project_root / raw_path,
        project_root / "config" / raw_path.name,
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Config file not found: '{config_arg}'. "
        f"Try '--config config/{raw_path.name}' or an absolute path."
    )


def main():
    parser = argparse.ArgumentParser(description="Build graph with modular GraphBuilder (mode s/ss).")
    parser.add_argument(
        "--config",
        default=str(project_root / "config" / "Graph-RAG.yaml"),
        help="Path ke file YAML config",
    )
    parser.add_argument(
        "--mode",
        choices=["s", "ss"],
        default="ss",
        help="Skema mode graph: s(semantic) or ss(semantic-spatial)",
    )
    args = parser.parse_args()

    config_path = _resolve_config_path(args.config)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    config = _apply_mode(config, args.mode)

    logger.info("Runtime mode : %s", config["runtime"]["mode"])
    logger.info("Dataset      : %s", config["data"]["dataset"])

    client = Neo4jClient(config)

    try:
        logger.info("\nConnecting to Neo4j...")
        client.connect()

        builder = GraphBuilder(client, config)
        logger.info("\nBuilding graph with modular GraphBuilder...")
        builder.build_graph()

        logger.info("Graph Statistics:")
        stats = client.get_database_stats()

        logger.info("\nNodes:")
        for label, count in stats["nodes"].items():
            logger.info(f"  {label}: {count:,}")

        logger.info("\nRelationships:")
        for rel_type, count in stats["relationships"].items():
            logger.info(f"  {rel_type}: {count:,}")

        logger.info("Graph build completed successfully!")

    except Exception as e:
        logger.error(f"Error: {e}")
        raise
    finally:
        client.close()


if __name__ == "__main__":
    main()