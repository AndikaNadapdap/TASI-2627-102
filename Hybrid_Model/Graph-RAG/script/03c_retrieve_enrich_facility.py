"""
Script 03c (facility): Enrich facility items for semantic / semantic-spatial modes.

Mode s  -> semantic-only facility enrichment output.
Mode ss -> semantic-spatial facility enrichment output plus
		region_district_index for wisata nearby item_id mapping.
"""

import os
import sys
import argparse
import yaml
import logging
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.graph.neo4j_client import Neo4jClient
from src.retrieval.kg_enricher_facility import KGEnricherFacility

load_dotenv()

logging.basicConfig(
	level=logging.INFO,
	format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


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


def _apply_mode(config: dict, mode: Optional[str]) -> dict:
	effective_mode = (mode or str(config.get("runtime", {}).get("mode", "ss"))).strip().lower()
	if effective_mode not in {"s", "ss"}:
		raise ValueError(f"Invalid mode '{effective_mode}'. Use 's' or 'ss'.")

	data_cfg = config.setdefault("data", {})
	dataset_key = "dataset_s" if effective_mode == "s" else "dataset_ss"
	dataset_name = data_cfg.get(dataset_key) or data_cfg.get("dataset")
	if not dataset_name:
		raise ValueError(
			f"Dataset for mode '{effective_mode}' is missing. Set data.{dataset_key} or data.dataset."
		)

	data_cfg["dataset"] = dataset_name
	config.setdefault("runtime", {})["mode"] = effective_mode
	config.setdefault("neo4j", {}).setdefault("active_profile", effective_mode)
	return config


def _apply_neo4j_env_override(config: dict) -> None:
	mode = str(config.get("runtime", {}).get("mode", "")).strip().lower()
	suffix = "_SS" if mode == "ss" else ("_S" if mode == "s" else "")

	neo4j = config.setdefault("neo4j", {})
	uri = os.getenv(f"NEO4J_URI{suffix}") or os.getenv("NEO4J_URI")
	user = (
		os.getenv(f"NEO4J_USERNAME{suffix}")
		or os.getenv(f"NEO4J_USER{suffix}")
		or os.getenv("NEO4J_USERNAME")
		or os.getenv("NEO4J_USER")
	)
	password = os.getenv(f"NEO4J_PASSWORD{suffix}") or os.getenv("NEO4J_PASSWORD")
	database = os.getenv(f"NEO4J_DATABASE{suffix}") or os.getenv("NEO4J_DATABASE")

	if uri:
		neo4j["uri"] = uri
	if user:
		neo4j["user"] = user
	if password:
		neo4j["password"] = password
	if database:
		neo4j["database"] = database


def _load_all_source_item_ids(config: dict) -> list[str]:
	data_cfg = config["data"]
	dataset_name = data_cfg["dataset"]
	source_cfg = config["domains"]["source"]

	raw_root = Path(data_cfg["raw_dir"])
	source_item_path = raw_root / dataset_name / source_cfg["folder"] / source_cfg["item_file"]
	if not source_item_path.exists():
		raise FileNotFoundError(
			f"Source item file not found: {source_item_path}. "
			"Expected raw/<dataset>/facility/facility.item."
		)

	with open(source_item_path, encoding="utf-8") as f:
		lines = [line.strip() for line in f if line.strip()]

	if not lines:
		raise ValueError(f"Source item file is empty: {source_item_path}")

	header_cols = lines[0].split("\t")
	item_col_idx = -1
	for idx, col in enumerate(header_cols):
		if col.split(":")[0] == "item_id":
			item_col_idx = idx
			break

	if item_col_idx < 0:
		raise ValueError(
			f"Column 'item_id' not found in {source_item_path}. Header: {header_cols}"
		)

	item_ids: list[str] = []
	for line in lines[1:]:
		parts = line.split("\t")
		if item_col_idx < len(parts):
			item_id = parts[item_col_idx].strip()
			if item_id:
				item_ids.append(item_id)

	item_ids = list(dict.fromkeys(item_ids))
	if not item_ids:
		raise ValueError(f"No source item IDs found in {source_item_path}")

	logger.info("Loaded %s facility items from %s", len(item_ids), source_item_path)
	return item_ids


def _drop_spatial_fields_semantic_mode(enriched: dict) -> None:
	items = enriched.get("items") if isinstance(enriched, dict) else None
	if not isinstance(items, dict):
		return

	for item in items.values():
		if not isinstance(item, dict):
			continue

		item.pop("district", None)
		item.pop("regency", None)
		item.pop("spatial", None)

		attrs = item.get("attributes")
		if isinstance(attrs, dict):
			attrs.pop("hasDistrict", None)
			attrs.pop("hasRegency", None)


def main():
	parser = argparse.ArgumentParser(description="Enrich facility items with mode-aware config.")
	parser.add_argument(
		"--config",
		default=str(project_root / "config" / "Graph-RAG.yaml"),
		help="Path ke file YAML config",
	)
	parser.add_argument(
		"--mode",
		choices=["s", "ss"],
		default=None,
		help="Mode dataset/profile Neo4j. Jika kosong, pakai runtime.mode di config.",
	)
	args = parser.parse_args()

	config_path = _resolve_config_path(args.config)
	with open(config_path, encoding="utf-8") as f:
		config = yaml.safe_load(f)
	config = _apply_mode(config, args.mode)
	_apply_neo4j_env_override(config)

	logger.info("Runtime mode : %s", config["runtime"]["mode"])
	logger.info("Dataset      : %s", config["data"]["dataset"])

	output_dir = Path(config["data"]["retrieval_dir"])
	output_dir.mkdir(parents=True, exist_ok=True)

	source_item_ids = _load_all_source_item_ids(config)
	candidates = {"__all_source_items__": source_item_ids}

	logger.info("Connecting to Neo4j...")
	client = Neo4jClient(config)
	client.connect()

	try:
		enricher = KGEnricherFacility(client, config)
		enriched = enricher.enrich_candidates(candidates)

		if config["runtime"]["mode"] == "s":
			_drop_spatial_fields_semantic_mode(enriched)

		mode = str(config.get("runtime", {}).get("mode", "ss")).strip().lower()
		mode_suffix = "-s" if mode == "s" else "-ss"
		out_path = output_dir / f"enrich_item_facility{mode_suffix}.json"
		enricher.save_enriched_to_json(enriched, str(out_path))

		item_count = len(enriched.get("items", {})) if isinstance(enriched, dict) else 0
		logger.info("Saved %s facility enriched items -> %s", item_count, out_path)

		if mode == "ss":
			idx = enriched.get("region_district_index", {})
			logger.info("region_district_index regions: %s", len(idx))

	finally:
		client.close()


if __name__ == "__main__":
	main()

