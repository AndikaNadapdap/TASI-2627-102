"""
Script 03b: Retrieve Candidates from Trained Recommender Checkpoint

Loads a trained RecBole-CDR checkpoint (.pth), performs full-sort prediction
on target test users, and saves Top-K candidates into JSON.

Run:
python Graph-RAG/script/03b_retrieve_candidates.py --checkpoint <model_name>.pth
"""

import json
import sys
import yaml
import logging
import argparse
from pathlib import Path

import numpy as np
import torch
from recbole.utils import init_logger, init_seed


# ===============================
# PROJECT ROOT
# ===============================
project_root = Path(__file__).parent.parent


def _configure_paths() -> None:
    sys.path.insert(0, str(project_root))

    recbole_cdr_path = project_root.parent / "RecBole-CDR"
    if recbole_cdr_path.exists():
        sys.path.insert(0, str(recbole_cdr_path))


_configure_paths()

from recbole_cdr.data import create_dataset, data_preparation
import recbole_cdr.model.cross_domain_recommender  # noqa: F401
from recbole_cdr.quick_start import run_recbole_cdr
from recbole_cdr.utils import get_model


# ===============================
# LOGGING
# ===============================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ===============================
# ARGPARSE
# ===============================
def _parse_args():
    parser = argparse.ArgumentParser(
        description="Retrieve candidates from RecBole checkpoint"
    )

    run_mode_group = parser.add_mutually_exclusive_group()
    run_mode_group.add_argument(
        "--retrain",
        action="store_true",
        help="Train ulang model RecBole-CDR dulu, lalu lanjut ambil kandidat",
    )

    run_mode_group.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Nama file checkpoint (.pth) yang ingin digunakan (tanpa/ dengan .pth)",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Nama model untuk mode --retrain (contoh: SimMF, BiTGCF)",
    )

    parser.add_argument(
        "--config_files",
        type=str,
        default=None,
        help="Path config RecBole-CDR untuk mode --retrain",
    )

    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        help="Mode data yang dipakai",
    )

    return parser.parse_args()


# ===============================
# LOAD CONFIG
# ===============================
def _load_graph_rag_config() -> dict:
    config_path = project_root / "config" / "Graph-RAG.yaml"
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _split_config_files(config_files_raw: str | None) -> list[str] | None:
    if not config_files_raw:
        return None
    return [item for item in config_files_raw.strip().split(" ") if item]


def _resolve_checkpoint_root(grag_config: dict, preferred_model: str | None = None) -> Path:
    base_root = Path(grag_config["checkpoint_dir"])

    if preferred_model:
        if base_root.name == preferred_model:
            return base_root

        sibling_model_dir = base_root.parent / preferred_model
        if sibling_model_dir.exists():
            return sibling_model_dir

        nested_model_dir = base_root / preferred_model
        if nested_model_dir.exists():
            return nested_model_dir

        # Fallback: use expected sibling path even when folder is not there yet.
        return sibling_model_dir

    return base_root


# ===============================
# PICK CHECKPOINT
# ===============================
def _pick_checkpoint_file(
    grag_config: dict,
    cli_checkpoint: str | None,
    preferred_model: str | None = None,
    force_latest: bool = False,
) -> Path:
    checkpoint_root = _resolve_checkpoint_root(grag_config, preferred_model=preferred_model)

    def resolve_model_path(filename: str) -> Path:
        direct_path = Path(filename)
        if direct_path.exists():
            return direct_path

        if not filename.endswith(".pth"):
            filename = f"{filename}.pth"

        if "/" in filename or "\\" in filename:
            joined_path = checkpoint_root / filename
            if joined_path.exists():
                return joined_path

        # Ambil nama model dari prefix
        model_name = filename.split("-")[0]

        candidates: list[Path] = [
            checkpoint_root / filename,
            checkpoint_root / model_name / filename,
            checkpoint_root.parent / model_name / filename,
            checkpoint_root.parent / filename,
        ]

        if checkpoint_root.name == model_name:
            candidates.insert(0, checkpoint_root / filename)

        model_path = next((path for path in candidates if path.exists()), None)

        if not model_path:
            raise FileNotFoundError(
                f"\n[ERROR] Checkpoint tidak ditemukan\n"
                f"→ Filename: {filename}\n"
                f"→ Search root: {checkpoint_root}\n"
                f"→ Tried: {candidates}"
            )

        return model_path

    # ===============================
    # PRIORITY 1: CLI
    # ===============================
    if cli_checkpoint:
        model_path = resolve_model_path(cli_checkpoint)
        logger.info("[SOURCE] Using checkpoint from CLI: %s", model_path)
        return model_path

    # ===============================
    # PRIORITY 2: CONFIG
    # ===============================
    checkpoint_name = grag_config.get("checkpoint_name")

    if checkpoint_name and not force_latest:
        model_path = resolve_model_path(checkpoint_name)
        logger.info("[SOURCE] Using checkpoint from config: %s", model_path)
        return model_path

    # ===============================
    # PRIORITY 3: AUTO PICK
    # ===============================
    pth_files = list(checkpoint_root.glob("*.pth")) + list(checkpoint_root.glob("*/*.pth"))

    if preferred_model:
        preferred_prefix = f"{preferred_model}-"
        filtered = [
            file_path
            for file_path in pth_files
            if file_path.stem.startswith(preferred_prefix)
            or file_path.parent.name == preferred_model
        ]
        if filtered:
            pth_files = filtered

    if not pth_files:
        raise FileNotFoundError(
            f"[AUTO] Tidak ada file .pth pada root pencarian: {checkpoint_root}"
        )

    latest = max(pth_files, key=lambda p: p.stat().st_mtime)

    logger.info("[SOURCE] Using latest checkpoint: %s", latest)
    return latest


# ===============================
# EXTRACT CANDIDATES
# ===============================
def _extract_candidates(checkpoint: dict, top_k: int) -> dict:
    config = checkpoint["config"]

    # Some checkpoints store worker-related params as None.
    # RecBole uses config["worker"] internally as DataLoader num_workers.
    # Torch DataLoader requires int >= 0, so normalize all relevant keys to 0.
    for worker_key in ("worker", "train_num_workers", "eval_num_workers", "num_workers"):
        try:
            worker_value = config[worker_key]
        except Exception:
            continue

        if worker_value is None or str(worker_value).strip().lower() == "none":
            config[worker_key] = 0

    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)

    dataset = create_dataset(config)
    train_data, _, test_data = data_preparation(config, dataset)

    model = get_model(config["model"])(config, train_data.dataset).to(config["device"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    target_item_vocab = dataset.target_domain_dataset.field2id_token["target_item_id"]
    target_user_vocab = dataset.target_domain_dataset.field2id_token["target_user_id"]

    user_to_candidates: dict[str, list[str]] = {}

    with torch.no_grad():
        for batch in test_data:
            interaction = batch[0]
            user_ids = interaction.target_user_id

            scores = model.full_sort_predict(interaction)
            scores = scores.view(-1, len(target_item_vocab))

            # remove padding item
            scores[:, 0] = -np.inf

            _, top_indices = torch.topk(scores, k=top_k)

            for i, item_indices in enumerate(top_indices):
                user_token = target_user_vocab[int(user_ids[i])]
                user_to_candidates[user_token] = [
                    target_item_vocab[int(item_idx)]
                    for item_idx in item_indices
                ]

    return user_to_candidates


# ===============================
# MAIN
# ===============================
def main() -> None:
    args = _parse_args()

    grag_config = _load_graph_rag_config()
    top_k = int(grag_config["retrieval"]["candidates"]["top_k"])

    output_dir = project_root / grag_config["data"]["retrieval_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # ===============================
    # MODE 1: RETRAIN + RETRIEVE
    # ===============================
    if args.retrain:
        if not args.model or not args.config_files:
            raise ValueError(
                "Mode --retrain wajib menyertakan --model dan --config_files"
            )

        config_file_list = _split_config_files(args.config_files)

        logger.info("[MODE] retrain + retrieve")
        logger.info("Training model: %s", args.model)
        logger.info("Config files: %s", config_file_list)

        run_recbole_cdr(model=args.model, config_file_list=config_file_list)

        # Setelah training selesai, pakai checkpoint terbaru dari model tersebut.
        model_path = _pick_checkpoint_file(
            grag_config,
            cli_checkpoint=None,
            preferred_model=args.model,
            force_latest=True,
        )

    # ===============================
    # MODE 2: LOAD CHECKPOINT
    # ===============================
    else:
        model_path = _pick_checkpoint_file(grag_config, args.checkpoint)

    logger.info("Graph-RAG config loaded")
    logger.info("Project root: %s", project_root)
    logger.info("Checkpoint: %s", model_path)

    # ===============================
    # LOAD MODEL
    # ===============================
    checkpoint = torch.load(model_path, weights_only=False)

    # ===============================
    # RUN INFERENCE
    # ===============================
    candidates = _extract_candidates(checkpoint, top_k=top_k)

    # ===============================
    # OUTPUT FILE (FOLLOW MODEL NAME)
    # ===============================
    model_name = model_path.stem
    mode = (args.mode or "").strip().upper()

    if mode:
        out_path = output_dir / f"{mode}-candidates-{model_name}-top{top_k}.json"
    else:
        out_path = output_dir / f"candidates-{model_name}-top{top_k}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(candidates, f, ensure_ascii=False, indent=2)

    logger.info("Saved candidates for %s users -> %s", len(candidates), out_path)
    logger.info("Next: run 03c_retrieve_enrich.py")


if __name__ == "__main__":
    main()