"""Jalankan sel kode sebuah notebook -ollama secara berurutan dari terminal (tanpa Jupyter).

Contoh:
    python run_notebook.py kg-semantik-wisata-ollama.ipynb --limit 1
    python run_notebook.py kg-semantik-wisata-ollama.ipynb --limit 10 --model aisingapore/Apertus-SEA-LION-v4-8B-IT
    python run_notebook.py kg-semantik-wisata-ollama.ipynb            # semua tempat (resume dari checkpoint)

Notebook tetap menjadi satu-satunya sumber logika; skrip ini hanya mengeksekusi selnya.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("notebook")
ap.add_argument("--limit", type=int, help="jumlah tempat (uji coba); kosong = semua")
ap.add_argument("--model", help="nama model Ollama (default di notebook: qwen3:8b)")
ap.add_argument("--input", help="path file input ulasan JSON")
ap.add_argument("--num-ctx", type=int)
ap.add_argument("--stop-after", type=int, help="berhenti setelah sel kode ke-N (debug)")
ap.add_argument("--env", action="append", default=[], metavar="KEY=VAL",
                help="variabel lingkungan tambahan, mis. --env KG_PILOT_COND=v2 (boleh berulang)")
args = ap.parse_args()

for kv in args.env:
    k, _, v = kv.partition("=")
    os.environ[k] = v

for env, val in [("KG_LIMIT", args.limit), ("KG_MODEL", args.model),
                 ("KG_INPUT", args.input and str(Path(args.input).resolve())), ("KG_NUM_CTX", args.num_ctx)]:
    if val is not None:
        os.environ[env] = str(val)

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", line_buffering=True)
    except AttributeError:
        pass

nb_path = Path(args.notebook).resolve()
os.chdir(nb_path.parent)
sys.path.insert(0, str(nb_path.parent))
nb = json.load(open(nb_path, encoding="utf-8"))

ns = {"__name__": "__main__"}
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
for n, cell in enumerate(code_cells, 1):
    print(f"\n----- [sel kode {n}/{len(code_cells)}] -----")
    exec(compile("".join(cell["source"]), f"{nb_path.name}#cell{n}", "exec"), ns)
    if args.stop_after and n >= args.stop_after:
        break
