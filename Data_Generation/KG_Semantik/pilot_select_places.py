"""Pilih 10 tempat wisata bertingkat untuk pilot KG v2 (hasil SEMENTARA).

Syarat tempat: ada di .link baseline, punya rating, dan punya triple di wisata.kg baseline
(supaya bisa dibandingkan juga dengan KG GPT-5-mini).
Strata jumlah ulasan: sedikit 3-7 (3 tempat), sedang 8-40 (4, termasuk jangkar DAIRWISA00001),
menengah 41-100 (2), besar 101-300 (1). Maksimal 2 tempat per kabupaten. Seed tetap.

    python pilot_select_places.py   ->  pilot_places_wisata.json
"""
import json
import random
from collections import Counter, OrderedDict
from pathlib import Path

SEED = 42
ANCHOR = "DAIRWISA00001"
STRATA = [("sedikit", 3, 7, 3), ("sedang", 8, 40, 4), ("menengah", 41, 100, 2), ("besar", 101, 300, 1)]
DATASET = Path("../../Hybrid_Model/Dataset/parawisata_semantik/wisata")

data = json.load(open("input_kg_llm_wisata_all.json", encoding="utf-8"))
groups = OrderedDict()
for r in data:
    groups.setdefault(r["place_id"], []).append(r)

link = {}
for line in open(DATASET / "wisata.link", encoding="utf-8").read().splitlines()[1:]:
    item, ent = line.split("\t")
    link[item] = ent
kg_heads = Counter(l.split("\t")[0] for l in open(DATASET / "wisata.kg", encoding="utf-8").read().splitlines()[1:])

eligible = {
    pid: rs for pid, rs in groups.items()
    if pid in link and kg_heads.get(link[pid], 0) > 0 and any(r["rating"] is not None for r in rs)
}

rng = random.Random(SEED)
chosen, per_kab = [], Counter()
for name, lo, hi, k in STRATA:
    pool = sorted(pid for pid, rs in eligible.items() if lo <= len(rs) <= hi)
    rng.shuffle(pool)
    picked = []
    if name == "sedang" and ANCHOR in pool:
        picked.append(ANCHOR)
        per_kab[ANCHOR[:4]] += 1
    for pid in pool:
        if len(picked) >= k:
            break
        if pid in picked or per_kab[pid[:4]] >= 2:
            continue
        picked.append(pid)
        per_kab[pid[:4]] += 1
    assert len(picked) == k, (name, picked)
    for pid in picked:
        chosen.append({
            "place_id": pid, "place_name": eligible[pid][0]["place_name"], "kabupaten": pid[:4],
            "strata": name, "n_ulasan": len(eligible[pid]), "entity_id": link[pid],
            "triple_baseline_gpt5mini": kg_heads[link[pid]],
        })

out = {"catatan": "Pilot SEMENTARA - qwen3:8b; bukan eksperimen akhir", "seed": SEED,
       "strata": [s[:3] for s in STRATA], "places": chosen}
json.dump(out, open("pilot_places_wisata.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
for c in chosen:
    print(f"{c['strata']:9s} {c['place_id']}  {c['n_ulasan']:4d} ulasan  {c['place_name']}")
print("Total ulasan:", sum(c["n_ulasan"] for c in chosen), "| kabupaten:", dict(per_kab))
