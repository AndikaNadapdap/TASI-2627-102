"""Pilot KG v2 vs baseline ulang (hasil SEMENTARA, model lokal lewat Ollama).

Dua kondisi dijalankan dengan model dan opsi inferensi yang sama:
- baseline : prompt & parser ASLI dari kg-semantik-{domain}-openai.ipynb, dieksekusi apa adanya
             (1 panggilan per tempat, keluaran teks bernomor, tanpa skema JSON).
- v2       : ekstraksi per ulasan (dikelompokkan per batch), skema JSON dengan enum relasi,
             kolom `bukti` (kutipan persis dari ulasan), tanpa kuota jumlah triple.
             Triple yang buktinya tidak ditemukan di teks ulasannya ditolak.

Metrik:
- A2 kepatuhan skema   : % relasi sesuai skema (persis), % tail sesuai aturan 1-2 kata
- A5 konsistensi kosakata: ukuran kosakata tail, rasio varian penulisan, % tail dari daftar contoh,
                           % tail yang hanya dipakai satu tempat
- Dukungan             : proksi otomatis (kata tail muncul di ulasan tempat) + sampel untuk penilai manusia
"""

import csv
import json
import random
import re
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import kg_ollama_common as kgo

REL_LINE = re.compile(r"^\s+- ((?:ex|dbo):\w+)\s+→\s*([^\n]+)", re.M)


# ------------------------------------------------------------------
# Baseline asli (diambil verbatim dari notebook OpenAI)
# ------------------------------------------------------------------
def load_original_baseline(openai_notebook, triples_per_place=30):
    """Eksekusi sel prompt & parser dari notebook asli tanpa mengubah isinya."""
    nb = json.load(open(openai_notebook, encoding="utf-8"))
    srcs = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    prompt_src = next(s for s in srcs if "def build_prompt_batch_reviews" in s)
    call_src = next(s for s in srcs if "def parse_numbered_triples" in s)
    ns = {"TRIPLES_PER_PLACE": triples_per_place}
    exec(prompt_src, ns)
    exec(call_src, ns)  # hanya mendefinisikan fungsi; call_openai tidak dipanggil
    system = re.search(r'"role": "system",\s*"content": "([^"]+)"', call_src).group(1)
    relations, guide = [], OrderedDict()
    for rel, ex in REL_LINE.findall(prompt_src):
        if rel not in guide:
            relations.append(rel)
            guide[rel] = ex.strip()
    return {
        "build_prompt": ns["build_prompt_batch_reviews"],
        "parse": ns["parse_numbered_triples"],
        "system": system,
        "relations": relations,
        "guide": guide,
        "prompt_sha": kgo.sha(prompt_src + call_src),
    }


def example_tails(guide):
    """Kumpulan tail yang muncul sebagai contoh di prompt (untuk A5)."""
    out = set()
    for ex in guide.values():
        ex = re.sub(r"\(.*?\)", "", ex)
        for t in ex.split(","):
            t = t.strip()
            if t:
                out.add(norm_tail(t))
    return out


# ------------------------------------------------------------------
# Utilitas teks
# ------------------------------------------------------------------
def norm_text(s):
    s = str(s).lower()
    s = re.sub(r"[^0-9a-zà-ÿ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_tail(t):
    t = str(t).strip()
    prefix = "cat:" if t.lower().startswith("cat:") else ""
    core = t[4:] if prefix else t
    core = re.sub(r"[\s\-]+", "_", core.strip()).strip("_").lower()
    return prefix + core


def with_review_ids(reviews):
    """review_id = user_id|place_id, ulasan kedua dst. dari pengguna yang sama diberi #2, #3 (konvensi README zip)."""
    seen = Counter()
    out = []
    for r in reviews:
        base = f"{r['user_id']}|{r['place_id']}"
        seen[base] += 1
        rid = base if seen[base] == 1 else f"{base}#{seen[base]}"
        out.append({**r, "review_id": rid})
    return out


def tail_supported_proxy(tail, place_text):
    """Proksi kasar: setiap kata tail (5 huruf pertama) muncul di teks ulasan tempat itu."""
    words = [w for w in re.split(r"[_\s]+", tail.replace("cat:", "").lower()) if len(w) >= 3]
    if not words:
        return False
    return all(w[:5] in place_text for w in words)


# ------------------------------------------------------------------
# Prompt & skema v2
# ------------------------------------------------------------------
def build_prompt_v2(place_name, batch, guide, domain_label="tempat wisata"):
    rel_lines = "\n".join(f"   - {rel:22s} contoh: {ex}" for rel, ex in guide.items())
    reviews = "\n".join(
        f"[{i}] (Rating: {r['rating']}/5) \"{r['ulasan']}\"" for i, r in enumerate(batch, 1)
    )
    # Bagian tetap di depan, ulasan di akhir: awalan prompt sama antar batch (cache prompt Ollama).
    return f"""Tugas: ekstraksi relasi untuk knowledge graph {domain_label} di kawasan Danau Toba.

Untuk SETIAP ulasan bernomor di bagian akhir, ekstrak HANYA aspek yang BENAR-BENAR disebut di ulasan itu.

ATURAN:
1. Setiap triple WAJIB punya "bukti": kutipan PERSIS (disalin kata per kata, 2-12 kata) dari ulasan yang sama.
2. "review_no" = nomor ulasan sumber triple.
3. Jangan menebak dan jangan menambah aspek yang tidak disebut. Tidak ada target jumlah triple.
   Ulasan yang tidak menyebut aspek relevan boleh tidak menghasilkan triple sama sekali.
4. "relation": pilih dari daftar relasi di bawah.
5. "tail": 1-2 kata Bahasa Indonesia, UMUM (bisa dipakai antar tempat), kapital di awal, spasi diganti "_".
   Untuk ex:hasCategory gunakan prefiks "cat:".
6. Kata-kata pada "contoh" hanya menunjukkan GAYA PENULISAN tail, BUKAN pilihan wajib.
   Jangan memakai contoh yang tidak disebut di ulasan.

RELASI:
{rel_lines}

FORMAT OUTPUT (JSON saja):
{{"triples": [{{"review_no": 1, "relation": "<relasi>", "tail": "<1-2 kata>", "bukti": "<kutipan persis>"}}]}}

TEMPAT: {place_name}

ULASAN:
{reviews}
"""


SYSTEM_V2 = ("You are a careful relation extraction system for a tourism knowledge graph. "
             "Extract only facts explicitly stated in each review, each with an exact supporting quote. "
             "Output only JSON matching the schema.")


def schema_v2(relations, n_reviews):
    return {
        "type": "object",
        "properties": {
            "triples": {
                "type": "array",
                "maxItems": 3 * n_reviews,  # cegah pengulangan tanpa henti (pilot: 53 item dari 10 ulasan)
                "items": {
                    "type": "object",
                    "properties": {
                        "review_no": {"type": "integer", "enum": list(range(1, n_reviews + 1))},
                        "relation": {"type": "string", "enum": list(relations)},
                        "tail": {"type": "string"},
                        "bukti": {"type": "string"},
                    },
                    "required": ["review_no", "relation", "tail", "bukti"],
                },
            }
        },
        "required": ["triples"],
    }


# ------------------------------------------------------------------
# Checkpoint sederhana
# ------------------------------------------------------------------
class Checkpoint:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done = {}
        if self.path.exists():
            for line in open(self.path, encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    self.done[rec["key"]] = rec

    def get(self, key):
        rec = self.done.get(key)
        return rec if rec and rec.get("status") == "ok" else None

    def put(self, rec):
        kgo.append_checkpoint(self.path, rec)
        self.done[rec["key"]] = rec


# ------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------
def run_baseline(places, groups, base, model, options, caps, ckpt_dir, max_triples=30):
    ck = Checkpoint(Path(ckpt_dir) / f"pilot_baseline_{kgo.model_tag(model)}.jsonl")
    run_key = kgo.sha(json.dumps({"m": model, "o": options, "p": base["prompt_sha"]}, sort_keys=True))
    out = []
    for i, p in enumerate(places, 1):
        pid = p["place_id"]
        reviews = groups[pid]
        prompt = base["build_prompt"](reviews[0]["place_name"], reviews)
        key = f"{pid}|{kgo.sha(run_key + prompt)}"
        rec = ck.get(key)
        if rec:
            print(f"[baseline {i}/{len(places)}] {p['place_name']}: lewati (checkpoint)")
        else:
            print(f"[baseline {i}/{len(places)}] {p['place_name']} ({len(reviews)} ulasan)")
            rec = {"key": key, "place_id": pid, "condition": "baseline", "n_reviews": len(reviews)}
            try:
                content, meta = kgo.call_ollama(model, base["system"], prompt, None, options, caps)
                parsed = base["parse"](content)
                rec.update(meta)
                rec["raw"] = content
                rec["parsed"] = [{"head": t["head"], "relation": t["relation"], "tail": t["tail"]} for t in parsed]
                rec["ctx_truncated"] = meta["prompt_tokens"] >= options["num_ctx"] - 8
                rec["status"] = "ok"
                print(f"   {meta['wall_seconds']}s | prompt={meta['prompt_tokens']} tok | triple terbaca={len(parsed)}"
                      + (" | PERINGATAN ctx_truncated" if rec["ctx_truncated"] else ""))
            except Exception as e:
                rec.update({"status": "error", "error": str(e)})
                print(f"   GAGAL: {e}")
            ck.put(rec)
        out.append(rec)
    return out


def run_v2(places, groups, base, model, options, caps, ckpt_dir, batch_size=10, domain_label="tempat wisata"):
    ck = Checkpoint(Path(ckpt_dir) / f"pilot_v2_{kgo.model_tag(model)}.jsonl")
    run_key = kgo.sha(json.dumps({"m": model, "o": options, "s": SYSTEM_V2, "b": batch_size}, sort_keys=True))
    out = []
    for i, p in enumerate(places, 1):
        pid = p["place_id"]
        reviews = with_review_ids(groups[pid])
        batches = [reviews[j:j + batch_size] for j in range(0, len(reviews), batch_size)]
        print(f"[v2 {i}/{len(places)}] {p['place_name']} ({len(reviews)} ulasan, {len(batches)} batch)")
        t_place = 0.0
        for b, batch in enumerate(batches, 1):
            prompt = build_prompt_v2(reviews[0]["place_name"], batch, base["guide"], domain_label)
            key = f"{pid}|b{b}|{kgo.sha(run_key + prompt)}"
            rec = ck.get(key)
            if rec:
                out.append(rec)
                t_place += rec.get("wall_seconds", 0)
                continue
            rec = {"key": key, "place_id": pid, "condition": "v2", "batch": b,
                   "review_ids": [r["review_id"] for r in batch]}
            schema = schema_v2(base["relations"], len(batch))
            for attempt in (1, 2):  # runner Ollama kadang berhenti (memori); coba sekali lagi
                try:
                    content, meta = kgo.call_ollama(model, SYSTEM_V2, prompt, schema, options, caps)
                    break
                except Exception as e:
                    content, meta = None, {"error": str(e)}
                    print(f"   batch {b}: percobaan {attempt} GAGAL: {e}")
                    time.sleep(10)
            if content is None:
                rec.update({"status": "error", **meta})
            else:
                rec.update(meta)
                rec["raw"] = content
                rec.update(validate_v2(content, batch, base["relations"]))
                rec["ctx_truncated"] = meta["prompt_tokens"] >= options["num_ctx"] - 8
                # Keluaran deterministik (temp 0, seed tetap): mengulang tidak mengubah hasil, jadi
                # keluaran terpotong yang bisa diselamatkan tetap dicatat "ok" (flag salvaged).
                rec["status"] = "ok" if (rec["json_valid"] or rec["salvaged"]) else "invalid_json"
                t_place += meta["wall_seconds"]
                flag = " | JSON terpotong, diselamatkan" if rec["salvaged"] else ("" if rec["json_valid"] else " | JSON tidak valid")
                print(f"   batch {b}/{len(batches)}: {meta['wall_seconds']}s | prompt={meta['prompt_tokens']} "
                      f"output={meta['completion_tokens']} tok ({meta['done_reason']}) | diterima={len(rec['accepted'])} "
                      f"tanpa_bukti={rec['n_no_evidence']}{flag}" + (" | PERINGATAN ctx_truncated" if rec["ctx_truncated"] else ""))
            ck.put(rec)
            out.append(rec)
        print(f"   total tempat: {t_place:.0f}s")
    return out


def salvage_items(content):
    """Ambil objek triple yang utuh dari JSON yang terpotong (mis. kena batas num_predict)."""
    start = content.find("[")
    if start < 0:
        return []
    dec, i, items = json.JSONDecoder(), start + 1, []
    while i < len(content):
        while i < len(content) and content[i] in " \n\r\t,":
            i += 1
        if i >= len(content) or content[i] != "{":
            break
        try:
            obj, i = dec.raw_decode(content, i)
        except ValueError:
            break  # objek terakhir terpotong
        items.append(obj)
    return items


def validate_v2(content, batch, relations):
    res = {"json_valid": False, "salvaged": False, "raw_triples": 0, "relation_in_schema": 0, "tail_ok": 0,
           "n_no_evidence": 0, "n_bad_review_no": 0, "accepted": []}
    try:
        items = json.loads(content)["triples"]
        assert isinstance(items, list)
        res["json_valid"] = True
    except Exception:
        items = salvage_items(content)
        if not items:
            return res
        res["salvaged"] = True
    res["raw_triples"] = len(items)
    rels = set(relations)
    for t in items:
        if not isinstance(t, dict):
            continue
        rel = str(t.get("relation", "")).strip()
        tail = str(t.get("tail", "")).strip()
        bukti = str(t.get("bukti", "")).strip()
        no = t.get("review_no")
        res["relation_in_schema"] += rel in rels
        ok_tail = rel in rels and kgo.tail_ok(rel, tail)
        res["tail_ok"] += ok_tail
        if not isinstance(no, int) or not 1 <= no <= len(batch):
            res["n_bad_review_no"] += 1
            continue
        nb = norm_text(bukti)
        if len(nb.split()) < 1 or nb not in norm_text(batch[no - 1]["ulasan"]):
            res["n_no_evidence"] += 1
            continue
        if rel not in rels or not tail:
            continue
        res["accepted"].append({"review_id": batch[no - 1]["review_id"], "relation": rel,
                                "tail": kgo.normalize_tail(tail), "bukti": bukti, "tail_ok": ok_tail})
    return res


def aggregate_v2(records, max_triples=30):
    """Gabungkan triple per tempat: dukungan = jumlah ulasan berbeda; urut menurun; maksimal max_triples."""
    per_place = defaultdict(lambda: defaultdict(lambda: {"forms": Counter(), "reviews": set(), "bukti": []}))
    for r in records:
        if r.get("status") != "ok":
            continue
        for t in r.get("accepted", []):
            slot = per_place[r["place_id"]][(t["relation"], norm_tail(t["tail"]))]
            slot["forms"][t["tail"]] += 1
            slot["reviews"].add(t["review_id"])
            if len(slot["bukti"]) < 3:
                slot["bukti"].append(t["bukti"])
    final = {}
    for pid, slots in per_place.items():
        rows = [{"relation": rel, "tail": s["forms"].most_common(1)[0][0], "support": len(s["reviews"]),
                 "review_ids": sorted(s["reviews"]), "bukti": s["bukti"]}
                for (rel, _), s in slots.items()]
        rows.sort(key=lambda x: -x["support"])
        final[pid] = rows[:max_triples]
    return final


# ------------------------------------------------------------------
# Metrik
# ------------------------------------------------------------------
def vocab_metrics(final_by_place, examples):
    """A5: dihitung dari triple akhir per tempat."""
    raw_forms, norm_forms, by_rel = set(), set(), defaultdict(set)
    places_per_tail = defaultdict(set)
    n = 0
    for pid, rows in final_by_place.items():
        for t in rows:
            n += 1
            nt = norm_tail(t["tail"])
            raw_forms.add(t["tail"])
            norm_forms.add(nt)
            by_rel[t["relation"]].add(nt)
            places_per_tail[(t["relation"], nt)].add(pid)
    in_ex = sum(1 for rows in final_by_place.values() for t in rows if norm_tail(t["tail"]) in examples)
    singletons = sum(1 for v in places_per_tail.values() if len(v) == 1)
    return {
        "triple_akhir": n,
        "kosakata_tail_unik": len(norm_forms),
        "rasio_varian_penulisan": round(len(raw_forms) / len(norm_forms), 2) if norm_forms else None,
        "pct_tail_dari_contoh_prompt": round(100 * in_ex / n, 1) if n else None,
        "pct_pasangan_relasi_tail_hanya_1_tempat": round(100 * singletons / len(places_per_tail), 1) if places_per_tail else None,
        "rata2_tail_unik_per_relasi": round(sum(len(v) for v in by_rel.values()) / len(by_rel), 1) if by_rel else None,
    }


def support_proxy(final_by_place, groups):
    tot = sup = 0
    for pid, rows in final_by_place.items():
        text = norm_text(" ".join(str(r["ulasan"]) for r in groups[pid]))
        for t in rows:
            tot += 1
            sup += tail_supported_proxy(t["tail"], text)
    return round(100 * (tot - sup) / tot, 1) if tot else None


def baseline_final(records, max_triples=30):
    return {r["place_id"]: [{"relation": t["relation"], "tail": t["tail"]} for t in r.get("parsed", [])][:max_triples]
            for r in records if r.get("status") == "ok"}


def compare(base_recs, v2_recs, groups, base):
    rels = set(base["relations"])
    examples = example_tails(base["guide"])

    b_ok = [r for r in base_recs if r.get("status") == "ok"]
    b_trip = [t for r in b_ok for t in r["parsed"]]
    b_final = baseline_final(base_recs)
    v_ok = [r for r in v2_recs if r.get("status") == "ok"]
    v_raw = sum(r["raw_triples"] for r in v_ok)
    v_final = aggregate_v2(v2_recs)

    def secs(recs):
        per = defaultdict(float)
        for r in recs:
            per[r["place_id"]] += r.get("wall_seconds", 0)
        return round(sum(per.values()) / len(per), 1) if per else None

    table = {
        "baseline": {
            "tempat": len(b_ok),
            "detik_per_tempat": secs(b_ok),
            "ctx_truncated": sum(bool(r.get("ctx_truncated")) for r in b_ok),
            "terpotong_num_predict": sum(r.get("done_reason") == "length" for r in b_ok),
            "A2_pct_relasi_sesuai_skema": round(100 * sum(t["relation"] in rels for t in b_trip) / len(b_trip), 1) if b_trip else None,
            "A2_pct_tail_aturan_ok": round(100 * sum(t["relation"] in rels and kgo.tail_ok(t["relation"], t["tail"]) for t in b_trip) / len(b_trip), 1) if b_trip else None,
            "triple_ditolak_di_luar_skema": sum(t["relation"] not in rels for t in b_trip),
            "pct_tanpa_dukungan_proksi": support_proxy(b_final, groups),
            **vocab_metrics(b_final, examples),
        },
        "v2": {
            "tempat": len({r["place_id"] for r in v_ok}),
            "detik_per_tempat": secs(v_ok),
            "ctx_truncated": sum(bool(r.get("ctx_truncated")) for r in v_ok),
            "batch_total/error": f"{len(v2_recs)}/{sum(r.get('status') != 'ok' for r in v2_recs)}",
            "pct_batch_json_valid": round(100 * sum(bool(r.get("json_valid")) for r in v2_recs) / len(v2_recs), 1) if v2_recs else None,
            "batch_terpotong_num_predict(diselamatkan)": f"{sum(r.get('done_reason') == 'length' for r in v2_recs)}({sum(bool(r.get('salvaged')) for r in v2_recs)})",
            "A2_pct_relasi_sesuai_skema": round(100 * sum(r["relation_in_schema"] for r in v_ok) / v_raw, 1) if v_raw else None,
            "A2_pct_tail_aturan_ok": round(100 * sum(r["tail_ok"] for r in v_ok) / v_raw, 1) if v_raw else None,
            "triple_ditolak_di_luar_skema": v_raw - sum(r["relation_in_schema"] for r in v_ok),
            "triple_ditolak_tanpa_bukti": sum(r["n_no_evidence"] for r in v_ok),
            "pct_ditolak_tanpa_bukti": round(100 * sum(r["n_no_evidence"] for r in v_ok) / v_raw, 1) if v_raw else None,
            "pct_tanpa_dukungan_proksi": support_proxy(v_final, groups),
            **vocab_metrics(v_final, examples),
        },
    }
    return table, b_final, v_final


def export_human_sample(b_final, v_final, groups, out_dir, per_place=6, seed=42):
    """Sampel buta untuk penilai manusia: kondisi disembunyikan, kuncinya di berkas terpisah."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for cond, final in (("baseline", b_final), ("v2", v_final)):
        for pid, trip in final.items():
            pick = trip if len(trip) <= per_place else rng.sample(trip, per_place)
            for t in pick:
                rows.append({"place_id": pid, "place_name": groups[pid][0]["place_name"],
                             "relation": t["relation"], "tail": t["tail"], "_cond": cond})
    rng.shuffle(rows)
    with open(out_dir / "penilaian_manusia_sampel.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "place_id", "place_name", "relation", "tail",
                    "label (didukung/sebagian/tidak)", "catatan"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["place_id"], r["place_name"], r["relation"], r["tail"], "", ""])
    with open(out_dir / "penilaian_manusia_kunci.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "kondisi"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["_cond"]])
    for pid in {r["place_id"] for r in rows}:
        with open(out_dir / f"ulasan_{pid}.txt", "w", encoding="utf-8") as f:
            for j, rv in enumerate(groups[pid], 1):
                f.write(f"[{j}] (Rating: {rv['rating']}/5) {rv['ulasan']}\n")
    return len(rows)
