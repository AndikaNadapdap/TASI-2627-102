"""Fungsi bersama untuk ekstraksi triple KG semantik memakai model lokal di Ollama.

Dipakai oleh kg-semantik-{wisata,hotel,restoran}-ollama.ipynb.

- Keluaran dipaksa mengikuti skema JSON lewat parameter `format` Ollama
  (relasi dibatasi `enum` sesuai daftar relasi domain).
- Inferensi deterministik: temperature 0 dan seed tetap.
- Checkpoint JSONL per tempat; menjalankan ulang akan melanjutkan (resume)
  dan hanya memproses tempat yang belum berhasil atau yang prompt-nya berubah.
- Head entity diisi oleh kode (dari file .link RecBole bila ada), bukan oleh LLM.
"""

import hashlib
import json
import os
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import requests

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL

REQUEST_TIMEOUT = 3600  # detik per tempat (inferensi CPU bisa lambat)


# ------------------------------------------------------------------
# Utilitas umum
# ------------------------------------------------------------------
def model_tag(model_name):
    """'qwen3:8b' -> 'qwen3-8b'; 'aisingapore/Apertus-SEA-LION-v4-8B-IT' -> 'apertus-sea-lion-v4-8b-it'."""
    name = model_name.split("/")[-1].lower()
    name = name.replace(":latest", "")
    return re.sub(r"[^a-z0-9.]+", "-", name).strip("-")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def slug_entity(place_name):
    """Aturan head lama: res:nama_tempat_huruf_kecil."""
    s = re.sub(r"\s+", "_", place_name.strip().lower())
    return "res:" + s


def load_link(link_file):
    """Baca file .link RecBole (item_id -> entity_id). Kosong bila file tidak ada."""
    mapping = {}
    if link_file and Path(link_file).exists():
        with open(link_file, encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    mapping[parts[0]] = parts[1]
    return mapping


# ------------------------------------------------------------------
# Skema JSON
# ------------------------------------------------------------------
def build_schema(relations, max_items):
    return {
        "type": "object",
        "properties": {
            "triples": {
                "type": "array",
                "maxItems": max_items,
                "items": {
                    "type": "object",
                    "properties": {
                        "relation": {"type": "string", "enum": list(relations)},
                        "tail": {"type": "string"},
                    },
                    "required": ["relation", "tail"],
                },
            }
        },
        "required": ["triples"],
    }


# ------------------------------------------------------------------
# Ollama
# ------------------------------------------------------------------
def _get(path):
    r = requests.get(OLLAMA_URL + path, timeout=30)
    r.raise_for_status()
    return r.json()


def _post(path, payload, timeout=REQUEST_TIMEOUT):
    r = requests.post(OLLAMA_URL + path, json=payload, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"Ollama {path} HTTP {r.status_code}: {r.text[:500]}")
    return r.json()


def model_capabilities(model):
    info = _post("/api/show", {"model": model}, timeout=60)
    return info.get("capabilities", []) or []


def check_ollama(model, options):
    """Cek server & model, muat model dengan num_ctx yang sama, lalu laporkan CPU/GPU."""
    try:
        version = _get("/api/version").get("version")
    except Exception as e:
        raise RuntimeError(
            f"Server Ollama tidak bisa dihubungi di {OLLAMA_URL}. Jalankan aplikasi Ollama dulu. ({e})"
        )
    names = {m["name"] for m in _get("/api/tags").get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        raise RuntimeError(
            f"Model '{model}' belum ada di Ollama. Jalankan: ollama pull {model}\n"
            f"Model tersedia: {sorted(names)}"
        )
    caps = model_capabilities(model)
    print(f"Ollama {version} @ {OLLAMA_URL}")
    print(f"Model: {model} | capabilities: {caps}")

    # Pemanasan: memuat model dengan opsi yang sama supaya tidak reload saat ekstraksi
    t0 = time.time()
    payload = {"model": model, "prompt": "OK", "stream": False,
               "options": {**options, "num_predict": 1}, "keep_alive": "30m"}
    if "thinking" in caps:
        payload["think"] = False
    _post("/api/generate", payload)
    print(f"Model dimuat dalam {time.time() - t0:.1f}s")

    for m in _get("/api/ps").get("models", []):
        if m.get("name", "").startswith(model.split(":")[0]):
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            pct = 100 * vram / size if size else 0
            where = "CPU saja" if vram == 0 else ("GPU penuh" if pct > 99 else f"{pct:.0f}% GPU / {100 - pct:.0f}% CPU")
            print(f"Memori model: {size / 1e9:.2f} GB | di VRAM: {vram / 1e9:.2f} GB -> {where}")
            print(f"Context length dimuat: {m.get('context_length', options.get('num_ctx'))}")
    return caps


def call_ollama(model, system_prompt, prompt, schema, options, caps):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": options,
        "keep_alive": "30m",
    }
    if schema is not None:  # None = teks bebas (dipakai baseline dengan prompt asli)
        payload["format"] = schema
    if "thinking" in caps:
        payload["think"] = False
    t0 = time.time()
    resp = _post("/api/chat", payload)
    wall = time.time() - t0
    meta = {
        "wall_seconds": round(wall, 2),
        "total_seconds": round(resp.get("total_duration", 0) / 1e9, 2),
        "load_seconds": round(resp.get("load_duration", 0) / 1e9, 2),
        "prompt_tokens": resp.get("prompt_eval_count", 0),
        "prompt_seconds": round(resp.get("prompt_eval_duration", 0) / 1e9, 2),
        "completion_tokens": resp.get("eval_count", 0),
        "completion_seconds": round(resp.get("eval_duration", 0) / 1e9, 2),
        "done_reason": resp.get("done_reason"),
    }
    return resp.get("message", {}).get("content", ""), meta


# ------------------------------------------------------------------
# Validasi
# ------------------------------------------------------------------
def tail_ok(relation, tail):
    """Tail sesuai aturan prompt: tidak kosong, 1-2 kata, hasCategory memakai prefiks cat:."""
    t = tail.strip()
    if not t:
        return False
    if relation == "ex:hasCategory" and not t.startswith("cat:"):
        return False
    words = [w for w in re.split(r"[_\s]+", t.replace("cat:", "")) if w]
    return 1 <= len(words) <= 2


def normalize_tail(tail):
    return re.sub(r"\s+", "_", tail.strip())


def parse_and_validate(content, relations, max_triples):
    """Kembalikan (triples_bersih, stats). stats dihitung dari keluaran mentah."""
    stats = {"json_valid": False, "raw_triples": 0, "relation_in_schema": 0,
             "tail_ok": 0, "duplicates": 0, "over_max": 0}
    try:
        data = json.loads(content)
        raw = data["triples"]
        if not isinstance(raw, list):
            raise ValueError("triples bukan list")
    except Exception:
        return [], stats
    stats["json_valid"] = True
    stats["raw_triples"] = len(raw)
    rel_set = set(relations)
    clean, seen = [], set()
    for t in raw:
        if not isinstance(t, dict):
            continue
        rel = str(t.get("relation", "")).strip()
        tail = str(t.get("tail", ""))
        in_schema = rel in rel_set
        ok = in_schema and tail_ok(rel, tail)
        stats["relation_in_schema"] += in_schema
        stats["tail_ok"] += ok
        if not in_schema or not tail.strip():
            continue
        key = (rel, normalize_tail(tail).lower())
        if key in seen:
            stats["duplicates"] += 1
            continue
        seen.add(key)
        clean.append({"relation": rel, "tail": normalize_tail(tail), "tail_ok": ok})
    if len(clean) > max_triples:
        stats["over_max"] = len(clean) - max_triples
        clean = clean[:max_triples]
    return clean, stats


# ------------------------------------------------------------------
# Checkpoint
# ------------------------------------------------------------------
def load_checkpoint(path):
    done = {}
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    done[rec["place_id"]] = rec  # baris terakhir menang
    return done


def append_checkpoint(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ------------------------------------------------------------------
# Loop ekstraksi
# ------------------------------------------------------------------
def run_extraction(domain, groups, build_prompt, system_prompt, relations, model, options,
                   link_file=None, limit=None, max_triples=30, checkpoint_dir="outputs/checkpoints"):
    """Proses tiap tempat dengan checkpoint & resume.

    Mengembalikan (results, records):
    - results: baris triple dengan kolom yang sama seperti notebook OpenAI
      (supaya sel Transform, Statistik, Simpan, dan Preview tetap jalan).
    - records: catatan per tempat (waktu, token, validitas) untuk laporan metrik.
    """
    caps = check_ollama(model, options)
    schema = build_schema(relations, max_triples)
    link = load_link(link_file)

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"kg_{domain}_{model_tag(model)}.jsonl"
    done = load_checkpoint(ckpt_path)
    run_key = sha(json.dumps({"model": model, "options": options, "system": system_prompt,
                              "schema": schema}, sort_keys=True))

    items = list(groups.items())
    if limit:
        items = items[:limit]
    print(f"Checkpoint: {ckpt_path} ({len(done)} tempat sudah tercatat)")
    print(f"Diproses: {len(items)} dari {len(groups)} tempat | model={model} | options={options}\n")

    records = []
    for idx, (place_id, ulasan_list) in enumerate(items, 1):
        place_name = ulasan_list[0]["place_name"]
        prompt = build_prompt(place_name, ulasan_list)
        key = sha(run_key + prompt)
        prev = done.get(place_id)
        if prev and prev.get("status") == "ok" and prev.get("key") == key:
            print(f"[{idx}/{len(items)}] {place_name}: lewati (checkpoint)")
            records.append(prev)
            continue

        print(f"[{idx}/{len(items)}] {place_name} ({place_id}) - {len(ulasan_list)} ulasan, ~{len(prompt) // 4} token prompt")
        rec = {"place_id": place_id, "place_name": place_name, "key": key,
               "model": model, "n_reviews": len(ulasan_list)}
        try:
            content, meta = call_ollama(model, system_prompt, prompt, schema, options, caps)
            triples, stats = parse_and_validate(content, relations, max_triples)
            rec.update(meta)
            rec.update(stats)
            rec["ctx_truncated"] = meta["prompt_tokens"] >= options["num_ctx"] - 8
            rec["raw"] = content
            rec["triples"] = triples
            rec["status"] = "ok" if stats["json_valid"] else "invalid_json"
            warn = " [PERINGATAN: prompt terpotong oleh num_ctx]" if rec["ctx_truncated"] else ""
            print(f"   {meta['wall_seconds']}s | prompt={meta['prompt_tokens']} tok, output={meta['completion_tokens']} tok"
                  f" | JSON valid={stats['json_valid']} | triple={len(triples)} | done={meta['done_reason']}{warn}")
        except Exception as e:
            rec.update({"status": "error", "error": str(e)})
            print(f"   GAGAL: {e}")
        append_checkpoint(ckpt_path, rec)
        records.append(rec)

    # Bangun results dengan logika cycling user yang sama seperti notebook asli
    results = []
    for place_id, ulasan_list in items:
        rec = next((r for r in records if r["place_id"] == place_id), None)
        if not rec or rec.get("status") != "ok":
            continue
        place_name = ulasan_list[0]["place_name"]
        ratings = [r["rating"] for r in ulasan_list]
        dominant_rating = Counter(ratings).most_common(1)[0][0]
        dominant_users = [r for r in ulasan_list if r["rating"] == dominant_rating]
        head = link.get(place_id) or slug_entity(place_name)
        for i, t in enumerate(rec["triples"]):
            u = dominant_users[i % len(dominant_users)]
            results.append({
                "place_id": place_id, "place_name": place_name,
                "user_id": u["user_id"], "user_name": u["user_name"],
                "rating": dominant_rating,
                "ulasan": f"Agregat dari {len(ulasan_list)} ulasan",
                "total_reviews_analyzed": len(ulasan_list),
                "total_dominant_users": len(dominant_users),
                "all_analyzed_user_ids": [r["user_id"] for r in ulasan_list],
                "entity_id": place_id,
                "head_id": head, "relation_id": t["relation"], "tail_id": t["tail"],
            })
    return results, records


# ------------------------------------------------------------------
# Laporan metrik
# ------------------------------------------------------------------
def summarize(records):
    n = len(records)
    called = [r for r in records if r.get("status") in ("ok", "invalid_json")]
    times = [r["wall_seconds"] for r in called]
    raw = sum(r.get("raw_triples", 0) for r in called)
    rel_ok = sum(r.get("relation_in_schema", 0) for r in called)
    tail_good = sum(r.get("tail_ok", 0) for r in called)
    out_tok = sum(r.get("completion_tokens", 0) for r in called)
    out_sec = sum(r.get("completion_seconds", 0) for r in called)
    pr_tok = sum(r.get("prompt_tokens", 0) for r in called)
    pr_sec = sum(r.get("prompt_seconds", 0) for r in called)
    return {
        "items": n,
        "errors": sum(r.get("status") == "error" for r in records),
        "sec_per_item_mean": round(statistics.mean(times), 1) if times else None,
        "sec_per_item_median": round(statistics.median(times), 1) if times else None,
        "sec_per_item_max": round(max(times), 1) if times else None,
        "json_valid_pct": round(100 * sum(r.get("json_valid", False) for r in called) / n, 1) if n else None,
        "relation_in_schema_pct": round(100 * rel_ok / raw, 1) if raw else None,
        "tail_rule_ok_pct": round(100 * tail_good / raw, 1) if raw else None,
        "triples_per_item_mean": round(statistics.mean(len(r.get("triples", [])) for r in called), 1) if called else None,
        "duplicates_removed": sum(r.get("duplicates", 0) for r in called),
        "ctx_truncated_items": sum(bool(r.get("ctx_truncated")) for r in called),
        "length_cutoff_items": sum(r.get("done_reason") == "length" for r in called),
        "prompt_tok_per_sec": round(pr_tok / pr_sec, 1) if pr_sec else None,
        "output_tok_per_sec": round(out_tok / out_sec, 1) if out_sec else None,
    }


def print_report(report, title="LAPORAN METRIK"):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    labels = {
        "items": "Jumlah tempat", "errors": "Error panggilan",
        "sec_per_item_mean": "Detik/tempat (rata-rata)", "sec_per_item_median": "Detik/tempat (median)",
        "sec_per_item_max": "Detik/tempat (maks)", "json_valid_pct": "JSON valid (%)",
        "relation_in_schema_pct": "Relasi sesuai skema (%)", "tail_rule_ok_pct": "Tail sesuai aturan 1-2 kata (%)",
        "triples_per_item_mean": "Triple/tempat (rata-rata)", "duplicates_removed": "Duplikat dibuang",
        "ctx_truncated_items": "Prompt terpotong num_ctx", "length_cutoff_items": "Terpotong num_predict",
        "prompt_tok_per_sec": "Kecepatan baca prompt (tok/s)", "output_tok_per_sec": "Kecepatan generate (tok/s)",
    }
    for k, v in report.items():
        print(f"  {labels.get(k, k):35s}: {v}")
    print("=" * 60)
