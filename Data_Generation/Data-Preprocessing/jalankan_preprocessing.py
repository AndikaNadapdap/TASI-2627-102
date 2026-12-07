#!/usr/bin/env python3
"""Jalankan ulang pipeline preprocessing ulasan (TA baseline) pada CSV ulasan mentah.

Logika pembersihan dan penyaringan TIDAK ditulis ulang: fungsinya diambil langsung dari sel
notebook di Data_Generation/Data-Preprocessing (cleaning_data, preprocessing_ulasan_*),
lalu dijalankan di sini. Hanya alur baca-tulis berkas yang berbeda (path Windows diganti argumen).

Keluaran (di --out):
  input_kg_llm_{wisata,hotel,restoran}_all.json   masukan notebook KG (kunci: user_id, user_name,
                                                   place_id, place_name, rating, ulasan)
  reviews/{wisata,hotel,restoran}.csv              review_id, tempat_id, domain, teks, rating, tanggal
  reviews_teks_asli/{domain}.csv                   review_id, teks_asli (teks sebelum preprocessing)
  kg_build_review_ids.csv                          review_id, tempat_id untuk semua ulasan masukan
  laporan/tabel_jumlah_per_tahap.csv|.md           jumlah baris per domain, kabupaten, dan tahap
  laporan/statistik_per_tempat.csv                 ulasan, kata, dan karakter per tempat
  laporan/ringkasan.json

Contoh (dijalankan dari akar repo):
  python Data_Generation/Data-Preprocessing/jalankan_preprocessing.py \\
      --raw "<folder [TA2] Ulasan_User_Overlap_Data>" \\
      --notebooks Data_Generation/Data-Preprocessing --out hasil_input_kg \\
      --link-dir Hybrid_Model/Dataset/parawisata_semantik
Perlu: pandas, numpy, nltk (+ data punkt_tab). Berkas hasil berisi user_name: JANGAN di-commit.
"""
import argparse, contextlib, io, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_WORDS, MIN_CHARS = 5, 20            # sama dengan ketiga notebook (sel konfigurasi)
KAB = [("DAIR", "DAIRI"), ("HUMB", "HUMBANG_HASUNDUTAN"), ("KARO", "KARO"), ("PAKP", "PAKPAK_BHARAT"),
       ("SAMO", "SAMOSIR"), ("SIMA", "SIMALUNGUN"), ("TAPU", "TAPANULI_UTARA"), ("TOBA", "TOBA_SAMOSIR")]
DOMAINS = {  # nama domain: (folder mentah, awalan berkas, kode JENIS)
    "wisata": ("Wisata", "wisata", "WISA"),
    "hotel": ("Hotel", "hotel", "HOTL"),
    "restoran": ("Restoran", "restoran", "REST"),
}
NB = {"wisata": "preprocessing_ulasan_wisata.ipynb", "hotel": "preprocessing_ulasan_hotel.ipynb",
      "restoran": "preprocessing_ulasan_restoran.ipynb"}
# angka yang dicatat di output notebook TA (ulasan awal -> lolos filter), untuk perbandingan
TA_NOTEBOOK = {"wisata": (45982, 20601), "hotel": (36931, 16525), "restoran": (71444, 25396)}
TA_TABEL_5_6 = {"wisata": 20602, "facility": 46628}


def code_cells(nb_path):
    d = json.load(open(nb_path, encoding="utf-8"))
    return ["".join(c["source"]) for c in d["cells"] if c["cell_type"] == "code"]


def pick(cells, marker):
    hit = [c for c in cells if marker in c]
    if len(hit) != 1:
        sys.exit(f"Sel dengan penanda '{marker}' ditemukan {len(hit)} kali (harus 1). Notebook berubah?")
    return hit[0]


def load_funcs(nb_dir, domain):
    """Jalankan sel fungsi dari notebook dalam namespace terpisah per domain."""
    from nltk.tokenize import word_tokenize
    ns = {"pd": pd, "np": np, "re": re, "json": json, "word_tokenize": word_tokenize,
          "MIN_WORDS": MIN_WORDS, "MIN_CHARS": MIN_CHARS}
    cells = code_cells(Path(nb_dir) / NB[domain])
    for marker in ["slang_normalization = {", "def clean_text(", "def has_min_words("]:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(pick(cells, marker), ns)
    return ns


def load_cleaning(nb_dir):
    ns = {"pd": pd, "re": re}
    cells = code_cells(Path(nb_dir) / "cleaning_data.ipynb")
    for marker in ["def clean_rating(", "def clean_review_date("]:
        exec(pick(cells, marker), ns)
    return ns["clean_rating"], ns["clean_review_date"]


def read_raw(raw_dir, domain):
    folder, prefix, kind = DOMAINS[domain]
    frames = []
    for code, kab in KAB:
        cands = [code] + (["PAPK"] if code == "PAKP" else [])   # zip memakai ejaan PAPK
        f = next((Path(raw_dir) / folder / f"{prefix}_{c}{kind}.csv" for c in cands
                  if (Path(raw_dir) / folder / f"{prefix}_{c}{kind}.csv").exists()), None)
        if f is None:
            sys.exit(f"Berkas {folder}/{prefix}_{code}{kind}.csv tidak ada di {raw_dir}")
        df = pd.read_csv(f, sep="|", encoding="utf-8", dtype={"user_id": str, "place_id": str})
        df["kabupaten"] = kab
        frames.append(df)
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder berisi Wisata/ Hotel/ Restoran/ (CSV mentah)")
    ap.add_argument("--notebooks", required=True, help="folder Data-Preprocessing (berisi notebook)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--link-dir", help="folder parawisata_semantik (berisi wisata/wisata.link, facility/facility.link)")
    a = ap.parse_args()

    out = Path(a.out); (out / "reviews").mkdir(parents=True, exist_ok=True)
    (out / "reviews_teks_asli").mkdir(exist_ok=True); (out / "laporan").mkdir(exist_ok=True)
    clean_rating, clean_date = load_cleaning(a.notebooks)

    links = {}
    if a.link_dir:
        for key, rel in [("wisata", "wisata/wisata.link"), ("facility", "facility/facility.link")]:
            p = Path(a.link_dir) / rel
            if p.exists():
                links[key] = set(pd.read_csv(p, sep="\t").iloc[:, 0].astype(str))

    stage_rows, place_rows, all_ids, summary = [], [], [], {}
    for domain in DOMAINS:
        ns = load_funcs(a.notebooks, domain)
        kept_frames = []
        for df in read_raw(a.raw, domain):
            kab = df["kabupaten"].iloc[0]
            d = df.copy()
            d["rating"] = d["rating"].apply(clean_rating)
            d["review_date"] = d["review_date"].apply(clean_date)
            d["original_review"] = d["review_text"]
            res = d["review_text"].apply(ns["preprocess_text"])          # persis seperti notebook
            d["tokens"] = res.apply(lambda x: x[0])
            d["processed_text"] = res.apply(lambda x: x[1])
            d["word_count"] = d["tokens"].apply(len)
            fr = d.apply(lambda r: ns["apply_heuristic_filter"](r, r["original_review"]), axis=1)
            d["filter_passed"] = fr.apply(lambda x: x[0]); d["filter_reason"] = fr.apply(lambda x: x[1])
            empty = int((d["review_text"].isna() | (d["review_text"] == "No review text")).sum())
            reasons = d.loc[~d["filter_passed"], "filter_reason"].value_counts().to_dict()
            kept = d[d["filter_passed"]].copy()
            stage_rows.append({"domain": domain, "kabupaten": kab, "ulasan_mentah": len(d),
                               "tanpa_teks": empty, "lolos_filter": len(kept),
                               "persen_lolos": round(len(kept) / len(d) * 100, 1),
                               "gugur_too_short": reasons.get("too_short", 0),
                               "gugur_not_informative": reasons.get("not_informative", 0),
                               "gugur_not_descriptive": reasons.get("not_descriptive", 0),
                               "rata2_kata_lolos": round(kept["word_count"].mean(), 1) if len(kept) else None})
            kept_frames.append(kept)
        kept = pd.concat(kept_frames, ignore_index=True)

        # --- input_kg_llm_<domain>_all.json (format sama dengan reduce_columns_*.ipynb) ---
        rec = kept[["user_id", "user_name", "place_id", "place_name", "rating", "processed_text"]] \
            .rename(columns={"processed_text": "ulasan"})
        rec.to_json(out / f"input_kg_llm_{domain}_all.json", orient="records", indent=2, force_ascii=False)

        # --- reviews/<domain>.csv ---
        rid = kept["user_id"].astype(str) + "|" + kept["place_id"].astype(str)
        dup_n = rid.groupby(rid).cumcount()                               # ulasan ke-2 dst: akhiran #n
        rid = rid.where(dup_n == 0, rid + "#" + (dup_n + 1).astype(str))
        rv = pd.DataFrame({"review_id": rid, "tempat_id": kept["place_id"], "domain": domain,
                           "teks": kept["processed_text"], "rating": kept["rating"],
                           "tanggal": kept["review_date"]})
        rv.to_csv(out / "reviews" / f"{domain}.csv", index=False, encoding="utf-8")
        pd.DataFrame({"review_id": rid, "teks_asli": kept["original_review"]}).to_csv(
            out / "reviews_teks_asli" / f"{domain}.csv", index=False, encoding="utf-8")
        all_ids.append(rv[["review_id", "tempat_id"]])

        # --- statistik per tempat ---
        g = kept.assign(chars=kept["processed_text"].str.len()).groupby(["place_id", "place_name"]).agg(
            ulasan=("processed_text", "size"), kata=("word_count", "sum"), karakter=("chars", "sum")).reset_index()
        g.insert(0, "domain", domain); place_rows.append(g)

        lk = links.get("wisata" if domain == "wisata" else "facility")
        if lk:
            lk = {x for x in lk if DOMAINS[domain][2] in x}                # hanya tempat domain ini
            miss = sorted(lk - set(kept["place_id"])); extra = sorted(set(kept["place_id"]) - lk)
            pd.DataFrame({"domain": domain, "place_id": miss + extra,
                          "keterangan": ["ada di .link, tidak ada ulasan lolos filter"] * len(miss)
                                        + ["ada ulasan lolos filter, tidak ada di .link"] * len(extra)}) \
              .to_csv(out / "laporan" / f"selisih_link_{domain}.csv", index=False)
        summary[domain] = {
            "ulasan_mentah": int(sum(r["ulasan_mentah"] for r in stage_rows if r["domain"] == domain)),
            "lolos_filter": int(len(kept)), "tempat_di_keluaran": int(kept["place_id"].nunique()),
            "review_id_ganda_dibedakan": int((dup_n > 0).sum()),
            "tempat_di_link": (len(set(kept["place_id"]) & lk) if lk else None),
            "tempat_link_tanpa_ulasan": (len(lk - set(kept["place_id"])) if lk else None),
            "rata2_kata": round(float(kept["word_count"].mean()), 1),
            "median_kata": float(kept["word_count"].median()),
        }

    pd.concat(all_ids).to_csv(out / "kg_build_review_ids.csv", index=False, encoding="utf-8")
    st = pd.DataFrame(stage_rows); st.to_csv(out / "laporan" / "tabel_jumlah_per_tahap.csv", index=False)
    pl = pd.concat(place_rows); pl.to_csv(out / "laporan" / "statistik_per_tempat.csv", index=False)
    summary["pembanding_TA"] = {"notebook_TA(awal,lolos)": TA_NOTEBOOK, "tabel_5_6": TA_TABEL_5_6}
    json.dump(summary, open(out / "laporan" / "ringkasan.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with open(out / "laporan" / "tabel_jumlah_per_tahap.md", "w", encoding="utf-8") as f:
        try:
            f.write(st.to_markdown(index=False))
        except ImportError:
            f.write(st.to_string(index=False))
    print(st.to_string(index=False)); print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
