# Preprocessing ulasan untuk masukan ekstraksi KG

Folder ini berisi notebook preprocessing dari pipeline baseline (TASI-2526-105) dan skrip untuk
menjalankannya ulang pada CSV ulasan mentah.

## Alur
CSV ulasan mentah per kabupaten (3 domain × 8 kabupaten) → pembersihan rating dan tanggal (`cleaning_data`)
→ preprocessing teks dan penyaringan (`preprocessing_ulasan_{wisata,hotel,restoran}`)
→ pemilihan kolom (`reduce_column/`) → `input_kg_llm_<domain>_all.json`, dibaca oleh
`Data_Generation/KG_Semantik/kg-semantik-*-ollama.ipynb`.

Penyaringan: minimal 5 kata dan 20 karakter, keragaman kata di atas 30%, memuat kata deskriptif.
Stopword dan stemming sengaja tidak dilakukan. `review_date` dibuang dari masukan LLM.

## `jalankan_preprocessing.py`
Menjalankan fungsi yang sama dari sel notebook (tidak ditulis ulang) pada CSV mentah dan menulis:
`input_kg_llm_{wisata,hotel,restoran}_all.json`, `reviews/<domain>.csv` (`review_id, tempat_id, domain, teks, rating, tanggal`),
`reviews_teks_asli/`, `kg_build_review_ids.csv`, dan `laporan/` (jumlah per tahap, selisih dengan `.link`, statistik per tempat).
Cara menjalankan ada di docstring skrip.

`laporan/tabel_jumlah_per_tahap.csv` di folder ini adalah jumlah ulasan per domain dan kabupaten dari data TA2
(hanya angka, tanpa teks).

## Data tidak disimpan di repo
Berkas masukan dan hasilnya memuat `user_name` (nama pengulas) dan teks ulasan hasil scraping, dan repo ini publik.
Pola berkas data ada di `.gitignore`. Bagikan data ke anggota tim lewat OneDrive/Drive.
