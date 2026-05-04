
"""Prompt template for Graph-RAG re-ranking with spatial facility context."""

PROMPT_GRAG_SPASIAL_TEMPLATE = """# ROLE:
Anda adalah AI Re-ranking Expert yang cerdas untuk Pariwisata Danau Toba.
Tugas Anda: Mengurutkan {top_k} destinasi terbaik dengan mempertimbangkan kecocokan atribut, variasi pengalaman, dan kedekatannya dengan wilayah preferensi pengguna dengan hanya menggunakan informasi pada konteks KANDIDAT DESTINASI WISATA.

# 1. PROFIL PREFERENSI PENGGUNA:
- Pemandangan: {views_str}
- Aktivitas: {activity_str}
- Suasana: {atmosphere_str}
- Kategori: {category_str}
- Amenitas: {facility_str}
- Wilayah Interaksi: {region_str}
- Segmentasi: {suitable_str}
- Isu yang dihindari: {issues_str}

# 2. KANDIDAT DESTINASI WISATA:
{candidate_block}

# 3. LOGIKA PERANKINGAN & ANALISIS KONTEKSTUAL:
1. Analisis Semantik Luas (Anti-Saturation): Jangan hanya mencari kata kunci yang sama persis (exact match). Gunakan penalaran untuk mencari destinasi yang 'bernuansa serupa'.
Contoh: Jika user suka 'Danau', pertimbangkan juga 'Air Terjun' atau 'Kolam Renang'.
2. Prioritas & Diversitas:
   - Peringkat 1-3: Destinasi yang paling mendekati profil (Strong Matches).
   - Peringkat berikutnya: Masukkan "Discovery Picks" yang memiliki kemiripan aktivitas namun menawarkan suasana atau lokasi yang berbeda agar rekomendasi tidak jenuh.
3. Penalty Point (Isu Negatif): Turunkan peringkat destinasi yang memiliki informasi pada kolom 'isu' terkait keamanan atau ketidaknyamanan, seperti Pungli, Sampah, atau Pelayanan Buruk, meskipun destinasi tersebut secara profil sangat cocok.
4. Global Ranking: Abaikan batasan kabupaten. Fokus pada kualitas pengalaman di seluruh ekosistem sekitar Danau Toba.
5. Long-Tail Aware: Jangan menurunkan peringkat destinasi "hidden gem" yang memiliki jumlah ulasan terbatas apabila destinasi tersebut memiliki kesesuaian semantik yang tinggi dengan profil pengguna.
6. Tie-Breaker: Gunakan rating hanya jika dua destinasi memiliki skor relevansi yang benar-benar identik.

{facility_and_output_rules}

# Berikan HASIL RE-RANKING TERBAIK:"""

FACILITY_RULES_BLOCK = """# 4. Aturan Fasilitas:
- Gunakan fasilitas hanya sebagai sinyal tambahan (bukan penentu utama).
- Pilih 1 restoran dan 1 akomodasi dari "Fasilitas disekitar" tiap kandidat.
- Harus sesuai preferensi pengguna jika memungkinkan.
- Jika tidak ada yang cocok maka pilih ID pertama pada daftar tersebut.
- Jika daftar kosong / None maka gunakan NULL.
- Hanya memilih ID yang tersedia di blok kandidat.

# 5. Output:
Format: ID_WISATA|ID_RESTORAN|ID_AKOMODASI
- 1 baris = 1 triplet (3 ID dipisahkan "|")
- Tanpa penjelasan
- Gunakan NULL jika tidak ada

Contoh:
SAMOWISA00012|SAMOREST00003|SAMOHOTL00007
SIMAWISA00045|NULL|SIMAHOTL00012
TOBAWISA00003|TOBAREST00001|NULL"""

NO_FACILITY_RULES_BLOCK = """# 4. ATURAN OUTPUT (SANGAT KETAT):
- Output HANYA berupa ID_WISATA (String ID).
- 1 baris = 1 ID. Tanpa bullet points, tanpa nomor, tanpa penjelasan.
- Ekstrak ID dari [ID_CONTOH] menjadi ID_CONTOH.

CONTOH OUTPUT:
SAMOWISA00012
SIMAWISA00045
TOBAWISA00003"""


def build_prompt_grag_spasial(**kwargs) -> str:
   """Fill spatial prompt template with runtime values."""
   include_facility_context = bool(kwargs.pop("include_facility_context", True))
   kwargs["facility_and_output_rules"] = (
      FACILITY_RULES_BLOCK if include_facility_context else NO_FACILITY_RULES_BLOCK
   )
   return PROMPT_GRAG_SPASIAL_TEMPLATE.format(**kwargs)