from pathlib import Path
from zipfile import ZipFile
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'Penjelasan_Pipeline_Proyek_TASI-2526-105.docx'
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21)
sec.top_margin = sec.bottom_margin = Cm(2)
sec.left_margin = sec.right_margin = Cm(2.2)
styles = doc.styles
styles['Normal'].font.name = 'Calibri'
styles['Normal'].font.size = Pt(11)
styles['Normal'].paragraph_format.space_after = Pt(7)
styles['Normal'].paragraph_format.line_spacing = 1.12
for name in ['Title', 'Subtitle', 'Heading 1', 'Heading 2']:
    styles[name].font.name = 'Calibri'
for name in ['Heading 1', 'Heading 2']:
    styles[name].font.color.rgb = RGBColor.from_string('17476B')
    styles[name].paragraph_format.keep_with_next = True
styles['Heading 1'].font.size = Pt(16)
styles['Heading 2'].font.size = Pt(12)
styles['Title'].font.size = Pt(28)
styles['Subtitle'].font.size = Pt(14)

header = sec.header.paragraphs[0]
header.text = 'TASI-2526-105  |  Dokumentasi Pipeline'
header.style = 'Caption'
footer = sec.footer.paragraphs[0]
footer.alignment = 2
footer.add_run('Halaman ')
field = OxmlElement('w:fldSimple')
field.set(qn('w:instr'), 'PAGE')
footer._p.append(field)


def p(text, style=None):
    return doc.add_paragraph(text, style)


def h(text, level=1):
    doc.add_heading(text, level=level)


def bullets(items):
    for item in items:
        p(item, 'List Bullet')


def steps(items):
    for i, item in enumerate(items, 1):
        p(f'{i}. {item}')


def table(headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = 'Light Shading Accent 1'
    for cell, text in zip(t.rows[0].cells, headers):
        cell.text = text
    repeat = OxmlElement('w:tblHeader')
    t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in rows:
        cells = t.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = str(value)
    for row in t.rows:
        prevent_split = OxmlElement('w:cantSplit')
        row._tr.get_or_add_trPr().append(prevent_split)
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(4)
                for run in para.runs:
                    run.font.size = Pt(10)
    p('')


def code(text):
    para = p(text)
    para.paragraph_format.space_before = Pt(5)
    para.paragraph_format.space_after = Pt(9)
    for run in para.runs:
        run.font.name = 'Consolas'
        run.font.size = Pt(9)
    shade = OxmlElement('w:shd')
    shade.set(qn('w:fill'), 'F0F4F7')
    para._p.get_or_add_pPr().append(shade)


def source(text):
    para = p('Rujukan kode: ' + text)
    for run in para.runs:
        run.italic = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor.from_string('526574')


doc.add_heading('Penjelasan Detail\nPipeline Proyek', 0)
p('Hybrid Graph-RAG untuk Rekomendasi Wisata Danau Toba', 'Subtitle')
p('Repositori: TASI-2526-105\nTanggal penelaahan: 6 November 2026')
p('Dokumen ini menjelaskan aliran data, pembangunan knowledge graph, training model rekomendasi, retrieval, pemeringkatan ulang oleh LLM, dan evaluasi berdasarkan kode serta artefak yang tersimpan dalam repositori.')
p('Batas penelaahan: analisis dilakukan terhadap kode, konfigurasi, notebook, dan file data. Training, pembangunan Neo4j, dan panggilan LLM tidak dijalankan ulang. Angka dataset merupakan hitungan baris file, bukan hasil statistik ulang setelah seluruh pemrosesan RecBole.')
h('Peta isi', 2)
for title in [
    '1. Gambaran pipeline keseluruhan',
    '2. Domain dan struktur dataset',
    '3. Pembangunan knowledge graph semantik',
    '4. Pembangunan knowledge graph spasial',
    '5. Persiapan data dan pembagian dataset',
    '6. Training SimMF dan BiTGCF',
    '7. Pengambilan kandidat rekomendasi',
    '8. Pembangunan graph Neo4j',
    '9. Ekstraksi profil preferensi pengguna',
    '10. Enrichment kandidat dan fasilitas',
    '11. Penyusunan prompt dan reranking LLM',
    '12. Evaluasi rekomendasi',
    '13. Temuan implementasi dan batas interpretasi',
    '14. Urutan operasional dan artefak pipeline',
]:
    p(title)
doc.add_page_break()

h('1. Gambaran pipeline keseluruhan')
p('Proyek ini merupakan sistem rekomendasi wisata yang menggabungkan model rekomendasi, knowledge graph (KG), dan large language model (LLM). Tujuannya adalah mencari destinasi yang sesuai dengan pola interaksi pengguna, karakteristik tempat, serta konteks geografis dan fasilitas pendukung.')
p('Alurnya dimulai dari data ulasan dan lokasi. Ulasan diubah menjadi atribut semantik, sedangkan koordinat serta jaringan jalan diolah menjadi relasi spasial. Model rekomendasi menghasilkan kandidat destinasi. Informasi kandidat dan profil pengguna kemudian diambil dari graph untuk menjadi konteks pemeringkatan ulang oleh LLM.')
table(['Tahap', 'Input utama', 'Output'], [
    ('KG semantik', 'Ulasan wisata, hotel, restoran', 'Triple atribut tempat'),
    ('KG spasial', 'Koordinat POI dan shapefile RBI', 'Relasi wilayah, nearby, dan jarak'),
    ('Persiapan dataset', 'Interaksi, metadata, KG', 'File RecBole, split, mapping ID'),
    ('Training', 'Interaksi train dan KG', 'Checkpoint SimMF atau BiTGCF'),
    ('Graph Neo4j', 'Wisata train, facility, metadata, KG', 'Graph untuk retrieval'),
    ('Retrieval', 'Checkpoint dan graph', 'Kandidat, profil pengguna, enrichment'),
    ('Generation/reranking', 'Prompt dengan konteks graph', 'Ranking ID destinasi dan opsi fasilitas'),
    ('Evaluasi', 'Ranking dan wisata test', 'Recall, Hit, MRR, NDCG'),
])
code('Ulasan → KG semantik ───────────────┐\nLokasi dan jaringan jalan → KG spasial ┤\nInteraksi pengguna → split data ──────┤\n                                     ↓\n          ┌──────────────────────────┴─────────────────┐\n          ↓                                            ↓\nTraining model → checkpoint → kandidat      Neo4j → profil + enrichment\n          └──────────────────────┬─────────────────────┘\n                                 ↓\n                     Konteks dan prompt LLM\n                                 ↓\n                     Reranking → hasil akhir\n                                 ↓\n                     Evaluasi pada wisata test')
p('Dua jalur bertemu sebelum LLM: jalur model mencari item yang layak dipertimbangkan, sedangkan jalur graph menyediakan alasan kontekstual untuk menilai kandidat. LLM berperan memilih dan mengurutkan kandidat yang disediakan.')
source('README.md; Hybrid_Model/Graph-RAG/; Hybrid_Model/RecBole-CDR/recbole_cdr/.')

h('2. Domain dan struktur dataset')
table(['Domain', 'Isi', 'Peran'], [
    ('Source: facility', 'Hotel dan restoran', 'Informasi tambahan perilaku dan preferensi pengguna'),
    ('Target: wisata', 'Destinasi wisata', 'Objek utama rekomendasi dan evaluasi'),
])
p('README menyebut 249 destinasi wisata dan 964 fasilitas. File dataset yang tersimpan saat penelaahan mempunyai jumlah baris sebagai berikut. Perbedaan ini perlu dicatat ketika mendeskripsikan versi dataset penelitian.')
table(['Data', 'Wisata', 'Facility'], [
    ('Baris item', '234', '916'),
    ('Baris interaksi', '45.570', '113.613'),
    ('Triple KG semantik', '4.023', '13.220'),
    ('Triple KG semantik-spasial', '10.012', '15.048'),
])
p('Tersedia dua varian: parawisata_semantik dan parawisata_semantik_spatial. Keduanya memiliki jumlah baris item serta interaksi yang sama; perbedaannya terutama pada knowledge graph.')
table(['Ekstensi', 'Kolom utama', 'Fungsi'], [
    ('.inter', 'user_id, item_id, rating', 'Riwayat interaksi untuk pembelajaran'),
    ('.item', 'item_id, count_review, rating', 'Metadata item'),
    ('.link', 'item_id, entity_id', 'Menghubungkan ID item dengan entitas KG'),
    ('.kg', 'head_id, relation_id, tail_id', 'Relasi antarentitas atau atribut'),
])
p('Contoh berikut bersifat ilustratif dan bukan kutipan baris dataset:')
code('.inter: USER_001 → WISATA_001 → rating 5\n.link:  WISATA_001 → res:Pantai_A\n.kg:    res:Pantai_A → ex:hasView → Danau\n        res:Pantai_A → ex:hasAtmosphere → Tenang')
p('File .link memungkinkan item hasil prediksi model diterjemahkan menjadi entitas yang memiliki informasi semantik. Keselarasan ID antara file interaksi, link, graph, dan hasil retrieval menjadi syarat agar pipeline dapat menyatukan informasi dengan benar.')
source('Hybrid_Model/Dataset/parawisata_semantik/; Hybrid_Model/Dataset/parawisata_semantik_spatial/.')

h('3. Pembangunan knowledge graph semantik')
p('Tiga notebook ekstraksi disediakan untuk wisata, hotel, dan restoran. Masing-masing membaca ulasan dari JSON, mengelompokkannya berdasarkan tempat, lalu meminta LLM mengekstrak atribut yang representatif.')
steps([
    'Membaca data ulasan dari JSON input.',
    'Mengelompokkan ulasan menurut tempat.',
    'Menggabungkan seluruh ulasan tempat sebagai konteks ekstraksi.',
    'Menyusun prompt sesuai domain wisata, hotel, atau restoran.',
    'Memanggil model gpt-5-mini dengan mekanisme retry.',
    'Mem-parsing respons menjadi triple dan mentransformasikannya ke format hasil.',
    'Menyimpan hasil ekstraksi sebagai JSON dan CSV serta metadata penggunaan API.',
])
p('Notebook dirancang memakai seluruh ulasan per tempat, meminta maksimal 30 triple representatif, dan melakukan satu panggilan utama per tempat. Retry dapat menyebabkan jumlah panggilan aktual lebih dari satu.')
bullets(['Pemandangan dan suasana tempat.', 'Aktivitas dan kategori tempat.', 'Fasilitas atau amenitas.', 'Kesesuaian untuk segmen pengunjung.', 'Masalah atau keluhan yang disebut dalam ulasan.'])
code('Contoh ulasan:\n“Pemandangan danaunya bagus, suasananya tenang,\ncocok untuk keluarga, tetapi ada masalah sampah.”\n\nContoh triple:\nPantai_A → hasView → Danau\nPantai_A → hasAtmosphere → Tenang\nPantai_A → suitableFor → Keluarga\nPantai_A → hasIssue → Sampah')
p('Hasil tahap ini mengubah teks bebas menjadi struktur yang dapat dicari, dihitung, dan dipakai ulang. LLM digunakan pada dua bagian proyek: ekstraksi pengetahuan pada tahap ini dan pemeringkatan rekomendasi pada tahap akhir.')
source('Data_Generation/KG_Semantik/kg-semantik-wisata-openai.ipynb; kg-semantik-hotel-openai.ipynb; kg-semantik-restoran-openai.ipynb.')

h('4. Pembangunan knowledge graph spasial')
p('Input spasial mencakup koordinat wisata, restoran, dan hotel, serta shapefile RBI untuk batas administrasi dan jaringan jalan. GeoPandas digunakan untuk pemrosesan geometri dan spatial join, sedangkan NetworkX digunakan untuk graf jalan.')
steps([
    'Membaca batas kecamatan serta jaringan jalan dari shapefile.',
    'Membaca lokasi point of interest (POI) untuk tiga jenis tempat.',
    'Membentuk GeoDataFrame dengan sistem koordinat EPSG:4326.',
    'Melakukan spatial join untuk menentukan wilayah administratif tiap POI.',
    'Membangun node graf dari koordinat penyusun jalan dan edge dari segmen jalan.',
    'Mencari kandidat lokasi sekitar dan menghitung jarak melalui jaringan jalan.',
    'Menyimpan relasi wilayah dan kedekatan beserta distance_km.',
])
p('Setiap edge jaringan jalan diberi bobot estimasi panjang segmen. Untuk sepasang POI, kode mencoba snapping ke jalan terdekat, mencari lintasan terpendek berbobot, dan menambahkan jarak akses dari serta menuju jalan.')
code('Jarak total = jarak POI asal ke jalan\n            + jarak lintasan pada jaringan jalan\n            + jarak jalan ke POI tujuan')
table(['Hubungan / parameter', 'Nilai pada notebook'], [
    ('Wisata ke wisata', 'Maksimal 10 km'),
    ('Wisata ke restoran', 'Maksimal 3 km'),
    ('Wisata ke hotel', 'Maksimal 3 km'),
    ('Batas pencarian jalan untuk snapping', '0,5 km'),
])
code('Wisata_A → hasDistrict → Kecamatan_X\nWisata_A → hasRegency → Kabupaten_Y\nWisata_A → nearbyRestaurant → Restoran_B\nWisata_A → nearbyAkomodation → Hotel_C\nWisata_A → nearbyAttraction → Wisata_D')
p('Batas implementasi: jika snapping gagal atau tidak ditemukan lintasan, kode memakai fallback jarak Euclidean. Konversi koordinat ke kilometer menggunakan pendekatan derajat × 111. Informasi ini mendukung estimasi kedekatan geografis, tetapi belum menjamin keterjangkauan perjalanan dan tidak menghasilkan estimasi waktu tempuh.')
source('Data_Generation/KG_Spasial/SPA_ALL_with_distance.ipynb.')

h('5. Persiapan data dan pembagian dataset')
p('Konfigurasi SimMF semantik-spasial menetapkan random split target dengan rasio 0,6 : 0,2 : 0,2, dikelompokkan berdasarkan pengguna dan menggunakan urutan acak (RO). Rasio ini merupakan konfigurasi yang tertulis, bukan verifikasi asal seluruh file split yang sudah tersedia.')
table(['Bagian', 'Rasio konfigurasi', 'Kegunaan'], [
    ('Train', '60%', 'Mempelajari parameter model dan membentuk riwayat pengguna'),
    ('Validation', '20%', 'Memilih checkpoint terbaik'),
    ('Test', '20%', 'Mengukur kualitas hasil akhir'),
])
p('Konfigurasi menetapkan threshold rating 3. Rating diproses menjadi label biner sesuai threshold sebelum dipakai dalam loss klasifikasi. File interaksi asli memakai rating 1–5, sedangkan split Graph-RAG yang tersimpan menggunakan nilai 0 atau 1.')
p('RecBole memetakan ID string menjadi indeks numerik untuk tabel embedding. Mapping perlu disimpan karena Graph-RAG dan hasil rekomendasi menggunakan ID asli. Notebook convert_data.ipynb mendemonstrasikan decoding ID internal menggunakan mapping JSON.')
code('ID asli pengguna/item\n        ↓ mapping RecBole\nIndeks numerik untuk embedding\n        ↓ prediksi model\nIndeks kandidat\n        ↓ inverse mapping\nID asli untuk graph, prompt, dan evaluasi')
p('Dataset class mendukung penggunaan seluruh source domain ketika source_split tidak aktif. Target domain memiliki train, validation, dan test. Pada graph Neo4j, pilihan yang diterapkan adalah wisata train serta seluruh facility.inter yang disediakan dalam direktori split.')
p('File wisata.train.inter yang tersimpan memiliki 36.147 baris. Karena itu, file tersebut tidak boleh langsung diklaim sebagai hasil konfigurasi 60/20/20 saat ini. Checkpoint, seed, mapping, versi dataset, dan split perlu dicocokkan saat reproduksi eksperimen.')
source('Hybrid_Model/config_model/SimMF_SEMANTIK-SPATIAL_Parawisata.yaml; Hybrid_Model/RecBole-CDR/recbole_cdr/data/dataset.py; Hybrid_Model/Graph-RAG/data-preprocessing/convert_data.ipynb.')

h('6. Training SimMF dan BiTGCF')
p('Entry point quick_start memuat konfigurasi CDRConfig, menetapkan seed, membangun dataset dan dataloader, membuat model serta trainer, menjalankan training dan validasi, lalu mengevaluasi checkpoint terbaik pada test. Kode juga menyediakan cabang cross-validation jika diaktifkan.')
code('Konfigurasi → seed → dataset → split/dataloader\n→ model → trainer.fit → checkpoint terbaik → evaluasi test')
h('6.1 Representasi pengguna dan item', 2)
p('Implementasi SimMF membuat empat tabel embedding: source_user_embedding, source_item_embedding, target_user_embedding, dan target_item_embedding. Setiap pengguna serta item direpresentasikan sebagai vektor. Konfigurasi contoh memakai dimensi 50.')
h('6.2 Graf interaksi dan propagasi', 2)
p('Masing-masing domain mempunyai graf bipartit user–item. Adjacency matrix dinormalisasi secara simetris agar agregasi informasi memperhitungkan derajat node.')
code('A_normalisasi = D^(-1/2) A D^(-1/2)\nE_(l+1) = Dropout(A_normalisasi × E_l)')
p('Hasil propagasi dinormalisasi, kemudian digabungkan dengan embedding awal. Konfigurasi contoh menggunakan dua layer dan penggabungan rata-rata. Representasi pengguna dipengaruhi item yang berinteraksi dengannya; representasi item dipengaruhi para pengguna yang berinteraksi dengannya.')
h('6.3 Knowledge graph sebagai regularisasi', 2)
p('SimMF membaca .link dan .kg untuk membentuk pasangan item yang terhubung langsung atau berbagi atribut. Sebagai contoh, dua wisata yang sama-sama memiliki atribut Danau dapat dijadikan pasangan untuk regularisasi kemiripan embedding.')
table(['Parameter KG', 'Nilai konfigurasi contoh'], [
    ('Frekuensi atribut yang dipakai', '2–20 item'),
    ('Tetangga terpilih per item', 'Maksimal 20'),
    ('Bobot awal pasangan langsung', '1,5'),
    ('Bobot dasar pasangan melalui atribut', '1,0'),
    ('Bobot loss KG', '0,05'),
])
p('Bobot pasangan melalui atribut disesuaikan dengan frekuensi atribut. Pasangan kemudian dipilih berdasarkan tetangga berbobot dan bobot dinormalisasi. Loss menggunakan weighted cosine distance untuk mendorong pasangan terkait memiliki representasi serupa.')
code('L_KG = Σ[w_ij × (1 − cosine(e_i, e_j))] / Σ[w_ij]')
p('Pembentuk pasangan SimMF menggunakan head dan tail. Jenis relasi serta angka jarak tidak dimodelkan sebagai embedding relasi atau bobot jarak secara langsung. Ini membatasi makna bagaimana informasi spasial masuk ke model kandidat.')
h('6.4 Skor prediksi dan fungsi loss', 2)
code('skor(u, i) = dot_product(e_u, e_i)\nL_domain = L_BCE + λ_reg × L_embedding + λ_KG × L_KG')
p('BCEWithLogitsLoss membandingkan skor dengan label interaksi biner. Regularisasi embedding membatasi besar representasi, sedangkan regularisasi KG menambahkan struktur keterkaitan item. Implementasi mengembalikan loss source dan target untuk training.')
table(['Parameter', 'Nilai konfigurasi contoh'], [
    ('Embedding size', '50'),
    ('Learning rate', '0,001'),
    ('Train batch size', '2.048'),
    ('Jumlah layer', '2'),
    ('Dropout', '0,1'),
    ('Regularisasi embedding', '0,00001'),
    ('Pemilihan checkpoint', 'Recall@20'),
])
h('6.5 Perbedaan mekanisme transfer domain', 2)
p('SimMF yang tersimpan mempropagasikan embedding source dan target secara terpisah. Pada forward()-nya tidak ditemukan lapisan transfer embedding eksplisit. BiTGCF mempunyai transfer_layer() yang mencampurkan representasi kedua domain untuk bagian yang overlap.')
p('Karena itu, klaim transfer pengetahuan lintas domain harus disesuaikan dengan implementasi model yang digunakan. Pada jalur Graph-RAG, penggabungan informasi wisata dan fasilitas terlihat langsung dalam proses pembentukan profil preferensi pengguna.')
source('Hybrid_Model/RecBole-CDR/recbole_cdr/quick_start/quick_start.py; recbole_cdr/model/cross_domain_recommender/simmf.py; bitgcf.py; Hybrid_Model/config_model/.')

h('7. Pengambilan kandidat rekomendasi')
p('Skrip 03b_retrieve_candidates.py memuat checkpoint terlatih untuk menghasilkan daftar item kandidat per pengguna target test. Skrip juga menyediakan mode retrain sebelum retrieval.')
steps([
    'Memilih checkpoint dari argumen, konfigurasi, atau berkas terbaru.',
    'Memuat konfigurasi dalam checkpoint dan menyiapkan kembali dataset serta split.',
    'Membuat model, memuat state_dict, dan mengaktifkan mode evaluasi.',
    'Mengambil batch pengguna target test.',
    'Menghitung skor full-sort terhadap seluruh item target.',
    'Menyingkirkan item padding dan memilih Top-K.',
    'Mengembalikan indeks numerik ke ID asli pengguna dan item.',
    'Menyimpan daftar kandidat terurut ke JSON.',
])
code('{\n  "USER_001": ["WISATA_012", "WISATA_034", "WISATA_008"],\n  "USER_002": ["WISATA_006", "WISATA_021", "WISATA_019"]\n}')
p('JSON kandidat menyimpan ID terurut, bukan skor numerik. YAML Graph-RAG saat ini menetapkan top_k 20, sementara notebook hybrid yang ditelaah membaca file kandidat Top-40 dan menghasilkan Top-20.')
code('40 kandidat model → seleksi dan reranking LLM → 20 hasil akhir')
p('Jika seluruh 20 kandidat dipertahankan dan hanya diurutkan ulang, perubahan utamanya berada pada metrik urutan. Memilih 20 dari 40 juga dapat mengubah himpunan item hasil sehingga Recall@20 dapat berubah.')
p('Pada skrip retrieval ini hanya item padding indeks 0 yang di-mask. Riwayat interaksi pengguna belum di-mask secara eksplisit, sehingga protokol kandidat perlu dicocokkan dengan evaluasi bawaan RecBole.')
source('Hybrid_Model/Graph-RAG/script/03b_retrieve_candidates.py; config/Graph-RAG.yaml; notebooks_grag/Semantic-Spatial_SimMF-recommended_OpenAI.ipynb.')

h('8. Pembangunan graph Neo4j')
p('Skrip 02_build_graph.py mengatur mode dan konfigurasi, menghubungkan Neo4j, lalu menjalankan GraphBuilder. Builder menyiapkan data, membuat constraint, mengimpor node serta relasi, dan memverifikasi struktur graph.')
code('(User)\n  └─ INTERACTED → (Item)\n                    └─ REFERS_TO → (Entity)\n                                     ├─ HAS_ATTRIBUTE → (Attribute)\n                                     ├─ LOCATED_IN → (Region)\n                                     └─ NEARBY → (Entity lain)')
p('Jenis atribut disimpan dalam properti hubungan HAS_ATTRIBUTE, sedangkan jenis kedekatan disimpan dalam properti hubungan NEARBY. Struktur aktual ini perlu dibedakan dari daftar nama relasi konseptual pada konfigurasi.')
table(['Sumber interaksi', 'Yang diimpor'], [
    ('Target wisata', 'wisata.train.inter saja'),
    ('Source facility', 'Seluruh facility.inter yang disediakan pada direktori split'),
])
p('Pemisahan tersebut menjaga interaksi wisata test agar tidak langsung menjadi riwayat pengguna dalam graph. Namun, asal ulasan untuk membangun atribut KG tetap perlu diperiksa apabila ingin memastikan seluruh pipeline bebas kebocoran informasi.')
table(['Mode', 'Perilaku'], [
    ('s', 'Menggunakan jalur semantik; import wilayah dan nearby dilewati'),
    ('ss', 'Mengimpor semantik, wilayah, serta hubungan nearby'),
])
source('Hybrid_Model/Graph-RAG/script/02_build_graph.py; src/graph/graph_builder.py.')

h('9. Ekstraksi profil preferensi pengguna')
p('UserProfiler mengambil atribut tempat yang pernah berinteraksi positif dengan pengguna pada domain wisata dan facility. Default nilai positif adalah 1,0, sesuai format biner dalam split yang tersimpan.')
steps([
    'Mengambil interaksi yang memenuhi daftar nilai rating positif.',
    'Mengambil atribut item yang terhubung pada graph.',
    'Menggabungkan atribut item wisata dan facility per pengguna.',
    'Menghitung frekuensi berbobot rating.',
    'Menyaring atribut kontekstual tertentu dan atribut bernilai negatif.',
    'Menormalisasi skor serta menangani pasangan atribut berlawanan.',
    'Memilih atribut utama per kategori.',
    'Menambahkan wilayah pada mode ss dan menyimpan profil ke JSON.',
])
code('Contoh riwayat positif:\nHotel A    : Tenang, Danau\nRestoran B : Danau\nWisata C   : Fotografi, Tenang\n\nProfil yang dapat diinferensikan:\nPemandangan dominan : Danau\nSuasana dominan     : Tenang\nAktivitas          : Fotografi')
p('Kode memisahkan issues_to_avoid, menyimpan riwayat yang dipakai dan asal profil, serta melewati pengguna tanpa interaksi wisata positif yang lolos query. Profil adalah inferensi dari riwayat, bukan preferensi eksplisit yang diisi pengguna.')
p('Output: user_preferences-s.json dan user_preferences-ss.json. Refined preferences berisi atribut beserta bobotnya; preferences menyediakan daftar atribut untuk konsumsi konteks.')
source('Hybrid_Model/Graph-RAG/src/retrieval/user_profiler.py; script/03a_retrieve_preferences.py.')

h('10. Enrichment kandidat dan fasilitas')
p('Daftar kandidat model hanya berisi ID. Enrichment menambahkan informasi graph sehingga kandidat mempunyai konteks yang dapat dipahami LLM.')
bullets(['Nama destinasi, rating, dan jumlah ulasan.', 'Kategori, aktivitas, pemandangan, serta suasana.', 'Fasilitas, kesesuaian pengunjung, dan atribut lain yang tersedia.', 'Wilayah administratif pada mode ss.', 'Restoran serta akomodasi sekitar jika fitur diaktifkan.'])
p('Output disimpan dalam enrich_item_wisata-s.json, enrich_item_wisata-ss.json, enrich_item_facility-s.json, dan enrich_item_facility-ss.json. Katalog ini digabungkan dengan kandidat menggunakan item_id.')
p('Pada mode spasial, pemilihan fasilitas mengambil daftar nearby, mengurutkannya berdasarkan jarak, memeriksa jenis restoran atau akomodasi, dan menghapus duplikasi. Cache disiapkan per destinasi agar konteks fasilitas dapat dipakai ulang untuk banyak pengguna.')
p('Proses enrichment juga mempunyai pembersihan atribut negatif dan penanganan atribut berlawanan. Karena itu, informasi yang masuk prompt merupakan hasil pemrosesan graph, bukan seluruh triple mentah tanpa filter.')
source('Hybrid_Model/Graph-RAG/src/retrieval/kg_enricher_wisata.py; kg_enricher_facility.py; llm/candidate_facility_ss.py; script/03c_retrieve_enrich_wisata.py; script/03c_retrieve_enrich_facility.py.')

h('11. Penyusunan prompt dan reranking LLM')
p('Notebook Semantic-Spatial_SimMF-recommended_OpenAI.ipynb memuat profil, kandidat, katalog wisata, dan katalog fasilitas, menormalisasi ID, lalu menyusun konteks prompt per pengguna.')
table(['Parameter notebook', 'Nilai tertulis'], [
    ('Model', 'gpt-5-mini'),
    ('TOP_C', '40 kandidat'),
    ('TOP_K', '20 hasil akhir'),
    ('MAX_USER', '500'),
    ('RANDOM_SEED', '42'),
    ('INCLUDE_FACILITY_CONTEXT', 'True'),
    ('BATCH_SIZE untuk penyimpanan', '50'),
])
code('Konteks prompt = profil pengguna\n               + atribut 40 kandidat wisata\n               + wilayah dan fasilitas sekitar\n               + aturan pemeringkatan serta format output')
p('Prompt meminta LLM mengevaluasi kemiripan semantik, mengutamakan kecocokan kuat pada posisi awal, menyertakan variasi pengalaman, menurunkan kandidat dengan isu tertentu, dan tidak mendiskriminasi tempat hanya karena ulasannya sedikit. Rating dipakai sebagai pembeda ketika relevansi setara.')
p('Fasilitas diposisikan sebagai sinyal tambahan. LLM diminta memilih restoran serta akomodasi dari ID yang tersedia dalam konteks. Jika tidak tersedia, output memakai NULL.')
code('Jika konteks fasilitas aktif:\nID_WISATA|ID_RESTORAN|ID_AKOMODASI\n\nJika konteks fasilitas tidak aktif:\nID_WISATA')
p('Keluaran utama implementasi ini adalah ranking ID terstruktur. Prompt meminta jawaban tanpa penjelasan naratif. Dengan demikian, generation dalam pipeline ini terutama berupa seleksi dan pemeringkatan, bukan penyusunan uraian rekomendasi untuk pengguna akhir.')
p('Prompt disimpan sebagai JSONL sebelum dikirim. Respons mentah, status sukses atau error, finish reason, model, dan metadata token juga disimpan. Loop panggilan LLM berjalan berurutan; batch size 50 digunakan untuk menyimpan buffer hasil secara berkala.')
source('Hybrid_Model/Graph-RAG/notebooks_grag/Semantic-Spatial_SimMF-recommended_OpenAI.ipynb; llm/context_ss.py; llm/prompt_ss.py; llm/normalize.py.')

h('12. Evaluasi rekomendasi')
p('Notebook evaluasi membandingkan BiTGCF, SimMF, serta hybrid SimMF + Graph-RAG pada mode semantik dan semantik-spasial. Ground truth dibentuk dari wisata.test.inter, dan daftar pengguna juga dibatasi menggunakan random_user.csv pada jalur evaluasi yang ditelaah.')
table(['Metrik', 'Yang diukur'], [
    ('Recall@20', 'Proporsi item relevan pengguna yang ditemukan dalam 20 hasil'),
    ('Hit@20', 'Ada atau tidaknya minimal satu item relevan dalam 20 hasil'),
    ('MRR@20', 'Kebalikan posisi item relevan pertama; makin awal makin tinggi'),
    ('NDCG@20', 'Kualitas urutan dengan penghargaan lebih besar pada posisi atas'),
])
p('Contoh: jika ground truth seorang pengguna berisi empat item relevan dan dua masuk hasil rekomendasi, Recall@20 pengguna itu adalah 2/4 = 0,5. Jika item relevan pertama berada pada posisi kedua, reciprocal rank-nya 1/2 = 0,5.')
p('Metrik dihitung per pengguna dan dirata-ratakan. Evaluasi utama menilai destinasi wisata. Pemilihan restoran dan hotel dalam output belum otomatis berarti kualitas fasilitas tersebut ikut diukur oleh metrik wisata.')
p('Notebook memproses hasil LLM berstatus sukses dan menggunakan irisan pengguna hasil dengan ground truth. Perbandingan eksperimen perlu memakai himpunan pengguna yang konsisten dan mencatat penanganan hasil gagal atau hilang.')
p('Dokumen ini tidak menyatakan peningkatan metrik hasil pengujian ulang. Tren pada README adalah ringkasan yang tersedia di repositori dan perlu diverifikasi terhadap artefak serta protokol evaluasi yang digunakan.')
source('Hybrid_Model/Graph-RAG/evaluation/evaluate-recommendation.ipynb; src/metrics/evaluator.py.')

h('13. Temuan implementasi dan batas interpretasi')
p('Temuan berikut membedakan desain pipeline dengan perilaku kode yang ditelaah. Poin-poin ini relevan untuk penulisan metodologi dan reproduksi hasil.')
h('13.1 Konfigurasi kandidat dan fasilitas belum seragam', 2)
p('YAML retrieval menetapkan Top-20 dan include_facility_context False. Notebook hybrid membaca Top-40 dan mengaktifkan konteks fasilitas. Parameter efektif perlu ditelusuri pada jalur eksekusi, bukan hanya dari satu YAML.')
h('13.2 Transfer domain berbeda menurut model', 2)
p('BiTGCF memiliki transfer layer eksplisit. SimMF yang tersimpan memproses dua domain secara terpisah pada forward(). Pada Graph-RAG, informasi wisata dan fasilitas digabungkan dalam profil pengguna. Klaim metodologi perlu menyatakan mekanisme mana yang dimaksud.')
h('13.3 Kandidat belum menyingkirkan riwayat pengguna secara eksplisit', 2)
p('Skrip kandidat hanya memberi skor negatif tak hingga pada padding item. Masking item yang sudah diinteraksikan pengguna belum terlihat pada jalur tersebut. Ini dapat membedakan protokol retrieval dari evaluasi model bawaan.')
h('13.4 Ground truth mencakup interaksi negatif', 2)
p('Pembentukan ground truth pada notebook mengambil semua item dalam test tanpa filter rating == 1. File test tersimpan berisi 6.509 baris rating 1,0 dan 247 baris rating 0,0. Dengan kode tersebut, item interaksi negatif juga masuk himpunan relevan.')
h('13.5 Parser evaluasi belum selaras dengan format tiga ID', 2)
p('Notebook evaluasi memecah output LLM berdasarkan baris dan membersihkan whitespace, tetapi tidak memisahkan string WISATA|RESTORAN|HOTEL. Jika output tiga ID digunakan langsung, string gabungan tidak akan cocok dengan ID wisata pada ground truth. Utilitas evaluator mendukung elemen tuple/list, tetapi string berpemisah pipa tetap membutuhkan parsing sebelumnya.')
h('13.6 Jarak dapat hilang ketika format data berubah', 2)
p('Notebook spasial menghasilkan distance_km, sedangkan file .kg gabungan yang tersimpan hanya mempunyai tiga kolom triple. GraphBuilder mengizinkan jarak kosong. Artefak enrichment yang tersedia memiliki contoh jarak numerik, tetapi regenerasi dari file gabungan saja belum tentu mempertahankan jarak tersebut.')
h('13.7 Pemisahan interaksi belum cukup untuk membuktikan bebas leakage', 2)
p('Graph menggunakan wisata train saja, tetapi KG semantik dibangun dari seluruh ulasan per tempat. Perlu diperiksa apakah ulasan pembentuk atribut mencakup ulasan yang berkaitan dengan interaksi test, terutama jika eksperimen menuntut pemisahan temporal atau bebas kebocoran informasi secara ketat.')
h('13.8 Split dan jumlah item perlu disesuaikan dengan versi artefak', 2)
p('Jumlah item file saat ini berbeda dari README. File split yang tersedia juga belum terbukti berasal dari konfigurasi training yang sekarang. Dataset, mapping, checkpoint, seed, serta berkas hasil perlu dikaitkan sebagai satu versi eksperimen.')
h('13.9 Pipeline belum menjadi satu perintah end-to-end', 2)
p('Tahapan masih tersebar dalam skrip dan notebook. Beberapa path menunjuk ke lingkungan Linux atau direktori Windows lain. Skrip kandidat membutuhkan checkpoint_dir yang tidak terdapat pada YAML Graph-RAG yang ditelaah. Menjalankan ulang pipeline membutuhkan penyelarasan konfigurasi dan kelengkapan artefak.')

h('14. Urutan operasional dan artefak pipeline')
table(['Urutan', 'Pekerjaan', 'Artefak utama'], [
    ('1', 'Ekstraksi KG semantik dari ulasan', 'JSON/CSV triple semantik'),
    ('2', 'Pembangunan KG spasial dari lokasi dan jalan', 'CSV relasi wilayah/nearby dan jarak'),
    ('3', 'Penyusunan dataset RecBole', '.inter, .item, .link, .kg'),
    ('4', 'Pembagian data dan pemetaan ID', 'Train/valid/test serta mapping JSON'),
    ('5', 'Training SimMF atau BiTGCF', 'Checkpoint .pth dan hasil validasi/test'),
    ('6', 'Pembangunan Neo4j', 'Graph pengguna, item, entitas, atribut, wilayah'),
    ('7', 'Ekstraksi preferensi dan enrichment', 'user_preferences dan enrich_item JSON'),
    ('8', 'Pengambilan kandidat dari checkpoint', 'JSON Top-K kandidat per pengguna'),
    ('9', 'Penyusunan konteks dan prompt', 'Prompt per pengguna dalam JSONL'),
    ('10', 'Pemanggilan LLM dan penyimpanan hasil', 'Raw output, status, metadata token'),
    ('11', 'Parsing rekomendasi dan evaluasi', 'Daftar ID terstruktur serta metrik'),
])
p('Pengambilan kandidat bergantung pada checkpoint, sedangkan profil dan enrichment bergantung pada graph. Kedua jalur dapat dipersiapkan secara independen setelah input masing-masing tersedia, lalu digabungkan pada penyusunan prompt. Evaluasi yang dapat dibandingkan membutuhkan pengguna, ground truth, aturan masking, format output, dan jumlah hasil yang konsisten.')

doc.core_properties.title = 'Penjelasan Detail Pipeline Proyek TASI-2526-105'
doc.core_properties.subject = 'Hybrid Graph-RAG untuk rekomendasi wisata Danau Toba'
doc.core_properties.author = 'Dokumentasi Proyek TASI-2526-105'
doc.core_properties.keywords = 'Graph-RAG, SimMF, BiTGCF, knowledge graph, Neo4j, rekomendasi wisata'
doc.save(OUTPUT)

# Structural verification: check the DOCX package and reopen its content.
with ZipFile(OUTPUT) as z:
    assert z.testzip() is None
reopened = Document(OUTPUT)
assert len(reopened.tables) >= 10
assert any('13.5 Parser' in para.text for para in reopened.paragraphs)
assert any('14. Urutan' in para.text for para in reopened.paragraphs)
print(f'Created: {OUTPUT}')
print(f'Size: {OUTPUT.stat().st_size:,} bytes')
print(f'Paragraphs: {len(reopened.paragraphs)}; tables: {len(reopened.tables)}')
