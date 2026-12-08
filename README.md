# PRIORITA: prioritas penanganan banjir dan longsor Jawa Barat (Group 07)

Aplikasi Streamlit yang membaca berita banjir/longsor, lalu mengeluarkan:
- **level prioritas penanganan** (Tinggi/Sedang/Rendah) dari TF-IDF + Logistic Regression, model yang terpilih di validasi (nomor 28 notebook);
- **urutan kebutuhan pemulihan** dari hybrid fusion IndoBERT + ResNet18 (IndoBERT saja kalau tidak ada foto), diurutkan mengikuti UU No. 24 Tahun 2007 (nomor 29);
- **laporan situasi**: alasan level menurut rubrik, fakta yang terdeteksi dari teks (korban, pengungsi, rumah, akses), peringatan "cek ulang", rencana aksi per fase (segera, tanggap darurat, pemulihan) beserta pihak dan dasar pasalnya, serta kalimat bukti;
- **ringkasan AI opsional** dari Gemini (API key gratis).

## Halaman

| Halaman | Isi |
|---|---|
| Analisis link | tempel satu link berita; judul, isi, foto, dan tanggal diambil otomatis lalu dianalisis |
| Input manual | untuk berita yang tidak bisa diambil (X/Twitter, Tempo) atau teks sendiri |
| Antrean berita | banyak link sekaligus atau file Excel/CSV; tabel antrean bisa diklik untuk membuka laporan tiap berita |
| Tentang model | alur, skor test, rubrik, dasar hukum, dan batasan |

## Isi folder

| File | Fungsi |
|---|---|
| `app.py` | halaman utama: tema, sidebar (logo, navigasi, pengaturan), navigasi antar halaman |
| `halaman/` | empat halaman di atas |
| `tampilan.py` | CSS dan komponen laporan (kartu level, langkah pertama, fakta, kebutuhan, rencana aksi) |
| `layanan.py` | mengunduh bobot IndoBERT dari GitHub Release bila belum ada, memuat model sekali (cache), dan menyusun laporan |
| `predictor.py` | preprocessing + model (sama dengan notebook, dicek oleh `export_model.py`) |
| `scraper.py` | mengambil berita dari link |
| `situasi.py` | fakta, alasan, peringatan, dan rencana aksi berbasis aturan |
| `ringkasan_ai.py` | ringkasan Gemini lewat REST API (tanpa paket tambahan) |
| `export_model.py` | dijalankan sekali untuk membuat `artifacts/` tanpa melatih ulang model neural |
| `.streamlit/config.toml` | tema gelap dengan warna dari logo UMN dan Sistem Informasi |
| `.streamlit/secrets.toml` | API key Gemini lokal; tidak ikut ke GitHub karena ada di `.gitignore` |
| `assets/` | logo (latar kotak-kotak dari file asli sudah dibersihkan) dan ikon tab |
| `artifacts/` | model hasil export; bobot IndoBERT (475 MB) tidak ada di repo, diunduh otomatis dari Release `model-v1` |

## Menjalankan di laptop

```bash
conda activate dl-group07
pip install -r requirements.txt   # kalau memakai env baru
streamlit run app.py
```

Jalankan dari root repo ini (di laptop pembuat: folder `deploy_streamlit`) supaya tema di `.streamlit/config.toml` terbaca. Saat pertama jalan, bobot IndoBERT diunduh dari GitHub Release (475 MB, sekali saja), lalu pemuatan model butuh sekitar 20 detik.

### Ringkasan AI (opsional)

1. Buat API key gratis di Google AI Studio (aistudio.google.com/apikey).
2. Tempel di sidebar, bagian **Ringkasan AI (Gemini)**. Supaya tidak perlu mengetik ulang, simpan sebagai `GEMINI_API_KEY = "..."` di `.streamlit/secrets.toml` (lokal) atau di Secrets Streamlit Cloud. Jangan push `secrets.toml` ke GitHub.
3. Di laporan, tekan **Buat ringkasan AI**. Judul dan isi berita baru dikirim ke Google saat tombol ini ditekan.

Model default `gemini-flash-latest` (alias Google untuk model Flash terbaru). Kalau model itu sedang penuh (kode 503) atau kuotanya habis (429), aplikasi otomatis mencoba sekali dengan `gemini-flash-lite-latest`, dan nama model yang menjawab ditampilkan di bawah ringkasan. Sudah diuji dengan API key sungguhan pada 7 Desember 2026: model utama sedang penuh, lalu model lite menjawab dalam beberapa detik. Kalau Google mengganti nama model, ubah di kolom **Nama model** di sidebar.

## Export model (sekali saja, sudah dijalankan)

```bash
python deploy_streamlit/export_model.py
```

Dijalankan dari folder project asli yang berisi notebook dan dataset (keduanya tidak ada di repo ini). Script ini menjalankan bagian persiapan data notebook saja (sampai sebelum training IndoBERT), melatih TF-IDF prioritas (beberapa detik) lalu menyimpannya ke `model_tfidf.pkl`, menyalin bobot neural yang sudah tersimpan, dan mengecek bahwa preprocessing serta skor test identik dengan notebook.

- Hanya model scikit-learn yang dijadikan `.pkl`. Model Keras/TensorFlow tidak aman di-pickle, jadi bobotnya tetap `.npz` dan arsitekturnya dibangun ulang di `predictor.py`.
- Notebook final tidak menyimpan bobot neural, sehingga aplikasi memakai checkpoint terbaik dari notebook eksperimen: kebutuhan hybrid 0,866 dan IndoBERT 0,854 (run notebook terakhir: 0,873 dan 0,837). Prioritas TF-IDF sama persis (0,661).

## Deploy ke Streamlit Community Cloud

Bobot IndoBERT (475 MB) melebihi batas 100 MB GitHub, jadi disimpan sebagai lampiran Release [`model-v1`](https://github.com/Herjuna3008/priorita/releases/tag/model-v1). Aplikasi mengunduhnya otomatis saat pertama jalan dan mengecek checksum SHA-256-nya.

1. Di share.streamlit.io, pilih **Create app**, repo `Herjuna3008/priorita`, branch `main`, file utama `app.py`.
2. Di **Advanced settings**, pilih Python 3.11, lalu isi Secrets dengan `GEMINI_API_KEY = "..."` kalau mau ringkasan AI.
3. TensorFlow + IndoBERT butuh RAM sekitar 1,5–2 GB, mendekati batas Community Cloud. Kalau aplikasi crash karena memori, matikan **Pakai IndoBERT + ResNet18** di sidebar, atau ganti `requirements.txt` dengan isi `requirements-ringan.txt` (mode ringan: prioritas tetap sama, kebutuhan memakai TF-IDF dengan skor 0,680, foto tidak dipakai).

## Batasan

- Label prioritas dibuat dengan bantuan AI (Claude) mengikuti rubrik UU 24/2007; hasil aplikasi indikatif dan perlu dicek petugas.
- Data test hanya 78 berita (18 Tinggi); recall Tinggi model prioritas 0,556. Tanda **cek ulang** muncul kalau teks menyebut korban meninggal, hilang, atau warga terisolasi tetapi level dari model bukan Tinggi.
- Fakta dan angka diambil dengan pola teks dan bisa keliru (misalnya jumlah korban hilang dari dua lokasi berbeda); selalu cek kalimat buktinya.
- Pengambilan isi berita diuji pada URL dataset: ANTARA, detik, CNN Indonesia, iNews, IDN Times, dan Republika terbaca 95–100%; Kompas hanya halaman pertama (63–85%); X/Twitter dan Tempo tidak bisa.

## Data dan tim
530 berita banjir dan longsor di Jawa Barat yang dikumpulkan sendiri dari portal berita dan X.
Proyek mata kuliah IS794 Deep Learning, Kelompok 07, Program Studi Sistem Informasi, Universitas Multimedia Nusantara.

| Nama | NIM |
|---|---|
| Herjuna Saputra Mahadana | 00000121450 |
| Clarissa Agatha Darren | 00000111290 |
| Natalie Saputra | 00000106075 |
| Patricia Arlene Bachtar | 00000110769 |
| Sebastianus Pradipa Widyawan | 00000111300 |

