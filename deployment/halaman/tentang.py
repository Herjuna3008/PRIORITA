import streamlit as st

from layanan import current_predictor
from tampilan import page_header

page_header("Tentang model", "Cara PRIORITA mengambil keputusan, skor modelnya, dan batas yang perlu diketahui.")
metrics = current_predictor().meta["metrics"]


def fmt(value):
    return f"{value:.3f}".replace(".", ",")


st.subheader("Alur analisis")
st.markdown(f"""
| Tahap | Cara kerja | Skor test (macro-F1, 78 berita) |
|---|---|---|
| Ambil berita | Judul, isi, foto, dan tanggal diambil dari link; teks dibersihkan seperti di notebook | – |
| Level prioritas | TF-IDF + Logistic Regression, model dengan val macro-F1 tertinggi dari lima kandidat | {fmt(metrics['prioritas_tfidf']['test_macro_f1'])} |
| Kebutuhan, ada foto | Hybrid fusion: embedding IndoBERT + fitur ResNet18 | {fmt(metrics['kebutuhan_hybrid']['test_macro_f1'])} |
| Kebutuhan, tanpa foto | IndoBERT (head + tail 512 token) | {fmt(metrics['kebutuhan_indobert']['test_macro_f1'])} |
| Kebutuhan, mode ringan | TF-IDF + Logistic Regression | {fmt(metrics['kebutuhan_tfidf']['test_macro_f1'])} |
| Fakta dan rencana aksi | Pola teks dan aturan dari rubrik serta UU No. 24 Tahun 2007 | – |
| Ringkasan AI (opsional) | Gemini merangkum berita dan memberi penilaian kedua | – |
""")

col_rubric, col_law = st.columns(2, gap="large")
with col_rubric:
    st.subheader("Rubrik level prioritas")
    st.markdown("- **Tinggi**: ada korban meninggal, hilang, atau tertimbun; warga terisolasi atau terjebak; atau "
                "pengungsi kelompok rentan yang kebutuhan dasarnya belum terpenuhi.\n"
                "- **Sedang**: tidak ada ancaman nyawa, tetapi ada pengungsi, rumah rusak berat, akses terputus, "
                "korban luka, ratusan rumah atau jiwa terdampak, atau kebutuhan logistik.\n"
                "- **Rendah**: dampak ringan, sudah surut atau tertangani, atau laporan umum tanpa rincian.")
with col_law:
    st.subheader("Dasar rencana aksi")
    st.markdown("UU No. 24 Tahun 2007 tentang Penanggulangan Bencana:\n"
                "- **Pasal 48**: tanggap darurat, yaitu kaji cepat, status darurat, penyelamatan dan evakuasi, "
                "kebutuhan dasar, kelompok rentan, dan pemulihan prasarana vital. Urutan kebutuhan mengikuti pasal "
                "ini: Health → Basic Needs → Housing → Infrastructure → Livelihood.\n"
                "- **Pasal 53**: kebutuhan dasar, yaitu air bersih dan sanitasi, pangan, sandang, kesehatan, "
                "psikososial, serta penampungan dan hunian.\n"
                "- **Pasal 55**: prioritas bagi kelompok rentan.\n"
                "- **Pasal 58**: rehabilitasi pascabencana.")

st.subheader("Batasan")
st.markdown("- Label prioritas untuk melatih model dibuat dengan bantuan AI (Claude) mengikuti rubrik di atas; "
            "112 dari 521 berita (21,5%) ditandai ragu. Hasil aplikasi bersifat indikatif dan perlu dicek petugas.\n"
            "- Data test hanya 78 berita (18 berita Tinggi), jadi skor di atas punya ketidakpastian sekitar ±0,04.\n"
            "- Model prioritas masih sering menurunkan berita Tinggi menjadi Sedang (recall Tinggi 0,556). Karena itu "
            "aplikasi memberi tanda **cek ulang** kalau teks menyebut korban meninggal, hilang, atau warga terisolasi "
            "tetapi level dari model bukan Tinggi.\n"
            "- Fakta dan angka diambil dengan pola teks, jadi bisa keliru; selalu cek kalimat buktinya.\n"
            "- Sebagian besar data latih berasal dari ANTARA, jadi gaya penulisan portal lain bisa memengaruhi hasil. "
            "Isi Kompas hanya terbaca halaman pertamanya; X/Twitter dan Tempo tidak bisa diambil otomatis.")

st.subheader("Data dan tim")
st.markdown("530 berita banjir dan longsor di Jawa Barat yang dikumpulkan sendiri dari portal berita dan X. "
            "Proyek mata kuliah IS794 Deep Learning, Kelompok 07, Program Studi Sistem Informasi, "
            "Universitas Multimedia Nusantara.")
st.markdown("""
| Nama | NIM |
|---|---|
| Herjuna Saputra Mahadana | 00000121450 |
| Clarissa Agatha Darren | 00000111290 |
| Natalie Saputra | 00000106075 |
| Patricia Arlene Bachtar | 00000110769 |
| Sebastianus Pradipa Widyawan | 00000111300 |
""")
