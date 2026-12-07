"""PRIORITA: prioritas penanganan dan rencana aksi dari berita banjir/longsor Jawa Barat.

Jalankan dari folder deploy_streamlit (supaya tema di .streamlit/config.toml terbaca):
    streamlit run app.py
"""
import os
from pathlib import Path

import streamlit as st
from PIL import Image

from layanan import current_predictor
from ringkasan_ai import DEFAULT_MODEL
from tampilan import inject_css, sidebar_brand

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="PRIORITA", page_icon=Image.open(BASE_DIR / "assets" / "ikon_umn.png"),
                   layout="wide")
inject_css()

pages = [
    st.Page("halaman/analisis_link.py", title="Analisis link", icon=":material/link:", default=True),
    st.Page("halaman/input_manual.py", title="Input manual", icon=":material/edit_note:"),
    st.Page("halaman/antrean.py", title="Antrean berita", icon=":material/format_list_numbered:"),
    st.Page("halaman/tentang.py", title="Tentang model", icon=":material/info:"),
]
current_page = st.navigation(pages, position="hidden")


def secret(name):
    """Nilai dari .streamlit/secrets.toml (atau Secrets di Streamlit Cloud), lalu variabel lingkungan."""
    try:
        return st.secrets.get(name) or os.environ.get(name, "")
    except Exception:  # belum ada file secrets
        return os.environ.get(name, "")


# kunci Gemini bisa diisi lewat Secrets/variabel lingkungan GEMINI_API_KEY, atau diketik di sidebar
st.session_state.setdefault("gemini_key", secret("GEMINI_API_KEY"))
st.session_state.setdefault("gemini_model", DEFAULT_MODEL)

sidebar_brand()
with st.sidebar:
    for page in pages:
        st.page_link(page)
    st.divider()
    st.toggle("Pakai IndoBERT + ResNet18 untuk kebutuhan", value=True, key="use_neural",
              help="Mati = mode ringan: kebutuhan diprediksi dengan TF-IDF, foto tidak dipakai.")
    predictor = current_predictor()
    if predictor.neural_ready:
        st.caption("Kebutuhan: hybrid IndoBERT + ResNet18 kalau ada foto, IndoBERT kalau tidak ada foto.")
    elif st.session_state["use_neural"]:
        st.warning(f"Model neural tidak bisa dimuat, kebutuhan memakai TF-IDF. Detail: {predictor.neural_error}")
    else:
        st.caption("Mode ringan: kebutuhan memakai TF-IDF, foto tidak dipakai.")
    with st.expander("Ringkasan AI (Gemini)", icon=":material/summarize:"):
        st.text_input("API key Gemini", type="password", key="gemini_key",
                      help="Gratis dari aistudio.google.com/apikey. Hanya disimpan selama sesi ini.")
        st.text_input("Nama model", key="gemini_model")
        st.caption("Opsional. Saat ringkasan dibuat, judul dan isi berita dikirim ke Google Gemini.")
    st.caption("IS794 Deep Learning · Kelompok 07 · Universitas Multimedia Nusantara")

current_page.run()
