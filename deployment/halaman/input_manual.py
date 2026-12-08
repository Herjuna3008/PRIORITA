import streamlit as st
from PIL import Image

from layanan import analyze, current_predictor
from scraper import load_image
from tampilan import empty_state, page_header, render_report

page_header("Input manual", "Untuk berita yang tidak bisa diambil dari link, misalnya dari X/Twitter atau Tempo.")

prefill = st.session_state.pop("manual_prefill", None)
if prefill:
    st.session_state["manual_judul"] = prefill["judul"]
    st.session_state["manual_isi"] = prefill["isi"]
    st.session_state["manual_url_foto"] = prefill["image_url"]
    st.session_state["manual_meta"] = {key: prefill[key] for key in ("url", "sumber", "tanggal")}
    st.info("Judul dan foto dari link sudah diisi. Lengkapi isi beritanya, lalu tekan Analisis.",
            icon=":material/info:")

with st.form("form_manual"):
    judul = st.text_input("Judul berita", key="manual_judul", placeholder="Judul berita")
    isi = st.text_area("Isi berita", key="manual_isi", height=260, placeholder="Tempel isi berita di sini")
    col_upload, col_url = st.columns(2)
    uploaded = col_upload.file_uploader("Foto berita (opsional)", type=["jpg", "jpeg", "png", "webp"])
    image_url = col_url.text_input("atau URL foto (opsional)", key="manual_url_foto", placeholder="https://...")
    submitted = st.form_submit_button("Analisis", type="primary")

if submitted:
    if not (judul.strip() or isi.strip()):
        st.error("Isi judul atau isi berita dulu.")
        st.stop()
    image = Image.open(uploaded) if uploaded is not None else load_image(image_url.strip())
    if uploaded is None and image_url.strip() and image is None:
        st.warning("Foto dari URL tidak bisa dibuka, jadi analisis memakai teks saja.")
    meta = st.session_state.get("manual_meta", {})
    with st.spinner("Menganalisis berita ..."):
        st.session_state["laporan_manual"] = analyze([{"judul": judul, "isi": isi, "image": image,
                                                        "url": meta.get("url", ""), "sumber": meta.get("sumber", ""),
                                                        "tanggal": meta.get("tanggal", "")}])[0]

if "laporan_manual" in st.session_state:
    st.divider()
    render_report(st.session_state["laporan_manual"], current_predictor().need_order)
else:
    empty_state("Isi judul dan isi berita, lalu tekan <b>Analisis</b>. Foto boleh dikosongkan; tanpa foto, "
                "kebutuhan diprediksi dari teks saja.")
