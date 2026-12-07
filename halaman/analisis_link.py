import streamlit as st

from layanan import CONTOH_LINK, analyze, current_predictor
from scraper import ScrapeError, fetch_article
from tampilan import empty_state, page_header, render_report

page_header("Analisis dari link berita",
            "Tempel link berita banjir atau longsor. Judul, isi, dan foto diambil otomatis, lalu dianalisis.")

with st.form("form_link", border=False):
    col_url, col_button = st.columns([6, 1], vertical_alignment="bottom")
    url = col_url.text_input("Link berita", key="link_url", placeholder="https://jabar.antaranews.com/berita/...")
    submitted = col_button.form_submit_button("Analisis", type="primary", width="stretch")
st.caption("Terbaca: ANTARA, detik, Kompas, CNN Indonesia, iNews, IDN Times, Republika, dan portal lain dengan "
           "format umum. X/Twitter dan Tempo belum bisa dibaca otomatis; pakai Input manual.")
st.button("Coba dengan contoh berita", type="tertiary", icon=":material/science:",
          on_click=lambda: st.session_state.update(link_url=CONTOH_LINK, link_auto=True))

run_url = url if submitted else (st.session_state["link_url"] if st.session_state.pop("link_auto", False) else None)
if run_url:
    try:
        with st.spinner("Mengambil berita ..."):
            article = fetch_article(run_url)
    except ScrapeError as err:
        st.error(str(err), icon=":material/link_off:")
        st.page_link("halaman/input_manual.py", label="Buka Input manual", icon=":material/edit_note:")
        st.stop()

    if not article["lengkap"]:
        st.session_state["manual_prefill"] = article
        st.warning(f"Isi berita dari {article['sumber']} tidak terbaca utuh (hanya {len(article['isi'].split())} "
                   "kata), jadi belum dianalisis. Judul dan fotonya sudah disiapkan di Input manual; tinggal "
                   "tempel isi beritanya.", icon=":material/warning:")
        st.page_link("halaman/input_manual.py", label="Lanjut ke Input manual", icon=":material/edit_note:")
        st.stop()

    with st.spinner("Menganalisis berita ..."):
        record = {key: article[key] for key in ("judul", "isi", "image", "url", "sumber", "tanggal")}
        st.session_state["laporan_link"] = analyze([record])[0]
    if len(article["isi"].split()) < 80:
        st.info("Isi berita cukup pendek, jadi hasilnya bisa kurang akurat.", icon=":material/info:")

if "laporan_link" in st.session_state:
    st.divider()
    render_report(st.session_state["laporan_link"], current_predictor().need_order)
else:
    empty_state("Belum ada berita yang dianalisis. Tempel link berita di atas, atau tekan <b>Coba dengan contoh "
                "berita</b> untuk melihat laporan dari berita banjir Sungai Cipalabuhan, Sukabumi.")
