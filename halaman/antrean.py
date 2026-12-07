import pandas as pd
import streamlit as st

from layanan import analyze, current_predictor
from predictor import as_text
from scraper import ScrapeError, fetch_article, load_image
from tampilan import FACT_ORDER, LEVEL_COLORS, empty_state, page_header, render_report

MAX_LINKS = 25
BATCH = 16

page_header("Antrean berita", "Analisis banyak berita sekaligus, lalu urutkan dari yang paling mendesak ditangani.")
predictor = current_predictor()

tab_links, tab_file = st.tabs(["Tempel beberapa link", "Unggah file Excel/CSV"])
with tab_links:
    links_text = st.text_area(f"Satu link per baris, maksimal {MAX_LINKS}", height=150, key="antrean_links",
                              placeholder="https://jabar.antaranews.com/berita/...\nhttps://www.detik.com/jabar/...")
    run_links = st.button("Proses link", type="primary", key="proses_link")
with tab_file:
    st.caption("Kolom wajib: Judul Berita dan Isi Berita. Kolom URL, Image URL, Lokasi Bencana, dan Prioritas "
               "Penanganan opsional.")
    data_file = st.file_uploader("File berita", type=["xlsx", "csv"], key="antrean_file")
    use_images = st.checkbox("Unduh foto dari kolom Image URL (lebih lambat)", key="antrean_foto")
    run_file = st.button("Proses file", type="primary", key="proses_file")

records, failures = [], []
if run_links:
    links = [line.strip() for line in links_text.splitlines() if line.strip()][:MAX_LINKS]
    if not links:
        st.error("Tempel minimal satu link dulu.")
    progress = st.progress(0.0, text="Mengambil berita ...") if links else None
    for i, link in enumerate(links, start=1):
        try:
            article = fetch_article(link)
            if article["lengkap"]:
                records.append({key: article[key] for key in ("judul", "isi", "image", "url", "sumber", "tanggal")})
            else:
                failures.append((link, "isi berita tidak terbaca utuh"))
        except ScrapeError as err:
            failures.append((link, str(err)))
        progress.progress(i / len(links), text=f"Mengambil berita ... {i}/{len(links)}")
    if progress:
        progress.empty()

if run_file:
    if data_file is None:
        st.error("Pilih file Excel atau CSV dulu.")
    else:
        data = pd.read_excel(data_file) if data_file.name.endswith(".xlsx") else pd.read_csv(data_file)
        data = data.rename(columns={"Lokasi Bencaca": "Lokasi Bencana"})
        missing = {"Judul Berita", "Isi Berita"} - set(data.columns)
        if missing:
            st.error("Kolom berikut tidak ada di file: " + ", ".join(sorted(missing)))
        else:
            progress = st.progress(0.0, text="Membaca file ...") if use_images else None
            for i, row in enumerate(data.to_dict("records"), start=1):
                image = load_image(row.get("Image URL")) if use_images else None
                records.append({"judul": as_text(row["Judul Berita"]), "isi": as_text(row["Isi Berita"]),
                                "image": image, "url": as_text(row.get("URL")),
                                "sumber": as_text(row.get("portal")), "tanggal": "",
                                "label": as_text(row.get("Prioritas Penanganan"))})
                if progress:
                    progress.progress(i / len(data), text=f"Mengunduh foto ... {i}/{len(data)}")
            if progress:
                progress.empty()

if records:
    reports = []
    progress = st.progress(0.0, text="Menganalisis berita ...")
    for start in range(0, len(records), BATCH):
        reports += analyze(records[start:start + BATCH])
        done = min(start + BATCH, len(records))
        progress.progress(done / len(records), text=f"Menganalisis berita ... {done}/{len(records)}")
    progress.empty()
    reports.sort(key=lambda r: (predictor.priority_levels.index(r["prioritas"]), r["p_prioritas"]["Tinggi"]),
                 reverse=True)
    st.session_state["antrean"] = reports
    st.session_state["antrean_gagal"] = failures
elif run_links and failures:
    st.session_state["antrean_gagal"] = failures

if st.session_state.get("antrean_gagal"):
    gagal = st.session_state["antrean_gagal"]
    with st.expander(f"{len(gagal)} link tidak bisa diambil", icon=":material/link_off:"):
        for link, reason in gagal:
            st.markdown(f"- `{link}`: {reason}")

reports = st.session_state.get("antrean")
if not reports:
    empty_state("Belum ada antrean. Tempel beberapa link berita atau unggah file Excel/CSV, lalu tekan "
                "<b>Proses</b>. Hasilnya diurutkan dari level Tinggi dengan peluang terbesar.")
    st.stop()

st.divider()
counts = {level: sum(r["prioritas"] == level for r in reports) for level in ("Tinggi", "Sedang", "Rendah")}
recheck = sum(bool(r["peringatan"]) for r in reports)
tiles = "".join(f'<div class="pr-tile" style="background:{LEVEL_COLORS[level][1]}"><div class="v" '
                f'style="color:{LEVEL_COLORS[level][0]}">{n}</div><div class="k">prioritas {level}</div></div>'
                for level, n in counts.items())
tiles += (f'<div class="pr-tile"><div class="v">{recheck}</div><div class="k">perlu cek ulang '
          f'(fakta berat, level bukan Tinggi)</div></div>')
st.markdown(f'<div class="pr-tiles" style="grid-template-columns:repeat(4,minmax(0,1fr));margin-bottom:14px">'
            f'{tiles}</div>', unsafe_allow_html=True)


def main_facts(report):
    facts = report["fakta"]
    return ", ".join(f"{facts[k]['jumlah'] or ''} {facts[k]['label']}".strip() for k in FACT_ORDER if k in facts)[:90]


table = pd.DataFrame({
    "No": range(1, len(reports) + 1),
    "Level": [r["prioritas"] for r in reports],
    "p(Tinggi)": [r["p_prioritas"]["Tinggi"] for r in reports],
    "Judul": [r["judul"] for r in reports],
    "Lokasi": [", ".join(r["lokasi"]) for r in reports],
    "Fakta utama": [main_facts(r) or "-" for r in reports],
    "Urutan kebutuhan": [" → ".join(r["urutan_kebutuhan"]) or "-" for r in reports],
    "Cek ulang": ["ya" if r["peringatan"] else "" for r in reports],
})
if any(r.get("label") for r in reports):
    table["Label anotasi"] = [r.get("label", "") for r in reports]
table["Sumber"] = [r["sumber"] or r["url"] for r in reports]

st.caption("Klik satu baris untuk membuka laporan lengkapnya di bawah tabel.")
styled = table.style.map(lambda v: f"color: {LEVEL_COLORS[v][0]}; font-weight: 600" if v in LEVEL_COLORS else "",
                         subset=["Level"])
event = st.dataframe(styled, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                     key="tabel_antrean",
                     column_config={"No": st.column_config.NumberColumn(width="small"),
                                    "p(Tinggi)": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0,
                                                                                 format="percent", width="small"),
                                    "Judul": st.column_config.TextColumn(width="large")})
st.download_button("Unduh antrean (CSV)", table.to_csv(index=False).encode("utf-8"), file_name="antrean_prioritas.csv",
                   mime="text/csv", icon=":material/download:")

if event.selection.rows:
    selected = reports[event.selection.rows[0]]
    st.divider()
    st.markdown(f'<div class="pr-label">Laporan berita nomor {event.selection.rows[0] + 1}</div>', unsafe_allow_html=True)
    render_report(selected, predictor.need_order)
