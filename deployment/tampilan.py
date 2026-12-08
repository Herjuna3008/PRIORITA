"""Komponen tampilan PRIORITA: CSS tema gelap, header, dan laporan situasi per berita.

Semua teks dari berita di-escape sebelum masuk HTML karena isinya berasal dari situs luar.
"""
import base64
import html
import re
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from ringkasan_ai import DEFAULT_MODEL, AIError, summarize
from situasi import FACT_RULES, PHASES

ASSET_DIR = Path(__file__).resolve().parent / "assets"
LEVEL_COLORS = {"Tinggi": ("#FF6B6B", "rgba(255,107,107,0.13)"),
                "Sedang": ("#F2B33D", "rgba(242,179,61,0.13)"),
                "Rendah": ("#43C97F", "rgba(67,201,127,0.13)")}
PHASE_COLORS = dict(zip(PHASES, ("#FF6B6B", "#F2B33D", "#43C97F")))
NEED_NAMES = {"Health": "kesehatan", "Basic Needs": "kebutuhan dasar", "Housing": "hunian",
              "Infrastructure": "prasarana", "Livelihood": "mata pencaharian"}
FACT_ORDER = ["meninggal", "hilang", "terisolasi", "luka", "pengungsi", "rentan", "rumah", "akses"]
SEVERE_FACTS = {"meninggal", "hilang", "terisolasi"}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1240px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.pr-card {background: #111C31; border: 1px solid #23324F; border-radius: 10px; padding: 16px 18px; margin-bottom: 14px;}
.pr-label {font-size: 0.82rem; color: #9AABC6; margin: 0 0 6px;}
.pr-level {font-size: 2.7rem; font-weight: 700; line-height: 1.05; margin: 0;}
.pr-sub {color: #9AABC6; font-size: 0.88rem;}
.pr-bars {display: grid; grid-template-columns: 64px 1fr 42px; gap: 6px 10px; align-items: center;
  font-size: 0.85rem; margin: 14px 0 4px;}
.pr-track {height: 8px; background: #1E2B45; border-radius: 4px; overflow: hidden;}
.pr-fill {height: 100%; border-radius: 4px;}
.pr-reason {font-size: 0.96rem; line-height: 1.6; margin: 12px 0 0;}
.pr-step {display: flex; gap: 12px; padding: 11px 0; border-top: 1px solid #1E2B45;}
.pr-step:first-of-type {border-top: none; padding-top: 2px;}
.pr-num {flex: none; width: 26px; height: 26px; border-radius: 50%; background: #1F74C2; color: #FFFFFF;
  display: flex; align-items: center; justify-content: center; font-weight: 600; font-size: 0.85rem;}
.pr-num.off {background: #1E2B45; color: #9AABC6;}
.pr-meta {color: #9AABC6; font-size: 0.8rem; margin-top: 3px;}
.pr-tiles {display: grid; grid-template-columns: repeat(auto-fill, minmax(132px, 1fr)); gap: 8px;}
.pr-tile {background: #16233D; border-radius: 8px; padding: 10px 12px;}
.pr-tile.severe {background: rgba(255,107,107,0.13);}
.pr-tile .v {font-size: 1.3rem; font-weight: 700; line-height: 1.2;}
.pr-tile.severe .v {color: #FF8A8A;}
.pr-tile .k {font-size: 0.8rem; color: #9AABC6;}
.pr-need {display: grid; grid-template-columns: 26px minmax(0, 1fr) 96px 40px; gap: 10px; align-items: center;
  padding: 7px 0;}
.pr-need .n {font-size: 0.95rem;}
.pr-need .n span {color: #9AABC6; font-size: 0.82rem;}
.pr-need.off .n {color: #8B9BB6;}
.pr-pct {text-align: right; font-size: 0.85rem; color: #C9D3E3;}
.pr-chip {display: inline-block; padding: 2px 9px; border-radius: 6px; background: #16233D; font-size: 0.8rem;
  margin: 0 6px 6px 0; color: #C9D3E3;}
.pr-title {font-size: 1.3rem; font-weight: 600; line-height: 1.35; margin: 0 0 6px;}
.pr-noimg {height: 96px; border-radius: 8px; background: #16233D; color: #9AABC6; font-size: 0.8rem;
  display: flex; align-items: center; justify-content: center;}
mark.pr {background: rgba(242,179,61,0.28); color: inherit; padding: 0 2px; border-radius: 3px;}
.pr-quote {border-top: 1px solid #1E2B45; padding: 10px 0; line-height: 1.6; font-size: 0.93rem;}
.pr-quote:first-of-type {border-top: none;}
.pr-phase {font-weight: 600; font-size: 0.98rem; margin: 0 0 2px;}
.pr-logo {background: #FFFFFF; border-radius: 10px; padding: 10px 12px; margin: 0 0 16px;}
.pr-logo img {width: 100%; display: block;}
.pr-wordmark {font-size: 1.55rem; font-weight: 700; margin: 0; line-height: 1.1;}
.pr-tagline {color: #9AABC6; font-size: 0.84rem; margin: 2px 0 10px;}
.pr-ai-title {color: #B9A2E6; font-weight: 600; font-size: 1.02rem; margin-bottom: 4px;}
[class*="st-key-aibox_"] {border-color: #5B308E !important;}
.pr-empty {border: 1px dashed #2C3D5E; border-radius: 10px; padding: 22px; color: #9AABC6; line-height: 1.6;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(value):
    return html.escape(str(value))


@lru_cache(maxsize=1)
def logo_data_uri():
    image = Image.open(ASSET_DIR / "logo_umn_is.png")
    image.thumbnail((560, 560))
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def sidebar_brand():
    st.sidebar.markdown(
        f'<div class="pr-logo"><img src="{logo_data_uri()}" alt="Logo Universitas Multimedia Nusantara dan '
        f'program studi Sistem Informasi"></div><div class="pr-wordmark">PRIORITA</div>'
        f'<div class="pr-tagline">Prioritas penanganan banjir dan longsor Jawa Barat</div>',
        unsafe_allow_html=True)


def page_header(title, subtitle):
    st.title(title)
    st.markdown(f'<div class="pr-sub" style="margin-top:-8px;font-size:1rem">{esc(subtitle)}</div>',
                unsafe_allow_html=True)


def empty_state(text):
    st.markdown(f'<div class="pr-empty">{text}</div>', unsafe_allow_html=True)


def pct(value):
    return f"{value * 100:.0f}%"


def bar(value, color):
    return (f'<div class="pr-track"><div class="pr-fill" style="width:{value * 100:.1f}%;background:{color}">'
            f'</div></div>')


def level_card(report):
    level = report["prioritas"]
    color, tint = LEVEL_COLORS[level]
    bars = "".join(f'<span>{lv}</span>{bar(p, LEVEL_COLORS[lv][0])}<span class="pr-pct">{pct(p)}</span>'
                   for lv, p in reversed(list(report["p_prioritas"].items())))
    return (f'<div class="pr-card" style="background:{tint};border-color:{color}">'
            f'<div class="pr-label">Level prioritas penanganan</div>'
            f'<div class="pr-level" style="color:{color}">{level}</div>'
            f'<span class="pr-sub">peluang {pct(report["p_prioritas"][level])} menurut model TF-IDF</span>'
            f'<div class="pr-bars">{bars}</div>'
            f'<div class="pr-reason">{esc(report["alasan"])}</div></div>')


def first_steps(report):
    steps = [a for a in report["aksi"] if a["fase"] == PHASES[0]][:3] or report["aksi"][:3]
    rows = "".join(f'<div class="pr-step"><div class="pr-num">{i}</div><div>{esc(a["aksi"])}'
                   f'<div class="pr-meta">{esc(a["pihak"])} · {esc(a["dasar"])}</div></div></div>'
                   for i, a in enumerate(steps, start=1))
    return (f'<div class="pr-card"><div class="pr-label">Langkah pertama, 0–24 jam</div>{rows}'
            f'<div class="pr-meta" style="margin-top:8px">Daftar lengkap ada di rencana aksi di bawah.</div></div>')


def facts_card(report):
    facts = report["fakta"]
    tiles = "".join(f'<div class="pr-tile{" severe" if key in SEVERE_FACTS else ""}">'
                    f'<div class="v">{esc(facts[key]["jumlah"] or "disebut")}</div>'
                    f'<div class="k">{esc(facts[key]["label"])}</div></div>'
                    for key in FACT_ORDER if key in facts)
    if not tiles:
        tiles = '<div class="pr-sub">Tidak terdeteksi korban, pengungsi, atau kerusakan dari teks berita.</div>'
    chips = "".join(f'<span class="pr-chip">{esc(name)}</span>' for name in report["lokasi"]) or \
        '<span class="pr-sub">tidak terdeteksi</span>'
    terms = "".join(f'<span class="pr-chip">{esc(term)}</span>' for term, _ in report["kata_kunci"][:6])
    return (f'<div class="pr-card"><div class="pr-label">Fakta dari berita, dideteksi otomatis</div>'
            f'<div class="pr-tiles">{tiles}</div>'
            f'<div class="pr-label" style="margin-top:14px">Lokasi kab/kota</div>{chips}'
            f'<div class="pr-label" style="margin-top:8px">Kata yang paling mendorong level</div>{terms}</div>')


def needs_card(report, need_order):
    rank = {need: i for i, need in enumerate(report["urutan_kebutuhan"], start=1)}
    rows = ""
    for need in need_order:
        p = report["p_kebutuhan"][need]
        on = need in rank
        rows += (f'<div class="pr-need{"" if on else " off"}"><div class="pr-num{"" if on else " off"}">'
                 f'{rank.get(need, "–")}</div><div class="n">{need} <span>{NEED_NAMES[need]}</span></div>'
                 f'{bar(p, "#1F74C2" if on else "#3A4A68")}<div class="pr-pct">{pct(p)}</div></div>')
    return (f'<div class="pr-card"><div class="pr-label">Urutan kebutuhan (UU 24/2007 Pasal 48)</div>{rows}'
            f'<div class="pr-meta" style="margin-top:6px">Model: {esc(report["model_kebutuhan"])}. Bernomor = '
            f'probabilitas minimal 50%.</div></div>')


def render_action_plan(report):
    st.subheader("Rencana aksi")
    st.caption("Disusun dari level, fakta, dan kebutuhan di atas. Centang yang sudah ditangani.")
    columns = st.columns(len(PHASES), gap="medium")
    for col, phase in zip(columns, PHASES):
        items = [a for a in report["aksi"] if a["fase"] == phase]
        with col, st.container(border=True):
            st.markdown(f'<div class="pr-phase" style="color:{PHASE_COLORS[phase]}">{phase}</div>'
                        f'<div class="pr-meta" style="margin:0 0 8px">{len(items)} aksi</div>', unsafe_allow_html=True)
            if not items:
                st.caption("Tidak ada aksi khusus di fase ini.")
            for i, item in enumerate(items):
                st.checkbox(item["aksi"], key=f"aksi_{report['id']}_{PHASES.index(phase)}_{i}")
                st.caption(f"{item['pihak']} · {item['dasar']} · muncul karena {item['pemicu']}")


def highlight(sentence):
    text = esc(sentence)
    for _, pattern, _ in FACT_RULES.values():
        text = re.sub(f"({pattern})", r'<mark class="pr">\1</mark>', text, flags=re.I)
    return text


def render_evidence(report):
    with st.expander("Kalimat bukti dari berita", expanded=False):
        if not report["bukti"]:
            st.caption("Tidak ada kalimat fakta yang terdeteksi.")
        quotes = "".join(f'<div class="pr-quote">{highlight(s)}</div>' for s in report["bukti"])
        st.markdown(quotes, unsafe_allow_html=True)
        st.caption("Angka diambil otomatis dari kalimat ini dan bisa keliru; cek kalimatnya sebelum dipakai.")


def render_ai(report):
    api_key = st.session_state.get("gemini_key", "").strip()
    with st.container(border=True, key=f"aibox_{report['id']}"):
        st.markdown('<div class="pr-ai-title">Ringkasan AI (Gemini)</div>', unsafe_allow_html=True)
        if report["ai"]:
            st.markdown(report["ai"])
            st.caption(f"Dibuat oleh {report['ai_model']} dari teks berita dan bisa keliru. Rencana aksi di atas "
                       "tetap acuan utama.")
        elif not api_key:
            st.caption("Opsional. Isi API key Gemini (gratis dari Google AI Studio) di sidebar, bagian Ringkasan "
                       "AI, untuk mendapat ringkasan naratif dan penilaian kedua atas level prioritas.")
        else:
            st.caption("Judul dan isi berita akan dikirim ke Google Gemini saat tombol ditekan.")
            if st.button("Buat ringkasan AI", key=f"ai_{report['id']}"):
                with st.spinner("Gemini sedang membaca berita ..."):
                    try:
                        report["ai"], report["ai_model"] = summarize(
                            api_key, report["judul"], report["teks"], report,
                            st.session_state.get("gemini_model") or DEFAULT_MODEL)
                    except AIError as err:
                        st.error(str(err))
                if report["ai"]:
                    st.rerun()


def report_markdown(report):
    lines = ["# Laporan situasi PRIORITA", "", f"**{report['judul']}**", ""]
    meta = [report.get("sumber"), report.get("tanggal"), ", ".join(report["lokasi"])]
    lines += [" · ".join(m for m in meta if m), report.get("url", ""), ""]
    lines += [f"## Level prioritas: {report['prioritas']} ({pct(report['p_prioritas'][report['prioritas']])})",
              report["alasan"], ""]
    if report["peringatan"]:
        lines += [f"> {report['peringatan']}", ""]
    lines += ["## Fakta dari berita"]
    lines += [f"- {f['label']}: {f['jumlah'] or 'disebut'}" for f in report["fakta"].values()] or ["- tidak ada"]
    lines += ["", "## Urutan kebutuhan"]
    lines += [f"{i}. {need} ({pct(report['p_kebutuhan'][need])})"
              for i, need in enumerate(report["urutan_kebutuhan"], start=1)] or ["- tidak ada"]
    lines += ["", "## Rencana aksi"]
    for phase in PHASES:
        lines += ["", f"### {phase}"]
        lines += [f"- [ ] {a['aksi']} ({a['pihak']}; {a['dasar']})" for a in report["aksi"] if a["fase"] == phase] \
            or ["- tidak ada"]
    if report["ai"]:
        lines += ["", f"## Ringkasan AI ({report['ai_model']})", report["ai"]]
    lines += ["", "---", "Dibuat otomatis oleh PRIORITA. Label prioritas untuk melatih model dibuat dengan bantuan "
              "AI, jadi hasil ini indikatif dan perlu dicek petugas."]
    return "\n".join(lines)


def render_report(report, need_order):
    left, right = st.columns([1, 5], gap="medium")
    with left:
        if report["image"] is not None:
            st.image(report["image"], width="stretch")
        else:
            st.markdown('<div class="pr-noimg">tanpa foto</div>', unsafe_allow_html=True)
    with right:
        meta = [report.get("sumber"), report.get("tanggal")]
        link = (f' · <a href="{esc(report["url"])}" target="_blank" rel="noopener">buka berita asli</a>'
                if report.get("url") else "")
        st.markdown(f'<div class="pr-title">{esc(report["judul"] or "(tanpa judul)")}</div>'
                    f'<span class="pr-sub">{esc(" · ".join(m for m in meta if m) or "input manual")}{link}</span>',
                    unsafe_allow_html=True)

    col_level, col_steps = st.columns([5, 7], gap="medium")
    with col_level:
        st.markdown(level_card(report), unsafe_allow_html=True)
        if report["peringatan"]:
            st.warning(report["peringatan"], icon=":material/report:")
    with col_steps:
        st.markdown(first_steps(report), unsafe_allow_html=True)

    col_facts, col_needs = st.columns(2, gap="medium")
    col_facts.markdown(facts_card(report), unsafe_allow_html=True)
    col_needs.markdown(needs_card(report, need_order), unsafe_allow_html=True)

    render_action_plan(report)
    render_evidence(report)
    render_ai(report)
    st.download_button("Unduh laporan (.md)", report_markdown(report).encode("utf-8"),
                       file_name=f"laporan_prioritas_{report['id']}.md", mime="text/markdown",
                       key=f"unduh_{report['id']}", icon=":material/download:")
