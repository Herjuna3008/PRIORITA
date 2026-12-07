"""Penghubung antara halaman Streamlit dan model: memuat predictor sekali, lalu menyusun laporan lengkap."""
import hashlib
import os
from pathlib import Path

import requests
import streamlit as st

from predictor import Predictor
from situasi import analyze_situation

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
CONTOH_LINK = ("https://jabar.antaranews.com/berita/586245/"
               "dua-korban-banjir-sungai-cipalabuhan-sukabumi-ditemukan-tertimbun-sampah")


# bobot IndoBERT (475 MB) melebihi batas file GitHub, jadi disimpan sebagai lampiran GitHub Release
MODEL_RELEASE_URL = os.environ.get("MODEL_RELEASE_URL",
                                   "https://github.com/Herjuna3008/priorita/releases/download/model-v1/")
REMOTE_FILES = {"indobert_classifier.npz": "c86e225bbb36644c8f8f13e9ddee8e801edcd8b5561d62463d10d311271296ef"}


def download_missing_artifacts():
    """Mengunduh bobot yang belum ada; mengembalikan pesan error atau None."""
    for name, sha256 in REMOTE_FILES.items():
        target = ARTIFACT_DIR / name
        if target.exists():
            continue
        partial = target.with_name(name + ".part")
        digest = hashlib.sha256()
        try:
            with requests.get(MODEL_RELEASE_URL + name, stream=True, timeout=60) as response:
                response.raise_for_status()
                with open(partial, "wb") as file:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        file.write(chunk)
                        digest.update(chunk)
        except requests.RequestException as err:
            partial.unlink(missing_ok=True)
            return f"gagal mengunduh {name} ({type(err).__name__})"
        if digest.hexdigest() != sha256:
            partial.unlink(missing_ok=True)
            return f"{name} yang terunduh rusak (checksum tidak cocok)"
        partial.rename(target)
    return None


@st.cache_resource(show_spinner="Memuat model, hanya sekali di awal (unduhan pertama bisa 1–2 menit) ...")
def get_predictor(use_neural):
    download_error = download_missing_artifacts() if use_neural else None
    predictor = Predictor(ARTIFACT_DIR, use_neural=use_neural)
    if download_error and not predictor.neural_ready:
        predictor.neural_error = download_error
    return predictor


def current_predictor():
    return get_predictor(st.session_state.get("use_neural", True))


def report_id(record):
    return hashlib.md5((record.get("url", "") + record["judul"] + record["isi"][:200]).encode()).hexdigest()[:10]


def analyze(records):
    """records: list of dict (judul, isi, image, url, sumber, tanggal). Hasil: laporan per berita."""
    predictor = current_predictor()
    results = predictor.analyze([r["judul"] for r in records], [r["isi"] for r in records],
                                [r.get("image") for r in records])
    reports = []
    for record, result in zip(records, results):
        situation = analyze_situation(result["teks"], result["prioritas"], result["p_prioritas"]["Tinggi"],
                                      result["urutan_kebutuhan"])
        reports.append({"id": report_id(record), "url": "", "sumber": "", "tanggal": "", "image": None,
                        **record, **result, **situation, "ai": None, "ai_model": ""})
    return reports
