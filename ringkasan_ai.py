"""Ringkasan naratif opsional dengan Gemini API (kunci gratis dari Google AI Studio).

Dipanggil hanya saat pengguna menekan tombol ringkasan dan sudah mengisi API key. Hasil model dan rencana aksi
berbasis aturan tetap menjadi inti; Gemini hanya merangkum dan menambah catatan.
"""
import requests

DEFAULT_MODEL = "gemini-flash-latest"  # alias Google yang selalu menunjuk model Flash terbaru
FALLBACK_MODEL = "gemini-flash-lite-latest"  # dipakai kalau model utama sibuk atau kuotanya habis
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

SYSTEM_PROMPT = """Kamu membantu petugas BPBD membaca berita bencana banjir/longsor di Jawa Barat.
Aturan:
- Pakai hanya fakta yang ada di teks berita. Jangan mengarang angka, nama, atau lokasi.
- Kalau informasi tidak ada di berita, tulis "tidak disebut".
- Bahasa Indonesia yang lugas, tanpa basa-basi.
Rubrik prioritas (UU No. 24 Tahun 2007):
- Tinggi: ada korban meninggal, hilang, atau tertimbun; warga terisolasi/terjebak; atau pengungsi kelompok rentan
  yang kebutuhan dasarnya belum terpenuhi.
- Sedang: tanpa ancaman nyawa, tetapi ada pengungsi, rumah rusak berat, akses terputus, korban luka, ratusan rumah
  atau jiwa terdampak, atau kebutuhan logistik.
- Rendah: dampak ringan, sudah surut/tertangani, atau laporan umum tanpa rincian.
Format jawaban (markdown, maksimal 220 kata):
**Ringkasan situasi**: 2-3 kalimat.
**Penilaian prioritas**: setuju atau tidak dengan level dari model, beserta alasannya menurut rubrik.
**Catatan tambahan**: maksimal 3 poin aksi spesifik untuk kejadian ini yang belum ada di daftar aksi.
**Perlu dicek**: maksimal 2 informasi penting yang belum jelas dari berita."""


class AIError(Exception):
    """Gagal membuat ringkasan; pesannya ditampilkan ke pengguna."""


def build_prompt(judul, teks, laporan):
    fakta = "; ".join(f"{v['label']}: {v['jumlah'] or 'disebut'}" for v in laporan["fakta"].values()) or "tidak ada"
    aksi = "\n".join(f"- [{a['fase']}] {a['aksi']}" for a in laporan["aksi"])
    p = laporan["p_prioritas"]
    return (f"Judul: {judul}\n\nIsi berita:\n{teks[:6000]}\n\n"
            f"Level dari model: {laporan['prioritas']} (Tinggi {p['Tinggi']:.0%}, Sedang {p['Sedang']:.0%}, "
            f"Rendah {p['Rendah']:.0%})\n"
            f"Urutan kebutuhan dari model: {' -> '.join(laporan['urutan_kebutuhan']) or 'tidak ada'}\n"
            f"Fakta yang terdeteksi otomatis: {fakta}\n"
            f"Daftar aksi yang sudah ada:\n{aksi}")


def call_gemini(api_key, model, body, timeout):
    try:
        response = requests.post(ENDPOINT.format(model=model), json=body, timeout=timeout,
                                 headers={"x-goog-api-key": api_key, "Content-Type": "application/json"})
    except requests.RequestException as err:
        raise AIError(f"Tidak bisa menghubungi Gemini ({type(err).__name__}). Cek koneksi internet.") from err

    if response.status_code != 200:
        try:
            detail = response.json().get("error", {}).get("message", "")
        except ValueError:
            detail = response.text[:200]
        hints = {400: "Cek API key-nya.", 403: "API key tidak punya akses ke model ini.",
                 404: "Nama model tidak dikenal. Ganti nama model di sidebar.",
                 429: "Kuota gratis habis untuk sementara. Coba lagi beberapa menit lagi.",
                 503: "Server Gemini sedang sibuk. Coba lagi sebentar lagi."}
        error = AIError(f"Gemini menolak permintaan (kode {response.status_code}). "
                        f"{hints.get(response.status_code, '')} Detail: {detail[:200]}")
        error.status_code = response.status_code
        raise error

    candidates = response.json().get("candidates", [])
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    if not text.strip():
        raise AIError("Gemini tidak mengembalikan teks (mungkin diblokir filter keamanan). Coba lagi.")
    return text.strip()


def summarize(api_key, judul, teks, laporan, model=DEFAULT_MODEL, timeout=60):
    """Mengembalikan (teks ringkasan, nama model yang menjawab).

    Kalau model utama sibuk (503) atau kuotanya habis (429), dicoba sekali dengan FALLBACK_MODEL,
    yang punya kuota gratis terpisah.
    """
    body = {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": build_prompt(judul, teks, laporan)}]}]}
    models = list(dict.fromkeys([model.strip() or DEFAULT_MODEL, FALLBACK_MODEL]))
    for i, name in enumerate(models):
        try:
            return call_gemini(api_key.strip(), name, body, timeout), name
        except AIError as err:
            if getattr(err, "status_code", None) not in (429, 503) or i == len(models) - 1:
                raise
