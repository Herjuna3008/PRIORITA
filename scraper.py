"""Mengambil judul, isi, foto, dan tanggal dari link berita.

Selector khusus disiapkan untuk portal yang ada di dataset (ANTARA, detik, Kompas, CNN Indonesia, iNews,
IDN Times, Republika). Portal lain memakai cara umum: meta og:title/og:image lalu paragraf <p>.
"""
import json
import re
from io import BytesIO
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from PIL import Image

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Accept-Language": "id-ID,id;q=0.9,en;q=0.8"}

# wadah isi artikel per portal, dicoba berurutan
BODY_SELECTORS = {
    "antaranews.com": [".wrap__article-detail-content", ".post-content"],
    "detik.com": [".detail__body-text", ".itp_bodycontent"],
    "kompas.com": [".read__content"],
    "cnnindonesia.com": [".detail-text", ".detail-wrap"],
    "inews.id": [".detail-desc", ".article-content", ".txt-detail"],
    "republika.co.id": [".article-content article", ".article-content"],
}
# portal yang diketahui tidak bisa dibaca tanpa login atau menolak akses otomatis
BLOCKED = {
    "x.com": "Postingan X/Twitter hanya bisa dibaca setelah login.",
    "twitter.com": "Postingan X/Twitter hanya bisa dibaca setelah login.",
    "tempo.co": "Tempo menolak akses otomatis.",
}
NOISE_PATTERN = re.compile(r"baca|related|terkait|ads|iklan|banner|share|social|tag|komentar|comment|newsletter",
                           re.I)
PORTAL_NAMES = {"antaranews.com": "ANTARA", "detik.com": "detik", "kompas.com": "Kompas",
                "cnnindonesia.com": "CNN Indonesia", "inews.id": "iNews", "idntimes.com": "IDN Times",
                "republika.co.id": "Republika", "tribunnews.com": "Tribun", "tempo.co": "Tempo",
                "x.com": "X", "twitter.com": "X"}


class ScrapeError(Exception):
    """Gagal mengambil berita; pesannya ditampilkan ke pengguna."""


def portal_key(host, table):
    return next((key for key in table if host == key or host.endswith("." + key)), None)


def meta_content(soup, *names):
    for name in names:
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
        if tag and tag.get("content"):
            return tag["content"].strip()
    return ""


def json_ld_items(soup):
    items = []
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        for item in data if isinstance(data, list) else [data]:
            if isinstance(item, dict):
                items.extend(item.get("@graph", [item]))
    return items


def extract_body(soup, host):
    # banyak portal (mis. IDN Times) menaruh isi lengkap di JSON-LD; ini yang paling bersih kalau ada
    for item in json_ld_items(soup):
        if len(str(item.get("articleBody", "")).split()) >= 60:
            return str(item["articleBody"])

    containers = [node for selector in BODY_SELECTORS.get(portal_key(host, BODY_SELECTORS), [])
                  for node in soup.select(selector)]
    for container in containers:
        for junk in container.find_all(["script", "style", "iframe", "figure", "aside", "table", "noscript"]):
            junk.decompose()
        for junk in container.find_all(class_=NOISE_PATTERN):
            junk.decompose()
        # hanya <p> terdalam: html.parser tidak menutup <p> otomatis, jadi <p> bisa bersarang dan teksnya terulang
        paragraphs = [p.get_text(" ", strip=True) for p in container.find_all("p") if not p.find("p")]
        paragraphs = [p for p in paragraphs if p]
        full_text = container.get_text("\n", strip=True)
        # sebagian halaman ANTARA menulis isi tanpa <p>; kalau <p> hanya mencakup sebagian kecil, ambil semua teks
        para_words = sum(len(p.split()) for p in paragraphs)
        text = "\n".join(paragraphs) if para_words >= 0.6 * len(full_text.split()) else full_text
        if len(text.split()) >= 30:
            return text

    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    return "\n".join(p for p in paragraphs if len(p.split()) >= 8)


def extract_date(soup):
    value = meta_content(soup, "article:published_time", "og:published_time", "pubdate", "publishdate",
                         "content_PublishedDate", "dtk:publishdate")
    if not value:
        value = next((str(item["datePublished"]) for item in json_ld_items(soup) if item.get("datePublished")), "")
    if not value and soup.find("time"):
        value = soup.find("time").get("datetime") or soup.find("time").get_text(strip=True)
    value = re.sub(r"^(\d{4})/(\d{2})/(\d{2})", r"\1-\2-\3", value or "")
    return value[:10] if re.match(r"\d{4}-\d{2}-\d{2}", value) else value


def load_image(url, timeout=15):
    """Mengunduh foto dan mengembalikan PIL.Image, atau None kalau gagal."""
    if not isinstance(url, str) or not url.startswith("http"):
        return None
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content))
        image.load()
        return image
    except Exception:
        return None


def fetch_article(url, timeout=15):
    url = (url or "").strip()
    if not re.match(r"https?://", url):
        raise ScrapeError("Link harus diawali http:// atau https://.")
    host = urlparse(url).netloc.lower().removeprefix("www.")
    blocked = portal_key(host, BLOCKED)
    if blocked:
        raise ScrapeError(BLOCKED[blocked] + " Salin judul dan isinya ke halaman Input manual.")

    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
    except requests.RequestException as err:
        raise ScrapeError(f"Halaman tidak bisa dibuka ({type(err).__name__}). Cek koneksi atau link-nya.") from err
    if response.status_code != 200:
        raise ScrapeError(f"Portal membalas kode {response.status_code}, jadi berita tidak bisa diambil. "
                          "Salin judul dan isinya ke halaman Input manual.")
    if "html" not in response.headers.get("Content-Type", "html"):
        raise ScrapeError("Link ini bukan halaman berita (bukan HTML).")
    response.encoding = response.apparent_encoding if response.encoding in (None, "ISO-8859-1") else response.encoding

    soup = BeautifulSoup(response.text, "html.parser")
    h1 = soup.find("h1")
    judul = h1.get_text(" ", strip=True) if h1 and len(h1.get_text(strip=True)) > 15 else meta_content(soup, "og:title")
    isi = extract_body(soup, host)
    image_url = meta_content(soup, "og:image", "twitter:image")
    key = portal_key(host, PORTAL_NAMES)
    return {
        "url": url,
        "judul": judul,
        "isi": isi,
        "image_url": image_url,
        "image": load_image(image_url),
        "tanggal": extract_date(soup),
        "sumber": PORTAL_NAMES[key] if key else host,
        "lengkap": bool(judul) and len(isi.split()) >= 30,
    }
