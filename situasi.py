"""Fakta dari teks berita, alasan level prioritas, dan rencana aksi berbasis aturan.

Semua di sini deterministik (pola teks + rubrik), tanpa model dan tanpa API:
- fakta: korban meninggal/hilang/luka, pengungsi, rumah rusak, akses putus, warga terisolasi, kelompok rentan;
- alasan: kenapa level prioritas masuk akal menurut rubrik (UU No. 24 Tahun 2007);
- peringatan: kalau fakta di teks bertentangan dengan level dari model;
- rencana aksi: dari level, fakta, dan kebutuhan yang diprediksi, dibagi per fase penanganan.
"""
import re

KAB_KOTA_JABAR = ["bandung barat", "bogor", "sukabumi", "cianjur", "bandung", "garut", "tasikmalaya", "ciamis",
                  "kuningan", "cirebon", "majalengka", "sumedang", "indramayu", "subang", "purwakarta", "karawang",
                  "bekasi", "pangandaran", "depok", "cimahi", "banjar"]

NUMBER_WORDS = {"satu": "1", "seorang": "1", "sebuah": "1", "dua": "2", "tiga": "3", "empat": "4", "lima": "5",
                "enam": "6", "tujuh": "7", "delapan": "8", "sembilan": "9", "sepuluh": "10", "sebelas": "11"}
NUMBER = (r"(?P<num>\d{1,3}(?:[.,]\d{3})+|\d+|" + "|".join(NUMBER_WORDS)
          + r"|belasan|puluhan|ratusan|ribuan)(?:\s+(?P<scale>ribu|juta))?")
UNIT = r"(?:orang|warga|jiwa|korban|kk|kepala keluarga|keluarga|unit|rumah|anak|balita|lansia|penumpang|pekerja)"
COUNT_PATTERN = re.compile(NUMBER + r"\s+(?:\w+\s+){0,2}?" + UNIT + r"\b", re.I)
# "tidak menimbulkan korban jiwa", "belum ada laporan korban", "mencegah korban jiwa", "korban nihil"
NEGATION_PATTERN = re.compile(r"\b(tidak|tak|belum|tanpa|nihil|mencegah|menghindari)\b[^.]{0,50}\bkorban"
                              r"|\bkorban\b[^.]{0,15}\bnihil\b", re.I)

# key: (label, pola kata kunci, apakah ditolak kalau kalimat berisi negasi korban)
FACT_RULES = {
    "meninggal": ("korban meninggal", r"meninggal|tewas|korban jiwa|wafat|menewaskan|jenazah|jasad", True),
    "hilang": ("korban hilang", r"\bhilang\b|belum ditemukan|masih dicari|dalam pencarian", True),
    "luka": ("korban luka", r"\bluka|terluka|cedera", True),
    "terisolasi": ("warga terisolasi/terjebak", r"terisolasi|(warga|orang|keluarga|penghuni|anak)\b[^.]{0,30}"
                                                 r"\b(terjebak|terkurung)", False),
    "pengungsi": ("warga mengungsi", r"mengungsi|pengungsi|pengungsian", False),
    "rumah": ("rumah terdampak", r"rumah\b[^.]{0,40}\b(rusak|terendam|hanyut|roboh|ambruk|tertimbun|tertimpa|"
                                 r"tergenang|terdampak|terseret)|(rusak|terendam|hanyut|tertimbun|tertimpa|tergenang)"
                                 r"\b[^.]{0,25}\brumah", False),
    "akses": ("akses jalan/jembatan terganggu", r"(jalan|jembatan|akses)\b[^.]{0,40}\b(putus|terputus|amblas|ambles|"
                                                r"tertutup|lumpuh|tidak bisa dilalui|tak bisa dilalui)", False),
    "rentan": ("kelompok rentan disebut", r"balita|bayi|lansia|lanjut usia|ibu hamil|menyusui|disabilitas|difabel",
               False),
}
SEVERE = ("meninggal", "hilang", "terisolasi")

PHASES = ["Segera (0–24 jam)", "Tanggap darurat (1–7 hari)", "Pemulihan"]


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", text) if len(s.strip()) > 20]


def format_count(match):
    num = match.group("num").lower()
    num = NUMBER_WORDS.get(num, num)
    return f"{num} {match.group('scale')}" if match.group("scale") else num


def nearest_count(sentence, keyword_span, max_gap=40):
    best = None
    for match in COUNT_PATTERN.finditer(sentence):
        gap = max(keyword_span[0] - match.end(), match.start() - keyword_span[1], 0)
        if gap <= max_gap and (best is None or gap < best[0]):
            best = (gap, format_count(match))
    return best[1] if best else None


def extract_facts(text):
    """Fakta yang disebut di berita: {key: {"label", "jumlah" (str/None), "kalimat"}}."""
    facts = {}
    negated = []
    for sentence in split_sentences(text):
        is_negated = bool(NEGATION_PATTERN.search(sentence))
        if is_negated:
            negated.append(sentence)
        for key, (label, pattern, reject_negation) in FACT_RULES.items():
            match = re.search(pattern, sentence, re.I)
            if not match or (reject_negation and is_negated):
                continue
            count = nearest_count(sentence, match.span()) if key not in ("akses", "rentan") else None
            if key not in facts or (facts[key]["jumlah"] is None and count):
                facts[key] = {"label": label, "jumlah": count, "kalimat": sentence}
    return facts, negated


def detect_locations(text):
    found, lowered = [], text.lower()
    for name in KAB_KOTA_JABAR:
        if re.search(rf"\b{name}\b", lowered) and not any(name in other for other in found):
            found.append(name)
    return [name.title() for name in found[:4]]


def describe(fact):
    return f"{fact['jumlah']} {fact['label'].replace('korban ', '').replace('warga ', '')}" \
        if fact["jumlah"] else fact["label"]


def level_reason(level, facts, negated):
    severe = [describe(facts[k]) for k in SEVERE if k in facts]
    moderate = [describe(facts[k]) for k in ("pengungsi", "rumah", "akses", "luka") if k in facts]
    if level == "Tinggi":
        if severe:
            reason = (f"Berita menyebut {', '.join(severe)}. Menurut rubrik, ancaman terhadap nyawa atau warga "
                      "yang terisolasi menempatkan kejadian ini di prioritas Tinggi.")
        else:
            reason = ("Pola berita ini mirip kejadian prioritas Tinggi menurut model, tetapi korban jiwa, korban "
                      "hilang, atau warga terisolasi tidak terdeteksi otomatis. Cek isi berita sebelum bertindak.")
    elif level == "Sedang":
        reason = ("Tidak terdeteksi ancaman nyawa, tetapi dampaknya cukup luas"
                  + (f": {', '.join(moderate)}." if moderate else ".")
                  + " Ini sesuai kriteria prioritas Sedang.")
    else:
        reason = ("Tidak terdeteksi korban jiwa, pengungsi, atau kerusakan berat. Dampaknya tampak ringan, "
                  "sudah surut, atau sudah tertangani.")
        if moderate:
            reason += f" Tetap perhatikan: {', '.join(moderate)}."
    if negated and not severe:
        reason += " Berita juga menyebut tidak ada korban jiwa."
    return reason


def consistency_warning(level, facts, p_tinggi):
    severe = [facts[k]["label"] for k in SEVERE if k in facts]
    if severe and level != "Tinggi":
        return (f"Periksa ulang: berita menyebut {', '.join(severe)}. Menurut rubrik, kejadian seperti ini "
                f"termasuk Tinggi, tetapi model memberi {level} (peluang Tinggi {p_tinggi:.0%}). "
                "Model prioritas masih sering menurunkan berita Tinggi menjadi Sedang.")
    return None


def action(phase, text, pihak, dasar, pemicu):
    return {"fase": phase, "aksi": text, "pihak": pihak, "dasar": dasar, "pemicu": pemicu}


def action_plan(level, facts, needs, locations):
    """Daftar aksi per fase. needs: kebutuhan yang lolos threshold, sudah dalam urutan UU 24/2007."""
    where = f" di {', '.join(locations)}" if locations else ""
    count = {key: (facts[key]["jumlah"] + " " if key in facts and facts[key]["jumlah"] else "") for key in facts}
    s, d, p = PHASES
    plan = []

    if level == "Tinggi":
        plan += [action(s, f"Aktifkan posko tanggap darurat dan lakukan kaji cepat lokasi{where}",
                        "BPBD", "UU 24/2007 Pasal 48 huruf a", "level Tinggi"),
                 action(s, "Laporkan ke kepala daerah untuk pertimbangan penetapan status tanggap darurat",
                        "BPBD, pemda", "UU 24/2007 Pasal 48 huruf b", "level Tinggi")]
    elif level == "Sedang":
        plan.append(action(s, f"Kaji cepat dampak dan kebutuhan warga{where}", "BPBD, kecamatan, desa",
                           "UU 24/2007 Pasal 48 huruf a", "level Sedang"))
    else:
        plan += [action(s, f"Verifikasi laporan ke kecamatan/desa{where} dan pantau perkembangan",
                        "BPBD, desa", "UU 24/2007 Pasal 48 huruf a", "level Rendah"),
                 action(d, "Siagakan petugas kalau hujan deras masih berlanjut", "BPBD", "kesiapsiagaan",
                        "level Rendah")]

    if "hilang" in facts:
        plan.append(action(s, f"Lanjutkan pencarian {count['hilang']}korban hilang", "Basarnas, TNI/Polri, relawan",
                           "UU 24/2007 Pasal 48 huruf c", "korban hilang disebut"))
    if "terisolasi" in facts:
        plan.append(action(s, "Evakuasi warga terisolasi atau kirim bantuan lewat jalur alternatif",
                           "BPBD, Basarnas, TNI/Polri", "UU 24/2007 Pasal 48 huruf c", "warga terisolasi disebut"))
    if "meninggal" in facts:
        plan += [action(s, f"Evakuasi dan identifikasi {count['meninggal']}korban meninggal, kabari keluarga",
                        "Polri (DVI), rumah sakit", "UU 24/2007 Pasal 48 huruf c", "korban meninggal disebut"),
                 action(d, "Salurkan santunan dan pendampingan bagi keluarga korban", "Dinas Sosial",
                        "UU 24/2007 Pasal 53 huruf e", "korban meninggal disebut")]
    if "luka" in facts:
        plan.append(action(s, f"Rujuk {count['luka']}korban luka ke puskesmas atau rumah sakit terdekat",
                           "Dinas Kesehatan, PMI", "UU 24/2007 Pasal 53 huruf d", "korban luka disebut"))
    if "pengungsi" in facts:
        plan.append(action(s, f"Data {count['pengungsi']}pengungsi dan pastikan lokasi pengungsian aman",
                           "BPBD, Dinas Sosial", "UU 24/2007 Pasal 53 huruf f", "warga mengungsi disebut"))
    if "pengungsi" in facts or "rentan" in facts:
        plan.append(action(d, "Dahulukan bayi, balita, ibu hamil/menyusui, lansia, dan penyandang disabilitas",
                           "Dinas Sosial, Dinas Kesehatan", "UU 24/2007 Pasal 55",
                           "kelompok rentan disebut" if "rentan" in facts else "warga mengungsi disebut"))
    if "akses" in facts:
        plan.append(action(d, "Kerahkan alat berat untuk membuka jalan/jembatan dan pasang jalur alternatif",
                           "Dinas PUPR, BPBD", "UU 24/2007 Pasal 48 huruf f", "akses terganggu disebut"))

    need_actions = {
        "Health": [action(d, "Buka pos kesehatan dan cegah penyakit pascabanjir (diare, ISPA, leptospirosis)",
                          "Dinas Kesehatan, puskesmas", "UU 24/2007 Pasal 53 huruf d", "kebutuhan Health"),
                   action(d, "Sediakan layanan psikososial bagi warga terdampak", "Dinas Sosial, relawan",
                          "UU 24/2007 Pasal 53 huruf e", "kebutuhan Health")],
        "Basic Needs": [action(d, "Distribusikan air bersih, makanan siap saji, sandang, dan fasilitas sanitasi; "
                                  "buka dapur umum bila perlu", "Dinas Sosial, BPBD, PMI",
                               "UU 24/2007 Pasal 53 huruf a–c", "kebutuhan Basic Needs")],
        "Housing": [action(d, "Siapkan hunian sementara bagi warga yang rumahnya tidak layak huni",
                           "BPBD, Dinas Sosial", "UU 24/2007 Pasal 53 huruf f", "kebutuhan Housing"),
                    action(p, "Data tingkat kerusakan rumah (ringan/sedang/berat) dan salurkan bantuan perbaikan",
                           "BPBD, Dinas Perumahan", "UU 24/2007 Pasal 58 ayat (1) huruf c", "kebutuhan Housing")],
        "Infrastructure": [action(d, "Perbaiki darurat prasarana vital: jalan, jembatan, listrik, dan air",
                                  "Dinas PUPR, PLN, PDAM", "UU 24/2007 Pasal 48 huruf f", "kebutuhan Infrastructure"),
                           action(p, "Rehabilitasi prasarana, normalisasi sungai/drainase, dan perkuat tebing rawan",
                                  "Dinas PUPR, BBWS", "UU 24/2007 Pasal 58 ayat (1) huruf b",
                                  "kebutuhan Infrastructure")],
        "Livelihood": [action(p, "Data kerugian sawah, ternak, dan usaha warga; siapkan bantuan pemulihan ekonomi",
                              "Dinas Pertanian, Dinas Koperasi/UMKM", "UU 24/2007 Pasal 58 ayat (1) huruf g",
                              "kebutuhan Livelihood")],
    }
    for need in needs:
        plan += need_actions.get(need, [])

    seen, unique = set(), []
    for item in plan:
        if item["aksi"] not in seen:
            seen.add(item["aksi"])
            unique.append(item)
    return sorted(unique, key=lambda item: PHASES.index(item["fase"]))


def evidence_sentences(facts, limit=4):
    """Kalimat bukti: kalimat tempat fakta ditemukan, tanpa duplikat."""
    return list(dict.fromkeys(fact["kalimat"] for fact in facts.values()))[:limit]


def analyze_situation(text, level, p_tinggi, needs):
    facts, negated = extract_facts(text)
    locations = detect_locations(text)
    return {
        "fakta": facts,
        "lokasi": locations,
        "alasan": level_reason(level, facts, negated),
        "peringatan": consistency_warning(level, facts, p_tinggi),
        "aksi": action_plan(level, facts, needs, locations),
        "bukti": evidence_sentences(facts),
    }
