"""Ekspor model Group 07 ke folder artifacts/ untuk aplikasi Streamlit, tanpa melatih ulang model neural.

Jalankan sekali dari folder project (folder yang berisi notebook dan dataset):
    python deploy_streamlit/export_model.py

Yang dilakukan:
1. Menjalankan cell kode Project_Group_07_Prioritas.ipynb dari awal sampai sebelum training IndoBERT pertama
   (load data, cleaning, label, split, TF-IDF, tokenisasi). Butuh sekitar 1-3 menit. Grafik tidak disimpan ulang.
2. Melatih TF-IDF + Logistic Regression prioritas (beberapa detik, deterministik, sama dengan notebook nomor 28)
   lalu menyimpannya bersama vectorizer ke artifacts/model_tfidf.pkl.
3. Menyalin bobot IndoBERT, ResNet18, dan fusion head yang sudah tersimpan di outputs/models,
   lalu mengecek preprocessing dan skor test lewat predictor.py, kode yang sama dengan yang dipakai aplikasi.
"""
import contextlib
import io
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["MPLBACKEND"] = "Agg"

import joblib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

DEPLOY_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DEPLOY_DIR.parent
ARTIFACT_DIR = DEPLOY_DIR / "artifacts"
NOTEBOOK = PROJECT_DIR / "Project_Group_07_Prioritas.ipynb"
FIRST_TRAINING_CELL = "bert = TFAutoModel.from_pretrained(indobert_dir)"

# bobot terbaik dari notebook eksperimen (Project_Group_07_revisi.ipynb), dipilih dari val macro-F1
CHECKPOINTS = {
    "indobert_classifier.npz": "indobert_best.npz",               # indobert_len512, val 0,8655
    "resnet18_classifier.npz": "resnet_best.npz",                 # resnet_stage2_lr1e-04, val 0,6481
    "fusion_head.npz": "hybrid_fusion_mdrop_seed42_best.npz",     # hybrid_fusion_mdrop_seed42, val 0,8896
}
# skor test checkpoint di atas (78 berita test, threshold 0,5), dipakai untuk mengecek hasil muat ulang
EXPECTED_TEST_MACRO_F1 = {"IndoBERT (teks)": 0.8542, "Hybrid (teks + gambar)": 0.8662}

PRIORITY_LEVELS = ["Rendah", "Sedang", "Tinggi"]
NEED_ORDER = ["Health", "Basic Needs", "Housing", "Infrastructure", "Livelihood"]  # urutan UU 24/2007, nomor 29


def run_notebook_until_training():
    cells = [cell for cell in json.loads(NOTEBOOK.read_text())["cells"] if cell["cell_type"] == "code"]
    namespace = {"display": lambda *args, **kwargs: None}
    plt.savefig = lambda *args, **kwargs: None  # grafik di outputs/figures tidak ditimpa
    for number, cell in enumerate(cells):
        source = "".join(cell["source"])
        if FIRST_TRAINING_CELL in source:
            print(f"cell kode 1-{number} dijalankan, berhenti sebelum training IndoBERT")
            return namespace
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(source, f"notebook cell kode {number}", "exec"), namespace)
        plt.close("all")
    raise RuntimeError("cell training IndoBERT tidak ditemukan di notebook")


def macro_f1(y_true, y_pred):
    return round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4)


os.chdir(PROJECT_DIR)  # notebook memakai path relatif (dataset, images/, outputs/)
sys.path.insert(0, str(DEPLOY_DIR))
from predictor import Predictor, clean_text, encode_text, prepare_image  # noqa: E402

print("1) Menjalankan bagian persiapan data notebook ...")
nb = run_notebook_until_training()
df, train_df, val_df, test_df = nb["df"], nb["train_df"], nb["val_df"], nb["test_df"]
label_columns = nb["label_columns"]
val_img_pos, test_img_pos = nb["val_img_pos"], nb["test_img_pos"]
vectorizer = nb["vectorizer"]

print("2) Melatih TF-IDF + Logistic Regression prioritas ...")
y_pri = {name: part["Prioritas Penanganan"].map(PRIORITY_LEVELS.index).values
         for name, part in (("train", train_df), ("val", val_df), ("test", test_df))}
priority_model = LogisticRegression(C=10, max_iter=2000, class_weight="balanced", random_state=nb["SEED"])
priority_model.fit(nb["X_train_tfidf"], y_pri["train"])
val_pred = priority_model.predict(vectorizer.transform(val_df["text"]))[val_img_pos]
test_pred = priority_model.predict(vectorizer.transform(test_df["text"]))[test_img_pos]
needs_test = nb["tfidf_model"].predict_proba(vectorizer.transform(test_df["text"]))[test_img_pos] >= 0.5
metrics = {
    "prioritas_tfidf": {"val_macro_f1": macro_f1(y_pri["val"][val_img_pos], val_pred),
                        "test_macro_f1": macro_f1(y_pri["test"][test_img_pos], test_pred),
                        "test_accuracy": round(accuracy_score(y_pri["test"][test_img_pos], test_pred), 4)},
    "kebutuhan_tfidf": {"test_macro_f1": macro_f1(nb["y_test_img"], needs_test)},
}
print("   prioritas:", metrics["prioritas_tfidf"], "| kebutuhan TF-IDF:", metrics["kebutuhan_tfidf"])

ARTIFACT_DIR.mkdir(exist_ok=True)
if hasattr(vectorizer, "stop_words_"):
    del vectorizer.stop_words_  # hanya untuk introspeksi; dibuang supaya file .pkl kecil
joblib.dump({"vectorizer": vectorizer,
             "priority_model": priority_model,
             "needs_model": nb["tfidf_model"],  # baseline kebutuhan, dipakai di mode ringan
             "priority_levels": PRIORITY_LEVELS,
             "label_columns": label_columns},
            ARTIFACT_DIR / "model_tfidf.pkl")
print("   tersimpan:", ARTIFACT_DIR / "model_tfidf.pkl")

print("3) Menyalin bobot neural dan tokenizer ...")
(ARTIFACT_DIR / "indobert").mkdir(exist_ok=True)
nb["tokenizer"].save_pretrained(ARTIFACT_DIR / "indobert")
shutil.copy2(PROJECT_DIR / "outputs/cache/indobert_tf/config.json", ARTIFACT_DIR / "indobert/config.json")
for target, source in CHECKPOINTS.items():
    shutil.copy2(PROJECT_DIR / "outputs/models" / source, ARTIFACT_DIR / target)

metadata = {
    "label_columns": label_columns,
    "need_order": NEED_ORDER,
    "priority_levels": PRIORITY_LEVELS,
    "threshold": 0.5,
    "max_length": 512,
    "head_tokens": 128,
    "checkpoints": CHECKPOINTS,
    "metrics": metrics,
}
(ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

print("4) Mengecek preprocessing aplikasi terhadap notebook ...")
app_texts = [clean_text(judul, isi) for judul, isi in zip(df["Judul Berita"], df["Isi Berita"])]
assert app_texts == df["text"].tolist(), "cleaning teks berbeda dengan notebook"
predictor = Predictor(ARTIFACT_DIR)
if not predictor.neural_ready:
    raise RuntimeError(f"model neural gagal dimuat: {predictor.neural_error}")
for key in ("input_ids", "attention_mask"):
    app_tokens = encode_text(predictor.tokenizer, test_df["text"].tolist())[key]
    assert np.array_equal(app_tokens, nb["tokens_512"]["test"][key]), f"tokenisasi berbeda ({key})"
test_img = test_df.iloc[test_img_pos]
images = [Image.open(path) for path in test_img["image_path"]]
app_pixels = np.stack([prepare_image(img) for img in images])
nb_pixels = nb["images_crop224"][nb["image_pos"][test_img.index].values].astype("float32")
assert np.array_equal(app_pixels, nb_pixels), "preprocessing gambar berbeda dengan notebook"
print("   cleaning 530 teks, tokenisasi, dan gambar test identik dengan notebook")

print("5) Mengecek skor test model neural yang dimuat ulang ...")
texts = test_img["text"].tolist()
scores = {"IndoBERT (teks)": macro_f1(nb["y_test_img"], predictor.needs_proba(texts)[0] >= 0.5),
          "Hybrid (teks + gambar)": macro_f1(nb["y_test_img"], predictor.needs_proba(texts, images)[0] >= 0.5)}
for name, score in scores.items():
    print(f"   {name}: macro-F1 test {score} (checkpoint: {EXPECTED_TEST_MACRO_F1[name]})")
    if abs(score - EXPECTED_TEST_MACRO_F1[name]) > 0.01:
        raise RuntimeError(f"skor {name} jauh dari checkpoint; urutan bobot kemungkinan tidak cocok")
metadata["metrics"]["kebutuhan_indobert"] = {"test_macro_f1": scores["IndoBERT (teks)"]}
metadata["metrics"]["kebutuhan_hybrid"] = {"test_macro_f1": scores["Hybrid (teks + gambar)"]}
(ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

size_mb = sum(path.stat().st_size for path in ARTIFACT_DIR.rglob("*") if path.is_file()) / 1e6
print(f"Selesai. Isi {ARTIFACT_DIR} ({size_mb:.0f} MB):")
for path in sorted(ARTIFACT_DIR.rglob("*")):
    if path.is_file():
        print(f"   {path.relative_to(ARTIFACT_DIR)}  {path.stat().st_size / 1e6:.1f} MB")
