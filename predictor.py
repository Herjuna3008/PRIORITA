"""Inference model Group 07: level prioritas penanganan dan kebutuhan pemulihan.

Modul ini hanya memuat model yang sudah dilatih, tidak melatih apa pun.
- Prioritas: TF-IDF + Logistic Regression (model_tfidf.pkl), model yang terpilih di validasi.
- Kebutuhan: hybrid fusion (IndoBERT + ResNet18) kalau ada gambar, IndoBERT saja kalau tidak ada gambar.
  Kalau bobot neural tidak tersedia, kebutuhan diprediksi dengan TF-IDF (mode ringan).

Preprocessing di sini meniru notebook Project_Group_07_Prioritas.ipynb (nomor 9, 12, dan 16).
export_model.py mengecek bahwa hasilnya identik dengan notebook.
"""
import json
import os
import re
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
from PIL import Image

NEURAL_FILES = ("indobert_classifier.npz", "resnet18_classifier.npz", "fusion_head.npz", "indobert/config.json")

# cleaning teks, sama dengan nomor 9 di notebook
FOOTER_PATTERN = re.compile(r"\n\s*Berita ini telah tayang di|\n\s*Pewarta\s*:|COPYRIGHT\s*©", re.I)
READ_ALSO_PATTERN = re.compile(r"^\s*Baca juga\s*:.*$", re.I | re.M)
INEWS_READ_ALSO_PATTERN = re.compile(r"^(.+)\n\s*Baca Juga\s*\n\1$", re.I | re.M)
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HTML_PATTERN = re.compile(r"<[^>]+>")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype="float32")


def as_text(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def clean_text(judul, isi):
    text = as_text(judul) + " " + as_text(isi)
    text = FOOTER_PATTERN.split(text, maxsplit=1)[0]
    text = INEWS_READ_ALSO_PATTERN.sub(" ", text)
    text = READ_ALSO_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", HTML_PATTERN.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip()


def encode_text(tokenizer, texts, max_length=512, head_tokens=128):
    """Tokenisasi head+tail: 128 token awal + 382 token akhir kalau teks lebih dari 510 token."""
    body = max_length - 2
    input_ids = np.full((len(texts), max_length), tokenizer.pad_token_id, dtype="int32")
    attention_mask = np.zeros((len(texts), max_length), dtype="int32")
    for row, ids in enumerate(tokenizer(list(texts), add_special_tokens=False)["input_ids"]):
        if len(ids) > body:
            ids = ids[:head_tokens] + ids[len(ids) - (body - head_tokens):]
        ids = [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]
        input_ids[row, :len(ids)] = ids
        attention_mask[row, :len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def prepare_image(image):
    """Sisi pendek di-resize ke 256, crop tengah 256, lalu crop tengah 224 (nomor 12 di notebook)."""
    img = image.convert("RGB")
    scale = 256 / min(img.size)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    left = (img.width - 256) // 2
    top = (img.height - 256) // 2
    crop256 = np.asarray(img.crop((left, top, left + 256, top + 256)), dtype=np.uint8)
    return crop256[16:240, 16:240].astype("float32")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def build_neural_models(artifact_dir, n_labels, max_length):
    """Membangun ulang arsitektur dari notebook eksperimen lalu memuat bobot .npz.

    Urutan bobot Keras bergantung pada flag trainable, jadi flag-nya disamakan dengan saat training:
    pooler IndoBERT dibekukan, dan hanya layer4 ResNet18 (selain BatchNorm) yang trainable.
    """
    import tensorflow as tf
    import tf_keras
    import transformers
    from transformers import AutoConfig, TFAutoModel

    transformers.logging.set_verbosity_error()
    layers = tf_keras.layers

    def load_weights(model, file_name):
        with np.load(artifact_dir / file_name) as stored:
            model.set_weights([stored[f"arr_{i}"] for i in range(len(stored.files))])
        return model

    # IndoBERT: [CLS] dari last_hidden_state -> Dropout -> Dense 5
    input_ids = tf_keras.Input((max_length,), dtype=tf.int32, name="input_ids")
    attention_mask = tf_keras.Input((max_length,), dtype=tf.int32, name="attention_mask")
    encoder = TFAutoModel.from_config(AutoConfig.from_pretrained(artifact_dir / "indobert"))
    encoder.bert.pooler.trainable = False
    cls = encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
    cls = layers.Dropout(0.1, name="text_features")(cls)
    logits = layers.Dense(n_labels, name="classification_layer")(cls)
    text_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
    text_model = load_weights(tf_keras.Model(text_inputs, logits, name="indobert"), "indobert_classifier.npz")
    text_model = tf_keras.Model(text_inputs, [text_model.output, text_model.get_layer("text_features").output])

    # ResNet18 (nama layer mengikuti torchvision), dipakai sebagai encoder gambar 512 dimensi
    def bn(name):
        return layers.BatchNormalization(epsilon=1e-5, momentum=0.9, name=name)

    def residual_block(x, filters, stride, name):
        shortcut = x
        y = layers.ZeroPadding2D(1)(x)
        y = layers.Conv2D(filters, 3, stride, use_bias=False, name=f"{name}_conv1")(y)
        y = layers.ReLU()(bn(f"{name}_bn1")(y))
        y = layers.ZeroPadding2D(1)(y)
        y = bn(f"{name}_bn2")(layers.Conv2D(filters, 3, 1, use_bias=False, name=f"{name}_conv2")(y))
        if stride != 1 or x.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, 1, stride, use_bias=False, name=f"{name}_downsample_0")(x)
            shortcut = bn(f"{name}_downsample_1")(shortcut)
        return layers.ReLU()(layers.Add()([y, shortcut]))

    image_input = tf_keras.Input((224, 224, 3), name="image")
    x = layers.ZeroPadding2D(3)(image_input)
    x = layers.ReLU()(bn("bn1")(layers.Conv2D(64, 7, 2, use_bias=False, name="conv1")(x)))
    x = layers.ZeroPadding2D(1)(x)
    x = layers.MaxPooling2D(3, 2)(x)
    for stage, (filters, stride) in enumerate([(64, 1), (128, 2), (256, 2), (512, 2)], start=1):
        x = residual_block(x, filters, stride, f"layer{stage}_0")
        x = residual_block(x, filters, 1, f"layer{stage}_1")
    backbone = tf_keras.Model(image_input, layers.GlobalAveragePooling2D(name="image_features")(x), name="resnet18")
    for layer in backbone.layers:
        layer.trainable = layer.name.startswith("layer4") and not isinstance(layer, layers.BatchNormalization)

    # augmentasi (RandomZoom, RandomContrast) hanya aktif saat training dan tidak punya bobot, jadi tidak dibangun
    image = tf_keras.Input((224, 224, 3), name="image")
    normalization = tf_keras.Sequential([layers.Rescaling(1 / 255),
                                         layers.Normalization(mean=IMAGENET_MEAN, variance=IMAGENET_STD ** 2)],
                                        name="imagenet_normalization")
    features = backbone(normalization(image), training=False)
    image_logits = layers.Dense(n_labels, name="classification_layer")(features)
    image_model = load_weights(tf_keras.Model(image, image_logits, name="resnet18_classifier"),
                               "resnet18_classifier.npz")
    image_encoder = tf_keras.Model(image_model.input, image_model.get_layer("classification_layer").input)

    # fusion head; ModalityDropout hanya aktif saat training, tetap dibangun supaya urutan bobotnya sama
    class ModalityDropout(layers.Layer):
        def __init__(self, rate, **kwargs):
            super().__init__(**kwargs)
            self.rate = rate

        def call(self, inputs, training=None):
            if not training or self.rate == 0:
                return inputs
            keep = tf.cast(tf.random.uniform((tf.shape(inputs)[0], 1)) >= self.rate, inputs.dtype)
            return inputs * keep

    text_features = tf_keras.Input((768,), name="text_features")
    image_features = tf_keras.Input((512,), name="image_features")
    text = layers.Dense(256, activation="relu")(layers.LayerNormalization()(text_features))
    img = layers.Dense(256, activation="relu")(layers.LayerNormalization()(image_features))
    img = ModalityDropout(0.2)(img)
    fused = layers.Concatenate(name="feature_fusion")([text, img])
    fusion_logits = layers.Dense(n_labels, name="classification_layer")(layers.Dropout(0.3)(fused))
    fusion_head = load_weights(tf_keras.Model({"text_features": text_features, "image_features": image_features},
                                              fusion_logits, name="fusion_head"), "fusion_head.npz")
    return text_model, image_encoder, fusion_head


class Predictor:
    def __init__(self, artifact_dir, use_neural=True):
        self.artifact_dir = Path(artifact_dir)
        self.meta = json.loads((self.artifact_dir / "metadata.json").read_text())
        self.label_columns = self.meta["label_columns"]
        self.need_order = self.meta["need_order"]
        self.priority_levels = self.meta["priority_levels"]
        self.threshold = self.meta["threshold"]

        tfidf = joblib.load(self.artifact_dir / "model_tfidf.pkl")
        self.vectorizer = tfidf["vectorizer"]
        self.priority_model = tfidf["priority_model"]
        self.needs_model_tfidf = tfidf["needs_model"]
        self.feature_names = self.vectorizer.get_feature_names_out()

        self.neural_error = None
        self.neural_ready = False
        if use_neural:
            missing = [name for name in NEURAL_FILES if not (self.artifact_dir / name).exists()]
            if missing:
                self.neural_error = "file belum ada: " + ", ".join(missing)
            else:
                try:
                    from transformers import AutoTokenizer
                    self.tokenizer = AutoTokenizer.from_pretrained(self.artifact_dir / "indobert")
                    self.text_model, self.image_encoder, self.fusion_head = build_neural_models(
                        self.artifact_dir, len(self.label_columns), self.meta["max_length"])
                    self.neural_ready = True
                except Exception as err:  # mis. TensorFlow tidak terpasang atau RAM tidak cukup
                    self.neural_error = f"{type(err).__name__}: {err}"

    def priority_proba(self, texts):
        return self.priority_model.predict_proba(self.vectorizer.transform(texts))

    def priority_terms(self, text, level_index, top_k=8):
        """Kata/frasa dengan kontribusi terbesar (bobot TF-IDF x koefisien) ke level yang diprediksi."""
        row = self.vectorizer.transform([text]).tocsr()
        contrib = row.data * self.priority_model.coef_[level_index, row.indices]
        order = np.argsort(contrib)[::-1][:top_k]
        return [(self.feature_names[row.indices[i]], float(contrib[i])) for i in order if contrib[i] > 0]

    def needs_proba(self, texts, images=None, batch_size=8):
        """Probabilitas 5 label kebutuhan dan nama model yang dipakai untuk setiap berita."""
        if not self.neural_ready:
            proba = self.needs_model_tfidf.predict_proba(self.vectorizer.transform(texts))
            return proba, ["TF-IDF (mode ringan)"] * len(texts)

        tokens = encode_text(self.tokenizer, texts, self.meta["max_length"], self.meta["head_tokens"])
        logits, text_features = self.text_model.predict(tokens, batch_size=batch_size, verbose=0)
        proba = sigmoid(logits)
        sources = ["IndoBERT (teks)"] * len(texts)

        with_image = [i for i, img in enumerate(images or []) if img is not None]
        if with_image:
            pixels = np.stack([prepare_image(images[i]) for i in with_image])
            image_features = self.image_encoder.predict(pixels, batch_size=batch_size, verbose=0)
            fused = self.fusion_head.predict({"text_features": text_features[with_image],
                                              "image_features": image_features}, batch_size=64, verbose=0)
            proba[with_image] = sigmoid(fused)
            for i in with_image:
                sources[i] = "Hybrid (teks + gambar)"
        return proba, sources

    def analyze(self, judul_list, isi_list, images=None):
        texts = [clean_text(judul, isi) for judul, isi in zip(judul_list, isi_list)]
        pri_proba = self.priority_proba(texts)
        need_proba, sources = self.needs_proba(texts, images)
        results = []
        for text, p_pri, p_need, source in zip(texts, pri_proba, need_proba, sources):
            level_index = int(p_pri.argmax())
            need_dict = {label: float(p) for label, p in zip(self.label_columns, p_need)}
            results.append({
                "teks": text,
                "prioritas": self.priority_levels[level_index],
                "p_prioritas": {level: float(p) for level, p in zip(self.priority_levels, p_pri)},
                "p_kebutuhan": need_dict,
                "urutan_kebutuhan": [need for need in self.need_order if need_dict[need] >= self.threshold],
                "model_kebutuhan": source,
                "kata_kunci": self.priority_terms(text, level_index),
            })
        return results
