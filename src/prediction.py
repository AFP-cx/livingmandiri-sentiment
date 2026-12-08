
import os
import joblib

from src.preprocessing import clean_text


MODEL_DIR = "models"

_model_cache = {}
_vectorizer_cache = None


def load_vectorizer():
    global _vectorizer_cache

    if _vectorizer_cache is None:
        path = os.path.join(
            MODEL_DIR,
            "tfidf_vectorizer.pkl"
        )

        if not os.path.exists(path):
            raise FileNotFoundError(
                "TF-IDF belum tersedia. "
                "Jalankan training terlebih dahulu."
            )

        _vectorizer_cache = joblib.load(path)

    return _vectorizer_cache


def load_model(model_name):
    if model_name not in ["random_forest", "xgboost"]:
        raise ValueError("Nama model tidak valid.")

    if model_name not in _model_cache:
        path = os.path.join(
            MODEL_DIR,
            f"{model_name}.pkl"
        )

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model {model_name} belum tersedia."
            )

        _model_cache[model_name] = joblib.load(path)

    return _model_cache[model_name]


def predict_review(text, model_name="random_forest"):
    """Memprediksi sentimen satu ulasan baru."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Teks ulasan tidak boleh kosong.")

    cleaned_text = clean_text(text)

    if not cleaned_text:
        raise ValueError("Teks tidak memiliki kata yang dapat diproses.")

    vectorizer = load_vectorizer()
    model = load_model(model_name)

    transformed_text = vectorizer.transform([cleaned_text])

    prediction = int(model.predict(transformed_text)[0])

    sentiment = "positif" if prediction == 1 else "negatif"

    return {
        "original_text": text,
        "cleaned_text": cleaned_text,
        "model": model_name,
        "sentiment": sentiment
    }
