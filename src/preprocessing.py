
import re
import pandas as pd


def clean_text(text):
    """Membersihkan satu teks ulasan."""

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataset(data, text_column="review"):
    """Membersihkan kolom ulasan dalam DataFrame."""

    if text_column not in data.columns:
        raise ValueError(f"Kolom '{text_column}' tidak ditemukan.")

    data = data.copy()
    data["cleaned_review"] = data[text_column].apply(clean_text)

    return data
