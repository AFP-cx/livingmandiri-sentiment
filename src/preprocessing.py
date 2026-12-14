
import re
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory


# Membuat stemmer Sastrawi
factory = StemmerFactory()
stemmer = factory.create_stemmer()


def clean_text(text):
    """Membersihkan dan melakukan stemming pada satu teks ulasan."""

    if not isinstance(text, str):
        return ""

    # Case folding
    text = text.lower()

    # Cleaning
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Stemming menggunakan Sastrawi
    text = stemmer.stem(text)

    return text


def preprocess_dataset(data, text_column="review"):
    """Membersihkan dan melakukan stemming pada kolom ulasan."""

    if text_column not in data.columns:
        raise ValueError(f"Kolom '{text_column}' tidak ditemukan.")

    data = data.copy()
    data["cleaned_review"] = data[text_column].apply(clean_text)

    return data
