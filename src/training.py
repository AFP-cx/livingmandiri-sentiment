
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.preprocessing import preprocess_dataset
from src.evaluation import evaluate_model


LABEL_MAPPING = {
    "negatif": 0,
    "positif": 1
}


def train_models(
    data,
    text_column="review",
    label_column="sentiment",
    test_size=0.2,
    random_state=42,
    model_dir="models",
    report_dir="reports"
):
    """Melatih dan mengevaluasi Random Forest serta XGBoost."""

    if text_column not in data.columns:
        raise ValueError(f"Kolom '{text_column}' tidak ditemukan.")

    if label_column not in data.columns:
        raise ValueError(f"Kolom '{label_column}' tidak ditemukan.")

    data = data.dropna(
        subset=[text_column, label_column]
    ).copy()

    data[label_column] = (
        data[label_column].astype(str).str.strip().str.lower()
    )

    invalid_labels = set(data[label_column]) - set(LABEL_MAPPING)

    if invalid_labels:
        raise ValueError(
            f"Label tidak dikenal: {invalid_labels}. "
            "Gunakan label positif dan negatif."
        )

    data = preprocess_dataset(data, text_column)

    data = data[data["cleaned_review"].str.strip() != ""]

    X = data["cleaned_review"]
    y = data[label_column].map(LABEL_MAPPING)

    if y.nunique() != 2:
        raise ValueError("Dataset harus memiliki dua kelas sentimen.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1
        ),

        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1
        )
    }

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    joblib.dump(
        vectorizer,
        os.path.join(model_dir, "tfidf_vectorizer.pkl")
    )

    all_results = {}

    for model_name, model in models.items():

        print(f"Training {model_name}...")

        model.fit(X_train_tfidf, y_train)

        results = evaluate_model(
            model,
            X_test_tfidf,
            y_test
        )

        joblib.dump(
            model,
            os.path.join(model_dir, f"{model_name}.pkl")
        )

        all_results[model_name] = results

        print(f"{model_name} selesai.")

    report_path = os.path.join(
        report_dir,
        "evaluation_results.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("Seluruh training dan evaluasi selesai.")

    return all_results
