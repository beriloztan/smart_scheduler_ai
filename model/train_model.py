"""
Train the intent classification model.
Saves the trained pipeline (TF-IDF + Logistic Regression) to model/intent_model.pkl.
Run this script once before launching the Streamlit app.
"""

import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "intent_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "intent_model.pkl")


def load_data(path: str):
    df = pd.read_csv(path)
    df["text"] = df["text"].str.lower().str.strip()
    return df["text"].tolist(), df["intent"].tolist()


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=5.0,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    print("=" * 50)
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print()
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    labels = sorted(set(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print(cm_df)
    print("=" * 50)


def main():
    print("Loading dataset...")
    X, y = load_data(DATA_PATH)
    print(f"Total samples: {len(X)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    print("Training pipeline (TF-IDF + Logistic Regression)...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    print("\nEvaluation on test set:")
    evaluate(pipeline, X_test, y_test)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
