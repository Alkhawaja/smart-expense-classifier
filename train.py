import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.services.classifier import save_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train expense classifier")
    parser.add_argument("--data", required=True, help="Path to CSV")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit("CSV file not found")

    df = pd.read_csv(data_path)
    required = {"description", "merchant", "category"}
    if not required.issubset(df.columns):
        missing = ", ".join(sorted(required - set(df.columns)))
        raise SystemExit(f"Missing columns: {missing}")

    texts = (df["description"].fillna("") + " " + df["merchant"].fillna("")).tolist()
    labels = df["category"].astype(str).tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.3f}")
    print(classification_report(y_test, predictions))

    save_model({"model": model, "labels": sorted(set(labels))})
    print("Model saved.")


if __name__ == "__main__":
    main()
