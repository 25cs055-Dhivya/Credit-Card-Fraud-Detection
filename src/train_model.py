"""Train and evaluate a credit card fraud detection model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "amount",
    "hour",
    "merchant_risk",
    "device_trust",
    "customer_tenure_months",
    "distance_from_home_km",
    "failed_attempts",
]
TARGET = "is_fraud"


def load_data(path: str) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(path)
    missing = sorted(set(FEATURES + [TARGET]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    return data[FEATURES], data[TARGET]


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud detection model.")
    parser.add_argument("--data", default="data/transactions.csv")
    parser.add_argument("--model", default="models/fraud_model.joblib")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    x, y = load_data(args.data)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    fraud_probability = pipeline.predict_proba(x_test)[:, 1]
    predictions = (fraud_probability >= args.threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="binary",
        zero_division=0,
    )
    roc_auc = roc_auc_score(y_test, fraud_probability)

    print("Evaluation")
    print("----------")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-score:  {f1:.3f}")
    print(f"ROC-AUC:   {roc_auc:.3f}")
    print()
    print("Confusion matrix [[TN, FP], [FN, TP]]")
    print(confusion_matrix(y_test, predictions))
    print()
    print(classification_report(y_test, predictions, zero_division=0))

    model_path = Path(args.model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "features": FEATURES, "threshold": args.threshold}, model_path)
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
