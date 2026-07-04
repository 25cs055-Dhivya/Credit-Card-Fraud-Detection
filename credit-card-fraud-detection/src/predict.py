"""Score a single transaction with a trained fraud detection model."""

from __future__ import annotations

import argparse

import joblib
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict fraud risk for one transaction.")
    parser.add_argument("--model", default="models/fraud_model.joblib")
    parser.add_argument("--amount", type=float, required=True)
    parser.add_argument("--hour", type=int, required=True)
    parser.add_argument("--merchant-risk", type=float, required=True)
    parser.add_argument("--device-trust", type=float, required=True)
    parser.add_argument("--customer-tenure", type=int, required=True)
    parser.add_argument("--distance-from-home", type=float, required=True)
    parser.add_argument("--failed-attempts", type=int, required=True)
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    features = artifact["features"]
    threshold = artifact["threshold"]

    row = pd.DataFrame(
        [
            {
                "amount": args.amount,
                "hour": args.hour,
                "merchant_risk": args.merchant_risk,
                "device_trust": args.device_trust,
                "customer_tenure_months": args.customer_tenure,
                "distance_from_home_km": args.distance_from_home,
                "failed_attempts": args.failed_attempts,
            }
        ],
        columns=features,
    )

    probability = artifact["pipeline"].predict_proba(row)[0, 1]
    label = "FRAUD" if probability >= threshold else "LEGITIMATE"
    print(f"Fraud probability: {probability:.3f}")
    print(f"Prediction: {label}")


if __name__ == "__main__":
    main()
