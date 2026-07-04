"""Generate synthetic credit card transaction data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_dataset(rows: int, fraud_rate: float, random_state: int) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    is_fraud = rng.binomial(1, fraud_rate, rows)

    amount = np.where(
        is_fraud == 1,
        rng.lognormal(mean=6.5, sigma=0.8, size=rows),
        rng.lognormal(mean=3.9, sigma=0.9, size=rows),
    )
    amount = np.clip(amount, 1, 5000)

    hour = np.where(
        is_fraud == 1,
        rng.choice([0, 1, 2, 3, 4, 22, 23], size=rows),
        rng.integers(6, 23, size=rows),
    )

    merchant_risk = np.where(
        is_fraud == 1,
        rng.beta(8, 2, size=rows),
        rng.beta(2, 8, size=rows),
    )

    device_trust = np.where(
        is_fraud == 1,
        rng.beta(2, 8, size=rows),
        rng.beta(8, 2, size=rows),
    )

    customer_tenure_months = np.where(
        is_fraud == 1,
        rng.integers(0, 12, size=rows),
        rng.integers(3, 96, size=rows),
    )

    distance_from_home_km = np.where(
        is_fraud == 1,
        rng.lognormal(mean=6.1, sigma=0.9, size=rows),
        rng.lognormal(mean=2.2, sigma=1.0, size=rows),
    )
    distance_from_home_km = np.clip(distance_from_home_km, 0, 3000)

    failed_attempts = np.where(
        is_fraud == 1,
        rng.poisson(2.2, size=rows),
        rng.poisson(0.2, size=rows),
    )
    failed_attempts = np.clip(failed_attempts, 0, 8)

    return pd.DataFrame(
        {
            "amount": np.round(amount, 2),
            "hour": hour,
            "merchant_risk": np.round(merchant_risk, 3),
            "device_trust": np.round(device_trust, 3),
            "customer_tenure_months": customer_tenure_months,
            "distance_from_home_km": np.round(distance_from_home_km, 2),
            "failed_attempts": failed_attempts,
            "is_fraud": is_fraud,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic fraud detection data.")
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--fraud-rate", type=float, default=0.035)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", default="data/transactions.csv")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = make_dataset(args.rows, args.fraud_rate, args.random_state)
    data.to_csv(output_path, index=False)
    print(f"Saved {len(data):,} rows to {output_path}")
    print(data["is_fraud"].value_counts(normalize=True).rename("class_share"))


if __name__ == "__main__":
    main()
