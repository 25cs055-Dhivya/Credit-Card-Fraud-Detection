"""Streamlit dashboard for credit card fraud scoring."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path("models/fraud_model.joblib")


st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="centered")
st.title("Credit Card Fraud Detection")

if not MODEL_PATH.exists():
    st.warning("Train the model first: `python src/train_model.py --data data/transactions.csv`")
    st.stop()

artifact = joblib.load(MODEL_PATH)
features = artifact["features"]
threshold = artifact["threshold"]

st.subheader("Transaction Details")
amount = st.number_input("Amount", min_value=0.0, value=250.0, step=10.0)
hour = st.slider("Transaction hour", min_value=0, max_value=23, value=14)
merchant_risk = st.slider("Merchant risk score", min_value=0.0, max_value=1.0, value=0.30, step=0.01)
device_trust = st.slider("Device trust score", min_value=0.0, max_value=1.0, value=0.75, step=0.01)
customer_tenure = st.number_input("Customer tenure in months", min_value=0, value=24, step=1)
distance_from_home = st.number_input("Distance from home in km", min_value=0.0, value=12.0, step=5.0)
failed_attempts = st.number_input("Recent failed attempts", min_value=0, value=0, step=1)

transaction = pd.DataFrame(
    [
        {
            "amount": amount,
            "hour": hour,
            "merchant_risk": merchant_risk,
            "device_trust": device_trust,
            "customer_tenure_months": customer_tenure,
            "distance_from_home_km": distance_from_home,
            "failed_attempts": failed_attempts,
        }
    ],
    columns=features,
)

probability = artifact["pipeline"].predict_proba(transaction)[0, 1]
prediction = probability >= threshold

st.metric("Fraud probability", f"{probability:.1%}")
if prediction:
    st.error("High fraud risk: review or block this transaction.")
else:
    st.success("Low fraud risk: transaction appears legitimate.")

st.caption(f"Decision threshold: {threshold:.2f}")
