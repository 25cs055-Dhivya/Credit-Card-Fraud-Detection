"""Streamlit dashboard for credit card fraud scoring."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import random


MODEL_PATH = Path("models/fraud_model.joblib")


st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="centered")
st.title("Credit Card Fraud Detection")

if not MODEL_PATH.exists():
    st.warning("Train the model first: `python src/train_model.py --data data/transactions.csv`")
    st.stop()

artifact = joblib.load(MODEL_PATH)
features = artifact["features"]
threshold = artifact["threshold"]



st.subheader("Automatically Generated Transaction Details")

amount = st.number_input("Amount", min_value=100, value=250, step=100)

if amount < 1000:
    hour = random.randint(8, 22)
    merchant_risk = round(random.uniform(0.0, 0.3), 2)
    device_trust = round(random.uniform(0.7, 1.0), 2)
    customer_tenure = random.randint(24, 120)
    distance_from_home = random.randint(1, 20)
    failed_attempts = random.randint(0, 1)

elif amount < 5000:
    hour = random.randint(6, 23)
    merchant_risk = round(random.uniform(0.3, 0.7), 2)
    device_trust = round(random.uniform(0.4, 0.8), 2)
    customer_tenure = random.randint(12, 60)
    distance_from_home = random.randint(10, 100)
    failed_attempts = random.randint(0, 3)

else:
    hour = random.randint(0, 5)
    merchant_risk = round(random.uniform(0.7, 1.0), 2)
    device_trust = round(random.uniform(0.0, 0.4), 2)
    customer_tenure = random.randint(1, 12)
    distance_from_home = random.randint(50, 500)
    failed_attempts = random.randint(3, 10)

st.write("Amount:", amount)
st.write("Transaction hour:", hour)
st.write("Merchant risk score:", merchant_risk)
st.write("Device trust score:", device_trust)
st.write("Customer tenure in months:", customer_tenure)
st.write("Distance from home in km:", distance_from_home)
st.write("Recent failed attempts:", failed_attempts)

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
st.write("Input Values:")
st.write(transaction)

st.write("Fraud Probability Value:", probability)
prediction = probability >= threshold

st.metric("Fraud probability", f"{probability:.1%}")
if prediction:
    st.error("High fraud risk: review or block this transaction.")
else:
    st.success("Low fraud risk: transaction appears legitimate.")

st.caption(f"Decision threshold: {threshold:.2f}")
