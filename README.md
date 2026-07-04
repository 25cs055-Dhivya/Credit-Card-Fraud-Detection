# Credit Card Fraud Detection

A complete machine learning project for detecting fraudulent credit card transactions. The project uses an imbalanced binary classification workflow with synthetic transaction data, preprocessing, model training, evaluation, and a small Streamlit app for interactive predictions.

## Project Structure

```text
credit-card-fraud-detection/
  app.py
  requirements.txt
  README.md
  data/
    sample_transactions.csv
  models/
    .gitkeep
  src/
    generate_dataset.py
    predict.py
    train_model.py
```

## Features

- Generates realistic synthetic credit card transactions.
- Handles class imbalance with class-weighted logistic regression.
- Evaluates fraud detection using precision, recall, F1-score, ROC-AUC, and confusion matrix.
- Saves a reusable model pipeline.
- Provides a command-line prediction script.
- Includes a Streamlit dashboard for single-transaction scoring.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Generate Data

```bash
python src/generate_dataset.py --rows 10000 --output data/transactions.csv
```

The generated dataset includes transaction amount, hour, merchant risk, device trust, customer tenure, distance from home, failed attempts, and fraud labels.

## Train the Model

```bash
python src/train_model.py --data data/transactions.csv --model models/fraud_model.joblib
```

The script prints evaluation metrics and saves the trained preprocessing/model pipeline.

## Predict a Transaction

```bash
python src/predict.py --model models/fraud_model.joblib --amount 850 --hour 2 --merchant-risk 0.92 --device-trust 0.15 --customer-tenure 3 --distance-from-home 740 --failed-attempts 4
```

## Run the Dashboard

```bash
streamlit run app.py
```

## Problem Statement

Credit card fraud detection is challenging because fraudulent transactions are rare compared with legitimate ones. A useful system must identify fraud with high recall while keeping false positives low enough that genuine customers are not frequently blocked.

## Methodology

1. Create or load transaction data.
2. Split the dataset into training and test sets with stratification.
3. Standardize numerical features.
4. Train a class-weighted logistic regression model.
5. Evaluate performance using fraud-focused metrics.
6. Save the trained pipeline for reuse.

## Notes

This project uses synthetic data so it can run immediately without external datasets. For a production-grade project, replace the generated data with a real, privacy-compliant transaction dataset and add monitoring for model drift, fraud pattern changes, and fairness risks.
