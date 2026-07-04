# Project Report: Credit Card Fraud Detection

## Abstract

This project builds a machine learning system to classify credit card transactions as legitimate or fraudulent. Fraud detection is an important financial security problem because fraudulent transactions are rare, fast-moving, and costly. The system uses transaction behavior features such as amount, transaction hour, merchant risk, device trust, customer tenure, distance from home, and recent failed attempts.

## Objective

The objective is to train a binary classification model that can estimate the probability of fraud for a transaction and flag high-risk transactions for review.

## Dataset

The project includes a synthetic dataset generator. Synthetic data makes the project easy to run without exposing private financial information. The generated data simulates patterns commonly linked with fraud, including:

- Higher transaction amounts.
- Late-night transaction times.
- Higher merchant risk scores.
- Lower device trust scores.
- Shorter customer history.
- Greater distance from the customer's usual location.
- More failed payment attempts.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Model

The project uses logistic regression with class balancing. Logistic regression is a strong baseline for fraud detection because it is fast, interpretable, and produces probability scores. Class weighting helps the model pay more attention to the minority fraud class.

## Evaluation Metrics

Accuracy alone is not enough for fraud detection because most transactions are legitimate. This project focuses on:

- Precision: How many flagged fraud cases are actually fraud.
- Recall: How many real fraud cases the model catches.
- F1-score: Balance between precision and recall.
- ROC-AUC: Ranking quality across thresholds.
- Confusion matrix: Counts of true positives, false positives, true negatives, and false negatives.

## Workflow

1. Generate or load transaction data.
2. Split data into training and testing sets.
3. Scale numerical features.
4. Train a class-weighted classifier.
5. Evaluate model performance.
6. Save the trained model pipeline.
7. Use the model through a command-line script or Streamlit dashboard.

## Future Improvements

- Use real anonymized transaction data.
- Try tree-based models such as random forest, gradient boosting, or XGBoost.
- Add transaction history features per customer.
- Tune the fraud decision threshold based on business cost.
- Add monitoring for model drift and changing fraud behavior.
- Build an API endpoint for real-time transaction scoring.

## Conclusion

The project demonstrates a practical fraud detection pipeline from data preparation to model deployment. It shows why fraud detection requires special attention to imbalanced data and business-focused evaluation metrics.
