# Telco Customer Churn - MLOps Pipeline

![CI](https://github.com/CodeWithFathima/telco-churn-mlops/actions/workflows/ci.yml/badge.svg)

## Business goal
The company wants to know which customers are likely to leave, so that it can
contact them early and try to keep them.

## ML task
This is a binary classification problem because the answer is one of two
values: Churn = Yes or No.

## Success metric
My main metric is recall, because missing a customer who is about to leave is
usually more costly than contacting one who was going to stay.
I will also track precision, F1 score and ROC-AUC.

## Dataset
Telco Customer Churn (Kaggle): about 7,000 customers and 21 columns,
including services, contract type, charges and the Churn label.

Limitation: the data has no dates. Timestamps and new incoming data will be
simulated for the feature store and monitoring.

## Pipeline
1. Data ingestion and validation
2. Data versioning (DVC)
3. Feature engineering
4. Feature store (Feast)
5. Model training (Scikit-learn, XGBoost)
6. Evaluation
7. Experiment tracking and model registry (MLflow)
8. Deployment (FastAPI, Docker)
9. Monitoring (Evidently AI)
10. CI/CD (GitHub Actions)

## Project structure
    data/raw/     original dataset
    notebooks/    exploration
    src/          pipeline code
    tests/        tests

## Setup (Windows)
    py -3.11 -m venv venv
    venv\Scripts\activate

## Results 

| Model | Recall | Precision | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| Baseline (always "stays"), validation | 0.00 | 0.00 | 0.00 | 0.50 | 0.73 |
| Logistic regression (champion), test | 0.78 | 0.52 | 0.62 | 0.85 | 0.75 |

Logistic regression and XGBoost tied on ROC-AUC in 5-fold cross-validation
(0.844 vs 0.843), so the simpler model with slightly better recall was chosen.
The test set was used once, for the final score.

## Run the API with Docker
    docker build -t telco-churn-api .
    docker run -p 8000:8000 telco-churn-api

Then open http://127.0.0.1:8000/docs and try POST /predict.

## Status
Done: data cleaning, stratified split, feature engineering (DVC pipeline),
experiment tracking and model registry (MLflow), FastAPI + Docker,
unit tests and CI (GitHub Actions).
Next: drift monitoring (Evidently), feature store (Feast), CI/CD for the
full pipeline.