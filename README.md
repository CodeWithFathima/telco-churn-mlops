# Telco Customer Churn - MLOps Pipeline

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

## Planned pipeline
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

## Status
In progress: project setup complete, data exploration next. ## Status
In progress: data cleaning and stratified split done (DVC pipeline).
Next: feature engineering.