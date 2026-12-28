import pandas as pd
import mlflow
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)

TARGET = "Churn"
ID_COL = "customerID"


def load(path):
    df = pd.read_parquet(path)
    X = df.drop(columns=[ID_COL, TARGET])
    y = df[TARGET]
    return X, y


def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
    }


if __name__ == "__main__":
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("telco-churn")

    X_train, y_train = load("data/features/train_features.parquet")
    X_val, y_val = load("data/features/val_features.parquet")

    with mlflow.start_run(run_name="baseline_dummy"):
        model = DummyClassifier(strategy="most_frequent")
        model.fit(X_train,y_train)
        metrics = evaluate(model, X_val, y_val)
        mlflow.log_param("model_type", "DummyClassifier")
        mlflow.log_param("strategy", "most_frequent")
        mlflow.log_metrics(metrics)
        print(metrics)