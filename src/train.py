import pandas as pd
import mlflow
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate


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

def run_experiment(run_name, model, params, data):
    X_train, y_train, X_val, y_val = data
    with mlflow.start_run(run_name=run_name):
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_val, y_val)
        mlflow.log_param("model_type", type(model).__name__)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        print(run_name, {k: round(v, 3) for k, v in metrics.items()})
    return metrics


if __name__ == "__main__":
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("telco-churn")

    X_train, y_train = load("data/features/train_features.parquet")
    X_val, y_val = load("data/features/val_features.parquet")
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    data = (X_train, y_train, X_val, y_val)

    run_experiment("baseline_dummy",
                   DummyClassifier(strategy="most_frequent"),
                   {"strategy": "most_frequent"}, data)
    
    run_experiment("logreg_balanced",
                   LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
                   {"class_weight": "balanced", "max_iter": 1000, "random_state": 42}, data)
   
    run_experiment("xgb_balanced",
                   XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, scale_pos_weight=spw, random_state=42),
                   {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.1,
                    "scale_pos_weight": float(spw), "random_state": 42}, data)    
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "logreg": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "xgb_balanced":XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, scale_pos_weight=spw, random_state=42)
    }

    for name, m in models.items():
        s = cross_validate(m, X_train, y_train, cv=cv,
                           scoring=["roc_auc", "recall", "precision"])
        print(name,
              "AUC", round(s["test_roc_auc"].mean(), 3), "+/-", round(s["test_roc_auc"].std(), 3),
              "recall", round(s["test_recall"].mean(), 3))