import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from train import load, evaluate
import joblib
import json
from pathlib import Path


if __name__ == "__main__":
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("telco-churn")

    X_train, y_train = load("data/features/train_features.parquet")
    X_val, y_val = load("data/features/val_features.parquet")
    X_test, y_test = load("data/features/test_features.parquet")

    params = {"class_weight": "balanced", "max_iter": 1000, "random_state": 42}
    model = LogisticRegression(**params)

    with mlflow.start_run(run_name="champion_logreg"):
        model.fit(X_train,y_train)
        joblib.dump(model, "models/model.joblib")
        val_m = evaluate(model, X_val, y_val)
        test_m = evaluate(model, X_test, y_test)
        Path("metrics").mkdir(exist_ok=True)
        with open("metrics/metrics.json", "w") as f:
            json.dump({"val": val_m, "test": test_m}, f, indent=2)        
        mlflow.log_params(params)
        mlflow.log_metrics({f"val_{k}": v for k, v in val_m.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
        mlflow.log_artifact("models/preprocessor.joblib")
        mlflow.sklearn.log_model(model, name="model",
                                 registered_model_name="telco-churn-model")
        print("val ", {k: round(v, 3) for k, v in val_m.items()})
        print("test", {k: round(v, 3) for k, v in test_m.items()})