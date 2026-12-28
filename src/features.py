import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib
from pathlib import Path


TARGET = "Churn"
ID_COL = "customerID"

# A: numbers, used as numbers
NUMERIC_COLS = ["tenure", "MonthlyCharges","TotalCharges","SeniorCitizen"]

# B: two values only, will become 0/1
BINARY_COLS = ["gender", "Partner", "OnlineSecurity", "OnlineBackup", "DeviceProtection","TechSupport",
               "StreamingTV", "StreamingMovies", "MultipleLines","PhoneService", "PaperlessBilling", "Dependents"]

# C: 3 or more categories, will become several 0/1 columns
CATEGORICAL_COLS = ["PaymentMethod","InternetService", "Contract"]

def build_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("bin", OneHotEncoder(drop="if_binary", sparse_output=False), BINARY_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
    ])

def make_features(df, pre, fit=False):
    X = df.drop(columns=[TARGET, ID_COL])
    arr = pre.fit_transform(X) if fit else pre.transform(X)
    out = pd.DataFrame(arr, columns=pre.get_feature_names_out(), index=df.index)
    out.insert(0, ID_COL, df[ID_COL].values)
    out[TARGET] = (df[TARGET] == "Yes").astype(int).values
    return out


if __name__ == "__main__":
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/processed/test.csv")

    pre = build_preprocessor()

    train_f = make_features(train, pre, fit=True)
    val_f   = make_features(val, pre, fit=False)
    test_f  = make_features(test, pre, fit=False)

    Path("data/features").mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    train_f.to_parquet("data/features/train_features.parquet", index=False)
    val_f.to_parquet("data/features/val_features.parquet", index=False)
    test_f.to_parquet("data/features/test_features.parquet", index=False)
    joblib.dump(pre, "models/preprocessor.joblib")

    print(train_f.shape, val_f.shape, test_f.shape)