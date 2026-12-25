import pandas as pd

RAW_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN_PATH = "data/processed/telco_clean.csv"

INTERNET_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                 "TechSupport", "StreamingTV", "StreamingMovies"]


def clean_data(df):
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    df[INTERNET_COLS] = df[INTERNET_COLS].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")
    return df


if __name__ == "__main__":
    df = pd.read_csv(RAW_PATH)
    df = clean_data(df)
    df.to_csv(CLEAN_PATH, index=False)
    print("Saved:", df.shape)