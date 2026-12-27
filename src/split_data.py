import pandas as pd
from sklearn.model_selection import train_test_split

CLEAN_PATH = "data/processed/telco_clean.csv"
RANDOM_STATE = 42


def split_data(df):

    train, temp = train_test_split(
    df,
    test_size=0.30,
    stratify=df["Churn"],
    random_state=RANDOM_STATE,
    )
    val, test = train_test_split(
    temp,
    test_size=0.50,
    stratify=temp["Churn"],
    random_state=RANDOM_STATE,
    )
    return train, val, test


if __name__ == "__main__":
    df = pd.read_csv(CLEAN_PATH)
    train, val, test = split_data(df)
    train.to_csv("data/processed/train.csv", index=False)
    val.to_csv("data/processed/val.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(name, part.shape, (part["Churn"] == "Yes").mean().round(3))