import sys

import pandas as pd

sys.path.insert(0, "src")
from data_cleaning import clean_data, INTERNET_COLS


def make_df():
    data = {
        "TotalCharges": ["29.85", " ", "100.5"],
        "MultipleLines": ["No phone service", "Yes", "No"],
    }
    for col in INTERNET_COLS:
        data[col] = ["No internet service", "Yes", "No"]
    return pd.DataFrame(data)


def test_total_charges_is_numeric_and_filled():
    out = clean_data(make_df())
    assert out["TotalCharges"].dtype == "float64"
    assert out["TotalCharges"].isna().sum() == 0
    assert out.loc[1, "TotalCharges"] == 0


def test_no_internet_service_is_replaced():
    out = clean_data(make_df())
    assert "No internet service" not in out[INTERNET_COLS].values

def test_no_phone_service_is_replaced():
    out = clean_data(make_df())
    assert "No phone service" not in out["MultipleLines"].values
