from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

REF_PATH = "data/processed/train.csv"
CUR_PATH = "data/processed/test.csv"
DROP_COLS = ["customerID", "Churn"]


def simulate_drift(df, seed=42):
    rng = np.random.default_rng(seed)
    out = df.copy()
    # 40% of customers become month-to-month
    mask = rng.random(len(out)) < 0.4
    out.loc[mask, "Contract"] = "Month-to-month"
    out["tenure"] = (out["tenure"] / 2).round().astype(int)  
    out["MonthlyCharges"] = (out["MonthlyCharges"] * 1.2).round(2)
    return out


if __name__ == "__main__":
    reference = pd.read_csv(REF_PATH).drop(columns=DROP_COLS)
    current_ok = pd.read_csv(CUR_PATH).drop(columns=DROP_COLS)
    current_bad = simulate_drift(current_ok)

    Path("reports").mkdir(exist_ok=True)
    for name, current in [("no_drift", current_ok), ("with_drift", current_bad)]:
        result = Report([DataDriftPreset()]).run(
            current_data=current, reference_data=reference
        )
        result.save_html(f"reports/drift_{name}.html")
        result.save_json(f"reports/drift_{name}.json")
        print("saved", name)