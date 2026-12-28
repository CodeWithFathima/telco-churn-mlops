import json
import sys

KEY_COLS = ["Contract", "tenure", "MonthlyCharges"]
SHARE_LIMIT = 0.15


def read_scores(path):
    with open(path) as f:
        data = json.load(f)
    scores = {}
    for m in data["metrics"]:
        cfg = m["config"]
        if cfg["type"].endswith("ValueDrift"):
            scores[cfg["column"]] = (m["value"], cfg["threshold"])
    return scores

def find_drifted(scores):
    return [name for name, (value, limit) in scores.items() if value >= limit]


def should_retrain(drifted, n_columns):
    key_drift = any(c in drifted for c in KEY_COLS)
    share_drift = len(drifted) / n_columns >= SHARE_LIMIT
    return key_drift or share_drift

if __name__ == "__main__":
    scores = read_scores(sys.argv[1])
    drifted = find_drifted(scores)
    print("drifted columns:", drifted)
    if should_retrain(drifted, len(scores)):
        print("DECISION: RETRAIN")
        sys.exit(1)
    print("DECISION: OK, no retraining needed")