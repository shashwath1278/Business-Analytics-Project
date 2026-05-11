from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS, DATA_PROC
from src.data import clean_transactions, load_online_retail
from src.features import build_customer_table
from src.shap_tools import explain_sample
from src.train_eval import FEATURE_COLS, save_artifacts, train_xgb, pr_curve_payload
import json


def main() -> None:
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    raw = load_online_retail()
    df = clean_transactions(raw)
    cust = build_customer_table(df)
    cust.to_csv(DATA_PROC / "customer_snapshot.csv", index=False)

    model, metrics, test_df = train_xgb(cust)
    save_artifacts(model, metrics)
    test_df.to_csv(ARTIFACTS / "test_predictions.csv", index=False)

    X_all = cust[FEATURE_COLS].astype(float)
    full_scores = cust.copy()
    full_scores["p_churn"] = model.predict_proba(X_all)[:, 1]
    full_scores["score_S"] = full_scores["p_churn"] * full_scores["aov"]
    full_scores.to_csv(ARTIFACTS / "full_customer_scores.csv", index=False)

    pr = pr_curve_payload(test_df["y_churn"].values.astype(int), test_df["p_churn"].values)
    (ARTIFACTS / "pr_curve.json").write_text(json.dumps(pr), encoding="utf-8")

    explain_sample(model, cust[FEATURE_COLS], ARTIFACTS)

    print("Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
