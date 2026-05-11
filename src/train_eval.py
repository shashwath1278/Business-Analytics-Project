from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
import xgboost as xgb

from .config import ARTIFACTS, OBSERVATION_POINT_T, RANDOM_STATE, TOP_K


FEATURE_COLS = [
    "recency_days",
    "frequency_invoices",
    "monetary_total",
    "sku_breadth",
    "avg_unit_price",
    "monetary_velocity",
    "std_gap",
    "mean_gap_filled",
    "is_one_time_buyer",
    "aov",
]


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    order = np.argsort(-scores)
    top = order[:k]
    y_top = y_true[top]
    return float(y_top.mean()) if len(y_top) else 0.0


def train_xgb(df: pd.DataFrame) -> tuple[xgb.XGBClassifier, dict, pd.DataFrame]:
    X = df[FEATURE_COLS].astype(float)
    y = df["y_churn"].astype(int).values

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df.index,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    scale_pos_weight = float(neg / max(pos, 1))

    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    p_test = model.predict_proba(X_test)[:, 1]
    aov_test = df.loc[idx_test, "aov"].values
    s_model = p_test * aov_test

    baseline_score = (
        df.loc[idx_test, "baseline_high_risk"].values * df.loc[idx_test, "aov"].values
        + df.loc[idx_test, "recency_days"].values / 10_000.0
    )

    k = min(TOP_K, len(y_test))
    metrics = {
        "observation_point_t": str(OBSERVATION_POINT_T.date()),
        "test_rows": int(len(y_test)),
        "positives_test": int(y_test.sum()),
        "prevalence_test": float(y_test.mean()),
        "roc_auc": float(roc_auc_score(y_test, p_test)),
        "pr_auc": float(average_precision_score(y_test, p_test)),
        "precision_at_k_model": precision_at_k(y_test, s_model, k),
        "precision_at_k_baseline": precision_at_k(y_test, baseline_score, k),
        "recall_at_k_model": float(
            np.sum((y_test[np.argsort(-s_model)[:k]] == 1)) / max(int(y_test.sum()), 1)
        ),
        "k": int(k),
    }

    out_df = df.loc[idx_test].copy()
    out_df["p_churn"] = p_test
    out_df["score_S"] = s_model
    out_df["baseline_rank_score"] = baseline_score

    return model, metrics, out_df


def save_artifacts(model: xgb.XGBClassifier, metrics: dict, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or ARTIFACTS
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(out_dir / "xgboost_churn.json")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.Series(FEATURE_COLS).to_csv(out_dir / "feature_columns.csv", index=False, header=["feature"])
    return out_dir


def pr_curve_payload(y_true: np.ndarray, scores: np.ndarray) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    return {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "thresholds": thresholds.tolist(),
    }
