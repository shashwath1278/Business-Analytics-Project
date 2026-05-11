from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from .train_eval import FEATURE_COLS


def _quintile_score(series: pd.Series, *, higher_is_better: bool) -> pd.Series:
    """
    Integer 1–5 from quintiles of `series` (pre-T snapshot).
    Recency: lower days = more recent → score 5 (use higher_is_better=False).
    """
    r = series.rank(method="first")
    labels = [1, 2, 3, 4, 5] if higher_is_better else [5, 4, 3, 2, 1]
    try:
        cat = pd.qcut(r, q=5, labels=labels, duplicates="drop")
        out = pd.to_numeric(cat, errors="coerce")
    except (ValueError, TypeError):
        out = pd.Series(np.nan, index=series.index)
    return out.fillna(3).astype(int)


def add_rfm_quintiles(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["R_Score"] = _quintile_score(out["recency_days"], higher_is_better=False)
    out["F_Score"] = _quintile_score(out["frequency_invoices"], higher_is_better=True)
    out["M_Score"] = _quintile_score(out["monetary_total"], higher_is_better=True)
    return out


def load_trained_model(model_path: Path) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    return model


def compute_shap_matrix(model: xgb.XGBClassifier, X: pd.DataFrame) -> pd.DataFrame:
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X.astype(float))
    if isinstance(sv, list):
        sv = sv[1]
    return pd.DataFrame(sv, columns=FEATURE_COLS, index=X.index)


def aggregate_rf_heatmap_with_shap(
    customers: pd.DataFrame,
    shap_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate by (R_Score, F_Score): counts, monetary, mean p, top-2 mean |SHAP| features."""
    df = customers[["R_Score", "F_Score", "M_Score", "monetary_total", "p_churn"]].copy()
    df[FEATURE_COLS] = shap_df[FEATURE_COLS].to_numpy(dtype=float, copy=False)

    rows: list[dict] = []
    for (r_s, f_s), grp in df.groupby(["R_Score", "F_Score"], sort=True):
        sub = grp[FEATURE_COLS]
        mean_abs = sub.abs().mean().sort_values(ascending=False)
        top1 = mean_abs.index[0]
        top2 = mean_abs.index[1] if len(mean_abs) > 1 else top1
        rows.append(
            {
                "R_Score": int(r_s),
                "F_Score": int(f_s),
                "Customer_Count": int(len(grp)),
                "Total_Monetary_Value": float(grp["monetary_total"].sum()),
                "Mean_P_Churn": float(grp["p_churn"].mean()),
                "Mean_M_Score": float(grp["M_Score"].mean()),
                "Top1_SHAP_Driver": top1,
                "Top1_Mean_Abs_SHAP": float(mean_abs.iloc[0]),
                "Top2_SHAP_Driver": top2,
                "Top2_Mean_Abs_SHAP": float(mean_abs.iloc[1]) if len(mean_abs) > 1 else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values(["R_Score", "F_Score"], ascending=[False, True])


def build_marketing_tables(
    customer_csv: Path,
    model_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (rf_heatmap_for_ppt, customer_detail_with_shap_columns)."""
    cust = pd.read_csv(customer_csv)
    model = load_trained_model(model_path)
    X = cust[FEATURE_COLS].astype(float)
    cust = cust.copy()
    cust["p_churn"] = model.predict_proba(X)[:, 1]
    cust = add_rfm_quintiles(cust)
    shap_df = compute_shap_matrix(model, X)
    heat = aggregate_rf_heatmap_with_shap(cust, shap_df)

    cust_out = cust[
        [
            "CustomerID",
            "R_Score",
            "F_Score",
            "M_Score",
            "recency_days",
            "frequency_invoices",
            "monetary_total",
            "p_churn",
            "y_churn",
        ]
    ].copy()
    for c in FEATURE_COLS:
        cust_out[f"shap_{c}"] = shap_df[c].to_numpy(copy=False)

    return heat, cust_out


def expand_rf_grid(heat: pd.DataFrame) -> pd.DataFrame:
    """Ensure all 25 (R_Score, F_Score) pairs exist for PPT matrix paste."""
    grid = pd.MultiIndex.from_product(
        [np.arange(1, 6), np.arange(1, 6)], names=["R_Score", "F_Score"]
    ).to_frame(index=False)
    out = grid.merge(heat, on=["R_Score", "F_Score"], how="left")
    out["Customer_Count"] = out["Customer_Count"].fillna(0).astype(int)
    out["Total_Monetary_Value"] = out["Total_Monetary_Value"].fillna(0.0)
    out["Mean_P_Churn"] = out["Mean_P_Churn"].fillna(0.0)
    out["Mean_M_Score"] = out["Mean_M_Score"].fillna(0.0)
    out["Top1_SHAP_Driver"] = out["Top1_SHAP_Driver"].fillna("")
    out["Top2_SHAP_Driver"] = out["Top2_SHAP_Driver"].fillna("")
    out["Top1_Mean_Abs_SHAP"] = out["Top1_Mean_Abs_SHAP"].fillna(0.0)
    out["Top2_Mean_Abs_SHAP"] = out["Top2_Mean_Abs_SHAP"].fillna(0.0)
    return out.sort_values(["R_Score", "F_Score"], ascending=[False, True])


def export_marketing_bundle(
    customer_csv: Path,
    model_path: Path,
    out_dir: Path,
    *,
    stem: str = "marketing_rfm_rf_heatmap",
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    heat, cust_detail = build_marketing_tables(customer_csv, model_path)
    heat = expand_rf_grid(heat)
    csv_path = out_dir / f"{stem}.csv"
    xlsx_path = out_dir / f"{stem}.xlsx"
    heat.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        heat.to_excel(writer, sheet_name="RF_Heatmap_PPT", index=False)
        cust_detail.head(2000).to_excel(writer, sheet_name="Customer_Sample", index=False)
        pd.DataFrame(
            [
                {"Definition": "R_Score 5 = most recent (lowest recency days in quintile)."},
                {"Definition": "F_Score / M_Score 5 = highest frequency / spend quintile."},
                {"Definition": "Top SHAP drivers = features with largest mean |SHAP| within the cell."},
            ]
        ).to_excel(writer, sheet_name="Definitions", index=False)
    return csv_path, xlsx_path
