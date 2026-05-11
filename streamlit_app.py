from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import ARTIFACTS, TOP_K
from src.train_eval import precision_at_k


st.set_page_config(page_title="Retail Churn — BA Capstone", layout="wide")


@st.cache_data
def load_bundle():
    metrics_path = ARTIFACTS / "metrics.json"
    test_path = ARTIFACTS / "test_predictions.csv"
    pr_path = ARTIFACTS / "pr_curve.json"
    full_path = ARTIFACTS / "full_customer_scores.csv"
    if not metrics_path.exists() or not test_path.exists():
        return None, None, None, None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    test_df = pd.read_csv(test_path)
    pr = json.loads(pr_path.read_text(encoding="utf-8")) if pr_path.exists() else None
    full_df = pd.read_csv(full_path) if full_path.exists() else None
    return metrics, test_df, pr, full_df


metrics, test_df, pr, full_scores_df = load_bundle()

st.title("Online Retail — Temporal Churn & Retention View")
st.caption("Features and labels follow the Sept 1, 2011 observation point described in your methodology.")

if metrics is None or test_df is None:
    st.warning(
        "Artifacts not found. From the project root, create a virtual environment, "
        "install requirements, then run: `python scripts/run_pipeline.py`"
    )
    st.stop()

cohort_df = full_scores_df if full_scores_df is not None else test_df

k_cfg = int(metrics.get("k", TOP_K))
k = st.sidebar.slider("Intervention budget (Top-K)", min_value=50, max_value=min(2000, len(test_df)), value=min(k_cfg, len(test_df)), step=50)

col1, col2, col3, col4 = st.columns(4)
col1.metric("PR-AUC (test)", f"{metrics['pr_auc']:.3f}")
col2.metric(f"Precision @ {k} (model)", f"{precision_at_k(test_df['y_churn'].values, test_df['score_S'].values, k):.3f}")
col3.metric(f"Precision @ {k} (baseline rank)", f"{precision_at_k(test_df['y_churn'].values, test_df['baseline_rank_score'].values, k):.3f}")
col4.metric("Churn prevalence (test)", f"{metrics['prevalence_test']:.1%}")

st.subheader("Precision–Recall (model scores)")
if pr is not None:
    prec = np.array(pr["precision"], dtype=float)
    rec = np.array(pr["recall"], dtype=float)
    pr_line = pd.DataFrame({"recall": rec, "precision": prec})
    fig_pr = px.line(pr_line, x="recall", y="precision", title="Model PR curve (test fold)")
    fig_pr.update_layout(height=420, xaxis_title="Recall", yaxis_title="Precision")
    st.plotly_chart(fig_pr, width="stretch")
else:
    st.info("PR curve file not found; re-run the pipeline to export `pr_curve.json`.")

st.subheader("What-if: discount campaign vs. simple win-back value")
st.caption(
    "Uses lookback `monetary_total` as a spend proxy. "
    "'Revenue saved' = win-back rate × spend among targeted customers who actually churned in the label window."
)
disc = st.slider("Discount (percent of historical lookback spend)", min_value=0, max_value=40, value=20, step=1)
p_hi = st.slider("Target everyone with P(churn) ≥", min_value=0.50, max_value=0.95, value=0.70, step=0.05)
win_back = st.slider("Assumed win-back success rate (if they churned)", min_value=5, max_value=50, value=25, step=1)

targeted = cohort_df.loc[cohort_df["p_churn"] >= p_hi].copy()
n_tgt = len(targeted)
churners = targeted.loc[targeted["y_churn"] == 1]
cost_discount = (disc / 100.0) * float(targeted["monetary_total"].sum())
rev_saved = (win_back / 100.0) * float(churners["monetary_total"].sum())
net = rev_saved - cost_discount

w1, w2, w3, w4 = st.columns(4)
w1.metric("Targeted customers", f"{n_tgt:,}")
w2.metric("Cost of discount (proxy)", f"£{cost_discount:,.0f}")
w3.metric("Expected revenue retained (proxy)", f"£{rev_saved:,.0f}")
w4.metric("Net (retained - discount)", f"£{net:,.0f}")
if full_scores_df is None:
    st.info("Re-run `run_pipeline.py` to generate `full_customer_scores.csv` for book-wide what-if (currently using test fold only).")

st.subheader("Retention-style view (Recency × Frequency)")
sample = test_df.sample(min(3000, len(test_df)), random_state=42).copy()
sample["churn_label"] = sample["y_churn"].astype(int).astype(str)
fig2 = px.scatter(
    sample,
    x="frequency_invoices",
    y="recency_days",
    color="churn_label",
    size="score_S",
    hover_data=["CustomerID", "p_churn", "aov", "monetary_velocity"],
    title="Test customers: higher recency (older) and lower frequency cluster toward churn risk",
    labels={"churn_label": "Churn (90d horizon)"},
)
fig2.update_layout(height=480)
st.plotly_chart(fig2, width="stretch")

st.subheader(f"Top-{k} targets by business score (Ŝ = P(churn) × AOV)")
ranked = test_df.sort_values("score_S", ascending=False).head(k)
st.dataframe(
    ranked[
        [
            "CustomerID",
            "score_S",
            "p_churn",
            "aov",
            "y_churn",
            "recency_days",
            "frequency_invoices",
            "monetary_velocity",
            "is_one_time_buyer",
        ]
    ],
    width="stretch",
    height=360,
)

st.subheader("Global explainability")
shap_path = ARTIFACTS / "shap_summary.png"
if shap_path.exists():
    st.image(str(shap_path), width="stretch")
else:
    st.info("Run the pipeline to generate `artifacts/shap_summary.png`.")
