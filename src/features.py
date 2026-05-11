from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    BASELINE_GAP_CAP_DAYS,
    BASELINE_GAP_FLOOR_DAYS,
    LABEL_END_INCLUSIVE,
    LABEL_START,
    LOOKBACK_START,
    MOMENTUM_DAYS,
    OBSERVATION_POINT_T,
)


def _date(x: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(x).normalize()


def build_customer_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per CustomerID as of OBSERVATION_POINT_T.
    Label: churn=1 if no purchase with invoice date in [LABEL_START, LABEL_END_INclusive] (by calendar day).
    """
    T = OBSERVATION_POINT_T
    lb_start = LOOKBACK_START
    momentum_start = T - pd.Timedelta(days=MOMENTUM_DAYS)

    df = df.copy()
    df["inv_day"] = df["InvoiceDate"].dt.normalize()

    look = df.loc[(df["inv_day"] >= _date(lb_start)) & (df["inv_day"] < _date(T))].copy()
    label = df.loc[
        (df["inv_day"] >= _date(LABEL_START))
        & (df["inv_day"] <= _date(LABEL_END_INCLUSIVE))
    ].copy()

    eligible = look.groupby("CustomerID", as_index=False).size()
    eligible = eligible.rename(columns={"size": "n_rows_lookback"})
    eligible_ids = set(eligible["CustomerID"].tolist())

    label_customers = set(label["CustomerID"].unique())
    y_churn = pd.Series({cid: 0 if cid in label_customers else 1 for cid in eligible_ids})
    y_churn.name = "y_churn"

    spend = look.groupby("CustomerID")["LineTotal"].sum().rename("monetary_total")
    inv = (
        look.groupby("CustomerID")["InvoiceNo"]
        .nunique()
        .rename("frequency_invoices")
    )
    sku_breadth = (
        look.groupby("CustomerID")["StockCode"].nunique().rename("sku_breadth")
    )

    last_day = look.groupby("CustomerID")["inv_day"].max().rename("last_purchase_day")
    recency_days = ((T.normalize() - last_day).dt.days).rename("recency_days")

    spend_last30 = (
        look.loc[look["inv_day"] >= _date(momentum_start)]
        .groupby("CustomerID")["LineTotal"]
        .sum()
        .rename("spend_last_30d")
    )

    lookback_days = max(int((T - lb_start).days), 1)
    uniform_rate = spend / lookback_days
    expected_30 = uniform_rate * MOMENTUM_DAYS
    monetary_velocity = spend_last30.reindex(spend.index).fillna(0.0) / (
        expected_30.replace(0, np.nan) + 1e-9
    )
    monetary_velocity = monetary_velocity.rename("monetary_velocity")

    agg = look.groupby("CustomerID", as_index=False).agg(
        _lt_sum=("LineTotal", "sum"),
        _qty_sum=("Quantity", "sum"),
    )
    agg["avg_unit_price"] = agg["_lt_sum"] / agg["_qty_sum"].replace(0, np.nan)
    avg_unit_price = agg.set_index("CustomerID")["avg_unit_price"]

    stats_rows: list[dict] = []
    for cid, g in look.groupby("CustomerID"):
        inv_days = (
            g.sort_values("InvoiceDate")
            .groupby("InvoiceNo", as_index=False)["InvoiceDate"]
            .min()
            .assign(inv_day=lambda x: x["InvoiceDate"].dt.normalize())
            .sort_values("inv_day")["inv_day"]
        )
        if len(inv_days) < 2:
            stats_rows.append(
                {
                    "CustomerID": cid,
                    "mean_gap": np.nan,
                    "std_gap": np.nan,
                    "n_order_days": int(len(inv_days)),
                }
            )
            continue
        gaps = inv_days.diff().dt.days.dropna()
        if gaps.empty:
            stats_rows.append(
                {
                    "CustomerID": cid,
                    "mean_gap": np.nan,
                    "std_gap": np.nan,
                    "n_order_days": int(len(inv_days)),
                }
            )
            continue
        std_gap = float(gaps.std(ddof=0)) if len(gaps) > 1 else 0.0
        stats_rows.append(
            {
                "CustomerID": cid,
                "mean_gap": float(gaps.mean()),
                "std_gap": std_gap,
                "n_order_days": int(len(inv_days)),
            }
        )
    order_stats = pd.DataFrame(stats_rows).set_index("CustomerID")

    feat = (
        pd.concat(
            [
                spend,
                inv,
                sku_breadth,
                last_day,
                recency_days,
                spend_last30.reindex(spend.index).fillna(0.0),
                monetary_velocity,
                avg_unit_price,
                order_stats,
            ],
            axis=1,
        )
        .join(y_churn, how="inner")
        .reset_index()
    )

    feat["aov"] = feat["monetary_total"] / feat["frequency_invoices"].replace(0, np.nan)
    feat["is_one_time_buyer"] = (feat["frequency_invoices"] == 1).astype(int)

    sentinel = float(lookback_days)
    mask_one = feat["is_one_time_buyer"] == 1
    feat.loc[mask_one, "std_gap"] = sentinel
    feat.loc[mask_one, "mean_gap"] = np.nan

    gaps_for_median = feat.loc[feat["is_one_time_buyer"] == 0, "mean_gap"].values
    global_median_gap = float(np.nanmedian(gaps_for_median))
    if not np.isfinite(global_median_gap):
        global_median_gap = 30.0
    feat["mean_gap_filled"] = feat["mean_gap"].fillna(global_median_gap)
    feat["baseline_threshold_gap"] = feat["mean_gap_filled"].clip(
        lower=BASELINE_GAP_FLOOR_DAYS, upper=BASELINE_GAP_CAP_DAYS
    )
    feat["baseline_high_risk"] = (
        feat["recency_days"] > 2 * feat["baseline_threshold_gap"]
    ).astype(int)

    feat["label_observable"] = 1

    return feat
