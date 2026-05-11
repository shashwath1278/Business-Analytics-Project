from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from .train_eval import FEATURE_COLS


def explain_sample(
    model: xgb.XGBClassifier,
    X: pd.DataFrame,
    out_dir: Path,
    sample_size: int = 4000,
    seed: int = 42,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = min(sample_size, len(X))
    idx = rng.choice(X.index.values, size=n, replace=False)
    Xs = X.loc[idx, FEATURE_COLS].astype(float)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xs)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, Xs, show=False, plot_type="dot", max_display=20)
    path = out_dir / "shap_summary.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

    shap_vals = pd.DataFrame(sv, columns=FEATURE_COLS, index=Xs.index)
    shap_vals.to_csv(out_dir / "shap_values_sample.csv")
    return path
