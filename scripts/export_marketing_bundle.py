from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS, DATA_PROC
from src.marketing_bundle import export_marketing_bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export R×F RFM quintile heatmap + SHAP drivers for PPT / Excel paste."
    )
    parser.add_argument(
        "--customer-csv",
        type=Path,
        default=DATA_PROC / "customer_snapshot.csv",
        help="Customer-level snapshot (from run_pipeline).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ARTIFACTS / "xgboost_churn.json",
        help="Trained XGBoost JSON model.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ARTIFACTS,
        help="Output directory for CSV + XLSX.",
    )
    parser.add_argument(
        "--stem",
        type=str,
        default="marketing_rfm_rf_heatmap",
        help="Base filename without extension.",
    )
    args = parser.parse_args()

    if not args.customer_csv.exists():
        raise SystemExit(
            f"Missing {args.customer_csv}. Run `python scripts/run_pipeline.py` first."
        )
    if not args.model.exists():
        raise SystemExit(f"Missing {args.model}. Run `python scripts/run_pipeline.py` first.")

    csv_path, xlsx_path = export_marketing_bundle(
        args.customer_csv,
        args.model,
        args.out_dir,
        stem=args.stem,
    )
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {xlsx_path}")


if __name__ == "__main__":
    main()
