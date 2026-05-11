from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

from .config import DATA_RAW, RETAIL_FILENAME, RETAIL_XLSX_URL

ZIP_FALLBACK_URL = "https://cdn.uci-ics-mlr-prod.aws.uci.edu/static/public/352/online+retail.zip"


def ensure_raw_dataset(path: Path | None = None) -> Path:
    path = path or (DATA_RAW / RETAIL_FILENAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    last_err: BaseException | None = None
    try:
        resp = requests.get(RETAIL_XLSX_URL, timeout=120)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        return path
    except requests.RequestException as exc:
        last_err = exc
    zresp = requests.get(ZIP_FALLBACK_URL, timeout=180)
    try:
        zresp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not download Online Retail from UCI (xlsx or zip). "
            "Place 'Online Retail.xlsx' under data/raw/ manually."
        ) from (last_err or exc)
    with zipfile.ZipFile(io.BytesIO(zresp.content)) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".xlsx")]
        if not members:
            raise RuntimeError("Downloaded UCI zip did not contain an .xlsx file.")
        path.write_bytes(zf.read(members[0]))
    return path


def load_online_retail(path: Path | None = None) -> pd.DataFrame:
    path = ensure_raw_dataset(path)
    df = pd.read_excel(path, engine="openpyxl")
    df.columns = [c.strip() for c in df.columns]
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.dropna(subset=["CustomerID"])
    out["CustomerID"] = out["CustomerID"].astype(int)
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], errors="coerce")
    out = out.dropna(subset=["InvoiceDate"])
    out = out.loc[out["Quantity"] > 0]
    out["LineTotal"] = out["Quantity"].astype(float) * out["UnitPrice"].astype(float)
    out = out.drop_duplicates(
        subset=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "CustomerID"],
        keep="first",
    )
    return out
