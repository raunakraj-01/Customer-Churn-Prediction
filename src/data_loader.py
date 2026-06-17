"""
data_loader.py
--------------
Handles dataset ingestion for the Churn Prediction System.
Supports CSV, Excel, and the IBM Telco dataset.
"""

import pandas as pd
import numpy as np
import os
from typing import Optional


IBM_TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def load_from_file(file_path: str) -> pd.DataFrame:
    """Load dataset from a CSV or Excel file path."""
    ext = os.path.splitext(file_path)[-1].lower()
    if ext == ".csv":
        df = pd.read_csv(file_path)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")
    return df


def load_from_upload(uploaded_file) -> pd.DataFrame:
    """Load dataset from a Streamlit UploadedFile object."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    elif name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file)
    else:
        raise ValueError(f"Unsupported file format: {name}")
    return df


def load_ibm_telco(save_path: str = "data/raw/telco_churn.csv") -> pd.DataFrame:
    """Download the IBM Telco dataset or read from cache."""
    if os.path.exists(save_path):
        df = pd.read_csv(save_path)
    else:
        df = pd.read_csv(IBM_TELCO_URL)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


def summarize_dataset(df: pd.DataFrame) -> dict:
    """Return a summary dict for display in the dashboard."""
    summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isnull().sum().sum()),
        "missing_pct": round(df.isnull().sum().sum() / df.size * 100, 2),
        "numeric_cols": list(df.select_dtypes(include=[np.number]).columns),
        "categorical_cols": list(df.select_dtypes(include=["object", "category"]).columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "shape": df.shape,
    }
    return summary


def detect_target_column(df: pd.DataFrame) -> Optional[str]:
    """Heuristically detect the churn target column."""
    candidates = ["Churn", "churn", "CHURN", "target", "label"]
    for col in candidates:
        if col in df.columns:
            return col
    return None
