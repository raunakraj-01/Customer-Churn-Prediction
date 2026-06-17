"""
feature_engineer.py
-------------------
Automated feature engineering module for the Churn Prediction System.
Creates derived features, bins, and interaction terms to improve model performance.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BRAND_COLORS = {
    "primary": "#6C63FF",
    "secondary": "#FF6584",
    "accent": "#43D9AD",
    "warning": "#FFB347",
    "cyan": "#00F0FF",
    "bg": "#0F1117",
    "surface": "#1A1D27",
    "text": "#E8EAF6",
}


def _base_layout(title: str) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=16, color=BRAND_COLORS["text"])),
        paper_bgcolor=BRAND_COLORS["surface"],
        plot_bgcolor=BRAND_COLORS["surface"],
        font=dict(color=BRAND_COLORS["text"]),
        margin=dict(l=40, r=20, t=50, b=40),
    )


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_RECIPES = {
    "AvgMonthlySpend": {
        "description": "Average monthly spending = TotalCharges / tenure",
        "requires": ["TotalCharges", "tenure"],
        "category": "Financial",
    },
    "TenureBin": {
        "description": "Tenure grouped into New (≤12), Mid (13–36), Loyal (37–60), Veteran (60+)",
        "requires": ["tenure"],
        "category": "Behavioral",
    },
    "IsNewCustomer": {
        "description": "Binary flag: tenure ≤ 6 months",
        "requires": ["tenure"],
        "category": "Behavioral",
    },
    "HasPremiumServices": {
        "description": "Count of premium add-ons (OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies)",
        "requires": [],  # dynamically checked
        "category": "Service",
    },
    "ContractRiskScore": {
        "description": "Risk multiplier based on contract type (Month-to-month=3, One year=2, Two year=1)",
        "requires": ["Contract"],
        "category": "Risk",
    },
    "ChargesPerService": {
        "description": "MonthlyCharges divided by number of active services",
        "requires": ["MonthlyCharges"],
        "category": "Financial",
    },
    "MonthlyChargeRatio": {
        "description": "MonthlyCharges / max(MonthlyCharges) — normalized spend level",
        "requires": ["MonthlyCharges"],
        "category": "Financial",
    },
    "TenureChargesInteraction": {
        "description": "tenure × MonthlyCharges — interaction capturing long-term high spenders",
        "requires": ["tenure", "MonthlyCharges"],
        "category": "Interaction",
    },
}

PREMIUM_SERVICE_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def get_available_features(df: pd.DataFrame) -> dict:
    """Return only the features that can be created from available columns."""
    available = {}
    cols_lower = {c.lower(): c for c in df.columns}

    for feat_name, recipe in FEATURE_RECIPES.items():
        required = recipe["requires"]
        if not required:
            # Special handling for HasPremiumServices
            if feat_name == "HasPremiumServices":
                if any(c in df.columns for c in PREMIUM_SERVICE_COLS):
                    available[feat_name] = recipe
            elif feat_name == "ChargesPerService":
                if "MonthlyCharges" in df.columns:
                    available[feat_name] = recipe
            else:
                available[feat_name] = recipe
        elif all(r in df.columns for r in required):
            available[feat_name] = recipe

    return available


def engineer_features(df: pd.DataFrame, selected_features: list) -> pd.DataFrame:
    """
    Apply selected feature engineering transformations to the DataFrame.
    Returns a new DataFrame with the engineered columns added.
    """
    df = df.copy()

    for feat in selected_features:
        if feat == "AvgMonthlySpend":
            tenure = pd.to_numeric(df["tenure"], errors="coerce").fillna(1)
            total = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
            df["AvgMonthlySpend"] = np.where(tenure > 0, total / tenure, 0)
            df["AvgMonthlySpend"] = df["AvgMonthlySpend"].round(2)

        elif feat == "TenureBin":
            tenure = pd.to_numeric(df["tenure"], errors="coerce").fillna(0)
            df["TenureBin"] = pd.cut(
                tenure,
                bins=[-1, 12, 36, 60, 999],
                labels=["New", "Mid", "Loyal", "Veteran"],
            )

        elif feat == "IsNewCustomer":
            tenure = pd.to_numeric(df["tenure"], errors="coerce").fillna(0)
            df["IsNewCustomer"] = (tenure <= 6).astype(str).map({
                "True": "Yes", "False": "No"
            })

        elif feat == "HasPremiumServices":
            count = pd.Series(0, index=df.index)
            for col in PREMIUM_SERVICE_COLS:
                if col in df.columns:
                    count += (df[col].astype(str).str.lower() == "yes").astype(int)
            df["HasPremiumServices"] = count

        elif feat == "ContractRiskScore":
            contract_map = {
                "Month-to-month": 3,
                "One year": 2,
                "Two year": 1,
            }
            df["ContractRiskScore"] = (
                df["Contract"].astype(str).map(contract_map).fillna(2).astype(int)
            )

        elif feat == "ChargesPerService":
            monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0)
            # Count active services
            service_count = pd.Series(1, index=df.index)  # base phone
            for col in PREMIUM_SERVICE_COLS + ["InternetService", "PhoneService"]:
                if col in df.columns:
                    service_count += (df[col].astype(str).str.lower().isin(
                        ["yes", "fiber optic", "dsl"]
                    )).astype(int)
            df["ChargesPerService"] = np.where(
                service_count > 0, monthly / service_count, 0
            ).round(2)

        elif feat == "MonthlyChargeRatio":
            monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0)
            max_charge = monthly.max() if monthly.max() > 0 else 1
            df["MonthlyChargeRatio"] = (monthly / max_charge).round(4)

        elif feat == "TenureChargesInteraction":
            tenure = pd.to_numeric(df["tenure"], errors="coerce").fillna(0)
            monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0)
            df["TenureChargesInteraction"] = (tenure * monthly).round(2)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_new_feature_distributions(
    df: pd.DataFrame, new_features: list, target_col: str
) -> go.Figure:
    """Histogram grid of newly created features, colored by churn."""
    churn_colors = ["#43D9AD", "#FF6584"]
    n_feats = len(new_features)
    if n_feats == 0:
        return go.Figure()

    n_cols = min(3, n_feats)
    n_rows = int(np.ceil(n_feats / n_cols))

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=new_features,
    )

    # Encode target for coloring
    df_plot = df.copy()
    if pd.api.types.is_numeric_dtype(df_plot[target_col]):
        df_plot["_target"] = df_plot[target_col].astype(int)
    else:
        df_plot["_target"] = (df_plot[target_col].astype(str).str.lower() == "yes").astype(int)

    for idx, feat in enumerate(new_features):
        if feat not in df_plot.columns:
            continue
        row = idx // n_cols + 1
        col = idx % n_cols + 1

        feat_data = pd.to_numeric(df_plot[feat], errors="coerce")
        if feat_data.isna().all():
            continue

        for label in [0, 1]:
            subset = feat_data[df_plot["_target"] == label].dropna()
            fig.add_trace(
                go.Histogram(
                    x=subset,
                    name=f"{'Churn' if label else 'No Churn'}",
                    marker_color=churn_colors[label],
                    opacity=0.75,
                    showlegend=(idx == 0),
                ),
                row=row, col=col,
            )

    fig.update_layout(
        **_base_layout("Engineered Feature Distributions by Churn"),
        barmode="overlay",
        height=300 * n_rows,
    )
    return fig


def plot_feature_comparison_table(
    df_before: pd.DataFrame, df_after: pd.DataFrame, new_features: list
) -> pd.DataFrame:
    """Summary stats for new features."""
    rows = []
    for feat in new_features:
        if feat in df_after.columns:
            col = pd.to_numeric(df_after[feat], errors="coerce")
            rows.append({
                "Feature": feat,
                "Category": FEATURE_RECIPES.get(feat, {}).get("category", "—"),
                "Type": str(df_after[feat].dtype),
                "Mean": col.mean() if not col.isna().all() else np.nan,
                "Std": col.std() if not col.isna().all() else np.nan,
                "Min": col.min() if not col.isna().all() else np.nan,
                "Max": col.max() if not col.isna().all() else np.nan,
                "Nulls": int(df_after[feat].isna().sum()),
            })
    return pd.DataFrame(rows)
