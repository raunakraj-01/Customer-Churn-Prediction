"""
clv.py
------
Customer Lifetime Value (CLV) estimation and Revenue Impact analysis.
Computes estimated CLV per customer, aggregates revenue at risk,
and generates Plotly charts for the Revenue Impact dashboard.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Brand palette (same as eda.py) ───────────────────────────────────────────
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

RISK_COLORS = {
    "High": "#FF6584",
    "Medium": "#FFB347",
    "Low": "#43D9AD",
}


def _base_layout(title: str) -> dict:
    """Shared Plotly layout matching the rest of ChurnShield."""
    return dict(
        title=dict(text=title, font=dict(size=16, color=BRAND_COLORS["text"])),
        paper_bgcolor=BRAND_COLORS["surface"],
        plot_bgcolor=BRAND_COLORS["surface"],
        font=dict(color=BRAND_COLORS["text"]),
        margin=dict(l=40, r=20, t=50, b=40),
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLV CALCULATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_clv(
    df: pd.DataFrame,
    monthly_col: str = "MonthlyCharges",
    tenure_col: str = "tenure",
    total_col: str = "TotalCharges",
    avg_lifespan_months: int = 60,
) -> pd.DataFrame:
    """
    Estimate Customer Lifetime Value for each row.

    CLV formula variants used:
        - Historical CLV  = MonthlyCharges × tenure  (what the customer already spent)
        - Projected CLV   = MonthlyCharges × avg_lifespan_months  (full projected value)
        - Remaining CLV   = MonthlyCharges × max(0, avg_lifespan_months - tenure)

    Falls back gracefully when columns are missing.
    """
    df = df.copy()

    has_monthly = monthly_col in df.columns
    has_tenure = tenure_col in df.columns
    has_total = total_col in df.columns

    # ── Historical CLV ──
    if has_total:
        df["HistoricalCLV"] = pd.to_numeric(df[total_col], errors="coerce").fillna(0)
    elif has_monthly and has_tenure:
        df["HistoricalCLV"] = (
            pd.to_numeric(df[monthly_col], errors="coerce").fillna(0)
            * pd.to_numeric(df[tenure_col], errors="coerce").fillna(0)
        )
    else:
        df["HistoricalCLV"] = 0.0

    # ── Projected CLV ──
    if has_monthly:
        monthly = pd.to_numeric(df[monthly_col], errors="coerce").fillna(0)
        df["ProjectedCLV"] = monthly * avg_lifespan_months
    else:
        df["ProjectedCLV"] = df["HistoricalCLV"]

    # ── Remaining CLV ──
    if has_monthly and has_tenure:
        tenure = pd.to_numeric(df[tenure_col], errors="coerce").fillna(0)
        remaining_months = np.maximum(avg_lifespan_months - tenure, 0)
        df["RemainingCLV"] = monthly * remaining_months
    else:
        df["RemainingCLV"] = df["ProjectedCLV"] - df["HistoricalCLV"]

    return df


def compute_revenue_at_risk(df: pd.DataFrame) -> dict:
    """
    Aggregate revenue-at-risk metrics from a DataFrame that already has
    ChurnProbability, RiskTier, and CLV columns.
    """
    if "ChurnProbability" not in df.columns or "RemainingCLV" not in df.columns:
        return {}

    # Expected revenue loss = churn_prob × remaining CLV
    df = df.copy()
    df["ExpectedLoss"] = df["ChurnProbability"] * df["RemainingCLV"]

    total_remaining = df["RemainingCLV"].sum()
    total_expected_loss = df["ExpectedLoss"].sum()
    total_historical = df["HistoricalCLV"].sum() if "HistoricalCLV" in df.columns else 0

    risk_breakdown = {}
    for tier in ["High", "Medium", "Low"]:
        mask = df["RiskTier"] == tier
        risk_breakdown[tier] = {
            "count": int(mask.sum()),
            "remaining_clv": float(df.loc[mask, "RemainingCLV"].sum()),
            "expected_loss": float(df.loc[mask, "ExpectedLoss"].sum()),
            "avg_probability": float(df.loc[mask, "ChurnProbability"].mean()) if mask.any() else 0.0,
        }

    return {
        "total_customers": len(df),
        "total_historical_revenue": float(total_historical),
        "total_remaining_clv": float(total_remaining),
        "total_expected_loss": float(total_expected_loss),
        "pct_at_risk": float(total_expected_loss / total_remaining * 100) if total_remaining > 0 else 0,
        "risk_breakdown": risk_breakdown,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY CHARTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_revenue_at_risk_gauge(metrics: dict) -> go.Figure:
    """Gauge chart showing percentage of total CLV at risk."""
    pct = metrics.get("pct_at_risk", 0)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=pct,
            number={"suffix": "%", "font": {"size": 42, "color": BRAND_COLORS["text"]}},
            title={"text": "Revenue at Risk", "font": {"size": 16, "color": BRAND_COLORS["text"]}},
            gauge={
                "axis": {"range": [0, 100], "tickfont": {"color": BRAND_COLORS["text"]}},
                "bar": {"color": BRAND_COLORS["secondary"]},
                "bgcolor": "rgba(255,255,255,0.05)",
                "bordercolor": "rgba(255,255,255,0.1)",
                "steps": [
                    {"range": [0, 25], "color": "rgba(67,217,173,0.15)"},
                    {"range": [25, 50], "color": "rgba(255,179,71,0.15)"},
                    {"range": [50, 100], "color": "rgba(255,101,132,0.15)"},
                ],
                "threshold": {
                    "line": {"color": "#FF6584", "width": 3},
                    "thickness": 0.8,
                    "value": pct,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor=BRAND_COLORS["surface"],
        plot_bgcolor=BRAND_COLORS["surface"],
        font=dict(color=BRAND_COLORS["text"]),
        height=300,
        margin=dict(l=30, r=30, t=60, b=20),
    )
    return fig


def plot_risk_tier_revenue(metrics: dict) -> go.Figure:
    """Stacked / grouped bar showing revenue breakdown by risk tier."""
    breakdown = metrics.get("risk_breakdown", {})
    tiers = ["High", "Medium", "Low"]
    remaining = [breakdown.get(t, {}).get("remaining_clv", 0) for t in tiers]
    expected_loss = [breakdown.get(t, {}).get("expected_loss", 0) for t in tiers]
    colors = [RISK_COLORS[t] for t in tiers]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Expected Loss",
        x=tiers, y=expected_loss,
        marker_color=[RISK_COLORS[t] for t in tiers],
        text=[f"${v:,.0f}" for v in expected_loss],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Remaining CLV",
        x=tiers, y=remaining,
        marker_color=["rgba(108,99,255,0.5)"] * 3,
        text=[f"${v:,.0f}" for v in remaining],
        textposition="outside",
    ))
    fig.update_layout(
        **_base_layout("Revenue by Risk Tier"),
        barmode="group",
        height=400,
        legend=dict(font=dict(color=BRAND_COLORS["text"])),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    return fig


def plot_clv_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram of Remaining CLV colored by Risk Tier."""
    fig = go.Figure()
    for tier in ["High", "Medium", "Low"]:
        subset = df[df["RiskTier"] == tier]
        if len(subset) == 0:
            continue
        fig.add_trace(go.Histogram(
            x=subset["RemainingCLV"],
            name=f"{tier} Risk",
            marker_color=RISK_COLORS[tier],
            opacity=0.75,
        ))
    fig.update_layout(
        **_base_layout("CLV Distribution by Risk Tier"),
        barmode="overlay",
        xaxis_title="Remaining CLV ($)",
        yaxis_title="Customer Count",
        height=400,
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    return fig


def plot_clv_vs_churn_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter plot: Churn Probability vs Remaining CLV, sized by Monthly Charges."""
    size_col = None
    for candidate in ["MonthlyCharges", "monthlycharges"]:
        if candidate in df.columns:
            size_col = candidate
            break

    fig = go.Figure()
    for tier in ["High", "Medium", "Low"]:
        subset = df[df["RiskTier"] == tier]
        if len(subset) == 0:
            continue
        marker_dict = dict(
            color=RISK_COLORS[tier],
            opacity=0.7,
            line=dict(width=0.5, color="rgba(255,255,255,0.2)"),
        )
        if size_col and size_col in subset.columns:
            sizes = pd.to_numeric(subset[size_col], errors="coerce").fillna(20)
            marker_dict["size"] = np.clip(sizes / sizes.max() * 25, 5, 30)

        fig.add_trace(go.Scatter(
            x=subset["ChurnProbability"],
            y=subset["RemainingCLV"],
            mode="markers",
            name=f"{tier} Risk",
            marker=marker_dict,
            hovertemplate=(
                "Churn Prob: %{x:.1%}<br>"
                "Remaining CLV: $%{y:,.0f}<br>"
                "<extra></extra>"
            ),
        ))

    fig.update_layout(
        **_base_layout("Churn Probability vs Remaining CLV"),
        xaxis_title="Churn Probability",
        yaxis_title="Remaining CLV ($)",
        height=450,
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickformat=".0%"),
    )
    return fig


def plot_top_at_risk_customers(df: pd.DataFrame, n: int = 15) -> go.Figure:
    """Horizontal bar chart of the top-N customers by expected revenue loss."""
    df = df.copy()
    df["ExpectedLoss"] = df["ChurnProbability"] * df["RemainingCLV"]
    top = df.nlargest(n, "ExpectedLoss").reset_index()

    # Create a label for each customer
    if "customerID" in top.columns:
        labels = top["customerID"].astype(str)
    else:
        labels = [f"Customer #{i}" for i in top["index"]]

    colors = [RISK_COLORS.get(t, BRAND_COLORS["primary"]) for t in top["RiskTier"]]

    fig = go.Figure(go.Bar(
        y=labels,
        x=top["ExpectedLoss"],
        orientation="h",
        marker_color=colors,
        text=[f"${v:,.0f}" for v in top["ExpectedLoss"]],
        textposition="outside",
        hovertemplate=(
            "Customer: %{y}<br>"
            "Expected Loss: $%{x:,.0f}<br>"
            "<extra></extra>"
        ),
    ))
    fig.update_layout(
        **_base_layout(f"Top {n} Customers by Expected Revenue Loss"),
        height=max(350, n * 35),
        xaxis_title="Expected Revenue Loss ($)",
        yaxis=dict(autorange="reversed"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    return fig


def plot_monthly_charges_by_risk(df: pd.DataFrame) -> go.Figure:
    """Box plot of MonthlyCharges split by risk tier."""
    monthly_col = None
    for candidate in ["MonthlyCharges", "monthlycharges"]:
        if candidate in df.columns:
            monthly_col = candidate
            break

    if monthly_col is None:
        fig = go.Figure()
        fig.update_layout(**_base_layout("Monthly Charges by Risk Tier (data unavailable)"))
        return fig

    fig = go.Figure()
    for tier in ["Low", "Medium", "High"]:
        subset = df[df["RiskTier"] == tier]
        if len(subset) == 0:
            continue
        fig.add_trace(go.Box(
            y=pd.to_numeric(subset[monthly_col], errors="coerce"),
            name=f"{tier} Risk",
            marker_color=RISK_COLORS[tier],
            boxmean="sd",
        ))
    fig.update_layout(
        **_base_layout("Monthly Charges by Risk Tier"),
        height=400,
        yaxis_title="Monthly Charges ($)",
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    return fig
