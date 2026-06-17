"""
stats_tests.py
--------------
Statistical hypothesis testing module for the Churn Prediction System.
Performs Chi-Square tests for categorical features and
t-tests / Mann-Whitney U tests for numerical features to assess
feature significance before model training.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.stats import chi2_contingency, ttest_ind, mannwhitneyu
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
# STATISTICAL TESTS
# ─────────────────────────────────────────────────────────────────────────────

def chi_square_tests(
    df: pd.DataFrame, target_col: str, alpha: float = 0.05
) -> pd.DataFrame:
    """
    Perform Chi-Square test of independence for each categorical feature
    against the target variable.

    Returns a DataFrame with: Feature, ChiSquare, PValue, DegreesOfFreedom,
                               CramersV, Significant
    """
    cat_cols = [
        c for c in df.select_dtypes(include=["object", "category"]).columns
        if c != target_col
    ]

    results = []
    for col in cat_cols:
        try:
            contingency = pd.crosstab(df[col], df[target_col])
            chi2, p_value, dof, expected = chi2_contingency(contingency)

            # Cramér's V for effect size
            n = contingency.sum().sum()
            k = min(contingency.shape) - 1
            cramers_v = np.sqrt(chi2 / (n * k)) if k > 0 and n > 0 else 0

            results.append({
                "Feature": col,
                "Chi-Square": round(chi2, 2),
                "P-Value": p_value,
                "Degrees of Freedom": dof,
                "Cramér's V": round(cramers_v, 4),
                "Effect Size": (
                    "Large" if cramers_v > 0.5
                    else "Medium" if cramers_v > 0.3
                    else "Small" if cramers_v > 0.1
                    else "Negligible"
                ),
                "Significant": "✅ Yes" if p_value < alpha else "❌ No",
            })
        except Exception:
            continue

    return pd.DataFrame(results).sort_values("P-Value")


def numerical_tests(
    df: pd.DataFrame, target_col: str, alpha: float = 0.05
) -> pd.DataFrame:
    """
    Perform two-sample t-test and Mann-Whitney U test for each numerical
    feature, comparing the churn vs non-churn groups.

    Returns a DataFrame with: Feature, T-Statistic, T-PValue, U-Statistic,
                               U-PValue, MeanChurn, MeanNoChurn, Significant
    """
    # Encode target if needed
    df = df.copy()
    if pd.api.types.is_numeric_dtype(df[target_col]):
        target_binary = df[target_col].astype(int)
    else:
        target_binary = (df[target_col].astype(str).str.lower() == "yes").astype(int)

    num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c != target_col
    ]

    results = []
    for col in num_cols:
        try:
            churn_vals = pd.to_numeric(
                df.loc[target_binary == 1, col], errors="coerce"
            ).dropna()
            no_churn_vals = pd.to_numeric(
                df.loc[target_binary == 0, col], errors="coerce"
            ).dropna()

            if len(churn_vals) < 2 or len(no_churn_vals) < 2:
                continue

            # Two-sample t-test (Welch's)
            t_stat, t_pval = ttest_ind(
                churn_vals, no_churn_vals, equal_var=False
            )

            # Mann-Whitney U (non-parametric alternative)
            u_stat, u_pval = mannwhitneyu(
                churn_vals, no_churn_vals, alternative="two-sided"
            )

            # Cohen's d effect size
            pooled_std = np.sqrt(
                (churn_vals.std() ** 2 + no_churn_vals.std() ** 2) / 2
            )
            cohens_d = abs(
                churn_vals.mean() - no_churn_vals.mean()
            ) / pooled_std if pooled_std > 0 else 0

            results.append({
                "Feature": col,
                "Mean (Churn)": round(churn_vals.mean(), 2),
                "Mean (No Churn)": round(no_churn_vals.mean(), 2),
                "T-Statistic": round(t_stat, 3),
                "T-Test P-Value": t_pval,
                "U-Statistic": round(u_stat, 1),
                "Mann-Whitney P-Value": u_pval,
                "Cohen's d": round(cohens_d, 3),
                "Effect Size": (
                    "Large" if cohens_d > 0.8
                    else "Medium" if cohens_d > 0.5
                    else "Small" if cohens_d > 0.2
                    else "Negligible"
                ),
                "Significant": "✅ Yes" if min(t_pval, u_pval) < alpha else "❌ No",
            })
        except Exception:
            continue

    return pd.DataFrame(results).sort_values("T-Test P-Value")


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_significance_chart(
    chi_df: pd.DataFrame, num_df: pd.DataFrame, alpha: float = 0.05
) -> go.Figure:
    """
    Horizontal bar chart of -log10(p-value) for all features.
    Features above the significance threshold are highlighted.
    """
    rows = []

    if not chi_df.empty:
        for _, r in chi_df.iterrows():
            rows.append({
                "Feature": r["Feature"],
                "P-Value": r["P-Value"],
                "Type": "Categorical (χ²)",
            })

    if not num_df.empty:
        for _, r in num_df.iterrows():
            rows.append({
                "Feature": r["Feature"],
                "P-Value": r["T-Test P-Value"],
                "Type": "Numerical (t-test)",
            })

    if not rows:
        fig = go.Figure()
        fig.update_layout(**_base_layout("No features to display"))
        return fig

    plot_df = pd.DataFrame(rows)
    plot_df["-log10(p)"] = -np.log10(plot_df["P-Value"].clip(lower=1e-300))
    plot_df = plot_df.sort_values("-log10(p)", ascending=True)

    threshold = -np.log10(alpha)

    colors = [
        BRAND_COLORS["accent"] if v > threshold else BRAND_COLORS["secondary"]
        for v in plot_df["-log10(p)"]
    ]

    fig = go.Figure(go.Bar(
        y=plot_df["Feature"],
        x=plot_df["-log10(p)"],
        orientation="h",
        marker_color=colors,
        text=[f"p={p:.2e}" for p in plot_df["P-Value"]],
        textposition="outside",
        hovertemplate=(
            "Feature: %{y}<br>"
            "-log10(p): %{x:.2f}<br>"
            "<extra></extra>"
        ),
    ))

    # Significance threshold line
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=BRAND_COLORS["warning"],
        annotation_text=f"α = {alpha}",
        annotation_font_color=BRAND_COLORS["warning"],
    )

    fig.update_layout(
        **_base_layout("Feature Significance — Hypothesis Tests"),
        xaxis_title="-log₁₀(p-value)  →  Higher = More Significant",
        height=max(400, len(rows) * 30),
        yaxis=dict(tickfont=dict(size=11)),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    return fig


def plot_effect_sizes(
    chi_df: pd.DataFrame, num_df: pd.DataFrame
) -> go.Figure:
    """Bar chart of effect sizes (Cramér's V for categoricals, Cohen's d for numericals)."""
    rows = []

    if not chi_df.empty:
        for _, r in chi_df.iterrows():
            rows.append({
                "Feature": r["Feature"],
                "Effect": r["Cramér's V"],
                "Type": "Cramér's V",
                "Size": r["Effect Size"],
            })

    if not num_df.empty:
        for _, r in num_df.iterrows():
            rows.append({
                "Feature": r["Feature"],
                "Effect": r["Cohen's d"],
                "Type": "Cohen's d",
                "Size": r["Effect Size"],
            })

    if not rows:
        fig = go.Figure()
        fig.update_layout(**_base_layout("No effect sizes to display"))
        return fig

    plot_df = pd.DataFrame(rows).sort_values("Effect", ascending=True)

    color_map = {
        "Large": BRAND_COLORS["secondary"],
        "Medium": BRAND_COLORS["warning"],
        "Small": BRAND_COLORS["primary"],
        "Negligible": "rgba(255,255,255,0.15)",
    }
    colors = [color_map.get(s, BRAND_COLORS["primary"]) for s in plot_df["Size"]]

    fig = go.Figure(go.Bar(
        y=plot_df["Feature"],
        x=plot_df["Effect"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:.3f} ({s})" for v, s in zip(plot_df["Effect"], plot_df["Size"])],
        textposition="outside",
    ))

    # Threshold lines
    fig.add_vline(x=0.1, line_dash="dot", line_color="rgba(255,255,255,0.2)",
                  annotation_text="Small", annotation_font_color="rgba(255,255,255,0.4)")
    fig.add_vline(x=0.3, line_dash="dot", line_color="rgba(255,255,255,0.2)",
                  annotation_text="Medium", annotation_font_color="rgba(255,255,255,0.4)")
    fig.add_vline(x=0.5, line_dash="dot", line_color="rgba(255,255,255,0.2)",
                  annotation_text="Large", annotation_font_color="rgba(255,255,255,0.4)")

    fig.update_layout(
        **_base_layout("Feature Effect Sizes on Churn"),
        xaxis_title="Effect Size (Cramér's V / Cohen's d)",
        height=max(400, len(rows) * 30),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    return fig
