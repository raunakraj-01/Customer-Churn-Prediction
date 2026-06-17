"""
eda.py
------
Automated Exploratory Data Analysis module.
Generates interactive Plotly figures for the Streamlit dashboard.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


BRAND_COLORS = {
    "primary": "#6C63FF",
    "secondary": "#FF6584",
    "accent": "#43D9AD",
    "warning": "#FFB347",
    "bg": "#0F1117",
    "surface": "#1A1D27",
    "text": "#E8EAF6",
}

CHURN_PALETTE = ["#43D9AD", "#FF6584"]  # No Churn, Churn


def _base_layout(title: str) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=16, color=BRAND_COLORS["text"])),
        paper_bgcolor=BRAND_COLORS["surface"],
        plot_bgcolor=BRAND_COLORS["surface"],
        font=dict(color=BRAND_COLORS["text"]),
        margin=dict(l=40, r=20, t=50, b=40),
    )


def plot_churn_distribution(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Pie + bar showing churn class distribution."""
    counts = df[target_col].value_counts()
    labels = counts.index.astype(str).tolist()
    values = counts.values.tolist()

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "pie"}, {"type": "bar"}]],
        subplot_titles=["Class Balance", "Count"],
    )

    fig.add_trace(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.55,
            marker=dict(colors=CHURN_PALETTE),
            textinfo="percent+label",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=CHURN_PALETTE),
            text=values,
            textposition="outside",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(**_base_layout("Churn Class Distribution"))
    return fig


def plot_numerical_histograms(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Grid of histograms for all numerical features, colored by churn."""
    num_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c != target_col
    ]
    if not num_cols:
        return go.Figure()

    n_cols = min(3, len(num_cols))
    n_rows = int(np.ceil(len(num_cols) / n_cols))

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=num_cols,
    )

    churn_labels = df[target_col].unique()
    for i, col in enumerate(num_cols):
        row = i // n_cols + 1
        col_pos = i % n_cols + 1
        for j, label in enumerate(sorted(churn_labels)):
            subset = df[df[target_col] == label][col].dropna()
            fig.add_trace(
                go.Histogram(
                    x=subset,
                    name=str(label),
                    marker_color=CHURN_PALETTE[j % 2],
                    opacity=0.75,
                    showlegend=(i == 0),
                ),
                row=row,
                col=col_pos,
            )

    fig.update_layout(
        **_base_layout("Numerical Feature Distributions by Churn"),
        barmode="overlay",
        height=280 * n_rows,
    )
    return fig


def plot_categorical_bars(df: pd.DataFrame, target_col: str) -> list:
    """Return a list of bar charts for each categorical feature."""
    cat_cols = [
        c
        for c in df.select_dtypes(include=["object", "category"]).columns
        if c != target_col
    ]
    figs = []
    for col in cat_cols:
        grouped = (
            df.groupby([col, target_col])
            .size()
            .reset_index(name="count")
        )
        grouped[target_col] = grouped[target_col].astype(str)
        fig = px.bar(
            grouped,
            x=col,
            y="count",
            color=target_col,
            barmode="group",
            title=f"{col} vs Churn",
            color_discrete_sequence=CHURN_PALETTE,
        )
        fig.update_layout(**_base_layout(f"{col} vs Churn"))
        figs.append((col, fig))
    return figs


def plot_correlation_heatmap(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Pearson correlation heatmap for numeric columns."""
    num_df = df.select_dtypes(include=[np.number])
    if target_col in num_df.columns:
        corr = num_df.corr()
    else:
        corr = num_df.corr()

    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.columns.tolist(),
            colorscale="RdBu",
            zmid=0,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
        )
    )
    fig.update_layout(**_base_layout("Feature Correlation Heatmap"), height=500)
    return fig


def plot_boxplots(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Box plots of numerical features split by churn — one subplot per feature."""
    num_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c != target_col
    ]
    if not num_cols:
        return go.Figure()

    n_cols = min(3, len(num_cols))
    n_rows = int(np.ceil(len(num_cols) / n_cols))

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=num_cols,
    )

    churn_labels = sorted(df[target_col].unique())
    for i, col in enumerate(num_cols):
        row = i // n_cols + 1
        col_pos = i % n_cols + 1
        for j, label in enumerate(churn_labels):
            subset = df[df[target_col] == label]
            fig.add_trace(
                go.Box(
                    y=subset[col],
                    name=str(label),
                    marker_color=CHURN_PALETTE[j % 2],
                    showlegend=(i == 0),
                    legendgroup=str(label),
                ),
                row=row, col=col_pos,
            )

    fig.update_layout(
        **_base_layout("Box Plots: Numeric Features by Churn"),
        height=320 * n_rows,
        boxmode="group",
    )
    return fig
