"""
fairness.py
-----------
Responsible AI & Fairness Analysis module for the Churn Prediction System.
Computes demographic fairness metrics, disparate impact ratios, and
equalized odds checks across sensitive attributes (Gender, SeniorCitizen).
Generates Plotly charts consistent with the ChurnShield brand.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix,
)

# ── Brand palette ─────────────────────────────────────────────────────────────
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

GROUP_COLORS = ["#6C63FF", "#FF6584", "#43D9AD", "#FFB347", "#00F0FF"]


def _base_layout(title: str) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=16, color=BRAND_COLORS["text"])),
        paper_bgcolor=BRAND_COLORS["surface"],
        plot_bgcolor=BRAND_COLORS["surface"],
        font=dict(color=BRAND_COLORS["text"]),
        margin=dict(l=40, r=20, t=50, b=40),
    )


# ─────────────────────────────────────────────────────────────────────────────
# SENSITIVE ATTRIBUTE DETECTION
# ─────────────────────────────────────────────────────────────────────────────

SENSITIVE_CANDIDATES = {
    "Gender": {"type": "categorical"},
    "gender": {"type": "categorical"},
    "SeniorCitizen": {"type": "binary"},
    "Age": {"type": "numerical"},
}


def detect_sensitive_attributes(df: pd.DataFrame) -> list:
    """Detect which sensitive/protected attributes exist in the dataset."""
    found = []
    for col in df.columns:
        if col in SENSITIVE_CANDIDATES:
            found.append(col)
    return found


def _prepare_groups(df: pd.DataFrame, attr: str) -> pd.Series:
    """Convert a sensitive attribute into group labels."""
    if attr == "SeniorCitizen":
        # Could be 0/1 or Yes/No
        vals = df[attr].astype(str).str.lower()
        return vals.map(
            lambda v: "Senior" if v in ("1", "yes", "true") else "Non-Senior"
        )
    elif attr == "Age":
        ages = pd.to_numeric(df[attr], errors="coerce").fillna(30)
        return pd.cut(
            ages, bins=[0, 30, 50, 65, 120],
            labels=["18-30", "31-50", "51-65", "65+"]
        ).astype(str)
    else:
        return df[attr].astype(str)


# ─────────────────────────────────────────────────────────────────────────────
# FAIRNESS METRICS COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: pd.Series,
) -> pd.DataFrame:
    """
    Compute classification metrics for each demographic group.

    Returns a DataFrame with: Group, Count, Accuracy, Precision, Recall,
    F1, FPR (False Positive Rate), Churn Rate (actual), Predicted Churn Rate.
    """
    results = []
    for group_name in sorted(groups.unique()):
        mask = groups.values == group_name
        if mask.sum() < 5:
            continue

        y_t = y_true[mask]
        y_p = y_pred[mask]

        cm = confusion_matrix(y_t, y_p, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        results.append({
            "Group": group_name,
            "Count": int(mask.sum()),
            "Accuracy": round(accuracy_score(y_t, y_p), 4),
            "Precision": round(precision_score(y_t, y_p, zero_division=0), 4),
            "Recall": round(recall_score(y_t, y_p, zero_division=0), 4),
            "F1": round(f1_score(y_t, y_p, zero_division=0), 4),
            "FPR": round(fpr, 4),
            "Actual Churn Rate": round(y_t.mean(), 4),
            "Predicted Churn Rate": round(y_p.mean(), 4),
        })

    return pd.DataFrame(results)


def compute_disparate_impact(
    y_pred: np.ndarray,
    groups: pd.Series,
    favorable_outcome: int = 0,
) -> dict:
    """
    Compute Disparate Impact Ratio between demographic groups.

    DI = (favorable_rate_protected / favorable_rate_unprotected)
    Fairness threshold: 0.80 ≤ DI ≤ 1.25 (4/5ths rule).
    """
    group_names = sorted(groups.unique())
    if len(group_names) < 2:
        return {}

    rates = {}
    for g in group_names:
        mask = groups.values == g
        favorable_count = (y_pred[mask] == favorable_outcome).sum()
        rates[g] = favorable_count / mask.sum() if mask.sum() > 0 else 0

    # Use the group with the highest favorable rate as reference
    ref_group = max(rates, key=rates.get)
    ref_rate = rates[ref_group]

    results = {}
    for g, rate in rates.items():
        di = rate / ref_rate if ref_rate > 0 else 0
        results[g] = {
            "favorable_rate": round(rate, 4),
            "disparate_impact": round(di, 4),
            "is_fair": 0.80 <= di <= 1.25,
        }

    return {
        "reference_group": ref_group,
        "reference_rate": round(ref_rate, 4),
        "groups": results,
    }


def compute_equalized_odds(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: pd.Series,
) -> pd.DataFrame:
    """
    Compute True Positive Rate (TPR) and False Positive Rate (FPR)
    per group for equalized odds analysis.

    Equalized Odds: TPR and FPR should be equal across groups.
    """
    results = []
    for group_name in sorted(groups.unique()):
        mask = groups.values == group_name
        if mask.sum() < 5:
            continue

        y_t = y_true[mask]
        y_p = y_pred[mask]

        cm = confusion_matrix(y_t, y_p, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        results.append({
            "Group": group_name,
            "TPR (Recall)": round(tpr, 4),
            "FPR": round(fpr, 4),
            "TPR-FPR Gap": round(abs(tpr - fpr), 4),
        })

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_group_metrics_comparison(
    metrics_df: pd.DataFrame, attr_name: str
) -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall, F1 across groups."""
    metric_cols = ["Accuracy", "Precision", "Recall", "F1"]
    groups = metrics_df["Group"].tolist()

    fig = go.Figure()
    for i, metric in enumerate(metric_cols):
        fig.add_trace(go.Bar(
            name=metric,
            x=groups,
            y=metrics_df[metric],
            marker_color=GROUP_COLORS[i % len(GROUP_COLORS)],
            text=[f"{v:.1%}" for v in metrics_df[metric]],
            textposition="outside",
        ))

    fig.update_layout(
        **_base_layout(f"Model Performance by {attr_name}"),
        barmode="group",
        height=420,
        yaxis=dict(range=[0, 1.15], gridcolor="rgba(255,255,255,0.05)"),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="center", x=0.5,
        ),
    )
    return fig


def plot_fpr_comparison(
    metrics_df: pd.DataFrame, attr_name: str
) -> go.Figure:
    """Bar chart comparing False Positive Rate across groups."""
    groups = metrics_df["Group"].tolist()
    fpr_values = metrics_df["FPR"].tolist()

    max_diff = max(fpr_values) - min(fpr_values) if len(fpr_values) > 1 else 0
    fairness_verdict = "✅ Fair" if max_diff < 0.05 else "⚠️ Moderate Disparity" if max_diff < 0.10 else "🔴 Significant Disparity"

    colors = [
        BRAND_COLORS["accent"] if v < 0.15
        else BRAND_COLORS["warning"] if v < 0.25
        else BRAND_COLORS["secondary"]
        for v in fpr_values
    ]

    fig = go.Figure(go.Bar(
        x=groups,
        y=fpr_values,
        marker_color=colors,
        text=[f"{v:.1%}" for v in fpr_values],
        textposition="outside",
    ))

    fig.update_layout(
        **_base_layout(f"False Positive Rate by {attr_name}"),
        height=380,
        yaxis=dict(
            range=[0, max(fpr_values) * 1.4 + 0.05],
            gridcolor="rgba(255,255,255,0.05)",
            title="False Positive Rate",
        ),
        annotations=[
            dict(
                x=0.98, y=0.98, xref="paper", yref="paper",
                text=f"Max Gap: {max_diff:.3f} — {fairness_verdict}",
                showarrow=False,
                font=dict(size=13, color=BRAND_COLORS["text"]),
                bgcolor="rgba(34,37,58,0.8)",
                bordercolor="rgba(255,255,255,0.1)",
                borderpad=6, xanchor="right",
            )
        ],
    )
    return fig


def plot_disparate_impact_chart(di_results: dict, attr_name: str) -> go.Figure:
    """Bar chart with fairness zone for disparate impact ratios."""
    if not di_results or "groups" not in di_results:
        fig = go.Figure()
        fig.update_layout(**_base_layout("Disparate Impact (insufficient data)"))
        return fig

    groups_data = di_results["groups"]
    group_names = list(groups_data.keys())
    di_values = [groups_data[g]["disparate_impact"] for g in group_names]
    is_fair = [groups_data[g]["is_fair"] for g in group_names]

    colors = [
        BRAND_COLORS["accent"] if fair else BRAND_COLORS["secondary"]
        for fair in is_fair
    ]

    fig = go.Figure()

    # Fairness zone shading
    fig.add_hrect(
        y0=0.80, y1=1.25,
        fillcolor="rgba(67,217,173,0.1)",
        line=dict(width=0),
        annotation_text="Fair Zone (0.80–1.25)",
        annotation_position="top left",
        annotation_font_color=BRAND_COLORS["accent"],
    )

    fig.add_trace(go.Bar(
        x=group_names,
        y=di_values,
        marker_color=colors,
        text=[f"{v:.3f}" for v in di_values],
        textposition="outside",
    ))

    # Threshold lines
    fig.add_hline(y=0.80, line_dash="dash", line_color=BRAND_COLORS["warning"],
                  annotation_text="Lower Bound (0.80)")
    fig.add_hline(y=1.25, line_dash="dash", line_color=BRAND_COLORS["warning"],
                  annotation_text="Upper Bound (1.25)")

    fig.update_layout(
        **_base_layout(f"Disparate Impact Ratio by {attr_name}"),
        height=420,
        yaxis=dict(
            title="Disparate Impact Ratio",
            gridcolor="rgba(255,255,255,0.05)",
            range=[0, max(max(di_values) * 1.3, 1.4)],
        ),
        annotations=[
            dict(
                x=0.98, y=0.02, xref="paper", yref="paper",
                text=f"Reference Group: {di_results['reference_group']}",
                showarrow=False,
                font=dict(size=11, color="#9CA3AF"),
                xanchor="right",
            )
        ],
    )
    return fig


def plot_equalized_odds(eo_df: pd.DataFrame, attr_name: str) -> go.Figure:
    """Grouped bar chart showing TPR and FPR per group for equalized odds."""
    groups = eo_df["Group"].tolist()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="True Positive Rate (Recall)",
        x=groups,
        y=eo_df["TPR (Recall)"],
        marker_color=BRAND_COLORS["primary"],
        text=[f"{v:.1%}" for v in eo_df["TPR (Recall)"]],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="False Positive Rate",
        x=groups,
        y=eo_df["FPR"],
        marker_color=BRAND_COLORS["secondary"],
        text=[f"{v:.1%}" for v in eo_df["FPR"]],
        textposition="outside",
    ))

    # Check equalized odds
    tpr_gap = eo_df["TPR (Recall)"].max() - eo_df["TPR (Recall)"].min()
    fpr_gap = eo_df["FPR"].max() - eo_df["FPR"].min()
    verdict = "✅ Equalized" if tpr_gap < 0.05 and fpr_gap < 0.05 else \
              "⚠️ Partial" if tpr_gap < 0.10 and fpr_gap < 0.10 else \
              "🔴 Not Equalized"

    fig.update_layout(
        **_base_layout(f"Equalized Odds Analysis — {attr_name}"),
        barmode="group",
        height=420,
        yaxis=dict(range=[0, 1.15], gridcolor="rgba(255,255,255,0.05)"),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="center", x=0.5,
        ),
        annotations=[
            dict(
                x=0.98, y=0.02, xref="paper", yref="paper",
                text=f"TPR Gap: {tpr_gap:.3f} | FPR Gap: {fpr_gap:.3f} — {verdict}",
                showarrow=False,
                font=dict(size=12, color=BRAND_COLORS["text"]),
                bgcolor="rgba(34,37,58,0.8)",
                bordercolor="rgba(255,255,255,0.1)",
                borderpad=6, xanchor="right",
            )
        ],
    )
    return fig


def plot_churn_rate_by_group(
    df: pd.DataFrame, attr: str, target_col: str
) -> go.Figure:
    """Bar chart showing actual churn rate per demographic group."""
    groups = _prepare_groups(df, attr)

    # Encode target
    if pd.api.types.is_numeric_dtype(df[target_col]):
        target = df[target_col].astype(int)
    else:
        target = (df[target_col].astype(str).str.lower() == "yes").astype(int)

    rates = []
    group_names = sorted(groups.unique())
    for g in group_names:
        mask = groups == g
        rate = target[mask].mean() if mask.sum() > 0 else 0
        rates.append({"Group": g, "Churn Rate": rate, "Count": int(mask.sum())})

    rates_df = pd.DataFrame(rates)

    fig = go.Figure(go.Bar(
        x=rates_df["Group"],
        y=rates_df["Churn Rate"],
        marker_color=[GROUP_COLORS[i % len(GROUP_COLORS)] for i in range(len(rates_df))],
        text=[f"{v:.1%}" for v in rates_df["Churn Rate"]],
        textposition="outside",
        hovertemplate=(
            "Group: %{x}<br>"
            "Churn Rate: %{y:.1%}<br>"
            "<extra></extra>"
        ),
    ))

    fig.update_layout(
        **_base_layout(f"Actual Churn Rate by {attr}"),
        height=380,
        yaxis=dict(
            title="Churn Rate",
            gridcolor="rgba(255,255,255,0.05)",
            tickformat=".0%",
            range=[0, max(rates_df["Churn Rate"]) * 1.4 + 0.05],
        ),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MODEL CARD GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

def generate_model_card(
    model_name: str,
    metrics: dict,
    dataset_info: dict,
    fairness_summary: str = "",
) -> str:
    """Generate a Markdown model card for documentation."""
    card = f"""
### 📋 Model Card — {model_name}

| Field | Details |
|---|---|
| **Model Type** | {model_name} |
| **Task** | Binary Classification (Customer Churn Prediction) |
| **Training Data** | {dataset_info.get('name', 'Customer Churn Dataset')} ({dataset_info.get('rows', '—')} rows × {dataset_info.get('cols', '—')} features) |
| **Test Split** | {dataset_info.get('test_pct', '20')}% stratified hold-out |
| **Preprocessing** | Median/Mode imputation → Label Encoding → StandardScaler → SMOTE |
| **Evaluation Metric** | ROC-AUC (primary), F1, Recall, Precision, Accuracy |

#### Performance Metrics
| Metric | Score |
|---|---|
| Accuracy | {metrics.get('accuracy', '—'):.2%} |
| Precision | {metrics.get('precision', '—'):.2%} |
| Recall | {metrics.get('recall', '—'):.2%} |
| F1 Score | {metrics.get('f1', '—'):.2%} |
| ROC-AUC | {metrics.get('roc_auc', '—'):.2%} |

#### Intended Use
- **Primary:** Identify customers at risk of churning so retention teams can take proactive action.
- **Users:** Customer success managers, marketing teams, business analysts.
- **Out of Scope:** Automated decision-making without human review. Not suitable for credit scoring, insurance pricing, or any use case with legal implications.

#### Ethical Considerations
- **Bias Mitigation:** Class imbalance addressed with SMOTE and `class_weight="balanced"`. Fairness metrics monitored across Gender and SeniorCitizen groups.
- **Privacy:** Customer IDs are dropped before training. No PII is used as model features.
- **Transparency:** SHAP explainability provides feature-level attribution for every prediction.
- **Human Oversight:** All predictions should be reviewed by domain experts before action. The model is a decision-support tool, not an automated decision-maker.

#### Limitations
- Model performance may degrade on populations significantly different from the training data.
- Feature engineering assumes telecom-specific column semantics.
- Predictions reflect correlations in historical data and may encode existing biases in business practices.

{fairness_summary}
"""
    return card
