"""
evaluator.py
------------
Model evaluation module:
  - Accuracy, Precision, Recall, F1, ROC-AUC
  - Confusion matrix (Plotly)
  - ROC curve (Plotly)
  - Feature importance chart
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.model_selection import learning_curve as sk_learning_curve

BRAND_COLORS = {
    "primary": "#6C63FF",
    "secondary": "#FF6584",
    "accent": "#43D9AD",
    "warning": "#FFB347",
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


def compute_metrics(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Compute all classification metrics."""
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else None,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }
    return metrics


def evaluate_all(models_dict: dict, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate all trained models and return metrics dict keyed by model name."""
    all_metrics = {}
    for name, result in models_dict.items():
        m = compute_metrics(result["model"], X_test, y_test)
        m["cv_score"] = result.get("cv_score")
        all_metrics[name] = m
    return all_metrics


def select_best_model(all_metrics: dict, criterion: str = "roc_auc") -> str:
    """Return the name of the best-performing model by criterion."""
    best_name = max(
        all_metrics,
        key=lambda n: all_metrics[n].get(criterion) or 0,
    )
    return best_name


def metrics_comparison_df(all_metrics: dict) -> pd.DataFrame:
    """Build a comparison DataFrame for all models."""
    rows = []
    for name, m in all_metrics.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1": m["f1"],
                "ROC-AUC": m["roc_auc"],
                "CV Score": m.get("cv_score"),
            }
        )
    return pd.DataFrame(rows).set_index("Model")


def plot_confusion_matrix(
    y_test: np.ndarray, y_pred: np.ndarray, model_name: str
) -> go.Figure:
    """Interactive confusion matrix heatmap."""
    cm = confusion_matrix(y_test, y_pred)
    labels = ["No Churn", "Churn"]
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale=[[0, BRAND_COLORS["surface"]], [1, BRAND_COLORS["primary"]]],
            text=cm,
            texttemplate="%{text}",
            showscale=True,
        )
    )
    fig.update_layout(
        **_base_layout(f"Confusion Matrix — {model_name}"),
        xaxis_title="Predicted",
        yaxis_title="Actual",
    )
    return fig


def plot_roc_curves(
    models_dict: dict, all_metrics: dict, y_test: np.ndarray
) -> go.Figure:
    """Overlay ROC curves for all models."""
    colors = [
        BRAND_COLORS["primary"],
        BRAND_COLORS["accent"],
        BRAND_COLORS["warning"],
    ]
    fig = go.Figure()
    # Diagonal baseline
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random (AUC=0.50)",
            line=dict(dash="dash", color="grey"),
        )
    )
    for i, (name, result) in enumerate(models_dict.items()):
        y_prob = all_metrics[name].get("y_prob")
        if y_prob is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = all_metrics[name]["roc_auc"]
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{name} (AUC={auc})",
                line=dict(color=colors[i % len(colors)], width=2),
            )
        )
    fig.update_layout(
        **_base_layout("ROC Curves — All Models"),
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
    )
    return fig


def plot_metrics_radar(all_metrics: dict) -> go.Figure:
    """Radar chart comparing models across all metrics."""
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    colors = [BRAND_COLORS["primary"], BRAND_COLORS["accent"], BRAND_COLORS["warning"]]

    fig = go.Figure()
    for i, (name, m) in enumerate(all_metrics.items()):
        values = [m.get(k) or 0 for k in metric_keys]
        values += [values[0]]  # close the polygon
        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=metric_labels + [metric_labels[0]],
                fill="toself",
                name=name,
                line_color=colors[i % len(colors)],
                opacity=0.6,
            )
        )
    fig.update_layout(
        **_base_layout("Model Comparison — Radar"),
        polar=dict(
            bgcolor=BRAND_COLORS["surface"],
            radialaxis=dict(visible=True, range=[0, 1]),
        ),
    )
    return fig


def plot_feature_importance(
    feature_names: list, importances: np.ndarray, model_name: str, top_n: int = 20
) -> go.Figure:
    """Horizontal bar chart of feature importances."""
    fi = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values("Importance", ascending=True).tail(top_n)

    fig = go.Figure(
        go.Bar(
            x=fi["Importance"],
            y=fi["Feature"],
            orientation="h",
            marker=dict(
                color=fi["Importance"],
                colorscale=[[0, BRAND_COLORS["secondary"]], [1, BRAND_COLORS["primary"]]],
            ),
        )
    )
    fig.update_layout(
        **_base_layout(f"Feature Importance — {model_name}"),
        xaxis_title="Importance",
        height=max(400, top_n * 22),
    )
    return fig


def plot_precision_recall_curves(
    models_dict: dict, all_metrics: dict, y_test: np.ndarray
) -> go.Figure:
    """Overlay Precision-Recall curves for all models."""
    colors = [
        BRAND_COLORS["primary"],
        BRAND_COLORS["accent"],
        BRAND_COLORS["warning"],
        BRAND_COLORS["secondary"],
    ]
    fig = go.Figure()

    # Baseline (random classifier)
    baseline = y_test.sum() / len(y_test)
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[baseline, baseline],
            mode="lines",
            name=f"Random (AP={baseline:.2f})",
            line=dict(dash="dash", color="grey"),
        )
    )

    for i, (name, _result) in enumerate(models_dict.items()):
        y_prob = all_metrics[name].get("y_prob")
        if y_prob is None:
            continue
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        fig.add_trace(
            go.Scatter(
                x=rec, y=prec,
                mode="lines",
                name=f"{name} (AP={ap:.3f})",
                line=dict(color=colors[i % len(colors)], width=2),
            )
        )

    fig.update_layout(
        **_base_layout("Precision-Recall Curves — All Models"),
        xaxis_title="Recall",
        yaxis_title="Precision",
        yaxis=dict(range=[0, 1.05]),
        xaxis=dict(range=[0, 1.05]),
    )
    return fig


def compute_learning_curve_data(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv: int = 5,
    n_points: int = 8,
) -> dict:
    """
    Compute learning curve data for a model.
    Returns train_sizes, train_scores_mean/std, val_scores_mean/std.
    """
    train_sizes_abs, train_scores, val_scores = sk_learning_curve(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        train_sizes=np.linspace(0.1, 1.0, n_points),
        n_jobs=-1,
        random_state=42,
    )
    return {
        "train_sizes": train_sizes_abs,
        "train_mean": train_scores.mean(axis=1),
        "train_std": train_scores.std(axis=1),
        "val_mean": val_scores.mean(axis=1),
        "val_std": val_scores.std(axis=1),
    }


def plot_learning_curves(lc_data: dict, model_name: str) -> go.Figure:
    """Plot learning curve with shaded confidence bands."""
    sizes = lc_data["train_sizes"]
    train_m = lc_data["train_mean"]
    train_s = lc_data["train_std"]
    val_m = lc_data["val_mean"]
    val_s = lc_data["val_std"]

    fig = go.Figure()

    # Training score band
    fig.add_trace(go.Scatter(
        x=np.concatenate([sizes, sizes[::-1]]),
        y=np.concatenate([train_m + train_s, (train_m - train_s)[::-1]]),
        fill="toself",
        fillcolor="rgba(108,99,255,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False,
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=sizes, y=train_m,
        mode="lines+markers",
        name="Training Score",
        line=dict(color=BRAND_COLORS["primary"], width=2),
        marker=dict(size=6),
    ))

    # Validation score band
    fig.add_trace(go.Scatter(
        x=np.concatenate([sizes, sizes[::-1]]),
        y=np.concatenate([val_m + val_s, (val_m - val_s)[::-1]]),
        fill="toself",
        fillcolor="rgba(67,217,173,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False,
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=sizes, y=val_m,
        mode="lines+markers",
        name="Validation Score",
        line=dict(color=BRAND_COLORS["accent"], width=2),
        marker=dict(size=6),
    ))

    # Gap annotation
    final_gap = abs(train_m[-1] - val_m[-1])
    verdict = "✅ Good Fit" if final_gap < 0.05 else "⚠️ Slight Overfit" if final_gap < 0.10 else "🔴 Overfitting"

    fig.update_layout(
        **_base_layout(f"Learning Curve — {model_name}"),
        xaxis_title="Training Set Size",
        yaxis_title="ROC-AUC Score",
        height=420,
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        annotations=[
            dict(
                x=0.98, y=0.02, xref="paper", yref="paper",
                text=f"Gap: {final_gap:.3f} — {verdict}",
                showarrow=False,
                font=dict(size=13, color=BRAND_COLORS["text"]),
                bgcolor="rgba(34,37,58,0.8)",
                bordercolor="rgba(255,255,255,0.1)",
                borderpad=6,
                xanchor="right",
            )
        ],
    )
    return fig
