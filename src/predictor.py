"""
predictor.py
------------
Inference module for single and batch churn predictions.
Assigns risk tiers and supports CSV export.
"""

import numpy as np
import pandas as pd
import os

RISK_HIGH = 0.70
RISK_MED = 0.40

RISK_LABELS = {
    "High": "🔴 High Risk",
    "Medium": "🟡 Medium Risk",
    "Low": "🟢 Low Risk",
}


def _assign_risk_tier(prob: float) -> str:
    if prob >= RISK_HIGH:
        return "High"
    elif prob >= RISK_MED:
        return "Medium"
    return "Low"


def predict_single(
    model,
    scaler,
    feature_names: list,
    input_dict: dict,
    encoders: dict,
) -> dict:
    """
    Predict churn probability for a single customer.

    input_dict: raw feature values (strings for categoricals, floats for numericals)
    """
    row = []
    for feat in feature_names:
        val = input_dict.get(feat, 0)
        if feat in encoders:
            le = encoders[feat]
            try:
                val = le.transform([str(val)])[0]
            except ValueError:
                val = 0
        row.append(val)

    X = np.array(row, dtype=float).reshape(1, -1)
    X_scaled = scaler.transform(X)
    prob = model.predict_proba(X_scaled)[0, 1]
    label = int(prob >= 0.5)
    risk = _assign_risk_tier(prob)

    return {
        "probability": round(float(prob), 4),
        "prediction": label,
        "risk_tier": risk,
        "risk_label": RISK_LABELS[risk],
    }


def predict_batch(
    model,
    scaler,
    feature_names: list,
    df: pd.DataFrame,
    target_col: str = None,
    encoders: dict = None,
) -> pd.DataFrame:
    """
    Predict churn for an entire DataFrame.

    Returns the original df augmented with:
        ChurnProbability, ChurnPrediction, RiskTier
    """
    df = df.copy()

    # Drop target if present
    if target_col and target_col in df.columns:
        df_features = df.drop(columns=[target_col])
    else:
        df_features = df.copy()

    # Encode categoricals
    if encoders:
        for col, le in encoders.items():
            if col in df_features.columns:
                df_features[col] = df_features[col].astype(str).apply(
                    lambda v: le.transform([v])[0]
                    if v in le.classes_
                    else 0
                )

    # Align columns to training feature set
    for feat in feature_names:
        if feat not in df_features.columns:
            df_features[feat] = 0
    df_features = df_features[feature_names]
    
    # Safely convert to numeric to handle empty strings (' ') before filling NaNs
    for col in df_features.columns:
        df_features[col] = pd.to_numeric(df_features[col], errors='coerce')
        
    # Handle any remaining missing values before scaling
    df_features = df_features.fillna(0)

    X = df_features.values.astype(float)
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[:, 1]
    preds = (probs >= 0.5).astype(int)

    df["ChurnProbability"] = np.round(probs, 4)
    df["ChurnPrediction"] = preds
    df["RiskTier"] = [_assign_risk_tier(p) for p in probs]

    return df


def export_predictions(df: pd.DataFrame, path: str = "outputs/predictions/predictions.csv") -> str:
    """Save prediction results to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return path
