"""
trainer.py
----------
Model training module supporting:
  - Logistic Regression
  - Random Forest
  - XGBoost (optional — requires libomp on macOS)
With hyperparameter tuning via GridSearchCV.
"""

import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
import warnings

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
MODEL_DIR = "models/saved"

MODEL_CONFIGS = {
    "Logistic Regression": {
        "model": LogisticRegression(
            random_state=RANDOM_STATE, max_iter=2000
        ),
        "params": [
            # L2 with lbfgs — wider C range to avoid over-regularization
            {
                "C": [0.001, 0.01, 0.1, 1, 10, 100],
                "penalty": ["l2"],
                "solver": ["lbfgs"],
            },
            # L1 with liblinear — sparsity-inducing, often better for high-dim data
            {
                "C": [0.01, 0.1, 1, 10, 100],
                "penalty": ["l1"],
                "solver": ["liblinear"],
            },
        ],
    },
    "Random Forest": {
        "model": RandomForestClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", "log2"],
        },
    },
    "Gradient Boosting": {
        "model": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "max_iter": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 5, None],
            "l2_regularization": [0.0, 0.1, 1.0],
        },
    }
}


def train_model(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    tune: bool = True,
    cv_folds: int = 5,
) -> dict:
    """
    Train a model with optional GridSearchCV hyperparameter tuning.

    Returns:
        dict with 'name', 'model', 'best_params', 'cv_score'
    """
    config = MODEL_CONFIGS[name]
    base_model = config["model"]
    params = config["params"]

    if tune and params:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
        grid = GridSearchCV(
            estimator=base_model,
            param_grid=params,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=0,
        )
        grid.fit(X_train, y_train)
        model = grid.best_estimator_
        best_params = grid.best_params_
        cv_score = round(grid.best_score_, 4)
    else:
        model = base_model
        model.fit(X_train, y_train)
        best_params = {}
        cv_score = None

    return {
        "name": name,
        "model": model,
        "best_params": best_params,
        "cv_score": cv_score,
    }


def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    tune: bool = True,
    progress_callback=None,
) -> dict:
    """Train all configured models and return a results dict."""
    results = {}
    for i, name in enumerate(MODEL_CONFIGS.keys()):
        if progress_callback:
            progress_callback(i, name)
        result = train_model(name, X_train, y_train, tune=tune)
        results[name] = result
    return results


def save_model(model_result: dict, path: str = None) -> str:
    """Persist a trained model to disk with joblib."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    if path is None:
        safe_name = model_result["name"].replace(" ", "_").lower()
        path = os.path.join(MODEL_DIR, f"{safe_name}.pkl")
    joblib.dump(model_result, path)
    return path


def load_model(path: str) -> dict:
    """Load a persisted model."""
    return joblib.load(path)


def list_saved_models() -> list:
    """List all saved .pkl files."""
    if not os.path.exists(MODEL_DIR):
        return []
    return [
        f for f in os.listdir(MODEL_DIR) if f.endswith(".pkl")
    ]
