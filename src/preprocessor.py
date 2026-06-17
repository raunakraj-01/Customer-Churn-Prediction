"""
preprocessor.py
---------------
Full preprocessing pipeline:
  - Missing value handling
  - Categorical encoding
  - Numerical scaling
  - SMOTE for class imbalance
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import warnings

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


def clean_telco_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply IBM Telco-specific cleaning steps."""
    df = df.copy()

    # TotalCharges is sometimes stored as a string with spaces
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Drop customerID if present
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    # Convert SeniorCitizen from 0/1 to No/Yes for consistency
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    return df


def encode_target(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Encode target column to integers to prevent stratification TypeErrors."""
    df = df.copy()
    if pd.api.types.is_numeric_dtype(df[target_col]) or pd.api.types.is_bool_dtype(df[target_col]):
        df[target_col] = df[target_col].astype(int)
    else:
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col].astype(str))
    return df


def preprocess(
    df: pd.DataFrame,
    target_col: str,
    apply_smote: bool = True,
    test_size: float = 0.2,
) -> dict:
    """
    Full preprocessing pipeline.

    Returns a dict with:
        X_train, X_test, y_train, y_test,
        feature_names, encoders, scaler,
        X_train_raw, X_test_raw  (unscaled, for SHAP display)
    """
    df = df.copy()

    # --- Encode target ---
    df = encode_target(df, target_col)
    y = df[target_col].values
    X = df.drop(columns=[target_col])

    # --- Separate column types ---
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    # --- Impute missing values ---
    if num_cols:
        num_imputer = SimpleImputer(strategy="median")
        X[num_cols] = num_imputer.fit_transform(X[num_cols])
    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])

    # --- Label-encode categoricals ---
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    feature_names = X.columns.tolist()

    # --- Train/test split (stratified) ---
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    # Keep unscaled copies for SHAP readability
    X_train_raw = X_train.copy()
    X_test_raw = X_test.copy()

    # --- Standard scaling ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # --- SMOTE ---
    if apply_smote:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "feature_names": feature_names,
        "encoders": encoders,
        "scaler": scaler,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }


def get_feature_importance_df(
    feature_names: list, importances: np.ndarray
) -> pd.DataFrame:
    """Return a sorted feature-importance DataFrame."""
    fi_df = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values("Importance", ascending=False)
    return fi_df
