import os
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(file_path: str) -> pd.DataFrame:
    """Load CSV data.

    Parameters:
        file_path: Path to CSV file.
    Returns:
        DataFrame with loaded data.
    """
    try:
        data = pd.read_csv(file_path)
        print(f"Successfully loaded data with {data.shape[0]} rows and {data.shape[1]} columns")
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        raise


# ----- Legacy helpers kept for backward-compatibility (used by web_app) -----

def handle_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """Fill numeric NA with mean and categorical NA with mode (in-place)."""
    for column in data.select_dtypes(include=["float64", "int64"]).columns:
        data[column].fillna(data[column].mean(), inplace=True)
    for column in data.select_dtypes(include=["object"]).columns:
        if not data[column].mode().empty:
            data[column].fillna(data[column].mode()[0], inplace=True)
    return data


def encode_features(data: pd.DataFrame) -> pd.DataFrame:
    """Attempt basic numeric conversion and one-hot encode remaining object columns (drop_first=True)."""
    for col in data.columns:
        if data[col].dtype == "object":
            try:
                data[col] = pd.to_numeric(data[col])
                print(f"Converted column {col} to numeric")
            except Exception:
                pass
    try:
        categorical_cols = data.select_dtypes(include=["object"]).columns
        if len(categorical_cols) > 0:
            data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)
            print(f"Encoded {len(categorical_cols)} categorical features")
    except Exception as e:
        print(f"Error during encoding: {e}")
    return data


def normalize_features(data: pd.DataFrame) -> pd.DataFrame:
    """Standardize numeric columns (excludes 'target' if present)."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    numeric_cols = data.select_dtypes(include=["float64", "int64"]).columns
    if "target" in numeric_cols:
        numeric_cols = numeric_cols.drop("target")
    if len(numeric_cols) > 0:
        try:
            data[numeric_cols] = scaler.fit_transform(data[numeric_cols])
            print(f"Normalized {len(numeric_cols)} numeric features")
        except Exception as e:
            print(f"Error during normalization: {e}")
    return data


# ----- Recommended, leakage-safe sklearn pipeline utilities -----

def infer_feature_types(
    df: pd.DataFrame,
    target_col: str = "target",
    categorical_cols: Optional[List[str]] = None,
    numeric_cols: Optional[List[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Infer numeric and categorical columns.

    If lists are provided, they are validated and used. Otherwise:
    - categorical: object dtype + common categorical clinical fields if present
    - numeric: remaining non-target columns
    """
    cols = [c for c in df.columns if c != target_col]

    if categorical_cols is None or numeric_cols is None:
        # Heuristic: known categorical features often in heart datasets
        known_cats = {"sex", "cp", "restecg", "slope", "thal", "fbs", "exang", "ca"}
        inferred_cats = [c for c in cols if (df[c].dtype == "object") or (c in known_cats)]
        inferred_num = [c for c in cols if c not in inferred_cats]
    else:
        inferred_cats = [c for c in categorical_cols if c in cols]
        inferred_num = [c for c in numeric_cols if c in cols]

    # Ensure no overlap and preserve order present in df
    cat_set = set(inferred_cats)
    num = [c for c in df.columns if c in inferred_num]
    cat = [c for c in df.columns if c in cat_set and c != target_col]

    return num, cat


def build_preprocessing_pipeline(
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> ColumnTransformer:
    """Create a ColumnTransformer with imputation, scaling for numeric and one-hot for categorical.

    Returns a transformer that outputs a dense matrix for ease of model consumption.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # OneHotEncoder with dense output for downstream models (e.g., Keras)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )
    return preprocessor


def get_feature_names_from_preprocessor(
    preprocessor: ColumnTransformer,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> List[str]:
    """Best-effort extraction of output feature names from a ColumnTransformer."""
    # Try the unified API available in sklearn >= 1.0
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        pass

    # Fallback: manually build names
    feature_names: List[str] = []
    # Numeric names
    feature_names.extend([f"num__{c}" for c in numeric_cols])

    # Categorical names: attempt via OneHotEncoder
    try:
        cat_pipeline = dict(preprocessor.named_transformers_).get("cat")
        if hasattr(cat_pipeline, "named_steps") and "onehot" in cat_pipeline.named_steps:
            ohe = cat_pipeline.named_steps["onehot"]
            ohe_names = list(ohe.get_feature_names_out(categorical_cols))
            feature_names.extend([f"cat__{n}" for n in ohe_names])
    except Exception:
        # If all else fails, just append generic names
        feature_names.extend([f"cat__{c}_{i}" for c in categorical_cols for i in range(10)])
    return feature_names


def split_features_target(df: pd.DataFrame, target_col: str = "target") -> Tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into X and y given target column name."""
    if target_col not in df.columns:
        raise ValueError(f"Dataset must contain '{target_col}' column.")
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y
