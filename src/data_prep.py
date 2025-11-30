
from typing import Tuple, List
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DATA_PATH


def load_data(path: str = None) -> pd.DataFrame:
    """Load churn dataset from CSV."""
    csv_path = DATA_PATH if path is None else path
    df = pd.read_csv(csv_path)

    # Clean up typical churn label formats
    if "Churn" not in df.columns:
        raise ValueError("Expected 'Churn' column as target in dataset.")

    # Convert Yes/No to 1/0 if needed
    if df["Churn"].dtype == object:
        df["Churn"] = df["Churn"].str.strip().str.lower().map({"yes": 1, "no": 0}).fillna(df["Churn"])

    return df


def get_feature_target(df: pd.DataFrame):
    y = df["Churn"]
    X = df.drop(columns=["Churn"])

    # Drop obvious ID columns if present
    for col in ["customerID", "customer_id", "id"]:
        if col in X.columns:
            X = X.drop(columns=[col])
    return X, y


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor, numeric_features, categorical_features
