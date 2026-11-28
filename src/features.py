"""Feature encoding and scaling."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config


def build_feature_matrix(df: pd.DataFrame):
    """Encode categoricals, scale numerics and return the model matrix.

    Returns the scaled matrix, the feature names and the fitted scaler.
    """
    numeric = df[config.NUMERIC_FEATURES].copy()
    # Spend is right skewed, so a log transform keeps it comparable to other features
    numeric["total_spend"] = np.log1p(numeric["total_spend"])

    scaler = StandardScaler()
    numeric_scaled = pd.DataFrame(
        scaler.fit_transform(numeric), columns=numeric.columns, index=df.index
    )

    # One-hot encoding (full dummy set so every level is interpretable)
    dummies = pd.get_dummies(
        df[config.CATEGORICAL_FEATURES], dtype=float
    ) * config.ONE_HOT_WEIGHT

    matrix = pd.concat([numeric_scaled, dummies], axis=1)
    return matrix.to_numpy(), list(matrix.columns), scaler
