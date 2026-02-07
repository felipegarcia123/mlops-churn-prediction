"""Feature selection utilities."""

import pandas as pd
from loguru import logger
from sklearn.feature_selection import mutual_info_classif


def select_by_mutual_info(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.01,
) -> list[str]:
    """Select features based on mutual information with the target."""
    # Only use numeric columns for MI
    X_numeric = X.select_dtypes(include=["number"])
    mi_scores = mutual_info_classif(X_numeric, y, random_state=42)
    mi_df = pd.DataFrame({"feature": X_numeric.columns, "mi_score": mi_scores})
    mi_df = mi_df.sort_values("mi_score", ascending=False)

    selected = mi_df[mi_df["mi_score"] > threshold]["feature"].tolist()
    n_total = len(X_numeric.columns)
    logger.info(f"Selected {len(selected)}/{n_total} features by MI (threshold={threshold})")
    return selected
