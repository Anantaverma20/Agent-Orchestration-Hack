"""Metrics computation tools for data quality assessment."""

import pandas as pd
import numpy as np
from typing import Dict, Any


def compute_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute data quality metrics for a dataframe.
    
    Args:
        df: Input dataframe
    
    Returns:
        Dictionary with metrics:
        - null_rate: Overall null rate (0.0 to 1.0)
        - dup_count: Number of duplicate rows
        - outlier_count: Estimated outlier count (using IQR method)
        - rows_dropped_pct: Percentage of rows dropped (always 0.0 for this function)
        - row_count: Total number of rows
        - col_count: Total number of columns
    """
    total_cells = df.shape[0] * df.shape[1]
    null_count = df.isnull().sum().sum()
    null_rate = null_count / total_cells if total_cells > 0 else 0.0
    
    dup_count = df.duplicated().sum()
    
    # Estimate outliers using IQR method for numeric columns
    outlier_count = 0
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        if IQR > 0:
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            outlier_count += outliers
    
    return {
        "null_rate": float(null_rate),
        "dup_count": int(dup_count),
        "outlier_count": int(outlier_count),
        "rows_dropped_pct": 0.0,  # This will be computed by comparing before/after
        "row_count": int(df.shape[0]),
        "col_count": int(df.shape[1]),
    }


def compare_metrics(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compare metrics before and after a transform.
    
    Args:
        before: Metrics dictionary before transform
        after: Metrics dictionary after transform
    
    Returns:
        Dictionary with deltas:
        - null_rate_delta: Change in null rate
        - dup_count_delta: Change in duplicate count
        - outlier_count_delta: Change in outlier count
        - rows_dropped_pct: Percentage of rows dropped
        - row_count_delta: Change in row count
        - col_count_delta: Change in column count
    """
    rows_dropped_pct = 0.0
    if before["row_count"] > 0:
        rows_dropped = before["row_count"] - after["row_count"]
        rows_dropped_pct = rows_dropped / before["row_count"]
    
    return {
        "null_rate_delta": after["null_rate"] - before["null_rate"],
        "dup_count_delta": after["dup_count"] - before["dup_count"],
        "outlier_count_delta": after["outlier_count"] - before["outlier_count"],
        "rows_dropped_pct": rows_dropped_pct,
        "row_count_delta": after["row_count"] - before["row_count"],
        "col_count_delta": after["col_count"] - before["col_count"],
    }


def compute_improvement_score(metrics_delta: Dict[str, Any]) -> float:
    """
    Compute an improvement score from metrics delta.
    
    Positive deltas for null_rate_delta, dup_count_delta, outlier_count_delta are bad.
    Negative deltas (reductions) are good.
    
    Args:
        metrics_delta: Dictionary from compare_metrics
    
    Returns:
        Improvement score (higher is better, can be negative)
    """
    # Weighted improvements
    score = 0.0
    
    # Null rate reduction is good (negative delta)
    score += -metrics_delta["null_rate_delta"] * 100
    
    # Duplicate reduction is good (negative delta)
    score += -metrics_delta["dup_count_delta"] * 0.1
    
    # Outlier reduction is good (negative delta)
    score += -metrics_delta["outlier_count_delta"] * 0.1
    
    # Row loss is bad (positive rows_dropped_pct)
    score -= metrics_delta["rows_dropped_pct"] * 1000
    
    return score

