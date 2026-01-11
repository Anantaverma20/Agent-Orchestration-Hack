"""Analysis tools for data quality assessment and decision-making."""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple
from scipy import stats


def analyze_numeric_distribution(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """
    Analyze numeric column distribution to recommend mean vs median imputation.
    
    Args:
        df: DataFrame
        col: Column name to analyze
    
    Returns:
        Dictionary with analysis results and recommendation
    """
    data = df[col].dropna()
    
    if len(data) < 3:
        return {
            "recommendation": "median",
            "reason": "Insufficient data for analysis",
            "skewness": 0.0,
            "outlier_pct": 0.0,
        }
    
    # Calculate skewness
    try:
        skewness = float(stats.skew(data))
    except:
        skewness = 0.0
    
    # Check for outliers using IQR
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    
    outlier_pct = 0.0
    if IQR > 0:
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = ((data < lower_bound) | (data > upper_bound)).sum()
        outlier_pct = outliers / len(data)
    
    # Decision logic:
    # - Use median if skewed (|skewness| > 1) or many outliers (>5%)
    # - Use mean if approximately normal
    if abs(skewness) > 1 or outlier_pct > 0.05:
        recommendation = "median"
        reason = f"Skewed distribution (skewness={skewness:.2f}) or high outliers ({outlier_pct:.1%})"
    else:
        recommendation = "mean"
        reason = f"Approximately normal distribution (skewness={skewness:.2f}, outliers={outlier_pct:.1%})"
    
    return {
        "recommendation": recommendation,
        "reason": reason,
        "skewness": float(skewness),
        "outlier_pct": float(outlier_pct),
        "mean": float(data.mean()),
        "median": float(data.median()),
    }


def detect_date_format(series: pd.Series) -> Optional[str]:
    """
    Auto-detect date format from sample values.
    
    Args:
        series: Series with potential date values
    
    Returns:
        Detected format string or None
    """
    sample_values = series.dropna().head(20)
    
    if len(sample_values) == 0:
        return None
    
    common_formats = [
        '%Y-%m-%d',
        '%m/%d/%Y',
        '%d/%m/%Y',
        '%Y-%m-%d %H:%M:%S',
        '%d-%m-%Y',
        '%Y/%m/%d',
        '%m-%d-%Y',
        '%d/%m/%Y %H:%M:%S',
        '%Y-%m-%dT%H:%M:%S',
    ]
    
    format_counts = {}
    
    for val in sample_values:
        val_str = str(val)
        for fmt in common_formats:
            try:
                pd.to_datetime(val_str, format=fmt)
                format_counts[fmt] = format_counts.get(fmt, 0) + 1
                break
            except:
                continue
    
    if format_counts:
        # Return most common format
        return max(format_counts.items(), key=lambda x: x[1])[0]
    
    # Try pandas auto-detection
    try:
        pd.to_datetime(sample_values.iloc[0], errors='raise')
        return "auto"  # Pandas can infer
    except:
        return None


def detect_misspellings(df: pd.DataFrame, col: str, threshold: float = 0.8) -> Dict[str, str]:
    """
    Detect potential misspellings in a categorical column using fuzzy matching.
    
    Args:
        df: DataFrame
        col: Column name to analyze
        threshold: Similarity threshold (0.0 to 1.0)
    
    Returns:
        Dictionary mapping misspellings to correct values
    """
    from difflib import get_close_matches
    
    unique_values = df[col].dropna().unique()
    if len(unique_values) < 2:
        return {}
    
    counts = df[col].value_counts()
    corrections = {}
    
    # Sort by frequency (least common first - these are likely misspellings)
    sorted_values = sorted(unique_values, key=lambda x: counts.get(x, 0))
    
    for val in sorted_values:
        val_str = str(val)
        # Find similar values
        similar = get_close_matches(
            val_str,
            [str(v) for v in unique_values if v != val],
            n=3,
            cutoff=threshold
        )
        
        if similar:
            # Find the actual values that match
            similar_vals = [v for v in unique_values if str(v) in similar]
            if similar_vals:
                # Most common similar value is likely correct
                most_common = max(similar_vals, key=lambda x: counts.get(x, 0))
                val_count = counts.get(val, 0)
                common_count = counts.get(most_common, 0)
                
                # Only correct if:
                # 1. The "correct" version appears significantly more (at least 2x)
                # 2. The "correct" version appears at least 3 times
                if common_count >= max(3, val_count * 2) and val != most_common:
                    corrections[val] = most_common
    
    return corrections


def analyze_column_names(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze column names for standardization issues.
    
    Args:
        df: DataFrame
    
    Returns:
        Dictionary with column name issues
    """
    issues = []
    needs_standardization = False
    
    for col in df.columns:
        col_issues = []
        col_str = str(col)
        
        if ' ' in col_str:
            col_issues.append("contains_spaces")
            needs_standardization = True
        
        if col_str != col_str.lower():
            col_issues.append("not_lowercase")
            needs_standardization = True
        
        if any(not c.isalnum() and c not in ['_', '-', '.'] for c in col_str):
            col_issues.append("special_characters")
            needs_standardization = True
        
        if col_str.startswith(' ') or col_str.endswith(' '):
            col_issues.append("leading_trailing_spaces")
            needs_standardization = True
        
        if col_issues:
            issues.append({
                "column": col,
                "issues": col_issues
            })
    
    return {
        "has_issues": needs_standardization,
        "issues": issues,
        "total_columns": len(df.columns),
        "columns_needing_fix": len(issues),
    }

