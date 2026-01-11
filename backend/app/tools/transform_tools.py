"""Transform execution tools - deterministic implementations of transform operations."""

import pandas as pd
import numpy as np
from typing import Dict, Any
from datetime import datetime

from ..preprocessing.dsl import TransformAction, TransformOp


def apply_transform(df: pd.DataFrame, action: TransformAction) -> pd.DataFrame:
    """
    Apply a single transform operation to a dataframe.
    
    This is a pure function - it does not modify the input dataframe.
    
    Args:
        df: Input dataframe (will not be modified)
        action: Transform action to apply
    
    Returns:
        New dataframe with transform applied
    
    Raises:
        ValueError: If transform parameters are invalid or operation fails
    """
    # Create a copy to avoid modifying the original
    result_df = df.copy()
    
    op = action.op
    params = action.params
    
    try:
        if op == TransformOp.DROP_DUPLICATES:
            subset = params.get("subset", None)
            result_df = result_df.drop_duplicates(subset=subset).reset_index(drop=True)
        
        elif op == TransformOp.IMPUTE_MEDIAN:
            columns = params["columns"]
            for col in columns:
                if col in result_df.columns and result_df[col].dtype in ['int64', 'float64']:
                    median_val = result_df[col].median()
                    result_df[col] = result_df[col].fillna(median_val)
        
        elif op == TransformOp.IMPUTE_MEAN:
            columns = params["columns"]
            for col in columns:
                if col in result_df.columns and result_df[col].dtype in ['int64', 'float64']:
                    mean_val = result_df[col].mean()
                    result_df[col] = result_df[col].fillna(mean_val)
        
        elif op == TransformOp.IMPUTE_MODE:
            columns = params["columns"]
            for col in columns:
                if col in result_df.columns:
                    mode_val = result_df[col].mode()
                    if len(mode_val) > 0:
                        result_df[col] = result_df[col].fillna(mode_val.iloc[0])
        
        elif op == TransformOp.CAST_TYPE:
            mapping = params["mapping"]
            for col, dtype in mapping.items():
                if col in result_df.columns:
                    try:
                        result_df[col] = result_df[col].astype(dtype)
                    except (ValueError, TypeError) as e:
                        raise ValueError(f"Failed to cast column {col} to {dtype}: {e}")
        
        elif op == TransformOp.TRIM_STRINGS:
            columns = params["columns"]
            for col in columns:
                if col in result_df.columns and result_df[col].dtype == 'object':
                    result_df[col] = result_df[col].astype(str).str.strip()
        
        elif op == TransformOp.STANDARDIZE_DATES:
            columns = params["columns"]
            date_format = params.get("format", None)
            for col in columns:
                if col in result_df.columns:
                    try:
                        if date_format:
                            result_df[col] = pd.to_datetime(result_df[col], format=date_format, errors='coerce')
                        else:
                            # Try auto-detection
                            result_df[col] = pd.to_datetime(result_df[col], errors='coerce', infer_datetime_format=True)
                    except Exception as e:
                        raise ValueError(f"Failed to standardize dates in column {col}: {e}")
        
        elif op == TransformOp.STANDARDIZE_COLUMN_NAMES:
            # Standardize all column names: lowercase, replace spaces with underscores, remove special chars
            new_columns = {}
            for col in result_df.columns:
                new_name = str(col).lower().strip()
                # Replace spaces and common separators with underscores
                new_name = new_name.replace(' ', '_').replace('-', '_').replace('.', '_')
                # Remove special characters, keep alphanumeric and underscores
                new_name = ''.join(c for c in new_name if c.isalnum() or c == '_')
                # Remove multiple consecutive underscores
                while '__' in new_name:
                    new_name = new_name.replace('__', '_')
                # Remove leading/trailing underscores
                new_name = new_name.strip('_')
                # Ensure not empty
                if not new_name:
                    new_name = f"column_{col}"
                if new_name != col:
                    new_columns[col] = new_name
            if new_columns:
                result_df = result_df.rename(columns=new_columns)
        
        elif op == TransformOp.FIX_MISSPELLINGS:
            columns = params["columns"]
            reference_dict = params.get("reference_dict", {})
            
            for col in columns:
                if col in result_df.columns and result_df[col].dtype == 'object':
                    if reference_dict:
                        # Use provided reference dictionary
                        result_df[col] = result_df[col].replace(reference_dict)
                    else:
                        # Auto-detect and fix using fuzzy matching
                        from difflib import get_close_matches
                        unique_values = result_df[col].dropna().unique()
                        counts = result_df[col].value_counts()
                        corrections = {}
                        
                        for val in unique_values:
                            # Find similar values (threshold 0.8 = 80% similarity)
                            similar = get_close_matches(
                                str(val), 
                                [str(v) for v in unique_values if v != val], 
                                n=3, 
                                cutoff=0.8
                            )
                            if similar:
                                # Most common similar value is likely correct
                                similar_vals = [v for v in unique_values if str(v) in similar]
                                if similar_vals:
                                    most_common = max(similar_vals, key=lambda x: counts.get(x, 0))
                                    if counts.get(most_common, 0) > counts.get(val, 0) * 1.5:
                                        # Only correct if the "correct" version appears significantly more
                                        corrections[val] = most_common
                        
                        if corrections:
                            result_df[col] = result_df[col].replace(corrections)
        
        elif op == TransformOp.CLIP_IQR:
            columns = params["columns"]
            k = params.get("k", 1.5)
            for col in columns:
                if col in result_df.columns and result_df[col].dtype in ['int64', 'float64']:
                    Q1 = result_df[col].quantile(0.25)
                    Q3 = result_df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - k * IQR
                    upper_bound = Q3 + k * IQR
                    result_df[col] = result_df[col].clip(lower=lower_bound, upper=upper_bound)
        
        elif op == TransformOp.DROP_COLUMNS:
            columns = params["columns"]
            result_df = result_df.drop(columns=columns, errors='ignore')
        
        elif op == TransformOp.RENAME_COLUMNS:
            mapping = params["mapping"]
            result_df = result_df.rename(columns=mapping)
        
        else:
            raise ValueError(f"Unknown transform operation: {op}")
        
        return result_df
    
    except Exception as e:
        raise ValueError(f"Transform {op} failed: {e}")

