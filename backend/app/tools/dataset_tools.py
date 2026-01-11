"""Dataset loading and saving tools."""

import pandas as pd
from typing import Optional
from pathlib import Path
import os


def load_dataset(run_id: str, step_id: Optional[str] = None) -> pd.DataFrame:
    """
    Load dataset from storage.
    
    Args:
        run_id: The run identifier
        step_id: Optional step identifier to load a specific version. If None, loads current.
    
    Returns:
        DataFrame loaded from storage
    
    Raises:
        FileNotFoundError: If dataset file doesn't exist
    """
    if step_id:
        file_path = Path(f"data/{run_id}/versions/step_{step_id}.csv")
    else:
        file_path = Path(f"data/{run_id}/current.csv")
    
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    
    try:
        return pd.read_csv(file_path, encoding='utf-8', low_memory=False)
    except UnicodeDecodeError:
        # Fallback to latin-1 if utf-8 fails
        return pd.read_csv(file_path, encoding='latin-1', low_memory=False)


def save_dataset(run_id: str, df: pd.DataFrame, step_id: Optional[str] = None) -> str:
    """
    Save dataset to storage.
    
    Args:
        run_id: The run identifier
        df: DataFrame to save
        step_id: Optional step identifier for versioning. If None, saves as current.
    
    Returns:
        Path where dataset was saved
    """
    if step_id:
        save_dir = Path(f"data/{run_id}/versions")
        file_path = save_dir / f"step_{step_id}.csv"
    else:
        save_dir = Path(f"data/{run_id}")
        file_path = save_dir / "current.csv"
    
    # Create directory if it doesn't exist
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save dataset
    df.to_csv(file_path, index=False, encoding='utf-8')
    
    return str(file_path)

