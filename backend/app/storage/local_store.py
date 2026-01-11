"""Local file storage abstraction for dataset versioning."""

import pandas as pd
from pathlib import Path
from typing import Optional
import os


class LocalStore:
    """Manages local file storage for datasets with versioning."""
    
    def __init__(self, base_dir: str = "data"):
        """
        Initialize local store.
        
        Args:
            base_dir: Base directory for storing datasets
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
    
    def save_version(self, run_id: str, df: pd.DataFrame, step_id: str) -> str:
        """
        Save a dataset version.
        
        Args:
            run_id: The run identifier
            df: DataFrame to save
            step_id: Step identifier for versioning
        
        Returns:
            Path where dataset was saved
        """
        versions_dir = self.base_dir / run_id / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = versions_dir / f"step_{step_id}.csv"
        df.to_csv(file_path, index=False, encoding='utf-8')
        
        return str(file_path)
    
    def load_version(self, run_id: str, step_id: Optional[str] = None) -> pd.DataFrame:
        """
        Load a dataset version.
        
        Args:
            run_id: The run identifier
            step_id: Optional step identifier. If None, loads current version.
        
        Returns:
            DataFrame loaded from storage
        
        Raises:
            FileNotFoundError: If dataset file doesn't exist
        """
        if step_id:
            file_path = self.base_dir / run_id / "versions" / f"step_{step_id}.csv"
        else:
            file_path = self.base_dir / run_id / "current.csv"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found at {file_path}")
        
        try:
            return pd.read_csv(file_path, encoding='utf-8', low_memory=False)
        except UnicodeDecodeError:
            # Fallback to latin-1 if utf-8 fails
            return pd.read_csv(file_path, encoding='latin-1', low_memory=False)
    
    def save_current(self, run_id: str, df: pd.DataFrame) -> str:
        """
        Save the current dataset version.
        
        Args:
            run_id: The run identifier
            df: DataFrame to save
        
        Returns:
            Path where dataset was saved
        """
        run_dir = self.base_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = run_dir / "current.csv"
        df.to_csv(file_path, index=False, encoding='utf-8')
        
        return str(file_path)
    
    def get_current_path(self, run_id: str) -> str:
        """
        Get the path to the current dataset.
        
        Args:
            run_id: The run identifier
        
        Returns:
            Path to current dataset file
        """
        return str(self.base_dir / run_id / "current.csv")
    
    def version_exists(self, run_id: str, step_id: str) -> bool:
        """
        Check if a version exists.
        
        Args:
            run_id: The run identifier
            step_id: Step identifier
        
        Returns:
            True if version exists, False otherwise
        """
        file_path = self.base_dir / run_id / "versions" / f"step_{step_id}.csv"
        return file_path.exists()
    
    def list_versions(self, run_id: str) -> list[str]:
        """
        List all version step IDs for a run.
        
        Args:
            run_id: The run identifier
        
        Returns:
            List of step IDs (without "step_" prefix)
        """
        versions_dir = self.base_dir / run_id / "versions"
        if not versions_dir.exists():
            return []
        
        step_ids = []
        for file_path in versions_dir.glob("step_*.csv"):
            step_id = file_path.stem.replace("step_", "")
            step_ids.append(step_id)
        
        return sorted(step_ids)

