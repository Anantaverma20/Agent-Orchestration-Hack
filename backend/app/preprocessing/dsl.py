"""
Transform DSL Schema - Allowlisted preprocessing operations.

This module defines the strict schema for transform actions that agents can propose.
Only operations in the allowlist are permitted.
"""

from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, field_validator


class TransformOp(str, Enum):
    """Allowlisted transform operations."""
    
    DROP_DUPLICATES = "drop_duplicates"
    IMPUTE_MEDIAN = "impute_median"
    IMPUTE_MEAN = "impute_mean"
    IMPUTE_MODE = "impute_mode"
    CAST_TYPE = "cast_type"
    TRIM_STRINGS = "trim_strings"
    STANDARDIZE_DATES = "standardize_dates"
    STANDARDIZE_COLUMN_NAMES = "standardize_column_names"
    FIX_MISSPELLINGS = "fix_misspellings"
    CLIP_IQR = "clip_iqr"
    DROP_COLUMNS = "drop_columns"
    RENAME_COLUMNS = "rename_columns"


class TransformAction(BaseModel):
    """A single transform action with operation and parameters."""
    
    op: TransformOp = Field(..., description="The transform operation to perform")
    params: Dict[str, Any] = Field(default_factory=dict, description="Operation-specific parameters")
    
    @field_validator('op')
    @classmethod
    def validate_op(cls, v):
        """Ensure operation is in allowlist."""
        if v not in TransformOp:
            raise ValueError(f"Operation {v} is not in allowlist. Allowed: {list(TransformOp)}")
        return v
    
    def validate_params(self) -> bool:
        """Validate parameters based on operation type."""
        op = self.op
        
        if op == TransformOp.DROP_DUPLICATES:
            # Optional: subset parameter
            return True
        
        elif op in (TransformOp.IMPUTE_MEDIAN, TransformOp.IMPUTE_MEAN, TransformOp.IMPUTE_MODE, TransformOp.TRIM_STRINGS):
            # Requires: columns (list of strings)
            if "columns" not in self.params:
                raise ValueError(f"{op} requires 'columns' parameter")
            if not isinstance(self.params["columns"], list):
                raise ValueError(f"{op} 'columns' must be a list")
            return True
        
        elif op == TransformOp.STANDARDIZE_COLUMN_NAMES:
            # No parameters needed - operates on all columns
            return True
        
        elif op == TransformOp.FIX_MISSPELLINGS:
            # Requires: columns (list) and optional reference_dict
            if "columns" not in self.params:
                raise ValueError(f"{op} requires 'columns' parameter")
            if not isinstance(self.params["columns"], list):
                raise ValueError(f"{op} 'columns' must be a list")
            # reference_dict is optional
            return True
        
        elif op == TransformOp.CAST_TYPE:
            # Requires: mapping (dict of column -> type)
            if "mapping" not in self.params:
                raise ValueError(f"{op} requires 'mapping' parameter")
            if not isinstance(self.params["mapping"], dict):
                raise ValueError(f"{op} 'mapping' must be a dict")
            return True
        
        elif op == TransformOp.STANDARDIZE_DATES:
            # Requires: columns (list), optional: format
            if "columns" not in self.params:
                raise ValueError(f"{op} requires 'columns' parameter")
            if not isinstance(self.params["columns"], list):
                raise ValueError(f"{op} 'columns' must be a list")
            return True
        
        elif op == TransformOp.CLIP_IQR:
            # Requires: columns (list), optional: k (default 1.5)
            if "columns" not in self.params:
                raise ValueError(f"{op} requires 'columns' parameter")
            if not isinstance(self.params["columns"], list):
                raise ValueError(f"{op} 'columns' must be a list")
            return True
        
        elif op == TransformOp.DROP_COLUMNS:
            # Requires: columns (list)
            if "columns" not in self.params:
                raise ValueError(f"{op} requires 'columns' parameter")
            if not isinstance(self.params["columns"], list):
                raise ValueError(f"{op} 'columns' must be a list")
            return True
        
        elif op == TransformOp.RENAME_COLUMNS:
            # Requires: mapping (dict of old_name -> new_name)
            if "mapping" not in self.params:
                raise ValueError(f"{op} requires 'mapping' parameter")
            if not isinstance(self.params["mapping"], dict):
                raise ValueError(f"{op} 'mapping' must be a dict")
            return True
        
        return True


class AgentActionResponse(BaseModel):
    """Response from an executor agent deciding on an action."""
    
    action: TransformAction = Field(..., description="The transform action to execute")
    reason: str = Field(..., description="Explanation for why this action was chosen")
    target_issue: str = Field(..., description="The issue this action addresses (duplicates|nulls|outliers|type_mismatch)")
    stop: bool = Field(default=False, description="Whether the agent wants to stop (no more actions needed)")
    
    def validate(self) -> bool:
        """Validate the action and its parameters."""
        return self.action.validate_params()


def validate_transform_action(action_dict: Dict[str, Any]) -> TransformAction:
    """
    Validate and create a TransformAction from a dictionary.
    
    Raises ValueError if operation is not allowlisted or parameters are invalid.
    """
    try:
        action = TransformAction(**action_dict)
        action.validate_params()
        return action
    except Exception as e:
        raise ValueError(f"Invalid transform action: {e}")


def get_allowed_ops_for_agent(agent_name: str) -> List[TransformOp]:
    """Get the list of allowed operations for a specific agent."""
    if agent_name == "SchemaFixAgent":
        return [TransformOp.CAST_TYPE, TransformOp.RENAME_COLUMNS]
    elif agent_name == "CleaningAgent":
        return [
            TransformOp.IMPUTE_MEDIAN,
            TransformOp.IMPUTE_MEAN,
            TransformOp.IMPUTE_MODE,
            TransformOp.DROP_DUPLICATES,
            TransformOp.TRIM_STRINGS,
            TransformOp.STANDARDIZE_DATES,
            TransformOp.FIX_MISSPELLINGS,
        ]
    elif agent_name == "SchemaFixAgent":
        return [
            TransformOp.CAST_TYPE,
            TransformOp.RENAME_COLUMNS,
            TransformOp.STANDARDIZE_COLUMN_NAMES,
        ]
    elif agent_name == "OutlierAgent":
        return [TransformOp.CLIP_IQR, TransformOp.DROP_COLUMNS]
    else:
        return list(TransformOp)  # All ops allowed for unknown agents

