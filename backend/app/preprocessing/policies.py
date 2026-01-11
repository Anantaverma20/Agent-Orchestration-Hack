"""Guardrails and policies for preprocessing pipeline."""

from typing import Dict, Any, List, Optional
from enum import Enum
from pydantic import BaseModel, Field

from ..orchestration.state import PreprocessingState


class PolicyAction(str, Enum):
    """Policy action types."""
    ALLOW = "ALLOW"
    STOP = "STOP"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"


class PolicyResult(BaseModel):
    """Result of a policy check."""
    
    allowed: bool = Field(..., description="Whether the action is allowed")
    reason: str = Field(..., description="Reason for the decision")
    action: PolicyAction = Field(..., description="Recommended action")
    
    class Config:
        use_enum_values = True


def data_loss_guard(state: PreprocessingState, threshold: float = 0.05) -> PolicyResult:
    """
    Guard against excessive data loss.
    
    Args:
        state: Current pipeline state
        threshold: Maximum allowed rows_dropped_pct (default 0.05 = 5%)
    
    Returns:
        PolicyResult
    """
    rows_dropped_pct = state["last_metrics"].get("rows_dropped_pct", 0.0)
    
    if rows_dropped_pct > threshold:
        return PolicyResult(
            allowed=False,
            reason=f"Data loss exceeds threshold: {rows_dropped_pct:.2%} > {threshold:.2%}",
            action=PolicyAction.APPROVAL_REQUIRED
        )
    
    return PolicyResult(
        allowed=True,
        reason=f"Data loss within acceptable range: {rows_dropped_pct:.2%}",
        action=PolicyAction.ALLOW
    )


def schema_guard(state: PreprocessingState, required_columns: List[str]) -> PolicyResult:
    """
    Guard against dropping required columns.
    
    Args:
        state: Current pipeline state
        required_columns: List of columns that cannot be dropped
    
    Returns:
        PolicyResult
    """
    if not required_columns:
        return PolicyResult(
            allowed=True,
            reason="No required columns specified",
            action=PolicyAction.ALLOW
        )
    
    # Check last action to see if it dropped a required column
    if state["action_history"]:
        last_action = state["action_history"][-1]["action"]
        if last_action.get("op") == "drop_columns":
            dropped_cols = last_action.get("params", {}).get("columns", [])
            dropped_required = [col for col in dropped_cols if col in required_columns]
            
            if dropped_required:
                return PolicyResult(
                    allowed=False,
                    reason=f"Attempted to drop required columns: {dropped_required}",
                    action=PolicyAction.STOP
                )
    
    return PolicyResult(
        allowed=True,
        reason="No required columns were dropped",
        action=PolicyAction.ALLOW
    )


def pii_guard(state: PreprocessingState) -> PolicyResult:
    """
    Guard against PII exposure (stub for MVP).
    
    Args:
        state: Current pipeline state
    
    Returns:
        PolicyResult
    """
    # TODO: Implement PII detection
    # For MVP, this is a stub that always allows
    # In production, would check for PII patterns and stop if detected
    
    return PolicyResult(
        allowed=True,
        reason="PII guard not implemented (stub)",
        action=PolicyAction.ALLOW
    )


def loop_guard(state: PreprocessingState, no_improvement_threshold: int = 2) -> PolicyResult:
    """
    Guard against infinite loops and lack of progress.
    
    Args:
        state: Current pipeline state
        no_improvement_threshold: Number of actions without improvement before stopping
    
    Returns:
        PolicyResult
    """
    action_history = state["action_history"]
    
    if len(action_history) < no_improvement_threshold:
        return PolicyResult(
            allowed=True,
            reason="Not enough actions to detect loop",
            action=PolicyAction.ALLOW
        )
    
    # Check for no improvement in last N actions
    # Compare improvement scores from recent actions
    if len(action_history) >= no_improvement_threshold:
        recent_scores = []
        for action in action_history[-no_improvement_threshold:]:
            # Check if metrics improved (negative deltas for bad metrics are good)
            metrics_delta = action.get("metrics_delta", {})
            null_delta = metrics_delta.get("null_rate_delta", 0)
            dup_delta = metrics_delta.get("dup_count_delta", 0)
            outlier_delta = metrics_delta.get("outlier_count_delta", 0)
            # Improvement means reduction in bad metrics (negative deltas)
            improved = (null_delta < 0) or (dup_delta < 0) or (outlier_delta < 0)
            recent_scores.append(improved)
        
        if not any(recent_scores):
            return PolicyResult(
                allowed=False,
                reason=f"No improvement detected in last {no_improvement_threshold} actions",
                action=PolicyAction.STOP
            )
    
    # Check for repeated error signatures
    if state.get("error_signature"):
        # Count occurrences of same error
        error_count = sum(
            1 for action in action_history
            if action.get("error_signature") == state["error_signature"]
        )
        
        if error_count >= 3:
            return PolicyResult(
                allowed=False,
                reason=f"Repeated error signature detected: {state['error_signature']}",
                action=PolicyAction.STOP
            )
    
    return PolicyResult(
        allowed=True,
        reason="No loop detected",
        action=PolicyAction.ALLOW
    )


def check_all_guardrails(
    state: PreprocessingState,
    required_columns: Optional[List[str]] = None
) -> List[PolicyResult]:
    """
    Run all guardrails and return results.
    
    Args:
        state: Current pipeline state
        required_columns: Optional list of required columns
    
    Returns:
        List of PolicyResult objects
    """
    results = []
    
    # Data loss guard
    results.append(data_loss_guard(state))
    
    # Schema guard
    if required_columns:
        results.append(schema_guard(state, required_columns))
    
    # PII guard
    results.append(pii_guard(state))
    
    # Loop guard
    results.append(loop_guard(state))
    
    return results


def should_stop(state: PreprocessingState, required_columns: Optional[List[str]] = None) -> tuple[bool, Optional[str]]:
    """
    Check if pipeline should stop based on guardrails.
    
    Args:
        state: Current pipeline state
        required_columns: Optional list of required columns
    
    Returns:
        Tuple of (should_stop, reason)
    """
    results = check_all_guardrails(state, required_columns)
    
    for result in results:
        if result.action == PolicyAction.STOP:
            return True, result.reason
        if result.action == PolicyAction.APPROVAL_REQUIRED:
            return True, f"APPROVAL_REQUIRED: {result.reason}"
    
    return False, None

