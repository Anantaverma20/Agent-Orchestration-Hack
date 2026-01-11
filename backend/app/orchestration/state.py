"""LangGraph state schema for preprocessing pipeline."""

from typing import Dict, List, Optional, Any, TypedDict, Annotated
from langgraph.graph.message import add_messages


class PreprocessingState(TypedDict):
    """State schema for the preprocessing pipeline."""
    
    # Dataset reference
    dataset_ref: str  # Path to current dataset
    run_id: str  # Run identifier
    
    # Action history
    action_history: List[Dict[str, Any]]  # List of {agent, action, metrics_delta, artifact_ids, step_id}
    
    # Budget tracking
    remaining_budget: Dict[str, int]  # {agent_name: int, total: int}
    
    # Metrics
    last_metrics: Dict[str, Any]  # null_rate, dup_count, outlier_count, rows_dropped_pct, row_count, col_count
    
    # Improvement tracking
    improvement_score: float  # Computed from metrics deltas
    
    # Stop conditions
    stop_reason: Optional[str]  # Why pipeline stopped
    
    # Status
    status: str  # "running", "completed", "stopped", "approval_required"
    
    # Artifacts and reports
    schema_diff: Optional[Dict[str, Any]]  # Schema differences detected
    dq_report: Optional[Dict[str, Any]]  # Data quality report
    postcheck_report: Optional[Dict[str, Any]]  # Post-processing check report
    
    # Error tracking
    error_signature: Optional[str]  # Signature of repeated errors for loop detection


def create_initial_state(
    run_id: str,
    dataset_path: str,
    max_actions_per_agent: int = 10,  # Increased for large datasets
    max_total_actions: int = 30  # Increased for large datasets
) -> PreprocessingState:
    """
    Create initial state for a preprocessing run.
    
    Args:
        run_id: Run identifier
        dataset_path: Path to initial dataset
        max_actions_per_agent: Maximum actions per agent
        max_total_actions: Maximum total actions across all agents
    
    Returns:
        Initial PreprocessingState
    """
    return PreprocessingState(
        dataset_ref=dataset_path,
        run_id=run_id,
        action_history=[],
        remaining_budget={
            "SchemaFixAgent": max_actions_per_agent,
            "CleaningAgent": max_actions_per_agent,
            "OutlierAgent": max_actions_per_agent,
            "total": max_total_actions,
        },
        last_metrics={
            "null_rate": 0.0,
            "dup_count": 0,
            "outlier_count": 0,
            "rows_dropped_pct": 0.0,
            "row_count": 0,
            "col_count": 0,
        },
        improvement_score=0.0,
        stop_reason=None,
        status="running",
        schema_diff=None,
        dq_report=None,
        postcheck_report=None,
        error_signature=None,
    )


def update_state_with_action(
    state: PreprocessingState,
    agent_name: str,
    action: Dict[str, Any],
    metrics_before: Dict[str, Any],
    metrics_after: Dict[str, Any],
    metrics_delta: Dict[str, Any],
    step_id: str,
    artifact_ids: List[str],
) -> PreprocessingState:
    """
    Update state after an agent action.
    
    Args:
        state: Current state
        agent_name: Name of agent that performed action
        action: Transform action dictionary
        metrics_before: Metrics before action
        metrics_after: Metrics after action
        metrics_delta: Metrics delta
        step_id: Step ID for this action
        artifact_ids: List of artifact IDs created
    
    Returns:
        Updated state
    """
    # Update action history
    action_entry = {
        "agent": agent_name,
        "action": action,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "metrics_delta": metrics_delta,
        "step_id": step_id,
        "artifact_ids": artifact_ids,
    }
    
    new_history = state["action_history"] + [action_entry]
    
    # Update budget
    new_budget = state["remaining_budget"].copy()
    if agent_name in new_budget:
        new_budget[agent_name] = max(0, new_budget[agent_name] - 1)
    new_budget["total"] = max(0, new_budget["total"] - 1)
    
    # Update metrics
    new_metrics = metrics_after.copy()
    
    # Compute improvement score
    from ..tools.metrics_tools import compute_improvement_score
    improvement_score = compute_improvement_score(metrics_delta)
    
    return PreprocessingState(
        dataset_ref=state["dataset_ref"],
        run_id=state["run_id"],
        action_history=new_history,
        remaining_budget=new_budget,
        last_metrics=new_metrics,
        improvement_score=improvement_score,
        stop_reason=state["stop_reason"],
        status=state["status"],
        schema_diff=state["schema_diff"],
        dq_report=state["dq_report"],
        postcheck_report=state["postcheck_report"],
        error_signature=state["error_signature"],
    )

