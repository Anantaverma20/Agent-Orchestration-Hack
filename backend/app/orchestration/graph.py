"""LangGraph orchestration for agent-driven preprocessing pipeline."""

from typing import Dict, Any, Literal
from langgraph.graph import StateGraph, END
import pandas as pd
import uuid

from .state import PreprocessingState, create_initial_state, update_state_with_action
from ..storage.local_store import LocalStore
from ..storage.mongo_store import MongoStore
from ..tools.dataset_tools import load_dataset, save_dataset
from ..tools.transform_tools import apply_transform
from ..tools.metrics_tools import compute_metrics, compare_metrics
from ..tools.artifact_tools import initialize_artifact_tools, create_artifact
from ..tools.analysis_tools import (
    analyze_numeric_distribution,
    detect_date_format,
    detect_misspellings,
    analyze_column_names,
)
from ..agents import SchemaFixAgent, CleaningAgent, OutlierAgent
from ..llm.client import create_llm_client
from ..preprocessing.policies import check_all_guardrails, should_stop
from ..preprocessing.dsl import TransformAction


class PreprocessingGraph:
    """LangGraph-based preprocessing pipeline with agent-driven execution."""
    
    def __init__(
        self,
        llm_client_type: str = "stub",
        mongo_uri: str = None,
        local_store: LocalStore = None,
    ):
        """
        Initialize preprocessing graph.
        
        Args:
            llm_client_type: Type of LLM client ("openai" or "stub")
            mongo_uri: MongoDB connection URI
            local_store: LocalStore instance (creates new if None)
        """
        self.llm_client = create_llm_client(llm_client_type)
        self.local_store = local_store or LocalStore()
        self.mongo_store = MongoStore(connection_uri=mongo_uri)
        
        # Initialize artifact tools
        initialize_artifact_tools(self.mongo_store)
        
        # Create agents
        self.schema_fix_agent = SchemaFixAgent(self.llm_client)
        self.cleaning_agent = CleaningAgent(self.llm_client)
        self.outlier_agent = OutlierAgent(self.llm_client)
        
        # Build graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state graph."""
        workflow = StateGraph(PreprocessingState)
        
        # Add nodes
        workflow.add_node("ingest", self._ingest_node)
        workflow.add_node("schema_check", self._schema_check_node)
        workflow.add_node("schema_fix_agent", self._schema_fix_agent_node)
        workflow.add_node("dq_check", self._dq_check_node)
        workflow.add_node("cleaning_agent", self._cleaning_agent_node)
        workflow.add_node("outlier_agent", self._outlier_agent_node)
        workflow.add_node("postcheck", self._postcheck_node)
        workflow.add_node("guardrails", self._guardrails_node)
        workflow.add_node("publish", self._publish_node)
        workflow.add_node("stop", self._stop_node)
        
        # Define flow
        workflow.set_entry_point("ingest")
        workflow.add_edge("ingest", "schema_check")
        workflow.add_edge("schema_check", "schema_fix_agent")
        workflow.add_edge("schema_fix_agent", "dq_check")
        workflow.add_edge("dq_check", "cleaning_agent")
        workflow.add_edge("cleaning_agent", "outlier_agent")
        workflow.add_edge("outlier_agent", "postcheck")
        workflow.add_edge("postcheck", "guardrails")
        workflow.add_conditional_edges(
            "guardrails",
            self._should_publish,
            {
                "publish": "publish",
                "stop": "stop",
            }
        )
        workflow.add_edge("publish", END)
        workflow.add_edge("stop", END)
        
        return workflow.compile()
    
    def _ingest_node(self, state: PreprocessingState) -> PreprocessingState:
        """Ingest dataset and initialize state."""
        # Load dataset
        try:
            df = pd.read_csv(state["dataset_ref"], encoding='utf-8', low_memory=False)
        except UnicodeDecodeError:
            # Fallback to latin-1 if utf-8 fails
            df = pd.read_csv(state["dataset_ref"], encoding='latin-1', low_memory=False)
        
        # Save initial version
        run_id = state.get("run_id") or str(uuid.uuid4())
        self.local_store.save_current(run_id, df)
        
        # Compute initial metrics
        metrics = compute_metrics(df)
        
        # Create initial state if needed
        if "run_id" not in state or state["run_id"] != run_id:
            state = create_initial_state(run_id, state["dataset_ref"])
        
        # Update state
        state["last_metrics"] = metrics
        state["dataset_ref"] = self.local_store.get_current_path(run_id)
        
        # Log to MongoDB
        self.mongo_store.create_or_update_run(run_id, "running")
        
        return state
    
    def _schema_check_node(self, state: PreprocessingState) -> PreprocessingState:
        """Perform enhanced schema check with column name analysis and data type insights."""
        run_id = state["run_id"]
        df = load_dataset(run_id)
        
        # Analyze column names
        column_name_analysis = analyze_column_names(df)
        
        # Analyze numeric columns for imputation strategy
        numeric_imputation_strategy = {}
        for col in df.select_dtypes(include=['int64', 'float64']).columns:
            if df[col].isnull().any():
                analysis = analyze_numeric_distribution(df, col)
                numeric_imputation_strategy[col] = analysis
        
        # Detect date format issues
        date_format_issues = {}
        for col in df.select_dtypes(include=['object']).columns:
            # Sample to check if it's a date column
            sample = df[col].dropna().head(10)
            if len(sample) > 0:
                # Try to parse as date
                try:
                    # Check if at least 50% can be parsed as dates
                    date_count = 0
                    for val in sample:
                        try:
                            pd.to_datetime(str(val), errors='raise')
                            date_count += 1
                        except:
                            pass
                    
                    if date_count / len(sample) >= 0.5:
                        detected_format = detect_date_format(df[col])
                        date_format_issues[col] = {
                            "is_date": True,
                            "detected_format": detected_format,
                            "sample_values": [str(v) for v in sample.head(3).tolist()],
                        }
                except:
                    pass
        
        # Detect misspellings in categorical columns
        misspelling_issues = {}
        for col in df.select_dtypes(include=['object']).columns:
            if df[col].nunique() < 100:  # Only check columns with reasonable number of unique values
                corrections = detect_misspellings(df, col, threshold=0.8)
                if corrections:
                    misspelling_issues[col] = corrections
        
        schema_info = {
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "row_count": len(df),
            "column_name_analysis": column_name_analysis,
            "numeric_imputation_strategy": numeric_imputation_strategy,
            "date_format_issues": date_format_issues,
            "misspelling_issues": misspelling_issues,
        }
        
        state["schema_diff"] = schema_info
        
        # Create artifact
        artifact_id = create_artifact(run_id, "schema_diff", schema_info)
        step_id = self.mongo_store.create_step(
            run_id, "schema_check", metrics_after=state["last_metrics"]
        )
        
        return state
    
    def _schema_fix_agent_node(self, state: PreprocessingState) -> PreprocessingState:
        """Schema fix agent loop."""
        return self._agent_loop(state, self.schema_fix_agent, "SchemaFixAgent")
    
    def _dq_check_node(self, state: PreprocessingState) -> PreprocessingState:
        """Perform deterministic data quality check."""
        run_id = state["run_id"]
        df = load_dataset(run_id)
        metrics = compute_metrics(df)
        
        # Enhanced DQ report with detailed null information
        null_columns = []
        null_counts = {}
        numeric_cols_with_nulls = []
        string_cols_with_nulls = []
        
        for col in df.columns:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                null_columns.append(col)
                null_counts[col] = int(null_count)
                if df[col].dtype in ['int64', 'float64']:
                    numeric_cols_with_nulls.append(col)
                elif df[col].dtype == 'object':
                    string_cols_with_nulls.append(col)
        
        # Sort by null count (descending)
        null_columns_sorted = sorted(null_columns, key=lambda x: null_counts[x], reverse=True)
        
        dq_report = {
            "null_columns": null_columns_sorted[:20],  # Top 20 columns with nulls
            "null_counts": {k: null_counts[k] for k in null_columns_sorted[:20]},
            "numeric_cols_with_nulls": numeric_cols_with_nulls[:15],
            "string_cols_with_nulls": string_cols_with_nulls[:15],
            "total_null_columns": len(null_columns),
            "duplicate_count": int(df.duplicated().sum()),
            "outlier_count": metrics["outlier_count"],
            "total_rows": len(df),
            "total_columns": len(df.columns),
        }
        
        state["dq_report"] = dq_report
        state["last_metrics"] = metrics
        
        # Create artifact
        artifact_id = create_artifact(run_id, "dq_report", dq_report)
        step_id = self.mongo_store.create_step(
            run_id, "dq_check", metrics_after=metrics
        )
        
        return state
    
    def _cleaning_agent_node(self, state: PreprocessingState) -> PreprocessingState:
        """Cleaning agent loop."""
        return self._agent_loop(state, self.cleaning_agent, "CleaningAgent")
    
    def _outlier_agent_node(self, state: PreprocessingState) -> PreprocessingState:
        """Outlier agent loop."""
        return self._agent_loop(state, self.outlier_agent, "OutlierAgent")
    
    def _agent_loop(
        self,
        state: PreprocessingState,
        agent: Any,
        agent_name: str
    ) -> PreprocessingState:
        """
        Execute agent in a bounded loop.
        
        Args:
            state: Current state
            agent: Agent instance
            agent_name: Name of agent
        
        Returns:
            Updated state
        """
        run_id = state["run_id"]
        budget = state["remaining_budget"]
        
        # Check budget
        if budget.get(agent_name, 0) <= 0 or budget.get("total", 0) <= 0:
            return state
        
        max_iterations = min(budget.get(agent_name, 0), budget.get("total", 0))
        
        for iteration in range(max_iterations):
            # Check budget again
            if state["remaining_budget"].get(agent_name, 0) <= 0:
                break
            if state["remaining_budget"].get("total", 0) <= 0:
                break
            
            # Load current dataset
            df = load_dataset(run_id)
            metrics_before = compute_metrics(df)
            
            # Get column names and types for context
            column_info = {
                "columns": list(df.columns),
                "numeric_columns": list(df.select_dtypes(include=['int64', 'float64']).columns),
                "string_columns": list(df.select_dtypes(include=['object']).columns),
            }
            
            # Build context for agent
            context = {
                "metrics": metrics_before,
                "dq_report": state.get("dq_report", {}),
                "schema_diff": state.get("schema_diff", {}),
                "action_history": state["action_history"],
                "allowed_ops": agent.allowed_ops,
                "column_info": column_info,
                "constraints": {
                    "max_actions": agent.max_actions,
                    "remaining_budget": state["remaining_budget"],
                },
            }
            
            # Agent decides action
            action_response = agent.decide_action(context)
            
            # Check if agent wants to stop
            if action_response.stop:
                break
            
            # Execute action
            try:
                # Apply transform
                df_after = apply_transform(df, action_response.action)
                
                # Save version
                step_id = str(uuid.uuid4())
                self.local_store.save_version(run_id, df_after, step_id)
                self.local_store.save_current(run_id, df_after)
                
                # Compute metrics after
                metrics_after = compute_metrics(df_after)
                metrics_delta = compare_metrics(metrics_before, metrics_after)
                
                # Create artifacts
                artifact_ids = []
                artifact_ids.append(
                    create_artifact(
                        run_id,
                        step_id,
                        "action_proposed",
                        action_response.dict()
                    )
                )
                artifact_ids.append(
                    create_artifact(
                        run_id,
                        step_id,
                        "metrics_delta",
                        metrics_delta
                    )
                )
                
                # Log step to MongoDB
                self.mongo_store.create_step(
                    run_id,
                    "agent_action",
                    agent_name=agent_name,
                    action=action_response.action.dict(),
                    metrics_before=metrics_before,
                    metrics_after=metrics_after,
                )
                
                # Update state
                state = update_state_with_action(
                    state,
                    agent_name,
                    action_response.action.dict(),
                    metrics_before,
                    metrics_after,
                    metrics_delta,
                    step_id,
                    artifact_ids,
                )
                
                # Check guardrails on updated state
                guardrail_results = check_all_guardrails(state)
                should_stop_flag, stop_reason = should_stop(state)
                
                if should_stop_flag:
                    state["stop_reason"] = stop_reason
                    if "APPROVAL_REQUIRED" in stop_reason:
                        state["status"] = "approval_required"
                    else:
                        state["status"] = "stopped"
                    break
                
                # Update dataset ref
                state["dataset_ref"] = self.local_store.get_current_path(run_id)
                
            except Exception as e:
                # Log error and stop this agent
                state["stop_reason"] = f"Error in {agent_name}: {e}"
                state["status"] = "stopped"
                break
        
        return state
    
    def _postcheck_node(self, state: PreprocessingState) -> PreprocessingState:
        """Perform post-processing check."""
        run_id = state["run_id"]
        df = load_dataset(run_id)
        metrics = compute_metrics(df)
        
        postcheck_report = {
            "final_metrics": metrics,
            "total_actions": len(state["action_history"]),
            "improvement_score": state["improvement_score"],
        }
        
        state["postcheck_report"] = postcheck_report
        state["last_metrics"] = metrics
        
        # Create artifact
        create_artifact(run_id, "postcheck", postcheck_report)
        self.mongo_store.create_step(run_id, "postcheck", metrics_after=metrics)
        
        return state
    
    def _guardrails_node(self, state: PreprocessingState) -> PreprocessingState:
        """Run final guardrails check."""
        # Guardrails are checked during agent loops, but this is final check
        should_stop_flag, stop_reason = should_stop(state)
        
        if should_stop_flag:
            state["stop_reason"] = stop_reason
            if "APPROVAL_REQUIRED" in stop_reason:
                state["status"] = "approval_required"
            else:
                state["status"] = "stopped"
        else:
            state["status"] = "completed"
        
        return state
    
    def _should_publish(self, state: PreprocessingState) -> Literal["publish", "stop"]:
        """Determine if should publish or stop."""
        if state["status"] in ["completed"]:
            return "publish"
        return "stop"
    
    def _publish_node(self, state: PreprocessingState) -> PreprocessingState:
        """Publish final dataset."""
        run_id = state["run_id"]
        
        # Update run summary
        self.mongo_store.update_run_summary(run_id, {
            "status": "completed",
            "final_metrics": state["last_metrics"],
            "action_history_summary": {
                "total_actions": len(state["action_history"]),
                "agents_used": list(set(a["agent"] for a in state["action_history"])),
            },
        })
        
        return state
    
    def _stop_node(self, state: PreprocessingState) -> PreprocessingState:
        """Stop pipeline."""
        run_id = state["run_id"]
        
        # Update run summary
        self.mongo_store.update_run_summary(run_id, {
            "status": state["status"],
            "stop_reason": state.get("stop_reason"),
            "final_metrics": state["last_metrics"],
            "action_history_summary": {
                "total_actions": len(state["action_history"]),
                "agents_used": list(set(a["agent"] for a in state["action_history"])),
            },
        })
        
        return state
    
    def run(self, dataset_path: str, run_id: str = None) -> PreprocessingState:
        """
        Run the preprocessing pipeline.
        
        Args:
            dataset_path: Path to input dataset
            run_id: Optional run ID (generates new if None)
        
        Returns:
            Final state
        """
        if run_id is None:
            run_id = str(uuid.uuid4())
        
        initial_state = create_initial_state(run_id, dataset_path)
        
        # Run graph
        final_state = self.graph.invoke(initial_state)
        
        return final_state

