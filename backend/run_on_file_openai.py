"""Run preprocessing pipeline on a specific CSV file using OpenAI."""

import sys
from pathlib import Path
from app.orchestration.graph import PreprocessingGraph
from app.config import config
import os
from dotenv import load_dotenv

# Load environment
load_dotenv('env.example')

def print_action_history(state):
    """Print action history from state."""
    print("\n" + "="*80)
    print("ACTION HISTORY")
    print("="*80)
    
    action_history = state.get("action_history", [])
    if not action_history:
        print("No actions taken.")
        return
    
    for i, action_entry in enumerate(action_history, 1):
        print(f"\nAction {i}:")
        print(f"  Agent: {action_entry.get('agent')}")
        action = action_entry.get('action', {})
        if isinstance(action, dict):
            op = action.get('op', 'unknown')
            params = action.get('params', {})
            print(f"  Action: {op}")
            if params:
                print(f"  Parameters: {params}")
        else:
            print(f"  Action: {action}")
        metrics_delta = action_entry.get("metrics_delta", {})
        print(f"  Metrics Delta:")
        for key, value in metrics_delta.items():
            if isinstance(value, float):
                print(f"    {key}: {value:.4f}")
            else:
                print(f"    {key}: {value}")
        print(f"  Step ID: {action_entry.get('step_id')}")


def print_metrics_summary(state):
    """Print metrics summary."""
    print("\n" + "="*80)
    print("METRICS SUMMARY")
    print("="*80)
    
    initial_metrics = None
    if state.get("action_history"):
        initial_metrics = state["action_history"][0].get("metrics_before", {})
    
    final_metrics = state.get("last_metrics", {})
    
    print("\nInitial Metrics:")
    if initial_metrics:
        for key, value in initial_metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
    else:
        print("  (No initial metrics available)")
    
    print("\nFinal Metrics:")
    for key, value in final_metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    if initial_metrics and final_metrics:
        print("\nImprovements:")
        if "null_rate" in initial_metrics and "null_rate" in final_metrics:
            null_reduction = initial_metrics["null_rate"] - final_metrics["null_rate"]
            print(f"  Null rate reduction: {null_reduction:.4f} ({null_reduction*100:.2f}%)")
        if "dup_count" in initial_metrics and "dup_count" in final_metrics:
            dup_reduction = initial_metrics["dup_count"] - final_metrics["dup_count"]
            print(f"  Duplicate reduction: {dup_reduction}")
        if "outlier_count" in initial_metrics and "outlier_count" in final_metrics:
            outlier_reduction = initial_metrics["outlier_count"] - final_metrics["outlier_count"]
            print(f"  Outlier reduction: {outlier_reduction}")


def print_final_status(state):
    """Print final status."""
    print("\n" + "="*80)
    print("FINAL STATUS")
    print("="*80)
    
    print(f"Status: {state.get('status', 'unknown')}")
    print(f"Stop Reason: {state.get('stop_reason', 'N/A')}")
    print(f"Total Actions: {len(state.get('action_history', []))}")
    print(f"Improvement Score: {state.get('improvement_score', 0):.2f}")
    print(f"Run ID: {state.get('run_id', 'N/A')}")


def main():
    """Run preprocessing on a specific file using OpenAI."""
    if len(sys.argv) < 2:
        print("Usage: python run_on_file_openai.py <path_to_csv_file>")
        print("\nExample:")
        print('  python run_on_file_openai.py "sample_data/fifa21 raw data v2.csv"')
        sys.exit(1)
    
    csv_path = Path(sys.argv[1])
    
    if not csv_path.exists():
        print(f"Error: File not found: {csv_path}")
        sys.exit(1)
    
    # Check for OpenAI key
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment.")
        print("Please set it in .env file or environment variables.")
        sys.exit(1)
    
    print("="*80)
    print("AGENT-DRIVEN PREPROCESSING PIPELINE (Using OpenAI)")
    print("="*80)
    print(f"\nProcessing file: {csv_path.absolute()}")
    
    # Initialize graph with OpenAI
    print("\nInitializing preprocessing graph with OpenAI...")
    graph = PreprocessingGraph(
        llm_client_type="openai",
        mongo_uri=config.MONGODB_URI,
    )
    
    # Run pipeline
    print("\n" + "="*80)
    print(f"RUNNING PIPELINE ON {csv_path.name}")
    print("="*80)
    
    try:
        state = graph.run(str(csv_path))
        
        print_action_history(state)
        print_metrics_summary(state)
        print_final_status(state)
        
        # Show cleaned CSV location
        print("\n" + "="*80)
        print("RESULTS")
        print("="*80)
        run_id = state.get('run_id')
        cleaned_csv = Path(f"data/{run_id}/current.csv")
        
        if cleaned_csv.exists():
            print(f"\nCleaned CSV saved at:")
            print(f"  {cleaned_csv.absolute()}")
            print(f"\nYou can compare the original and cleaned files.")
        else:
            print(f"\nWarning: Cleaned CSV not found at {cleaned_csv}")
        
        print(f"\nRun ID: {run_id}")
        print(f"You can query this run using the /chat endpoint with this run ID.")
        
    except Exception as e:
        print(f"\nError running pipeline: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

