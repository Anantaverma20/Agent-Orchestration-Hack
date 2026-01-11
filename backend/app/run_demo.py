"""Demo script to run the preprocessing pipeline on sample CSVs."""

import pandas as pd
import os
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from app.orchestration.graph import PreprocessingGraph
from app.config import config


def create_sample_csv1(output_path: str):
    """Create first sample CSV with various data quality issues."""
    data = {
        "name": ["Alice", "Bob", "Charlie", "Alice", "David", None, "Eve"],
        "age": ["25", "30", "35", "25", "40", "28", "150"],  # String ages, outlier
        "salary": [50000, 60000, None, 50000, 70000, 55000, 80000],  # Null, duplicate
        "email": ["alice@example.com", "bob@example.com ", "charlie@example.com", "alice@example.com", "david@example.com", "frank@example.com", "eve@example.com"],  # Whitespace, duplicate
        "join_date": ["2020-01-15", "2019-03-20", "2021-06-10", "2020-01-15", "2018-11-05", "2022-02-28", "2023-12-01"],
    }
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Created sample CSV 1: {output_path}")


def create_sample_csv2(output_path: str):
    """Create second sample CSV with different issues."""
    data = {
        "product_id": [1, 2, 3, 4, 5, 6, 7, 8],
        "product_name": ["Widget A", "Widget B", "Widget C", "Widget A", "Widget D", "Widget E", "Widget F", "Widget G"],
        "price": [10.99, 20.50, 15.75, 10.99, 25.00, 30.00, 1000.00, 35.50],  # Duplicate, outlier
        "category": ["Electronics", "Electronics", "Clothing", "Electronics", "Clothing", "Food", "Electronics", "Clothing"],
        "stock": [100, 50, None, 100, 75, 200, 10, 150],  # Null
        "last_updated": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-01", "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-07"],
    }
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Created sample CSV 2: {output_path}")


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
        print(f"  Action: {action_entry.get('action')}")
        print(f"  Reason: {action_entry.get('metrics_delta', {}).get('reason', 'N/A')}")
        print(f"  Metrics Delta:")
        metrics_delta = action_entry.get("metrics_delta", {})
        for key, value in metrics_delta.items():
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
            print(f"  {key}: {value}")
    else:
        print("  (No initial metrics available)")
    
    print("\nFinal Metrics:")
    for key, value in final_metrics.items():
        print(f"  {key}: {value}")
    
    if initial_metrics and final_metrics:
        print("\nImprovements:")
        if "null_rate" in initial_metrics and "null_rate" in final_metrics:
            null_reduction = initial_metrics["null_rate"] - final_metrics["null_rate"]
            print(f"  Null rate reduction: {null_reduction:.2%}")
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
    """Run demo on sample CSVs."""
    print("="*80)
    print("AGENT-DRIVEN PREPROCESSING PIPELINE DEMO")
    print("="*80)
    
    # Create sample data directory
    sample_dir = Path("sample_data")
    sample_dir.mkdir(exist_ok=True)
    
    # Create sample CSVs
    csv1_path = sample_dir / "sample1.csv"
    csv2_path = sample_dir / "sample2.csv"
    
    if not csv1_path.exists():
        create_sample_csv1(str(csv1_path))
    if not csv2_path.exists():
        create_sample_csv2(str(csv2_path))
    
    # Initialize graph
    print("\nInitializing preprocessing graph...")
    graph = PreprocessingGraph(
        llm_client_type=config.LLM_CLIENT_TYPE,
        mongo_uri=config.MONGODB_URI,
    )
    
    # Run on first CSV
    print("\n" + "="*80)
    print("RUNNING PIPELINE ON SAMPLE CSV 1")
    print("="*80)
    state1 = graph.run(str(csv1_path))
    
    print_action_history(state1)
    print_metrics_summary(state1)
    print_final_status(state1)
    
    # Run on second CSV
    print("\n\n" + "="*80)
    print("RUNNING PIPELINE ON SAMPLE CSV 2")
    print("="*80)
    state2 = graph.run(str(csv2_path))
    
    print_action_history(state2)
    print_metrics_summary(state2)
    print_final_status(state2)
    
    print("\n" + "="*80)
    print("DEMO COMPLETE")
    print("="*80)
    print(f"\nRun IDs:")
    print(f"  CSV 1: {state1.get('run_id')}")
    print(f"  CSV 2: {state2.get('run_id')}")
    
    # Show cleaned CSV locations
    print(f"\nCleaned CSV Files:")
    run_id1 = state1.get('run_id')
    run_id2 = state2.get('run_id')
    cleaned_csv1 = Path(f"data/{run_id1}/current.csv")
    cleaned_csv2 = Path(f"data/{run_id2}/current.csv")
    
    if cleaned_csv1.exists():
        print(f"  CSV 1 cleaned: {cleaned_csv1.absolute()}")
    if cleaned_csv2.exists():
        print(f"  CSV 2 cleaned: {cleaned_csv2.absolute()}")
    
    print(f"\nYou can query these runs using the /chat endpoint with these run IDs.")


if __name__ == "__main__":
    main()

