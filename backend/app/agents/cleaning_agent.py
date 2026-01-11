"""Cleaning agent for handling nulls, duplicates, and format issues."""

from typing import Dict, Any
from .base_agent import BaseExecutorAgent
from ..llm.client import LLMClient


class CleaningAgent(BaseExecutorAgent):
    """Agent that fixes data quality issues like nulls, duplicates, and formatting."""
    
    def __init__(self, llm_client: LLMClient, max_actions: int = 5):
        """
        Initialize cleaning agent.
        
        Args:
            llm_client: LLM client for decision-making
            max_actions: Maximum actions this agent can take
        """
        super().__init__("CleaningAgent", llm_client, max_actions)
    
    def _build_prompt(self, context: Dict[str, Any]) -> str:
        """Build prompt for cleaning decisions."""
        metrics = context.get("metrics", {})
        dq_report = context.get("dq_report", {})
        action_history = context.get("action_history", [])
        column_info = context.get("column_info", {})
        schema_diff = context.get("schema_diff", {})
        
        # Include column names in prompt
        columns_text = ""
        if column_info:
            cols = column_info.get("columns", [])
            numeric_cols = column_info.get("numeric_columns", [])
            string_cols = column_info.get("string_columns", [])
            if cols:
                columns_text = f"\n\nAvailable columns ({len(cols)} total): {', '.join(cols[:30])}"
                if len(cols) > 30:
                    columns_text += f" ... and {len(cols) - 30} more"
            if numeric_cols:
                columns_text += f"\nNumeric columns: {', '.join(numeric_cols[:20])}"
            if string_cols:
                columns_text += f"\nString columns: {', '.join(string_cols[:20])}"
        
        # Add schema insights
        schema_insights = self._format_schema_insights(schema_diff)
        
        prompt = f"""You are a CleaningAgent responsible for fixing data quality issues.

Your role is to identify and fix:
- Missing/null values (use mean/median/mode based on data distribution)
- Duplicate rows
- String formatting issues (whitespace, trimming)
- Date format inconsistencies
- Misspellings in categorical data

You can ONLY use these operations: {self._format_allowed_ops()}

Current metrics:
- Null rate: {metrics.get('null_rate', 0):.2%}
- Duplicate count: {metrics.get('dup_count', 0)}
- Row count: {metrics.get('row_count', 'N/A')}

Data quality report summary:
{self._format_dq_summary(dq_report)}{columns_text}{schema_insights}

Previous actions taken: {len(action_history)} actions

Constraints:
- You must propose ONE action at a time
- Each action must be valid and well-justified
- CRITICAL: Look at the "Columns with nulls" list above - if ANY columns are listed, you MUST fix them
- IMPORTANT: Process columns in order (highest null count first)
- Work systematically: 
  * For numeric columns: Use the recommended strategy (mean/median) from "Recommended Imputation Strategy" above
  * If no recommendation, use median for skewed data or data with outliers, mean for normal distributions
  * For string/categorical columns: Use impute_mode
- You can include MULTIPLE columns in one action if they're the same type and same strategy
- For date columns: Use standardize_dates with the detected format (if provided)
- For misspellings: Use fix_misspellings with the detected corrections (if provided)
- DO NOT repeat actions on columns you've already processed - check action_history
- Set stop=true ONLY when the "Columns with nulls" list is empty AND dup_count is 0 AND no format issues remain
- Maximum {self.max_actions} actions total - use them efficiently by processing multiple columns per action
- Be careful not to drop too many rows (data loss guard will trigger if >5%)
- Example for numeric with mean: {{"op": "impute_mean", "params": {{"columns": ["col1", "col2"]}}}}
- Example for numeric with median: {{"op": "impute_median", "params": {{"columns": ["col1", "col2"]}}}}
- Example for dates: {{"op": "standardize_dates", "params": {{"columns": ["date_col"], "format": "%Y-%m-%d"}}}}
- Example for misspellings: {{"op": "fix_misspellings", "params": {{"columns": ["category_col"], "reference_dict": {{"misspelled": "correct"}}}}}}

Respond with a JSON object containing:
- action: {{"op": "<operation>", "params": {{...}}}}
- reason: Brief explanation
- target_issue: "nulls" | "duplicates" | "format" | "none"
- stop: true ONLY if no issues remain, false otherwise
"""
        return prompt
    
    def _format_dq_summary(self, dq_report: Dict[str, Any]) -> str:
        """Format DQ report summary for prompt."""
        if not dq_report:
            return "No DQ report available"
        
        summary_lines = []
        if "null_columns" in dq_report and dq_report["null_columns"]:
            null_cols = dq_report["null_columns"]
            null_counts = dq_report.get("null_counts", {})
            summary_lines.append(f"Columns with nulls ({len(null_cols)} total):")
            # Show top 10 columns with null counts
            for col in null_cols[:10]:
                count = null_counts.get(col, 0)
                pct = (count / dq_report.get("total_rows", 1)) * 100
                summary_lines.append(f"  - {col}: {count} nulls ({pct:.1f}%)")
            if len(null_cols) > 10:
                summary_lines.append(f"  ... and {len(null_cols) - 10} more columns with nulls")
            
            # Include numeric and string columns separately
            if dq_report.get("numeric_cols_with_nulls"):
                summary_lines.append(f"\nNumeric columns with nulls: {', '.join(dq_report['numeric_cols_with_nulls'][:10])}")
            if dq_report.get("string_cols_with_nulls"):
                summary_lines.append(f"String columns with nulls: {', '.join(dq_report['string_cols_with_nulls'][:10])}")
        
        if "duplicate_count" in dq_report:
            summary_lines.append(f"\nDuplicate rows: {dq_report['duplicate_count']}")
        if "format_issues" in dq_report:
            summary_lines.append(f"Format issues: {dq_report['format_issues']}")
        
        return "\n".join(summary_lines) if summary_lines else "No specific cleaning issues reported"
    
    def _format_schema_insights(self, schema_diff: Dict[str, Any]) -> str:
        """Format schema insights for prompt."""
        if not schema_diff:
            return ""
        
        insights = []
        
        # Numeric imputation strategy
        if "numeric_imputation_strategy" in schema_diff:
            strategy = schema_diff["numeric_imputation_strategy"]
            if strategy:
                insights.append("\nRecommended Imputation Strategy for Numeric Columns:")
                for col, analysis in list(strategy.items())[:10]:
                    rec = analysis.get("recommendation", "median")
                    reason = analysis.get("reason", "")
                    insights.append(f"  - {col}: Use {rec} ({reason})")
        
        # Date format issues
        if "date_format_issues" in schema_diff:
            date_issues = schema_diff["date_format_issues"]
            if date_issues:
                insights.append("\nDate Format Issues Detected:")
                for col, info in list(date_issues.items())[:5]:
                    fmt = info.get("detected_format", "unknown")
                    insights.append(f"  - {col}: Format detected as '{fmt}'")
        
        # Misspelling issues
        if "misspelling_issues" in schema_diff:
            misspellings = schema_diff["misspelling_issues"]
            if misspellings:
                insights.append("\nPotential Misspellings Detected:")
                for col, corrections in list(misspellings.items())[:3]:
                    corrections_list = list(corrections.items())[:5]
                    if corrections_list:
                        corr_str = ", ".join([f"'{k}' -> '{v}'" for k, v in corrections_list])
                        insights.append(f"  - {col}: {corr_str}")
        
        return "\n".join(insights)

