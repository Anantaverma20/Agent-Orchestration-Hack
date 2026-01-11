"""Outlier agent for handling outliers and range issues."""

from typing import Dict, Any
from .base_agent import BaseExecutorAgent
from ..llm.client import LLMClient


class OutlierAgent(BaseExecutorAgent):
    """Agent that fixes outlier and range issues."""
    
    def __init__(self, llm_client: LLMClient, max_actions: int = 5):
        """
        Initialize outlier agent.
        
        Args:
            llm_client: LLM client for decision-making
            max_actions: Maximum actions this agent can take
        """
        super().__init__("OutlierAgent", llm_client, max_actions)
    
    def _build_prompt(self, context: Dict[str, Any]) -> str:
        """Build prompt for outlier handling decisions."""
        metrics = context.get("metrics", {})
        dq_report = context.get("dq_report", {})
        action_history = context.get("action_history", [])
        column_info = context.get("column_info", {})
        
        # Include numeric column names in prompt
        numeric_cols_text = ""
        if column_info:
            numeric_cols = column_info.get("numeric_columns", [])
            if numeric_cols:
                numeric_cols_text = f"\n\nNumeric columns available for outlier detection ({len(numeric_cols)} total): {', '.join(numeric_cols[:15])}"
                if len(numeric_cols) > 15:
                    numeric_cols_text += f" ... and {len(numeric_cols) - 15} more"
        
        prompt = f"""You are an OutlierAgent responsible for handling outliers and range issues.

Your role is to identify and fix:
- Statistical outliers (using IQR method)
- Values outside expected ranges
- Extreme values that may be errors

You can ONLY use these operations: {self._format_allowed_ops()}

Current metrics:
- Outlier count: {metrics.get('outlier_count', 0)}
- Row count: {metrics.get('row_count', 'N/A')}

Data quality report summary:
{self._format_dq_summary(dq_report)}
{numeric_cols_text}

Previous actions taken: {len(action_history)} actions

Constraints:
- You must propose ONE action at a time
- Each action must be valid and well-justified
- IMPORTANT: If outlier_count > 0, you MUST take action to handle outliers
- Set stop=true ONLY when outlier_count is 0 or when outliers are within acceptable range
- Maximum {self.max_actions} actions total
- Be VERY careful with drop_columns - only drop if absolutely necessary
- Prefer clip_iqr over dropping columns when possible
- For large datasets, focus on the most problematic columns first

Respond with a JSON object containing:
- action: {{"op": "<operation>", "params": {{...}}}}
- reason: Brief explanation
- target_issue: "outliers" | "ranges" | "none"
- stop: true ONLY if no outlier issues remain, false otherwise
"""
        return prompt
    
    def _format_dq_summary(self, dq_report: Dict[str, Any]) -> str:
        """Format DQ report summary for prompt."""
        if not dq_report:
            return "No DQ report available"
        
        summary_lines = []
        if "outlier_columns" in dq_report:
            summary_lines.append(f"Columns with outliers: {dq_report['outlier_columns']}")
        if "outlier_count" in dq_report:
            summary_lines.append(f"Total outliers detected: {dq_report['outlier_count']}")
        if "range_issues" in dq_report:
            summary_lines.append(f"Range issues: {dq_report['range_issues']}")
        
        return "\n".join(summary_lines) if summary_lines else "No specific outlier issues reported"

