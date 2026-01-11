"""Schema fix agent for handling type mismatches and column renames."""

from typing import Dict, Any
from .base_agent import BaseExecutorAgent
from ..llm.client import LLMClient


class SchemaFixAgent(BaseExecutorAgent):
    """Agent that fixes schema issues like type mismatches and column naming."""
    
    def __init__(self, llm_client: LLMClient, max_actions: int = 5):
        """
        Initialize schema fix agent.
        
        Args:
            llm_client: LLM client for decision-making
            max_actions: Maximum actions this agent can take
        """
        super().__init__("SchemaFixAgent", llm_client, max_actions)
    
    def _build_prompt(self, context: Dict[str, Any]) -> str:
        """Build prompt for schema fixing decisions."""
        metrics = context.get("metrics", {})
        dq_report = context.get("dq_report", {})
        action_history = context.get("action_history", [])
        schema_diff = context.get("schema_diff", {})
        column_info = context.get("column_info", {})
        
        # Format column name issues
        column_name_info = ""
        if schema_diff and "column_name_analysis" in schema_diff:
            analysis = schema_diff["column_name_analysis"]
            if analysis.get("has_issues"):
                column_name_info = f"\n\nColumn Name Issues Detected:\n"
                column_name_info += f"- {analysis.get('columns_needing_fix', 0)} columns need standardization\n"
                issues_list = analysis.get("issues", [])[:10]
                for issue in issues_list:
                    col = issue.get("column", "")
                    issues = issue.get("issues", [])
                    column_name_info += f"  - '{col}': {', '.join(issues)}\n"
                column_name_info += "\nUse standardize_column_names to fix all column names at once."
        
        prompt = f"""You are a SchemaFixAgent responsible for fixing data schema issues.

Your role is to identify and fix:
- Type mismatches (e.g., numeric columns stored as strings)
- Column naming issues (inconsistent naming, typos, special characters, spaces)
- Column name standardization (lowercase, underscores, no special chars)

You can ONLY use these operations: {self._format_allowed_ops()}

Current metrics:
- Row count: {metrics.get('row_count', 'N/A')}
- Column count: {metrics.get('col_count', 'N/A')}

Data quality report summary:
{self._format_dq_summary(dq_report)}{column_name_info}

Previous actions taken: {len(action_history)} actions

Constraints:
- You must propose ONE action at a time
- Each action must be valid and well-justified
- If column name issues are detected, use standardize_column_names FIRST
- Then handle type mismatches using cast_type
- Set stop=true when no more schema issues remain
- Maximum {self.max_actions} actions total

Respond with a JSON object containing:
- action: {{"op": "<operation>", "params": {{...}}}}
- reason: Brief explanation
- target_issue: "type_mismatch" | "column_naming" | "none"
- stop: true if no more actions needed, false otherwise
"""
        return prompt
    
    def _format_dq_summary(self, dq_report: Dict[str, Any]) -> str:
        """Format DQ report summary for prompt."""
        if not dq_report:
            return "No DQ report available"
        
        summary_lines = []
        if "schema_issues" in dq_report:
            summary_lines.append(f"Schema issues: {dq_report['schema_issues']}")
        if "type_mismatches" in dq_report:
            summary_lines.append(f"Type mismatches: {dq_report['type_mismatches']}")
        
        return "\n".join(summary_lines) if summary_lines else "No specific schema issues reported"

