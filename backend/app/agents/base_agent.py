"""Base executor agent for preprocessing decisions."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
from ..llm.client import LLMClient
from ..preprocessing.dsl import AgentActionResponse, TransformAction, get_allowed_ops_for_agent


class BaseExecutorAgent(ABC):
    """Base class for executor agents that decide preprocessing actions."""
    
    def __init__(
        self,
        name: str,
        llm_client: LLMClient,
        max_actions: int = 5,
        allowed_ops: List[str] = None
    ):
        """
        Initialize executor agent.
        
        Args:
            name: Agent name
            llm_client: LLM client for decision-making
            max_actions: Maximum actions this agent can take
            allowed_ops: List of allowed operation names (if None, uses agent-specific defaults)
        """
        self.name = name
        self.llm_client = llm_client
        self.max_actions = max_actions
        
        if allowed_ops is None:
            allowed_ops_enum = get_allowed_ops_for_agent(name)
            self.allowed_ops = [op.value for op in allowed_ops_enum]
        else:
            self.allowed_ops = allowed_ops
    
    def decide_action(self, context: Dict[str, Any]) -> AgentActionResponse:
        """
        Decide on a preprocessing action based on context.
        
        Args:
            context: Context dictionary with:
                - metrics: Current metrics summary
                - dq_report: Data quality report summary
                - action_history: Previous actions taken
                - allowed_ops: List of allowed operations
                - constraints: Pipeline constraints
        
        Returns:
            AgentActionResponse with proposed action
        """
        prompt = self._build_prompt(context)
        
        # Generate response schema for structured output
        response_schema = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "object",
                    "properties": {
                        "op": {"type": "string"},
                        "params": {"type": "object"}
                    },
                    "required": ["op", "params"]
                },
                "reason": {"type": "string"},
                "target_issue": {"type": "string"},
                "stop": {"type": "boolean"}
            },
            "required": ["action", "reason", "target_issue", "stop"]
        }
        
        try:
            response = self.llm_client.generate(prompt, response_schema)
            
            # Validate and create AgentActionResponse
            action_response = AgentActionResponse(**response)
            
            # Validate action is in allowed ops
            if action_response.action.op.value not in self.allowed_ops:
                raise ValueError(
                    f"Agent {self.name} proposed disallowed operation {action_response.action.op.value}. "
                    f"Allowed: {self.allowed_ops}"
                )
            
            # Validate action parameters
            action_response.action.validate_params()
            
            return action_response
        
        except Exception as e:
            # If LLM fails or returns invalid response, return stop action
            return AgentActionResponse(
                action=TransformAction(op="drop_duplicates", params={}),
                reason=f"Error in decision-making: {e}",
                target_issue="error",
                stop=True
            )
    
    @abstractmethod
    def _build_prompt(self, context: Dict[str, Any]) -> str:
        """
        Build the prompt for the LLM based on context.
        
        Args:
            context: Context dictionary
        
        Returns:
            Prompt string
        """
        pass
    
    def _format_allowed_ops(self) -> str:
        """Format allowed operations list for prompt."""
        return ", ".join(self.allowed_ops)

