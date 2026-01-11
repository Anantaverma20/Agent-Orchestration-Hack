"""LLM client abstraction for agent decision-making."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import os
import json


class LLMClient(ABC):
    """Abstract base class for LLM clients."""
    
    @abstractmethod
    def generate(self, prompt: str, response_schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: The prompt to send to the LLM
            response_schema: Optional JSON schema for structured output
        
        Returns:
            Dictionary response from LLM
        """
        pass


class OpenAIClient(LLMClient):
    """OpenAI API client implementation."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        """
        Initialize OpenAI client.
        
        Args:
            api_key: OpenAI API key. If None, uses OPENAI_API_KEY env var.
            model: Model name to use
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package not installed. Install with: pip install openai")
        
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not provided and OPENAI_API_KEY env var not set")
        
        self.client = OpenAI(api_key=api_key)
        self.model = model
    
    def generate(self, prompt: str, response_schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Generate a response using OpenAI API.
        
        Args:
            prompt: The prompt to send
            response_schema: Optional JSON schema for structured output
        
        Returns:
            Dictionary response parsed from JSON
        """
        try:
            # Use JSON mode for structured output
            # Note: For true structured outputs with schema validation, 
            # consider using OpenAI's structured outputs API or function calling
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content
            if isinstance(content, str):
                return json.loads(content)
            return content
        except Exception as e:
            raise RuntimeError(f"OpenAI API call failed: {e}")


class StubLLMClient(LLMClient):
    """Stub LLM client for testing with deterministic responses."""
    
    def __init__(self, responses: Optional[Dict[str, str]] = None):
        """
        Initialize stub client.
        
        Args:
            responses: Optional dictionary mapping prompt patterns to responses.
                      If None, uses default deterministic responses.
        """
        self.responses = responses or {}
        self.agent_call_counts = {}  # Track calls per agent
    
    def generate(self, prompt: str, response_schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Generate a deterministic stub response.
        
        Args:
            prompt: The prompt (used to select response)
            response_schema: Ignored for stub
        
        Returns:
            Dictionary response
        """
        # Check for exact match in responses dict
        if prompt in self.responses:
            response_str = self.responses[prompt]
        else:
            # Determine which agent this is for
            agent_name = None
            if "SchemaFixAgent" in prompt:
                agent_name = "SchemaFixAgent"
            elif "CleaningAgent" in prompt:
                agent_name = "CleaningAgent"
            elif "OutlierAgent" in prompt:
                agent_name = "OutlierAgent"
            
            # Track calls per agent
            if agent_name:
                self.agent_call_counts[agent_name] = self.agent_call_counts.get(agent_name, 0) + 1
                call_count = self.agent_call_counts[agent_name]
            else:
                call_count = 1
            
            # Parse prompt to understand data issues
            has_nulls = "null" in prompt.lower() or "Null rate" in prompt
            has_duplicates = "duplicate" in prompt.lower() or "dup_count" in prompt
            has_outliers = "outlier" in prompt.lower()
            has_type_issues = "type" in prompt.lower() or "dtype" in prompt.lower()
            
            # Generate appropriate response based on agent and data issues
            if agent_name == "SchemaFixAgent":
                if call_count == 1 and has_type_issues:
                    # Extract column names from prompt if possible
                    if "age" in prompt.lower():
                        response_str = '''{
                            "action": {"op": "cast_type", "params": {"mapping": {"age": "int64"}}},
                            "reason": "Converting age column from string to integer type",
                            "target_issue": "type_mismatch",
                            "stop": false
                        }'''
                    else:
                        response_str = '''{
                            "action": {"op": "cast_type", "params": {"mapping": {}}},
                            "reason": "No schema issues found",
                            "target_issue": "none",
                            "stop": true
                        }'''
                else:
                    response_str = '''{
                        "action": {"op": "cast_type", "params": {"mapping": {}}},
                        "reason": "No more schema issues found",
                        "target_issue": "none",
                        "stop": true
                    }'''
            
            elif agent_name == "CleaningAgent":
                if call_count == 1 and has_nulls:
                    # Find columns with nulls from prompt
                    if "salary" in prompt.lower():
                        response_str = '''{
                            "action": {"op": "impute_median", "params": {"columns": ["salary"]}},
                            "reason": "Imputing missing values in salary column using median",
                            "target_issue": "nulls",
                            "stop": false
                        }'''
                    elif "stock" in prompt.lower():
                        response_str = '''{
                            "action": {"op": "impute_median", "params": {"columns": ["stock"]}},
                            "reason": "Imputing missing values in stock column using median",
                            "target_issue": "nulls",
                            "stop": false
                        }'''
                    else:
                        response_str = '''{
                            "action": {"op": "impute_median", "params": {"columns": []}},
                            "reason": "No null values to impute",
                            "target_issue": "none",
                            "stop": false
                        }'''
                elif call_count == 2 and has_duplicates:
                    response_str = '''{
                        "action": {"op": "drop_duplicates", "params": {"subset": null}},
                        "reason": "Removing duplicate rows",
                        "target_issue": "duplicates",
                        "stop": false
                    }'''
                elif call_count == 3 and ("email" in prompt.lower() or "trim" in prompt.lower() or "whitespace" in prompt.lower()):
                    response_str = '''{
                        "action": {"op": "trim_strings", "params": {"columns": ["email"]}},
                        "reason": "Trimming whitespace from email column",
                        "target_issue": "format",
                        "stop": false
                    }'''
                elif call_count == 4 and ("name" in prompt.lower() and has_nulls):
                    # Handle null names - drop rows with null names
                    response_str = '''{
                        "action": {"op": "drop_columns", "params": {"columns": []}},
                        "reason": "Cannot impute names, but will handle in next step",
                        "target_issue": "nulls",
                        "stop": false
                    }'''
                else:
                    response_str = '''{
                        "action": {"op": "drop_duplicates", "params": {}},
                        "reason": "No more cleaning needed",
                        "target_issue": "none",
                        "stop": true
                    }'''
            
            elif agent_name == "OutlierAgent":
                if call_count == 1 and has_outliers:
                    # Check for specific outlier values in prompt
                    if "age" in prompt.lower() and ("150" in prompt or "outlier_count: 1" in prompt):
                        response_str = '''{
                            "action": {"op": "clip_iqr", "params": {"columns": ["age"], "k": 1.5}},
                            "reason": "Clipping outliers in age column (value 150 is clearly an error)",
                            "target_issue": "outliers",
                            "stop": false
                        }'''
                    elif "price" in prompt.lower() and ("1000" in prompt or "outlier" in prompt.lower()):
                        response_str = '''{
                            "action": {"op": "clip_iqr", "params": {"columns": ["price"], "k": 1.5}},
                            "reason": "Clipping outliers in price column",
                            "target_issue": "outliers",
                            "stop": false
                        }'''
                    else:
                        # Still try to clip if outliers are mentioned
                        response_str = '''{
                            "action": {"op": "clip_iqr", "params": {"columns": ["age"], "k": 1.5}},
                            "reason": "Clipping outliers detected in data",
                            "target_issue": "outliers",
                            "stop": false
                        }'''
                elif call_count == 1:
                    # No outliers mentioned, check anyway
                    response_str = '''{
                        "action": {"op": "clip_iqr", "params": {"columns": []}},
                        "reason": "No outliers detected",
                        "target_issue": "none",
                        "stop": true
                    }'''
                else:
                    response_str = '''{
                        "action": {"op": "clip_iqr", "params": {"columns": []}},
                        "reason": "No more outlier issues",
                        "target_issue": "none",
                        "stop": true
                    }'''
            
            else:
                response_str = '''{
                    "action": {"op": "drop_duplicates", "params": {}},
                    "reason": "Default action",
                    "target_issue": "duplicates",
                    "stop": true
                }'''
        
        try:
            return json.loads(response_str)
        except json.JSONDecodeError:
            # If response is not JSON, wrap it
            return {"response": response_str}


def create_llm_client(client_type: Optional[str] = None) -> LLMClient:
    """
    Factory function to create an LLM client.
    
    Args:
        client_type: Type of client ("openai", "stub", or None for auto-detect)
    
    Returns:
        LLMClient instance
    """
    if client_type is None:
        client_type = os.getenv("LLM_CLIENT_TYPE", "stub")
    
    if client_type == "openai":
        return OpenAIClient()
    elif client_type == "stub":
        return StubLLMClient()
    else:
        raise ValueError(f"Unknown LLM client type: {client_type}")

