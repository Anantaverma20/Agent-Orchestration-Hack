"""Configuration management for the preprocessing pipeline."""

import os
from typing import Optional


class Config:
    """Application configuration."""
    
    # MongoDB
    MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
    MONGODB_DATABASE: str = os.getenv("MONGODB_DATABASE", "preprocessing")
    
    # LLM
    LLM_CLIENT_TYPE: str = os.getenv("LLM_CLIENT_TYPE", "stub")
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    
    # Storage
    DATA_DIR: str = os.getenv("DATA_DIR", "data")
    
    # Pipeline limits
    MAX_ACTIONS_PER_AGENT: int = int(os.getenv("MAX_ACTIONS_PER_AGENT", "10"))
    MAX_TOTAL_ACTIONS: int = int(os.getenv("MAX_TOTAL_ACTIONS", "30"))
    MAX_REPLANS: int = int(os.getenv("MAX_REPLANS", "2"))
    
    # Guardrails
    DATA_LOSS_THRESHOLD: float = float(os.getenv("DATA_LOSS_THRESHOLD", "0.05"))
    NO_IMPROVEMENT_THRESHOLD: int = int(os.getenv("NO_IMPROVEMENT_THRESHOLD", "2"))
    
    # FastAPI
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))


config = Config()

