"""Artifact management tools for storing and retrieving artifacts."""

from typing import Dict, Any, Optional
from ..storage.mongo_store import MongoStore


# Global MongoStore instance (will be initialized)
_mongo_store: Optional[MongoStore] = None


def initialize_artifact_tools(mongo_store: MongoStore):
    """Initialize the artifact tools with a MongoStore instance."""
    global _mongo_store
    _mongo_store = mongo_store


def create_artifact(run_id: str, artifact_type: str, data: Dict[str, Any], step_id: Optional[str] = None) -> str:
    """
    Create an artifact record in MongoDB.
    
    Args:
        run_id: The run identifier
        artifact_type: Type of artifact (e.g., "schema_diff", "dq_report", "action_history")
        data: Artifact data dictionary
        step_id: Optional step ID to link artifact to a step
    
    Returns:
        Artifact ID
    """
    if _mongo_store is None:
        raise RuntimeError("Artifact tools not initialized. Call initialize_artifact_tools() first.")
    
    return _mongo_store.create_artifact(run_id, step_id, artifact_type, data)


def get_artifact(run_id: str, artifact_id: str) -> Dict[str, Any]:
    """
    Retrieve an artifact from MongoDB.
    
    Args:
        run_id: The run identifier
        artifact_id: The artifact ID
    
    Returns:
        Artifact data dictionary
    """
    if _mongo_store is None:
        raise RuntimeError("Artifact tools not initialized. Call initialize_artifact_tools() first.")
    
    return _mongo_store.get_artifact(run_id, artifact_id)


def get_artifacts_by_type(run_id: str, artifact_type: str) -> list[Dict[str, Any]]:
    """
    Retrieve all artifacts of a specific type for a run.
    
    Args:
        run_id: The run identifier
        artifact_type: Type of artifact to retrieve
    
    Returns:
        List of artifact dictionaries
    """
    if _mongo_store is None:
        raise RuntimeError("Artifact tools not initialized. Call initialize_artifact_tools() first.")
    
    return _mongo_store.get_artifacts_by_type(run_id, artifact_type)

