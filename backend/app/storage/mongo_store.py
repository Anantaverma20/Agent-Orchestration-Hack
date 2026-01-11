"""MongoDB storage for steps, artifacts, and run summaries."""

from typing import Dict, Any, Optional, List
from datetime import datetime
from pymongo import MongoClient
from pymongo.collection import Collection
from bson import ObjectId
import os


class MongoStore:
    """Manages MongoDB storage for steps, artifacts, and runs."""
    
    def __init__(self, connection_uri: Optional[str] = None, database_name: str = "preprocessing"):
        """
        Initialize MongoDB store.
        
        Args:
            connection_uri: MongoDB connection URI. If None, uses MONGODB_URI env var or defaults to localhost.
            database_name: Database name to use
        """
        if connection_uri is None:
            connection_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
        
        self.connected = False
        self._in_memory_storage = {
            "steps": [],
            "artifacts": [],
            "runs": {}
        }
        
        try:
            self.client = MongoClient(connection_uri, serverSelectionTimeoutMS=5000)
            # Test connection
            self.client.server_info()
            self.db = self.client[database_name]
            self.steps: Collection = self.db.steps
            self.artifacts: Collection = self.db.artifacts
            self.runs: Collection = self.db.runs
            
            # Create indexes
            self.steps.create_index([("run_id", 1), ("step_id", 1)])
            self.artifacts.create_index([("run_id", 1), ("step_id", 1)])
            self.runs.create_index([("run_id", 1)])
            self.connected = True
        except Exception as e:
            # MongoDB not available - use in-memory storage
            print(f"Warning: MongoDB not available ({e}). Using in-memory storage.")
            # Set dummy collections to avoid AttributeError
            self.steps = None
            self.artifacts = None
            self.runs = None
    
    def create_step(
        self,
        run_id: str,
        step_type: str,
        agent_name: Optional[str] = None,
        action: Optional[Dict[str, Any]] = None,
        metrics_before: Optional[Dict[str, Any]] = None,
        metrics_after: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> str:
        """
        Create a step record.
        
        Args:
            run_id: The run identifier
            step_type: Type of step (e.g., "agent_action", "schema_check", "dq_check")
            agent_name: Name of agent that performed the action (if applicable)
            action: Transform action dictionary (if applicable)
            metrics_before: Metrics before the step (if applicable)
            metrics_after: Metrics after the step (if applicable)
            **kwargs: Additional fields to store
        
        Returns:
            Step ID
        """
        step_doc = {
            "step_id": str(ObjectId()),
            "run_id": run_id,
            "step_type": step_type,
            "timestamp": datetime.utcnow(),
            **kwargs
        }
        
        if agent_name:
            step_doc["agent_name"] = agent_name
        if action:
            step_doc["action"] = action
        if metrics_before:
            step_doc["metrics_before"] = metrics_before
        if metrics_after:
            step_doc["metrics_after"] = metrics_after
        
        if self.connected:
            self.steps.insert_one(step_doc)
        else:
            self._in_memory_storage["steps"].append(step_doc)
        
        return step_doc["step_id"]
    
    def create_artifact(
        self,
        run_id: str,
        step_id: Optional[str],
        artifact_type: str,
        data: Dict[str, Any]
    ) -> str:
        """
        Create an artifact record.
        
        Args:
            run_id: The run identifier
            step_id: Optional step ID to link artifact to a step
            artifact_type: Type of artifact (e.g., "schema_diff", "dq_report")
            data: Artifact data dictionary
        
        Returns:
            Artifact ID
        """
        artifact_doc = {
            "artifact_id": str(ObjectId()),
            "run_id": run_id,
            "step_id": step_id,
            "artifact_type": artifact_type,
            "data": data,
            "timestamp": datetime.utcnow(),
        }
        
        if self.connected:
            self.artifacts.insert_one(artifact_doc)
        else:
            self._in_memory_storage["artifacts"].append(artifact_doc)
        
        return artifact_doc["artifact_id"]
    
    def get_artifact(self, run_id: str, artifact_id: str) -> Dict[str, Any]:
        """
        Retrieve an artifact.
        
        Args:
            run_id: The run identifier
            artifact_id: The artifact ID
        
        Returns:
            Artifact document (without _id)
        """
        if self.connected:
            artifact = self.artifacts.find_one({"run_id": run_id, "artifact_id": artifact_id})
            if artifact is None:
                raise ValueError(f"Artifact {artifact_id} not found for run {run_id}")
            artifact.pop("_id", None)
            return artifact
        else:
            # In-memory lookup
            for artifact in self._in_memory_storage["artifacts"]:
                if artifact.get("run_id") == run_id and artifact.get("artifact_id") == artifact_id:
                    return artifact
            raise ValueError(f"Artifact {artifact_id} not found for run {run_id}")
    
    def get_artifacts_by_type(self, run_id: str, artifact_type: str) -> List[Dict[str, Any]]:
        """
        Retrieve all artifacts of a specific type for a run.
        
        Args:
            run_id: The run identifier
            artifact_type: Type of artifact to retrieve
        
        Returns:
            List of artifact documents
        """
        if self.connected:
            artifacts = list(self.artifacts.find(
                {"run_id": run_id, "artifact_type": artifact_type},
                sort=[("timestamp", 1)]
            ))
            # Remove MongoDB _id fields
            for artifact in artifacts:
                artifact.pop("_id", None)
            return artifacts
        else:
            # In-memory lookup
            return [
                artifact for artifact in self._in_memory_storage["artifacts"]
                if artifact.get("run_id") == run_id and artifact.get("artifact_type") == artifact_type
            ]
    
    def get_steps_by_run(self, run_id: str, step_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Retrieve all steps for a run.
        
        Args:
            run_id: The run identifier
            step_type: Optional filter by step type
        
        Returns:
            List of step documents
        """
        query = {"run_id": run_id}
        if step_type:
            query["step_type"] = step_type
        
        if self.connected:
            steps = list(self.steps.find(query, sort=[("timestamp", 1)]))
            # Remove MongoDB _id fields
            for step in steps:
                step.pop("_id", None)
            return steps
        else:
            # In-memory lookup
            return [
                step for step in self._in_memory_storage["steps"]
                if step.get("run_id") == run_id and (not step_type or step.get("step_type") == step_type)
            ]
    
    def create_or_update_run(
        self,
        run_id: str,
        status: str,
        **kwargs
    ) -> None:
        """
        Create or update a run summary.
        
        Args:
            run_id: The run identifier
            status: Run status (e.g., "running", "completed", "stopped", "approval_required")
            **kwargs: Additional fields to store
        """
        run_doc = {
            "run_id": run_id,
            "status": status,
            "updated_at": datetime.utcnow(),
            **kwargs
        }
        
        if self.connected:
            existing = self.runs.find_one({"run_id": run_id})
            if existing:
                run_doc["created_at"] = existing.get("created_at", datetime.utcnow())
                self.runs.update_one({"run_id": run_id}, {"$set": run_doc})
            else:
                run_doc["created_at"] = datetime.utcnow()
                self.runs.insert_one(run_doc)
        else:
            # In-memory storage
            if run_id in self._in_memory_storage["runs"]:
                run_doc["created_at"] = self._in_memory_storage["runs"][run_id].get("created_at", datetime.utcnow())
            else:
                run_doc["created_at"] = datetime.utcnow()
            self._in_memory_storage["runs"][run_id] = run_doc
    
    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a run summary.
        
        Args:
            run_id: The run identifier
        
        Returns:
            Run document or None if not found
        """
        if self.connected:
            run = self.runs.find_one({"run_id": run_id})
            if run:
                run.pop("_id", None)
            return run
        else:
            return self._in_memory_storage["runs"].get(run_id)
    
    def update_run_summary(self, run_id: str, updates: Dict[str, Any]) -> None:
        """
        Update run summary fields.
        
        Args:
            run_id: The run identifier
            updates: Dictionary of fields to update
        """
        updates["updated_at"] = datetime.utcnow()
        if self.connected:
            self.runs.update_one({"run_id": run_id}, {"$set": updates})
        else:
            if run_id in self._in_memory_storage["runs"]:
                self._in_memory_storage["runs"][run_id].update(updates)
            else:
                updates["created_at"] = datetime.utcnow()
                self._in_memory_storage["runs"][run_id] = updates

