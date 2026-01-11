"""Chat endpoint with MongoDB grounding for answering questions about preprocessing runs."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional, List
import os

from ..storage.mongo_store import MongoStore
from ..tools.artifact_tools import get_artifacts_by_type, get_artifact
from ..llm.client import create_llm_client


router = APIRouter()

# Initialize MongoDB store
mongo_store = MongoStore(
    connection_uri=os.getenv("MONGODB_URI"),
    database_name=os.getenv("MONGODB_DATABASE", "preprocessing")
)

# Initialize LLM client
llm_client = create_llm_client(os.getenv("LLM_CLIENT_TYPE", "stub"))


class ChatRequest(BaseModel):
    """Chat request model."""
    question: str
    run_id: str


class ChatResponse(BaseModel):
    """Chat response model."""
    answer: str
    citations: List[Dict[str, str]]  # List of {type, id, reference} dicts


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Answer questions about a preprocessing run using MongoDB artifacts.
    
    The response is grounded in stored artifacts and includes citations.
    """
    run_id = request.run_id
    question = request.question
    
    # Retrieve all relevant artifacts
    artifacts = _retrieve_artifacts(run_id)
    
    # Retrieve run summary
    run_summary = mongo_store.get_run(run_id)
    if not run_summary:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    
    # Build context from artifacts
    context = _build_context(artifacts, run_summary)
    
    # Generate answer using LLM
    prompt = _build_prompt(question, context)
    response = llm_client.generate(prompt)
    
    # Extract answer and citations
    answer = response.get("answer", "I couldn't generate an answer.")
    citations = _extract_citations(response, artifacts)
    
    return ChatResponse(answer=answer, citations=citations)


def _retrieve_artifacts(run_id: str) -> Dict[str, List[Dict[str, Any]]]:
    """Retrieve all artifacts for a run."""
    artifact_types = [
        "schema_diff",
        "dq_report",
        "action_history",
        "postcheck",
        "action_proposed",
        "metrics_delta",
    ]
    
    artifacts = {}
    for artifact_type in artifact_types:
        artifacts[artifact_type] = get_artifacts_by_type(run_id, artifact_type)
    
    return artifacts


def _build_context(artifacts: Dict[str, List[Dict[str, Any]]], run_summary: Dict[str, Any]) -> str:
    """Build context string from artifacts and run summary."""
    context_parts = []
    
    # Run summary
    context_parts.append("=== RUN SUMMARY ===")
    context_parts.append(f"Status: {run_summary.get('status', 'unknown')}")
    context_parts.append(f"Total Actions: {run_summary.get('action_history_summary', {}).get('total_actions', 0)}")
    if run_summary.get('final_metrics'):
        context_parts.append(f"Final Metrics: {run_summary['final_metrics']}")
    
    # Schema diff
    if artifacts.get("schema_diff"):
        context_parts.append("\n=== SCHEMA DIFFERENCES ===")
        for artifact in artifacts["schema_diff"]:
            context_parts.append(f"Artifact ID: {artifact.get('artifact_id')}")
            context_parts.append(f"Data: {artifact.get('data', {})}")
    
    # DQ Report
    if artifacts.get("dq_report"):
        context_parts.append("\n=== DATA QUALITY REPORT ===")
        for artifact in artifacts["dq_report"]:
            context_parts.append(f"Artifact ID: {artifact.get('artifact_id')}")
            context_parts.append(f"Data: {artifact.get('data', {})}")
    
    # Action History
    if artifacts.get("action_history") or artifacts.get("action_proposed"):
        context_parts.append("\n=== ACTION HISTORY ===")
        # Get steps from MongoDB
        steps = mongo_store.get_steps_by_run(run_summary["run_id"], "agent_action")
        for step in steps[:10]:  # Limit to last 10 actions
            context_parts.append(f"Step ID: {step.get('step_id')}")
            context_parts.append(f"Agent: {step.get('agent_name')}")
            context_parts.append(f"Action: {step.get('action', {})}")
            if step.get('metrics_before') and step.get('metrics_after'):
                context_parts.append(f"Metrics Before: {step['metrics_before']}")
                context_parts.append(f"Metrics After: {step['metrics_after']}")
    
    # Postcheck
    if artifacts.get("postcheck"):
        context_parts.append("\n=== POSTCHECK REPORT ===")
        for artifact in artifacts["postcheck"]:
            context_parts.append(f"Artifact ID: {artifact.get('artifact_id')}")
            context_parts.append(f"Data: {artifact.get('data', {})}")
    
    return "\n".join(context_parts)


def _build_prompt(question: str, context: str) -> str:
    """Build prompt for LLM."""
    return f"""You are a helpful assistant that answers questions about data preprocessing runs.

You have access to the following context from a preprocessing run:

{context}

Question: {question}

Instructions:
- Answer the question based on the context provided
- Cite specific artifacts, step IDs, or metrics when relevant
- If information is not available in the context, say so
- Format citations as: [Artifact: <artifact_id>] or [Step: <step_id>]

Respond with a JSON object containing:
- answer: Your answer to the question
- citations: List of citations with type, id, and reference
"""


def _extract_citations(response: Dict[str, Any], artifacts: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """Extract citations from LLM response."""
    citations = response.get("citations", [])
    
    # Ensure citations are in the right format
    formatted_citations = []
    for citation in citations:
        if isinstance(citation, dict):
            formatted_citations.append({
                "type": citation.get("type", "unknown"),
                "id": citation.get("id", ""),
                "reference": citation.get("reference", ""),
            })
    
    return formatted_citations

