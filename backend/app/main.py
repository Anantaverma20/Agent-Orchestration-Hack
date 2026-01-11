"""Main FastAPI application."""

from fastapi import FastAPI
from app.api import chat_router

app = FastAPI(
    title="Agent-Driven Preprocessing Pipeline",
    description="Multi-agent data preprocessing system with MongoDB logging and guardrails",
    version="0.1.0",
)

app.include_router(chat_router, prefix="/api", tags=["chat"])


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Agent-Driven Preprocessing Pipeline API",
        "version": "0.1.0",
        "endpoints": {
            "chat": "/api/chat",
        },
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}

