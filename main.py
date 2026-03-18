"""
FastAPI entry point for the Mini Agent Orchestrator.

Single endpoint:
  POST /process
  Body: {"request": "<natural language instruction>"}

The endpoint is async end-to-end: FastAPI, the planner HTTP call to OpenAI,
and all tool calls are all awaited without blocking the event loop.
"""

import logging
import os

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from models import AgentRequest, AgentResponse
from orchestrator import Orchestrator

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Mini Agent Orchestrator",
    description="Event-driven order processing agent with LLM planning.",
    version="1.0.0",
)


@app.post("/process", response_model=AgentResponse)
async def process_request(body: AgentRequest) -> AgentResponse:
    """
    Accept a natural language user request, plan it into tasks,
    execute the tasks asynchronously, and return the execution report.
    """
    if not body.request.strip():
        raise HTTPException(status_code=400, detail="'request' field must not be empty.")

    orchestrator = Orchestrator()
    result = await orchestrator.run(body.request)
    # Return 200 regardless of business-logic success; the 'success' field
    # in the response body communicates the outcome to the client.
    return result


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Dev runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
