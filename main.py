"""
FastAPI entry point for the Mini Agent Orchestrator.

Endpoints:
  POST /process
    Accepts a natural language request. Returns 202 immediately with a
    request_id. Runs the pipeline in the background.

  GET  /status/{request_id}
    Returns the current Job state (queued | running | done).
    Once done, includes the full AgentResponse in the 'result' field.

  GET  /health
    Liveness probe.

Feature 2 design note:
  The job store is an in-memory dict. It is sufficient for a single-process
  deployment and requires no external dependencies. The production replacement
  would be Redis (for persistence across restarts and multi-process support).
  A TTL policy (e.g. evict jobs older than 24h) would also be needed in
  production; that is omitted here to keep the code focused on the core logic.
"""

import logging
import os
import uuid
from datetime import datetime, timezone

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException

from models import AgentRequest, AgentResponse, Job, JobStatus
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
    description=(
        "Event-driven order processing agent.\n\n"
        "**Workflow:**\n"
        "1. `POST /process` — submit a natural language request, get back a `request_id`.\n"
        "2. `GET /status/{request_id}` — poll until `status == done`, then read `result`."
    ),
    version="2.0.0",
)

# ---------------------------------------------------------------------------
# In-memory job store (Feature 2)
# ---------------------------------------------------------------------------
_jobs: dict = {}


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

async def _run_job(request_id: str, user_request: str) -> None:
    """Executed by FastAPI's BackgroundTasks after the HTTP response is sent."""
    job = _jobs[request_id]
    job.status     = JobStatus.RUNNING
    job.started_at = datetime.now(timezone.utc)

    orchestrator = Orchestrator()
    result: AgentResponse = await orchestrator.run(
        user_request, request_id=request_id
    )

    job.result       = result
    job.status       = JobStatus.DONE
    job.completed_at = datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post(
    "/process",
    status_code=202,
    summary="Submit a natural language order request",
    response_description="Job accepted. Poll /status/{request_id} for the result.",
)
async def process_request(
    body: AgentRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    if not body.request.strip():
        raise HTTPException(status_code=400, detail="'request' field must not be empty.")

    request_id = str(uuid.uuid4())

    job = Job(
        request_id   = request_id,
        status       = JobStatus.QUEUED,
        user_request = body.request,
        queued_at    = datetime.now(timezone.utc),
    )
    _jobs[request_id] = job

    background_tasks.add_task(_run_job, request_id, body.request)

    return {
        "request_id": request_id,
        "status":     "queued",
        "poll_url":   f"/status/{request_id}",
    }


@app.get(
    "/status/{request_id}",
    response_model=Job,
    summary="Poll job status and retrieve the result when done",
)
async def get_status(request_id: str) -> Job:
    job = _jobs.get(request_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"No job found with request_id '{request_id}'.",
        )
    return job


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "jobs_in_store": len(_jobs)}


# ---------------------------------------------------------------------------
# Dev runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)