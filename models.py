"""
Shared Pydantic models for the agent pipeline.

New fields vs original:
  Task          - attempts, started_at, completed_at, duration_ms
  AgentResponse - request_id, started_at, completed_at, duration_ms
  Job           - async job wrapper for the background execution model
  JobStatus     - QUEUED | RUNNING | DONE
"""

from datetime import datetime
from enum import Enum
from typing import Any, List, Optional

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Task lifecycle
# ---------------------------------------------------------------------------

class TaskStatus(str, Enum):
    PENDING = "pending"
    SUCCESS = "success"
    FAILED  = "failed"
    SKIPPED = "skipped"


class Task(BaseModel):
    """
    One unit of work the orchestrator will execute.

    attempts    : how many times the tool was called (>1 means retries fired)
    started_at  : wall-clock time the tool was first invoked
    completed_at: wall-clock time the tool returned (or was marked failed/skipped)
    duration_ms : elapsed milliseconds from first invocation to completion
    """
    tool:         str
    args:         dict
    status:       TaskStatus    = TaskStatus.PENDING
    result:       Optional[Any] = None
    error:        Optional[str] = None
    attempts:     int           = 0
    started_at:   Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_ms:  Optional[float]    = None


# ---------------------------------------------------------------------------
# Request / response
# ---------------------------------------------------------------------------

class AgentRequest(BaseModel):
    request: str


class AgentResponse(BaseModel):
    """
    Full execution report returned by the orchestrator.

    request_id  : UUID that links this response back to the originating job
    started_at  : when the orchestrator began processing
    completed_at: when it finished
    duration_ms : total wall-clock time for the whole pipeline
    """
    request_id:   str
    success:      bool
    tasks:        List[Task]
    message:      str
    started_at:   Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_ms:  Optional[float]    = None


# ---------------------------------------------------------------------------
# Async job (feature 2: background execution + polling)
# ---------------------------------------------------------------------------

class JobStatus(str, Enum):
    QUEUED  = "queued"
    RUNNING = "running"
    DONE    = "done"


class Job(BaseModel):
    """
    Persists the lifecycle of a single background execution.

    POST /process creates a Job in QUEUED state and returns request_id.
    GET  /status/{request_id} returns the Job, including the full
    AgentResponse once status == DONE.
    """
    request_id:   str
    status:       JobStatus
    user_request: str
    result:       Optional[AgentResponse] = None
    queued_at:    datetime
    started_at:   Optional[datetime] = None
    completed_at: Optional[datetime] = None