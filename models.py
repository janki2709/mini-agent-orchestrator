"""
Shared Pydantic models for the agent pipeline.
"""
from enum import Enum
from typing import Any, List, Optional

from pydantic import BaseModel


class TaskStatus(str, Enum):
    PENDING = "pending"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class Task(BaseModel):
    """
    Represents one unit of work the orchestrator will execute.
    'tool'   : the function name to call (cancel_order | send_email)
    'args'   : keyword arguments to pass to the tool
    'status' : lifecycle state, mutated in-place by the orchestrator
    'result' : tool return value on success
    'error'  : error message on failure
    """
    tool: str
    args: dict
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None


class AgentRequest(BaseModel):
    request: str


class AgentResponse(BaseModel):
    success: bool
    tasks: List[Task]
    message: str
