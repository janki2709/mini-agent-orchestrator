"""
Orchestrator module.

Four features added vs the original:

Feature 1 - Retry with exponential backoff
  cancel_order is the only unreliable tool (20% failure rate). Rather than
  giving up on the first failure, the orchestrator retries up to max_retries
  times with delays of base_delay * 2^(attempt-1) seconds. TypeError (wrong
  args from the planner) is treated as a permanent failure and not retried.

Feature 2 - Async job model
  Orchestrator.run() now accepts an optional request_id. main.py generates
  the UUID before launching the background task so the HTTP response can
  return it immediately. The orchestrator just stamps it onto AgentResponse.

Feature 3 - Parallel cancel execution (true DAG)
  All cancel_order tasks are gathered with asyncio.gather and run concurrently.
  This matters when a user cancels multiple orders: the orders are independent
  so there is no reason to cancel them one at a time. send_email tasks remain
  sequential and only start once ALL cancel tasks have succeeded.

Feature 4 - Per-task audit log
  Task gains started_at, completed_at, duration_ms, and attempts fields.
  AgentResponse gains started_at, completed_at, duration_ms for the pipeline
  as a whole. These are set in _execute_with_retry and _execute_task.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from models import AgentResponse, Task, TaskStatus
from planner import plan
from tools import TOOL_REGISTRY
from validator import ValidationError, validate_plan, validate_request

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Orchestrator:
    def __init__(
        self,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
    ) -> None:
        """
        max_retries       : maximum attempts for cancel_order before giving up.
                            Set to 1 in tests to skip retry waits.
        retry_base_delay  : seconds for the first retry back-off interval.
                            Subsequent intervals double each time.
                            Set to 0 in tests to avoid sleeping.
        """
        self.max_retries      = max_retries
        self.retry_base_delay = retry_base_delay

    # ---------------------------------------------------------------------- #
    # Public entry point
    # ---------------------------------------------------------------------- #

    async def run(
        self,
        user_request: str,
        request_id: Optional[str] = None,
    ) -> AgentResponse:
        if request_id is None:
            request_id = str(uuid.uuid4())

        pipeline_start = _now()

        # ------------------------------------------------------------------ #
        # Step 0: Request-level validation (before any LLM call)
        # ------------------------------------------------------------------ #
        try:
            validate_request(user_request)
        except ValidationError as exc:
            return self._early_exit(request_id, pipeline_start, [],
                                    f"Request rejected: {exc.reason}")

        # ------------------------------------------------------------------ #
        # Step 1: Plan
        # ------------------------------------------------------------------ #
        try:
            tasks: List[Task] = await plan(user_request)
        except Exception as exc:
            logger.error("Planner raised: %s", exc)
            return self._early_exit(request_id, pipeline_start, [],
                                    f"Planning failed: {exc}")

        if not tasks:
            return self._early_exit(request_id, pipeline_start, [],
                                    "No actionable steps could be extracted from the request.")

        # ------------------------------------------------------------------ #
        # Step 1b: Plan-level validation (after planning, before execution)
        # ------------------------------------------------------------------ #
        try:
            validate_plan(tasks)
        except ValidationError as exc:
            return self._early_exit(request_id, pipeline_start, tasks,
                                    f"Plan rejected: {exc.reason}")

        # ------------------------------------------------------------------ #
        # Step 2: Split plan into phases
        #
        # cancel_tasks: run in PARALLEL with retry (Feature 1 + 3)
        # email_tasks:  run SEQUENTIALLY after all cancels succeed
        # other_tasks:  anything else, run sequentially before cancel phase
        # ------------------------------------------------------------------ #
        cancel_tasks = [t for t in tasks if t.tool == "cancel_order"]
        email_tasks  = [t for t in tasks if t.tool == "send_email"]
        other_tasks  = [t for t in tasks
                        if t.tool not in ("cancel_order", "send_email")]

        pipeline_failed = False

        # ------------------------------------------------------------------ #
        # Step 3: Other tasks (sequential, no retry)
        # ------------------------------------------------------------------ #
        for task in other_tasks:
            await self._execute_task(task)
            if task.status == TaskStatus.FAILED:
                pipeline_failed = True
                break

        # ------------------------------------------------------------------ #
        # Step 4: Cancel tasks in PARALLEL with retry (Features 1 + 3)
        # ------------------------------------------------------------------ #
        if not pipeline_failed and cancel_tasks:
            await asyncio.gather(*[
                self._execute_with_retry(task) for task in cancel_tasks
            ])
            if any(t.status == TaskStatus.FAILED for t in cancel_tasks):
                pipeline_failed = True

        # ------------------------------------------------------------------ #
        # Step 5: Email tasks sequentially — only if all prior phases passed
        # ------------------------------------------------------------------ #
        if pipeline_failed:
            for t in email_tasks:
                t.status = TaskStatus.SKIPPED
                t.error  = "Skipped due to earlier failure."
        else:
            for task in email_tasks:
                await self._execute_task(task)
                if task.status == TaskStatus.FAILED:
                    # Skip remaining email tasks on first email failure
                    idx = email_tasks.index(task)
                    for remaining in email_tasks[idx + 1:]:
                        remaining.status = TaskStatus.SKIPPED
                        remaining.error  = "Skipped due to earlier failure."
                    break

        # ------------------------------------------------------------------ #
        # Step 6: Build response with pipeline-level audit fields (Feature 4)
        # ------------------------------------------------------------------ #
        pipeline_end = _now()
        duration_ms  = round(
            (pipeline_end - pipeline_start).total_seconds() * 1000, 2
        )
        overall_success = all(t.status == TaskStatus.SUCCESS for t in tasks)

        return AgentResponse(
            request_id   = request_id,
            success      = overall_success,
            tasks        = tasks,
            message      = self._build_summary(tasks, overall_success),
            started_at   = pipeline_start,
            completed_at = pipeline_end,
            duration_ms  = duration_ms,
        )

    # ---------------------------------------------------------------------- #
    # Feature 1: retry with exponential backoff
    # ---------------------------------------------------------------------- #

    async def _execute_with_retry(self, task: Task) -> None:
        """
        Execute a cancel_order task with up to self.max_retries attempts.

        Retry policy:
          - Retries only on application-level failure (result["success"] == False).
            This covers the simulated 20% failure rate.
          - Does NOT retry on TypeError (wrong args from the planner) or on
            unexpected exceptions. These are programming errors, not transient
            failures, and retrying them would just repeat the same error.
          - Delay between attempts: retry_base_delay * 2^(attempt-1)
            e.g. 1s, 2s, 4s for base_delay=1 and max_retries=3.

        Feature 4: populates started_at, completed_at, duration_ms, attempts.
        """
        task.started_at = _now()
        tool_fn = TOOL_REGISTRY.get(task.tool)

        if tool_fn is None:
            task.status      = TaskStatus.FAILED
            task.error       = f"Unknown tool '{task.tool}'."
            task.attempts    = 0
            task.completed_at = _now()
            task.duration_ms  = 0.0
            return

        last_result = None

        for attempt in range(1, self.max_retries + 1):
            task.attempts = attempt

            try:
                result = await tool_fn(**task.args)
            except TypeError as exc:
                # Wrong argument names: permanent failure, do not retry.
                task.status = TaskStatus.FAILED
                task.error  = f"Argument error calling '{task.tool}': {exc}"
                break
            except Exception as exc:
                task.status = TaskStatus.FAILED
                task.error  = f"Unexpected error in '{task.tool}': {exc}"
                break

            if isinstance(result, dict) and result.get("success") is False:
                last_result = result
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "Tool '%s' failed on attempt %d/%d. Retrying in %.1fs.",
                        task.tool, attempt, self.max_retries, delay,
                    )
                    await asyncio.sleep(delay)
                # Loop continues to next attempt
            else:
                task.status = TaskStatus.SUCCESS
                task.result = result
                logger.info("Tool '%s' succeeded on attempt %d.", task.tool, attempt)
                break

        else:
            # All retry attempts exhausted without a successful result.
            task.status = TaskStatus.FAILED
            task.error  = (
                last_result.get("reason", "All retry attempts exhausted.")
                if last_result else "All retry attempts exhausted."
            )
            task.result = last_result
            logger.warning(
                "Tool '%s' failed after %d attempts.", task.tool, self.max_retries
            )

        task.completed_at = _now()
        task.duration_ms  = round(
            (task.completed_at - task.started_at).total_seconds() * 1000, 2
        )

    # ---------------------------------------------------------------------- #
    # Single-attempt execution (send_email and other tools)
    # ---------------------------------------------------------------------- #

    async def _execute_task(self, task: Task) -> None:
        """Execute a task exactly once with no retry. Used for send_email."""
        task.started_at = _now()
        task.attempts   = 1
        tool_fn         = TOOL_REGISTRY.get(task.tool)

        if tool_fn is None:
            task.status      = TaskStatus.FAILED
            task.error       = f"Unknown tool '{task.tool}'."
            task.completed_at = _now()
            task.duration_ms  = 0.0
            return

        logger.info("Executing tool '%s' with args %s", task.tool, task.args)

        try:
            result = await tool_fn(**task.args)
        except TypeError as exc:
            task.status = TaskStatus.FAILED
            task.error  = f"Argument error calling '{task.tool}': {exc}"
        except Exception as exc:
            task.status = TaskStatus.FAILED
            task.error  = f"Unexpected error in '{task.tool}': {exc}"
        else:
            if isinstance(result, dict) and result.get("success") is False:
                task.status = TaskStatus.FAILED
                task.error  = result.get("reason", "Tool reported failure.")
                task.result = result
            else:
                task.status = TaskStatus.SUCCESS
                task.result = result
                logger.info("Tool '%s' succeeded.", task.tool)
        finally:
            task.completed_at = _now()
            task.duration_ms  = round(
                (task.completed_at - task.started_at).total_seconds() * 1000, 2
            )

    # ---------------------------------------------------------------------- #
    # Helpers
    # ---------------------------------------------------------------------- #

    @staticmethod
    def _early_exit(
        request_id: str,
        started_at: datetime,
        tasks: List[Task],
        message: str,
    ) -> AgentResponse:
        completed_at = _now()
        return AgentResponse(
            request_id   = request_id,
            success      = False,
            tasks        = tasks,
            message      = message,
            started_at   = started_at,
            completed_at = completed_at,
            duration_ms  = round(
                (completed_at - started_at).total_seconds() * 1000, 2
            ),
        )

    @staticmethod
    def _build_summary(tasks: List[Task], success: bool) -> str:
        lines = (
            ["All tasks completed successfully."]
            if success else
            ["Pipeline did not complete successfully."]
        )
        for i, t in enumerate(tasks, 1):
            if t.status == TaskStatus.SUCCESS:
                attempt_note = f" (attempt {t.attempts})" if t.attempts > 1 else ""
                lines.append(f"  [{i}] {t.tool}: OK{attempt_note}")
            elif t.status == TaskStatus.FAILED:
                lines.append(f"  [{i}] {t.tool}: FAILED - {t.error}")
            elif t.status == TaskStatus.SKIPPED:
                lines.append(f"  [{i}] {t.tool}: SKIPPED")
            else:
                lines.append(f"  [{i}] {t.tool}: PENDING")
        return "\n".join(lines)