"""
Orchestrator module.

Responsibility: given an ordered list of Tasks produced by the Planner,
execute them sequentially, enforce guardrails between steps, and return
a final AgentResponse.

Design decisions
----------------
Sequential execution (not parallel):
  The two tasks are data-dependent: send_email must reference the outcome of
  cancel_order.  Parallelising them would require a two-phase approach that
  adds complexity with no benefit for a two-node DAG.  Sequential async
  coroutines are the right call here.

Guardrail position:
  After every task execution the orchestrator inspects the result before
  proceeding to the next task.  This is checked at the boundary between tasks,
  not inside the tools themselves, keeping the tools free of policy logic.

State representation:
  State lives on the Task objects (status, result, error fields).  There is no
  separate state machine class.  For a two-task workflow this is sufficient and
  avoids over-engineering.  Each request gets its own fresh Task list so there
  is no cross-request state leakage.

LLM unreliability:
  The Planner module already handles LLM failures by falling back to the mock
  parser.  The orchestrator treats a missing or empty plan as a distinct failure
  case and surfaces a clear error without executing any tools.
"""

import logging
from typing import List

from models import AgentRequest, AgentResponse, Task, TaskStatus
from planner import plan
from tools import TOOL_REGISTRY
from validator import ValidationError, validate_plan, validate_request

logger = logging.getLogger(__name__)


class Orchestrator:
    async def run(self, user_request: str) -> AgentResponse:
        # ------------------------------------------------------------------ #
        # Step 0: Request-level validation (before any LLM call)
        # ------------------------------------------------------------------ #
        try:
            validate_request(user_request)
        except ValidationError as exc:
            return AgentResponse(
                success=False,
                tasks=[],
                message=f"Request rejected: {exc.reason}",
            )

        # ------------------------------------------------------------------ #
        # Step 1: Plan
        # ------------------------------------------------------------------ #
        try:
            tasks: List[Task] = await plan(user_request)
        except Exception as exc:
            logger.error("Planner raised: %s", exc)
            return AgentResponse(
                success=False,
                tasks=[],
                message=f"Planning failed: {exc}",
            )

        if not tasks:
            return AgentResponse(
                success=False,
                tasks=[],
                message="No actionable steps could be extracted from the request.",
            )

        # ------------------------------------------------------------------ #
        # Step 1b: Plan-level validation (after planning, before execution)
        # ------------------------------------------------------------------ #
        try:
            validate_plan(tasks)
        except ValidationError as exc:
            return AgentResponse(
                success=False,
                tasks=tasks,
                message=f"Plan rejected: {exc.reason}",
            )

        # ------------------------------------------------------------------ #
        # Step 2: Execute tasks in order, checking guardrails between each step
        # ------------------------------------------------------------------ #
        for task in tasks:
            tool_fn = TOOL_REGISTRY.get(task.tool)

            # Unknown tool: skip and mark as failed
            if tool_fn is None:
                task.status = TaskStatus.FAILED
                task.error  = f"Unknown tool '{task.tool}'."
                logger.warning("Unknown tool requested: %s", task.tool)
                # Treat an unknown tool as a hard stop
                self._skip_remaining(tasks, tasks.index(task) + 1)
                break

            # Execute the tool
            logger.info("Executing tool '%s' with args %s", task.tool, task.args)
            try:
                result = await tool_fn(**task.args)
            except TypeError as exc:
                # Wrong arguments supplied by the planner
                task.status = TaskStatus.FAILED
                task.error  = f"Argument error calling '{task.tool}': {exc}"
                self._skip_remaining(tasks, tasks.index(task) + 1)
                break
            except Exception as exc:
                task.status = TaskStatus.FAILED
                task.error  = f"Unexpected error in '{task.tool}': {exc}"
                self._skip_remaining(tasks, tasks.index(task) + 1)
                break

            # Inspect the result for application-level failure
            if isinstance(result, dict) and result.get("success") is False:
                task.status = TaskStatus.FAILED
                task.error  = result.get("reason", "Tool reported failure.")
                task.result = result
                logger.warning(
                    "Tool '%s' returned failure. Stopping pipeline.", task.tool
                )
                # Guardrail: skip all subsequent tasks
                self._skip_remaining(tasks, tasks.index(task) + 1)
                break

            task.status = TaskStatus.SUCCESS
            task.result = result
            logger.info("Tool '%s' succeeded.", task.tool)

        # ------------------------------------------------------------------ #
        # Step 3: Summarise
        # ------------------------------------------------------------------ #
        overall_success = all(t.status == TaskStatus.SUCCESS for t in tasks)
        message = self._build_summary(tasks, overall_success)

        return AgentResponse(success=overall_success, tasks=tasks, message=message)

    # ---------------------------------------------------------------------- #
    # Helpers
    # ---------------------------------------------------------------------- #

    @staticmethod
    def _skip_remaining(tasks: List[Task], start_index: int) -> None:
        """Mark all tasks from start_index onward as SKIPPED."""
        for task in tasks[start_index:]:
            task.status = TaskStatus.SKIPPED
            task.error  = "Skipped due to earlier failure."

    @staticmethod
    def _build_summary(tasks: List[Task], success: bool) -> str:
        if success:
            lines = ["All tasks completed successfully."]
        else:
            lines = ["Pipeline did not complete successfully."]

        for i, t in enumerate(tasks, 1):
            if t.status == TaskStatus.SUCCESS:
                lines.append(f"  [{i}] {t.tool}: OK")
            elif t.status == TaskStatus.FAILED:
                lines.append(f"  [{i}] {t.tool}: FAILED - {t.error}")
            elif t.status == TaskStatus.SKIPPED:
                lines.append(f"  [{i}] {t.tool}: SKIPPED")
            else:
                lines.append(f"  [{i}] {t.tool}: PENDING (not reached)")

        return "\n".join(lines)