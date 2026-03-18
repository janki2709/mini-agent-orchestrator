"""
Comprehensive test suite for the Mini Agent Orchestrator.

Test classes:

  TestPipelineSuccess         - happy paths: single order, multiple orders,
                                 single + multiple recipients, cancel-only
  TestGuardrail               - cancel failure stops pipeline, skips emails
  TestRequestValidation       - email-only requests rejected pre-planning
  TestPlanValidation          - malformed email addresses rejected pre-execution
  TestMockPlanner             - regex extraction: orders, emails, edge cases
  TestRetry                   - exponential backoff, success after N retries,
                                 exhausted retries, attempt count on task
  TestParallelCancelExecution - multiple orders run concurrently
  TestAuditLog                - timing fields on tasks and AgentResponse
  TestOrchestratorEdgeCases   - empty plan, unknown tool, wrong args,
                                 planner exception, concurrent requests
  TestJobAPI                  - POST /process returns 202 + request_id,
                                 GET /status lifecycle, 404 on unknown id
"""

import asyncio

import pytest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import tools
from main import app, _jobs
from models import AgentResponse, JobStatus, TaskStatus, Task
from orchestrator import Orchestrator


# ===========================================================================
# Shared helpers
# ===========================================================================

def cancel_success(order_id="9921"):
    return {"success": True,  "order_id": order_id,
            "message": f"Order #{order_id} cancelled."}

def cancel_failure(order_id="9921"):
    return {"success": False, "order_id": order_id,
            "reason": "Already shipped."}

def email_success(email="user@example.com"):
    return {"success": True, "recipient": email, "status": "delivered"}

def make_plan(*task_dicts):
    return [Task(**t) for t in task_dicts]

def inject(cancel_result=None, email_result=None):
    """Replace TOOL_REGISTRY with AsyncMocks. Returns (cancel_mock, email_mock)."""
    c = AsyncMock(return_value=cancel_result or cancel_success())
    e = AsyncMock(return_value=email_result  or email_success())
    tools.TOOL_REGISTRY["cancel_order"] = c
    tools.TOOL_REGISTRY["send_email"]   = e
    return c, e

def fast_orchestrator(**kwargs):
    """Orchestrator with retry disabled for speed in non-retry tests."""
    return Orchestrator(max_retries=1, retry_base_delay=0, **kwargs)


# ===========================================================================
# 1. FULL PIPELINE SUCCESS
# ===========================================================================

class TestPipelineSuccess:

    @pytest.mark.asyncio
    async def test_single_order_single_recipient(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            c, e = inject(cancel_success("9921"), email_success("u@x.com"))
            r = await fast_orchestrator().run("Cancel #9921 email u@x.com")

        assert r.success is True
        assert r.tasks[0].status == TaskStatus.SUCCESS
        assert r.tasks[1].status == TaskStatus.SUCCESS
        c.assert_awaited_once()
        e.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_two_recipients_both_emailed(self):
        sent_to = []

        async def fake_email(email, message):
            sent_to.append(email)
            return email_success(email)

        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "a@t.com", "message": "Done."}},
                {"tool": "send_email",   "args": {"email": "b@t.com", "message": "Done."}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = AsyncMock(return_value=cancel_success("5000"))
            tools.TOOL_REGISTRY["send_email"]   = fake_email
            r = await fast_orchestrator().run("Cancel #5000 email a@t.com and b@t.com")

        assert r.success is True
        assert set(sent_to) == {"a@t.com", "b@t.com"}

    @pytest.mark.asyncio
    async def test_cancel_only_no_email_task(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            c, e = inject(cancel_success())
            r = await fast_orchestrator().run("Cancel #9921")

        assert r.success is True
        assert len(r.tasks) == 1
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_response_has_request_id(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject()
            r = await fast_orchestrator().run("Cancel #9921", request_id="fixed-id")

        assert r.request_id == "fixed-id"

    @pytest.mark.asyncio
    async def test_request_id_auto_generated_when_not_provided(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject()
            r = await fast_orchestrator().run("Cancel #9921")

        assert r.request_id is not None
        assert len(r.request_id) > 0

    @pytest.mark.asyncio
    async def test_success_summary_message(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject()
            r = await fast_orchestrator().run("Cancel #9921")

        assert "All tasks completed successfully" in r.message


# ===========================================================================
# 2. GUARDRAIL
# ===========================================================================

class TestGuardrail:

    @pytest.mark.asyncio
    async def test_single_email_skipped_on_cancel_failure(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            c, e = inject(cancel_failure())
            r = await fast_orchestrator().run("Cancel #9921 email u@x.com")

        assert r.success is False
        assert r.tasks[0].status == TaskStatus.FAILED
        assert r.tasks[1].status == TaskStatus.SKIPPED
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_all_recipients_skipped_on_cancel_failure(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "a@t.com", "message": "Done."}},
                {"tool": "send_email",   "args": {"email": "b@t.com", "message": "Done."}},
            )
            c, e = inject(cancel_failure("5000"))
            r = await fast_orchestrator().run("Cancel #5000 email a@t.com b@t.com")

        assert r.success is False
        skipped = [t for t in r.tasks if t.status == TaskStatus.SKIPPED]
        assert len(skipped) == 2
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_failed_task_has_error_reason(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            inject(cancel_failure())
            r = await fast_orchestrator().run("Cancel #9921 email u@x.com")

        assert r.tasks[0].error is not None
        assert len(r.tasks[0].error) > 0

    @pytest.mark.asyncio
    async def test_skipped_tasks_have_error_message(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            inject(cancel_failure())
            r = await fast_orchestrator().run("Cancel #9921 email u@x.com")

        for t in r.tasks:
            if t.status == TaskStatus.SKIPPED:
                assert t.error is not None


# ===========================================================================
# 3. REQUEST-LEVEL VALIDATION
# ===========================================================================

class TestRequestValidation:

    @pytest.mark.asyncio
    async def test_email_only_rejected(self):
        r = await fast_orchestrator().run("Send confirmation email to test@test.com")
        assert r.success is False
        assert "Request rejected" in r.message
        assert r.tasks == []

    @pytest.mark.asyncio
    async def test_email_me_no_cancel_rejected(self):
        r = await fast_orchestrator().run("Email me at hello@world.com")
        assert r.success is False
        assert "Request rejected" in r.message

    @pytest.mark.asyncio
    async def test_notify_only_rejected(self):
        r = await fast_orchestrator().run("Notify alice@company.com about my order")
        assert r.success is False
        assert "Request rejected" in r.message

    @pytest.mark.asyncio
    async def test_mail_only_rejected(self):
        r = await fast_orchestrator().run("Mail a receipt to receipt@test.com")
        assert r.success is False
        assert "Request rejected" in r.message

    @pytest.mark.asyncio
    async def test_planner_not_called_on_request_rejection(self):
        with patch("orchestrator.plan") as mp:
            await fast_orchestrator().run("Send email to test@test.com")
        mp.assert_not_called()

    def test_validate_request_rejects_email_only(self):
        from validator import ValidationError, validate_request
        with pytest.raises(ValidationError):
            validate_request("Send confirmation email to test@test.com")

    def test_validate_request_passes_cancel_with_email(self):
        from validator import validate_request
        validate_request("Cancel order #9921 and email user@example.com")


# ===========================================================================
# 4. PLAN-LEVEL VALIDATION
# ===========================================================================

class TestPlanValidation:

    @pytest.mark.asyncio
    async def test_bare_word_email_rejected(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "abc", "message": "Done."}},
            )
            c, e = inject()
            r = await fast_orchestrator().run("Cancel #5000 email to abc")

        assert r.success is False
        assert "Plan rejected" in r.message
        assert "abc" in r.message
        c.assert_not_awaited()
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_tld_rejected(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "john@company", "message": "Done."}},
            )
            c, e = inject()
            r = await fast_orchestrator().run("Cancel #5000 email john@company")

        assert r.success is False
        assert "Plan rejected" in r.message
        c.assert_not_awaited()
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_mixed_valid_invalid_rejects_all(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "valid@test.com", "message": "Done."}},
                {"tool": "send_email",   "args": {"email": "notanemail",     "message": "Done."}},
            )
            c, e = inject()
            r = await fast_orchestrator().run("Cancel #5000 email valid@test.com and notanemail")

        assert r.success is False
        assert "notanemail" in r.message
        c.assert_not_awaited()
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_multiple_invalid_all_reported(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "bad1", "message": "Done."}},
                {"tool": "send_email",   "args": {"email": "bad2", "message": "Done."}},
            )
            c, e = inject()
            r = await fast_orchestrator().run("Cancel #5000 email bad1 bad2")

        assert "bad1" in r.message
        assert "bad2" in r.message
        c.assert_not_awaited()
        e.assert_not_awaited()

    def test_validate_plan_raises_on_bad_email(self):
        from validator import ValidationError, validate_plan
        tasks = make_plan(
            {"tool": "cancel_order", "args": {"order_id": "5000"}},
            {"tool": "send_email",   "args": {"email": "abc", "message": "Done."}},
        )
        with pytest.raises(ValidationError) as exc_info:
            validate_plan(tasks)
        assert "abc" in exc_info.value.reason

    def test_validate_plan_passes_valid_emails(self):
        from validator import validate_plan
        tasks = make_plan(
            {"tool": "cancel_order", "args": {"order_id": "5000"}},
            {"tool": "send_email",   "args": {"email": "a@test.com", "message": "Done."}},
            {"tool": "send_email",   "args": {"email": "b@test.com", "message": "Done."}},
        )
        validate_plan(tasks)  # must not raise


# ===========================================================================
# 5. MOCK PLANNER
# ===========================================================================

class TestMockPlanner:

    def test_single_order_single_email(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel my order #9921 and email me at user@example.com")
        assert tasks[0].tool == "cancel_order"
        assert tasks[0].args["order_id"] == "9921"
        assert tasks[1].tool == "send_email"
        assert tasks[1].args["email"] == "user@example.com"

    def test_order_id_without_hash(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel order 4400 and email confirmed@test.com")
        assert tasks[0].args["order_id"] == "4400"

    def test_cancel_only_no_email_keyword(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel order #42")
        assert len(tasks) == 1
        assert tasks[0].tool == "cancel_order"

    def test_two_valid_recipients(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel #5000 and email both a@test.com and b@test.com")
        emails = {t.args["email"] for t in tasks if t.tool == "send_email"}
        assert emails == {"a@test.com", "b@test.com"}

    def test_three_recipients_with_commas(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel #3333 and email to a@t.com, b@t.com, c@t.com")
        emails = {t.args["email"] for t in tasks if t.tool == "send_email"}
        assert emails == {"a@t.com", "b@t.com", "c@t.com"}

    def test_bare_word_recipient_captured(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel #5000 and email confirmation to abc")
        email_tasks = [t for t in tasks if t.tool == "send_email"]
        assert email_tasks[0].args["email"] == "abc"

    def test_multiple_order_ids_extracted(self):
        """Feature 3: all order IDs produce separate cancel_order tasks."""
        from planner import _mock_plan
        tasks = _mock_plan("Cancel orders #1001, #1002 and #1003 and email u@t.com")
        cancel_tasks = [t for t in tasks if t.tool == "cancel_order"]
        order_ids = {t.args["order_id"] for t in cancel_tasks}
        assert order_ids == {"1001", "1002", "1003"}

    def test_two_order_ids_two_cancel_tasks(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel #1001 and #1002 and email u@t.com")
        cancel_tasks = [t for t in tasks if t.tool == "cancel_order"]
        assert len(cancel_tasks) == 2

    def test_multiple_orders_confirmation_message_lists_all(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel #1001 and #1002 and email u@t.com")
        email_task = next(t for t in tasks if t.tool == "send_email")
        assert "1001" in email_task.args["message"]
        assert "1002" in email_task.args["message"]

    def test_remove_keyword(self):
        from planner import _mock_plan
        tasks = _mock_plan("Remove order #7777 and notify me at notify@test.com")
        assert tasks[0].tool == "cancel_order"

    def test_delete_keyword(self):
        from planner import _mock_plan
        tasks = _mock_plan("Delete order #3333 and send confirmation to done@test.com")
        assert tasks[0].tool == "cancel_order"

    def test_no_duplicate_cancel_tasks_for_same_order(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel #9921 and also #9921 and email u@t.com")
        cancel_tasks = [t for t in tasks if t.tool == "cancel_order"]
        assert len(cancel_tasks) == 1

    def test_no_duplicate_email_tasks_for_same_address(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel #5000 and email user@example.com at user@example.com")
        email_tasks = [t for t in tasks if t.tool == "send_email"]
        emails = [t.args["email"] for t in email_tasks]
        assert len(emails) == len(set(emails))

    def test_unrelated_request_returns_empty(self):
        from planner import _mock_plan
        assert _mock_plan("What is the weather today?") == []


# ===========================================================================
# 6. RETRY (Feature 1)
# ===========================================================================

class TestRetry:

    @pytest.mark.asyncio
    async def test_succeeds_on_second_attempt(self):
        """Tool fails once then succeeds: task status SUCCESS, attempts == 2."""
        call_count = 0

        async def flaky(order_id):
            nonlocal call_count
            call_count += 1
            return cancel_success(order_id) if call_count >= 2 else cancel_failure(order_id)

        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = flaky
            r = await Orchestrator(max_retries=3, retry_base_delay=0).run("Cancel #9921")

        assert r.success is True
        assert r.tasks[0].status == TaskStatus.SUCCESS
        assert r.tasks[0].attempts == 2

    @pytest.mark.asyncio
    async def test_succeeds_on_third_attempt(self):
        """Tool fails twice then succeeds: attempts == 3."""
        call_count = 0

        async def flaky(order_id):
            nonlocal call_count
            call_count += 1
            return cancel_success(order_id) if call_count >= 3 else cancel_failure(order_id)

        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = flaky
            r = await Orchestrator(max_retries=3, retry_base_delay=0).run("Cancel #9921")

        assert r.success is True
        assert r.tasks[0].attempts == 3

    @pytest.mark.asyncio
    async def test_fails_after_all_retries_exhausted(self):
        """Tool always fails: task FAILED, attempts == max_retries."""
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = AsyncMock(
                return_value=cancel_failure()
            )
            r = await Orchestrator(max_retries=3, retry_base_delay=0).run("Cancel #9921")

        assert r.success is False
        assert r.tasks[0].status == TaskStatus.FAILED
        assert r.tasks[0].attempts == 3

    @pytest.mark.asyncio
    async def test_email_skipped_only_after_all_retries_exhausted(self):
        """send_email must NOT fire until cancel_order has truly exhausted retries."""
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = AsyncMock(
                return_value=cancel_failure()
            )
            e = AsyncMock(return_value=email_success())
            tools.TOOL_REGISTRY["send_email"] = e
            r = await Orchestrator(max_retries=3, retry_base_delay=0).run(
                "Cancel #9921 email u@x.com"
            )

        assert r.success is False
        assert r.tasks[1].status == TaskStatus.SKIPPED
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_type_error_not_retried(self):
        """Wrong argument names are a permanent error and must not be retried."""
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_number": "9921"}},
            )
            from tools import cancel_order as real_cancel
            tools.TOOL_REGISTRY["cancel_order"] = real_cancel
            r = await Orchestrator(max_retries=3, retry_base_delay=0).run("Cancel #9921")

        assert r.success is False
        assert r.tasks[0].status == TaskStatus.FAILED
        # TypeError fires on first call; attempts should be 1
        assert r.tasks[0].attempts == 1

    @pytest.mark.asyncio
    async def test_retry_failure_message_in_response(self):
        """After exhausting retries, the failure reason from the tool appears."""
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = AsyncMock(
                return_value=cancel_failure()
            )
            r = await Orchestrator(max_retries=2, retry_base_delay=0).run("Cancel #9921")

        assert "Pipeline did not complete" in r.message
        assert r.tasks[0].error is not None


# ===========================================================================
# 7. PARALLEL CANCEL EXECUTION (Feature 3)
# ===========================================================================

class TestParallelCancelExecution:

    @pytest.mark.asyncio
    async def test_two_orders_both_cancelled(self):
        """Two cancel_order tasks: both must complete with SUCCESS."""
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "1001"}},
                {"tool": "cancel_order", "args": {"order_id": "1002"}},
                {"tool": "send_email",   "args": {"email": "u@t.com", "message": "Done."}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = AsyncMock(
                side_effect=lambda order_id: cancel_success(order_id)
            )
            tools.TOOL_REGISTRY["send_email"] = AsyncMock(return_value=email_success())
            r = await fast_orchestrator().run("Cancel #1001 #1002 email u@t.com")

        cancel_tasks = [t for t in r.tasks if t.tool == "cancel_order"]
        assert all(t.status == TaskStatus.SUCCESS for t in cancel_tasks)
        assert len(cancel_tasks) == 2

    @pytest.mark.asyncio
    async def test_email_sent_only_after_all_orders_cancelled(self):
        """send_email must not fire until all cancel tasks succeed."""
        call_log = []

        async def tracked_cancel(order_id):
            call_log.append(("cancel", order_id))
            return cancel_success(order_id)

        async def tracked_email(email, message):
            call_log.append(("email", email))
            return email_success(email)

        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "1001"}},
                {"tool": "cancel_order", "args": {"order_id": "1002"}},
                {"tool": "send_email",   "args": {"email": "u@t.com", "message": "Done."}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = tracked_cancel
            tools.TOOL_REGISTRY["send_email"]   = tracked_email
            r = await fast_orchestrator().run("Cancel #1001 #1002 email u@t.com")

        assert r.success is True
        cancel_calls = [e for e in call_log if e[0] == "cancel"]
        email_calls  = [e for e in call_log if e[0] == "email"]
        assert len(cancel_calls) == 2
        assert len(email_calls) == 1

    @pytest.mark.asyncio
    async def test_one_order_fails_all_emails_skipped(self):
        """If one of two parallel cancel_order tasks fails, all emails are skipped."""
        async def mixed_cancel(order_id):
            return cancel_success(order_id) if order_id == "1001" else cancel_failure(order_id)

        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "1001"}},
                {"tool": "cancel_order", "args": {"order_id": "1002"}},
                {"tool": "send_email",   "args": {"email": "u@t.com", "message": "Done."}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = mixed_cancel
            e = AsyncMock(return_value=email_success())
            tools.TOOL_REGISTRY["send_email"] = e
            r = await fast_orchestrator().run("Cancel #1001 #1002 email u@t.com")

        assert r.success is False
        email_task = next(t for t in r.tasks if t.tool == "send_email")
        assert email_task.status == TaskStatus.SKIPPED
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_mock_planner_produces_one_cancel_per_order(self):
        """_mock_plan emits one cancel_order task per unique order ID."""
        from planner import _mock_plan
        tasks = _mock_plan("Cancel orders #1001, #1002 and #1003 and email u@t.com")
        cancel_tasks = [t for t in tasks if t.tool == "cancel_order"]
        assert len(cancel_tasks) == 3
        order_ids = {t.args["order_id"] for t in cancel_tasks}
        assert order_ids == {"1001", "1002", "1003"}


# ===========================================================================
# 8. AUDIT LOG (Feature 4)
# ===========================================================================

class TestAuditLog:

    @pytest.mark.asyncio
    async def test_successful_task_has_timing_fields(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject(cancel_success())
            r = await fast_orchestrator().run("Cancel #9921")

        t = r.tasks[0]
        assert t.started_at   is not None
        assert t.completed_at is not None
        assert t.duration_ms  is not None
        assert t.duration_ms  >= 0

    @pytest.mark.asyncio
    async def test_failed_task_has_timing_fields(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject(cancel_failure())
            r = await fast_orchestrator().run("Cancel #9921")

        t = r.tasks[0]
        assert t.started_at   is not None
        assert t.completed_at is not None
        assert t.duration_ms  is not None

    @pytest.mark.asyncio
    async def test_skipped_task_has_no_timing_fields(self):
        """Skipped tasks are never executed so must have no timing data."""
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            inject(cancel_failure())
            r = await fast_orchestrator().run("Cancel #9921 email u@x.com")

        skipped = next(t for t in r.tasks if t.status == TaskStatus.SKIPPED)
        assert skipped.started_at  is None
        assert skipped.duration_ms is None

    @pytest.mark.asyncio
    async def test_successful_task_attempts_is_one(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject(cancel_success())
            r = await fast_orchestrator().run("Cancel #9921")

        assert r.tasks[0].attempts == 1

    @pytest.mark.asyncio
    async def test_response_has_pipeline_timing(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject(cancel_success())
            r = await fast_orchestrator().run("Cancel #9921")

        assert r.started_at   is not None
        assert r.completed_at is not None
        assert r.duration_ms  is not None
        assert r.duration_ms  >= 0

    @pytest.mark.asyncio
    async def test_completed_at_after_started_at(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject(cancel_success())
            r = await fast_orchestrator().run("Cancel #9921")

        assert r.completed_at >= r.started_at

    @pytest.mark.asyncio
    async def test_summary_message_notes_retries(self):
        """When a task succeeds on attempt > 1, summary must note the attempt count."""
        call_count = 0

        async def flaky(order_id):
            nonlocal call_count
            call_count += 1
            return cancel_success(order_id) if call_count >= 2 else cancel_failure(order_id)

        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = flaky
            r = await Orchestrator(max_retries=3, retry_base_delay=0).run("Cancel #9921")

        assert "attempt 2" in r.message

    @pytest.mark.asyncio
    async def test_early_exit_response_has_timing(self):
        """Even rejected requests must have pipeline timing in the response."""
        r = await fast_orchestrator().run("Send email to test@test.com")
        assert r.started_at   is not None
        assert r.completed_at is not None
        assert r.duration_ms  is not None


# ===========================================================================
# 9. EDGE CASES
# ===========================================================================

class TestOrchestratorEdgeCases:

    @pytest.mark.asyncio
    async def test_empty_plan_returns_failure(self):
        with patch("orchestrator.plan", return_value=[]):
            r = await fast_orchestrator().run("hello world")
        assert r.success is False
        assert "No actionable steps" in r.message

    @pytest.mark.asyncio
    async def test_planner_exception_returns_failure(self):
        with patch("orchestrator.plan", side_effect=Exception("LLM timeout")):
            r = await fast_orchestrator().run("Cancel order #9921")
        assert r.success is False
        assert "Planning failed" in r.message

    @pytest.mark.asyncio
    async def test_unknown_tool_fails_cleanly(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "refund_order", "args": {"order_id": "9921"}},
            )
            r = await fast_orchestrator().run("Cancel #9921")
        assert r.success is False
        failed = [t for t in r.tasks if t.status == TaskStatus.FAILED]
        assert len(failed) == 1
        assert "refund_order" in failed[0].error

    @pytest.mark.asyncio
    async def test_unknown_tool_skips_remaining(self):
        with patch("orchestrator.plan") as mp, \
             patch("orchestrator.validate_request"):
            mp.return_value = make_plan(
                {"tool": "refund_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            _, e = inject()
            r = await fast_orchestrator().run("Refund #9921 email u@x.com")

        assert r.tasks[1].status == TaskStatus.SKIPPED
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_wrong_args_fails_cleanly(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_number": "9921"}},
            )
            from tools import cancel_order as real_cancel
            tools.TOOL_REGISTRY["cancel_order"] = real_cancel
            r = await fast_orchestrator().run("Cancel #9921")

        assert r.success is False
        assert r.tasks[0].status == TaskStatus.FAILED

    @pytest.mark.asyncio
    async def test_concurrent_requests_independent_state(self):
        async def run_one(order_id, email):
            with patch("orchestrator.plan") as mp:
                mp.return_value = make_plan(
                    {"tool": "cancel_order", "args": {"order_id": order_id}},
                    {"tool": "send_email",   "args": {"email": email, "message": "Done."}},
                )
                tools.TOOL_REGISTRY["cancel_order"] = AsyncMock(
                    return_value=cancel_success(order_id)
                )
                tools.TOOL_REGISTRY["send_email"] = AsyncMock(
                    return_value=email_success(email)
                )
                return await fast_orchestrator().run(f"Cancel #{order_id} email {email}")

        r1, r2 = await asyncio.gather(
            run_one("1111", "one@test.com"),
            run_one("2222", "two@test.com"),
        )
        assert r1.success is True
        assert r2.success is True
        assert r1.request_id != r2.request_id

    @pytest.mark.asyncio
    async def test_result_populated_on_success(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject(cancel_success())
            r = await fast_orchestrator().run("Cancel #9921")

        assert r.tasks[0].result is not None
        assert r.tasks[0].result["success"] is True

    @pytest.mark.asyncio
    async def test_error_none_on_success(self):
        with patch("orchestrator.plan") as mp:
            mp.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject(cancel_success())
            r = await fast_orchestrator().run("Cancel #9921")

        assert r.tasks[0].error is None


# ===========================================================================
# 10. JOB API (Feature 2)
# ===========================================================================

class TestJobAPI:
    """
    Tests for POST /process and GET /status/{request_id}.
    Uses FastAPI's synchronous TestClient which runs the app event loop
    internally and waits for background tasks to complete before returning.
    """

    def setup_method(self):
        """Clear the job store between tests."""
        _jobs.clear()

    def test_post_returns_202(self):
        client = TestClient(app)
        resp = client.post("/process", json={"request": "Cancel order #9921"})
        assert resp.status_code == 202

    def test_post_returns_request_id(self):
        client = TestClient(app)
        resp = client.post("/process", json={"request": "Cancel order #9921"})
        body = resp.json()
        assert "request_id" in body
        assert len(body["request_id"]) > 0

    def test_post_returns_poll_url(self):
        client = TestClient(app)
        resp = client.post("/process", json={"request": "Cancel order #9921"})
        body = resp.json()
        assert "poll_url" in body
        assert body["request_id"] in body["poll_url"]

    def test_post_empty_request_returns_400(self):
        client = TestClient(app)
        resp = client.post("/process", json={"request": "   "})
        assert resp.status_code == 400

    def test_get_status_done_after_background_task(self):
        """
        TestClient flushes background tasks synchronously, so polling
        immediately after POST should return status == done.
        """
        client = TestClient(app)
        post_resp = client.post("/process", json={"request": "Cancel order #9921"})
        rid = post_resp.json()["request_id"]

        get_resp = client.get(f"/status/{rid}")
        assert get_resp.status_code == 200
        body = get_resp.json()
        assert body["status"] == "done"

    def test_get_status_result_present_when_done(self):
        client = TestClient(app)
        post_resp = client.post("/process", json={"request": "Cancel order #9921"})
        rid = post_resp.json()["request_id"]

        body = client.get(f"/status/{rid}").json()
        assert body["result"] is not None

    def test_get_status_result_has_request_id(self):
        client = TestClient(app)
        post_resp = client.post("/process", json={"request": "Cancel order #9921"})
        rid = post_resp.json()["request_id"]

        body = client.get(f"/status/{rid}").json()
        assert body["result"]["request_id"] == rid

    def test_get_status_404_for_unknown_id(self):
        client = TestClient(app)
        resp = client.get("/status/nonexistent-id-xyz")
        assert resp.status_code == 404

    def test_different_requests_have_different_ids(self):
        client = TestClient(app)
        r1 = client.post("/process", json={"request": "Cancel order #1111"}).json()
        r2 = client.post("/process", json={"request": "Cancel order #2222"}).json()
        assert r1["request_id"] != r2["request_id"]

    def test_health_endpoint(self):
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"