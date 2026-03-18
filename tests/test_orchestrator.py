"""
Comprehensive test suite for the Mini Agent Orchestrator.

Covers:
  - Full pipeline success (single and multiple recipients)
  - Guardrail: cancel failure skips all downstream email tasks
  - Request-level validation (email-only, no order action)
  - Plan-level validation (invalid / malformed email addresses)
  - Mock planner extraction (order ID, single email, multiple emails,
    bare-word recipients, mixed valid+invalid, preposition variants)
  - Orchestrator edge cases (empty plan, unknown tool, no plan found)

Run with:
    pytest tests/ -v
"""

import pytest
from unittest.mock import AsyncMock, patch

import tools
from models import AgentResponse, TaskStatus, Task
from orchestrator import Orchestrator


# ===========================================================================
# Shared helpers
# ===========================================================================

def cancel_success(order_id="9921"):
    return {"success": True, "order_id": order_id, "message": f"Order #{order_id} cancelled."}

def cancel_failure(order_id="9921"):
    return {"success": False, "order_id": order_id, "reason": "Already shipped."}

def email_success(email="user@example.com"):
    return {"success": True, "recipient": email, "status": "delivered"}

def make_plan(*task_dicts):
    """Helper to build a list of Task objects from plain dicts."""
    return [Task(**t) for t in task_dicts]

def inject_tools(cancel_result=None, email_result=None):
    """
    Replaces TOOL_REGISTRY entries with AsyncMocks.
    Returns (cancel_mock, email_mock) for assertion use.
    """
    c = AsyncMock(return_value=cancel_result or cancel_success())
    e = AsyncMock(return_value=email_result  or email_success())
    tools.TOOL_REGISTRY["cancel_order"] = c
    tools.TOOL_REGISTRY["send_email"]   = e
    return c, e


# ===========================================================================
# 1. FULL PIPELINE SUCCESS
# ===========================================================================

class TestPipelineSuccess:

    @pytest.mark.asyncio
    async def test_single_recipient_success(self):
        """Standard happy path: cancel + one email, both succeed."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "user@example.com", "message": "Cancelled."}},
            )
            c, e = inject_tools(cancel_success("9921"), email_success("user@example.com"))
            result: AgentResponse = await Orchestrator().run(
                "Cancel my order #9921 and email me the confirmation at user@example.com"
            )

        assert result.success is True
        assert result.tasks[0].status == TaskStatus.SUCCESS
        assert result.tasks[1].status == TaskStatus.SUCCESS
        c.assert_awaited_once()
        e.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_two_recipients_both_emailed(self):
        """Two valid recipients: both send_email tasks must succeed."""
        sent_to = []

        async def fake_email(email, message):
            sent_to.append(email)
            return email_success(email)

        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "a@test.com", "message": "Done."}},
                {"tool": "send_email",   "args": {"email": "b@test.com", "message": "Done."}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = AsyncMock(return_value=cancel_success("5000"))
            tools.TOOL_REGISTRY["send_email"]   = fake_email

            result: AgentResponse = await Orchestrator().run(
                "Cancel order #5000 and email both a@test.com and b@test.com"
            )

        assert result.success is True
        assert set(sent_to) == {"a@test.com", "b@test.com"}
        assert all(t.status == TaskStatus.SUCCESS for t in result.tasks)

    @pytest.mark.asyncio
    async def test_three_recipients_all_emailed(self):
        """Three recipients: all three send_email tasks must succeed."""
        sent_to = []

        async def fake_email(email, message):
            sent_to.append(email)
            return email_success(email)

        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "1234"}},
                {"tool": "send_email",   "args": {"email": "alice@co.com", "message": "Done."}},
                {"tool": "send_email",   "args": {"email": "bob@co.com",   "message": "Done."}},
                {"tool": "send_email",   "args": {"email": "carol@co.com", "message": "Done."}},
            )
            tools.TOOL_REGISTRY["cancel_order"] = AsyncMock(return_value=cancel_success("1234"))
            tools.TOOL_REGISTRY["send_email"]   = fake_email

            result: AgentResponse = await Orchestrator().run(
                "Cancel order #1234 and send confirmation to alice@co.com, bob@co.com and carol@co.com"
            )

        assert result.success is True
        assert set(sent_to) == {"alice@co.com", "bob@co.com", "carol@co.com"}

    @pytest.mark.asyncio
    async def test_cancel_only_no_email(self):
        """Cancel with no email address: only cancel_order should run."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            c, e = inject_tools(cancel_success("9921"))

            result: AgentResponse = await Orchestrator().run("Cancel order #9921")

        assert result.success is True
        assert len(result.tasks) == 1
        assert result.tasks[0].tool == "cancel_order"
        assert result.tasks[0].status == TaskStatus.SUCCESS
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_response_contains_summary_message(self):
        """Success response message must confirm all tasks completed."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            inject_tools()
            result: AgentResponse = await Orchestrator().run("Cancel #9921 email u@x.com")

        assert "All tasks completed successfully" in result.message


# ===========================================================================
# 2. GUARDRAIL: cancel failure stops the pipeline
# ===========================================================================

class TestGuardrail:

    @pytest.mark.asyncio
    async def test_single_recipient_skipped_on_cancel_failure(self):
        """cancel_order fails -> send_email must be SKIPPED, not called."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            c, e = inject_tools(cancel_failure("9921"))
            result: AgentResponse = await Orchestrator().run(
                "Cancel my order #9921 and email u@x.com"
            )

        assert result.success is False
        assert result.tasks[0].status == TaskStatus.FAILED
        assert result.tasks[1].status == TaskStatus.SKIPPED
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_all_recipients_skipped_on_cancel_failure(self):
        """With two recipients, BOTH send_email tasks must be SKIPPED."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "a@test.com", "message": "Done."}},
                {"tool": "send_email",   "args": {"email": "b@test.com", "message": "Done."}},
            )
            c, e = inject_tools(cancel_failure("5000"))
            result: AgentResponse = await Orchestrator().run(
                "Cancel order #5000 and email both a@test.com and b@test.com"
            )

        assert result.success is False
        skipped = [t for t in result.tasks if t.status == TaskStatus.SKIPPED]
        assert len(skipped) == 2
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_failed_task_contains_error_reason(self):
        """The failed cancel_order task must expose the failure reason."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            inject_tools(cancel_failure("9921"))
            result: AgentResponse = await Orchestrator().run(
                "Cancel #9921 email u@x.com"
            )

        failed_task = result.tasks[0]
        assert failed_task.error is not None
        assert len(failed_task.error) > 0

    @pytest.mark.asyncio
    async def test_skipped_tasks_contain_skipped_message(self):
        """Every SKIPPED task must have an explanatory error string."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            inject_tools(cancel_failure("9921"))
            result: AgentResponse = await Orchestrator().run(
                "Cancel #9921 email u@x.com"
            )

        skipped = [t for t in result.tasks if t.status == TaskStatus.SKIPPED]
        for t in skipped:
            assert t.error is not None


# ===========================================================================
# 3. REQUEST-LEVEL VALIDATION (rejected before planning)
# ===========================================================================

class TestRequestValidation:

    @pytest.mark.asyncio
    async def test_email_only_no_order_action_rejected(self):
        """Email intent with no cancel keyword: reject before any planning."""
        result: AgentResponse = await Orchestrator().run(
            "Send confirmation email to test@test.com"
        )
        assert result.success is False
        assert "Request rejected" in result.message
        assert result.tasks == []

    @pytest.mark.asyncio
    async def test_email_me_no_cancel_rejected(self):
        result: AgentResponse = await Orchestrator().run("Email me at hello@world.com")
        assert result.success is False
        assert "Request rejected" in result.message
        assert result.tasks == []

    @pytest.mark.asyncio
    async def test_notify_only_no_order_rejected(self):
        result: AgentResponse = await Orchestrator().run(
            "Notify alice@company.com about my order"
        )
        assert result.success is False
        assert "Request rejected" in result.message
        assert result.tasks == []

    @pytest.mark.asyncio
    async def test_mail_only_rejected(self):
        result: AgentResponse = await Orchestrator().run(
            "Mail a receipt to receipt@test.com"
        )
        assert result.success is False
        assert "Request rejected" in result.message

    @pytest.mark.asyncio
    async def test_request_validation_does_not_call_planner(self):
        """Planner must not be invoked if the request fails validation."""
        with patch("orchestrator.plan") as mock_plan:
            await Orchestrator().run("Send email to test@test.com")
        mock_plan.assert_not_called()


# ===========================================================================
# 4. PLAN-LEVEL VALIDATION (invalid email addresses)
# ===========================================================================

class TestPlanValidation:

    @pytest.mark.asyncio
    async def test_bare_word_email_rejected(self):
        """'abc' as the email address must be rejected before tool calls."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "abc", "message": "Done."}},
            )
            c, e = inject_tools()
            result: AgentResponse = await Orchestrator().run(
                "Cancel order #5000 and email confirmation to abc"
            )

        assert result.success is False
        assert "Plan rejected" in result.message
        assert "abc" in result.message
        c.assert_not_awaited()
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_tld_rejected(self):
        """'john@company' (no TLD) must be rejected."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "john@company", "message": "Done."}},
            )
            c, e = inject_tools()
            result: AgentResponse = await Orchestrator().run(
                "Cancel order #5000 and email john@company"
            )

        assert result.success is False
        assert "Plan rejected" in result.message
        c.assert_not_awaited()
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_mixed_valid_and_invalid_email_rejected(self):
        """If one address in a multi-recipient plan is invalid, reject all."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "valid@test.com", "message": "Done."}},
                {"tool": "send_email",   "args": {"email": "notanemail",     "message": "Done."}},
            )
            c, e = inject_tools()
            result: AgentResponse = await Orchestrator().run(
                "Cancel order #5000 and email both valid@test.com and notanemail"
            )

        assert result.success is False
        assert "Plan rejected" in result.message
        assert "notanemail" in result.message
        c.assert_not_awaited()
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_multiple_invalid_emails_all_reported(self):
        """All invalid addresses must appear in the rejection message."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "5000"}},
                {"tool": "send_email",   "args": {"email": "bad1",  "message": "Done."}},
                {"tool": "send_email",   "args": {"email": "bad2",  "message": "Done."}},
            )
            c, e = inject_tools()
            result: AgentResponse = await Orchestrator().run(
                "Cancel order #5000 and email bad1 and bad2"
            )

        assert result.success is False
        assert "bad1" in result.message
        assert "bad2" in result.message
        c.assert_not_awaited()
        e.assert_not_awaited()

    def test_validate_plan_raises_on_bad_email(self):
        """validate_plan must raise ValidationError for invalid addresses."""
        from validator import ValidationError, validate_plan

        tasks = make_plan(
            {"tool": "cancel_order", "args": {"order_id": "5000"}},
            {"tool": "send_email",   "args": {"email": "abc", "message": "Done."}},
        )
        with pytest.raises(ValidationError) as exc_info:
            validate_plan(tasks)
        assert "abc" in exc_info.value.reason

    def test_validate_plan_passes_for_valid_emails(self):
        """validate_plan must not raise when all addresses are well-formed."""
        from validator import validate_plan

        tasks = make_plan(
            {"tool": "cancel_order", "args": {"order_id": "5000"}},
            {"tool": "send_email",   "args": {"email": "a@test.com", "message": "Done."}},
            {"tool": "send_email",   "args": {"email": "b@test.com", "message": "Done."}},
        )
        validate_plan(tasks)  # must not raise

    def test_validate_request_rejects_email_only(self):
        """validate_request must raise ValidationError for email-only intent."""
        from validator import ValidationError, validate_request

        with pytest.raises(ValidationError):
            validate_request("Send confirmation email to test@test.com")

    def test_validate_request_passes_for_cancel_with_email(self):
        """validate_request must not raise when cancel intent is present."""
        from validator import validate_request

        validate_request("Cancel order #9921 and email user@example.com")  # must not raise


# ===========================================================================
# 5. MOCK PLANNER EXTRACTION
# ===========================================================================

class TestMockPlanner:

    def test_extracts_order_id_and_single_email(self):
        from planner import _mock_plan
        tasks = _mock_plan("Cancel my order #9921 and email me at user@example.com")

        assert tasks[0].tool == "cancel_order"
        assert tasks[0].args["order_id"] == "9921"
        assert tasks[1].tool == "send_email"
        assert tasks[1].args["email"] == "user@example.com"

    def test_extracts_order_id_without_hash(self):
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
        tasks = _mock_plan("Cancel order #5000 and email both a@test.com and b@test.com")

        email_tasks = [t for t in tasks if t.tool == "send_email"]
        emails = {t.args["email"] for t in email_tasks}

        assert len(email_tasks) == 2
        assert emails == {"a@test.com", "b@test.com"}

    def test_three_recipients_with_commas(self):
        from planner import _mock_plan
        tasks = _mock_plan(
            "Cancel order #3333 and email to a@test.com, b@test.com, c@test.com"
        )
        email_tasks = [t for t in tasks if t.tool == "send_email"]
        emails = {t.args["email"] for t in email_tasks}

        assert len(email_tasks) == 3
        assert emails == {"a@test.com", "b@test.com", "c@test.com"}

    def test_bare_word_recipient_captured_for_validation(self):
        """'abc' after 'to' must be passed through so the validator can reject it."""
        from planner import _mock_plan
        tasks = _mock_plan("Cancel order #5000 and email confirmation to abc")

        email_tasks = [t for t in tasks if t.tool == "send_email"]
        assert len(email_tasks) == 1
        assert email_tasks[0].args["email"] == "abc"

    def test_invalid_mixed_with_valid_both_captured(self):
        """valid@test.com and notanemail must both appear as separate tasks."""
        from planner import _mock_plan
        tasks = _mock_plan("Cancel order #5000 and email both valid@test.com and notanemail")

        email_tasks = [t for t in tasks if t.tool == "send_email"]
        emails = {t.args["email"] for t in email_tasks}

        assert "valid@test.com" in emails
        assert "notanemail" in emails

    def test_remove_keyword_treated_as_cancel(self):
        from planner import _mock_plan
        tasks = _mock_plan("Remove order #7777 and notify me at notify@test.com")

        assert tasks[0].tool == "cancel_order"
        assert tasks[0].args["order_id"] == "7777"

    def test_delete_keyword_treated_as_cancel(self):
        from planner import _mock_plan
        tasks = _mock_plan("Delete order #3333 and send confirmation to done@test.com")

        assert tasks[0].tool == "cancel_order"

    def test_confirmation_message_references_order_id(self):
        """The email message body must include the order ID."""
        from planner import _mock_plan
        tasks = _mock_plan("Cancel order #9999 and email user@example.com")

        email_task = next(t for t in tasks if t.tool == "send_email")
        assert "9999" in email_task.args["message"]

    def test_no_duplicate_email_tasks_for_same_address(self):
        """The same address must not appear twice in the plan."""
        from planner import _mock_plan
        tasks = _mock_plan("Cancel order #5000 and email user@example.com at user@example.com")

        email_tasks = [t for t in tasks if t.tool == "send_email"]
        emails = [t.args["email"] for t in email_tasks]
        assert len(emails) == len(set(emails))

    def test_returns_empty_for_unrelated_request(self):
        from planner import _mock_plan
        tasks = _mock_plan("What is the weather today?")
        assert tasks == []


# ===========================================================================
# 6. ORCHESTRATOR EDGE CASES
# ===========================================================================

class TestOrchestratorEdgeCases:

    @pytest.mark.asyncio
    async def test_empty_plan_returns_failure(self):
        with patch("orchestrator.plan", return_value=[]):
            result: AgentResponse = await Orchestrator().run("hello world")

        assert result.success is False
        assert "No actionable steps" in result.message

    @pytest.mark.asyncio
    async def test_planner_exception_returns_failure(self):
        """If the planner raises, the orchestrator must return a clean failure."""
        with patch("orchestrator.plan", side_effect=Exception("LLM timeout")):
            result: AgentResponse = await Orchestrator().run("Cancel order #9921")

        assert result.success is False
        assert "Planning failed" in result.message

    @pytest.mark.asyncio
    async def test_unknown_tool_in_plan_fails_cleanly(self):
        """An unrecognised tool name must fail the task, not raise an exception."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "refund_order", "args": {"order_id": "9921"}},
            )
            result: AgentResponse = await Orchestrator().run("Refund order #9921")

        assert result.success is False
        failed = [t for t in result.tasks if t.status == TaskStatus.FAILED]
        assert len(failed) == 1
        assert "refund_order" in failed[0].error

    @pytest.mark.asyncio
    async def test_unknown_tool_skips_remaining_tasks(self):
        """After an unknown tool, all subsequent tasks must be SKIPPED.

        validate_request is patched to a no-op here because the synthetic
        request ('refund') would otherwise be rejected at Step 0 before the
        planner is ever reached. The behaviour under test is the orchestrator's
        post-planning loop, not the validator.
        """
        with patch("orchestrator.plan") as mock_plan, \
             patch("orchestrator.validate_request"):
            mock_plan.return_value = make_plan(
                {"tool": "refund_order", "args": {"order_id": "9921"}},
                {"tool": "send_email",   "args": {"email": "u@x.com", "message": "Done."}},
            )
            _, e = inject_tools()
            result: AgentResponse = await Orchestrator().run("Refund #9921 email u@x.com")

        assert len(result.tasks) == 2
        assert result.tasks[1].status == TaskStatus.SKIPPED
        e.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_wrong_args_to_tool_fails_cleanly(self):
        """Wrong keyword arguments from the planner must produce a FAILED task."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                # 'order_number' is wrong; tool expects 'order_id'
                {"tool": "cancel_order", "args": {"order_number": "9921"}},
            )
            # Restore real tool so TypeError fires
            from tools import cancel_order as real_cancel
            tools.TOOL_REGISTRY["cancel_order"] = real_cancel

            result: AgentResponse = await Orchestrator().run("Cancel #9921")

        assert result.success is False
        assert result.tasks[0].status == TaskStatus.FAILED

    @pytest.mark.asyncio
    async def test_concurrent_requests_do_not_share_state(self):
        """Two simultaneous requests must produce independent AgentResponses."""
        import asyncio

        async def run_one(order_id, email):
            with patch("orchestrator.plan") as mp:
                mp.return_value = make_plan(
                    {"tool": "cancel_order", "args": {"order_id": order_id}},
                    {"tool": "send_email",   "args": {"email": email, "message": "Done."}},
                )
                tools.TOOL_REGISTRY["cancel_order"] = AsyncMock(return_value=cancel_success(order_id))
                tools.TOOL_REGISTRY["send_email"]   = AsyncMock(return_value=email_success(email))
                return await Orchestrator().run(f"Cancel #{order_id} email {email}")

        r1, r2 = await asyncio.gather(
            run_one("1111", "one@test.com"),
            run_one("2222", "two@test.com"),
        )

        assert r1.success is True
        assert r2.success is True
        assert r1.tasks[0].args["order_id"] != r2.tasks[0].args["order_id"]

    @pytest.mark.asyncio
    async def test_result_field_populated_on_success(self):
        """A successful task must have its result field populated."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject_tools(cancel_success("9921"))
            result: AgentResponse = await Orchestrator().run("Cancel #9921")

        assert result.tasks[0].result is not None
        assert result.tasks[0].result["success"] is True

    @pytest.mark.asyncio
    async def test_error_field_none_on_success(self):
        """A successful task must have error=None."""
        with patch("orchestrator.plan") as mock_plan:
            mock_plan.return_value = make_plan(
                {"tool": "cancel_order", "args": {"order_id": "9921"}},
            )
            inject_tools(cancel_success("9921"))
            result: AgentResponse = await Orchestrator().run("Cancel #9921")

        assert result.tasks[0].error is None