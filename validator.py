"""
Validator module.

Performs all input and plan-level checks BEFORE the orchestrator
executes any tools. Keeps validation logic in one place and out of
both the planner and the tools.

Checks performed
----------------
1. email_only_request : rejects requests that mention emailing but have
                        no order action (cancel / remove / delete).
2. invalid_emails     : validates every email address found in the plan.
                        Rejects the whole plan if any address is malformed.

A ValidationError carries a human-readable 'reason' string that is
surfaced directly in the AgentResponse.message field.
"""

import re
from typing import List

from models import Task

# ---------------------------------------------------------------------------
# Simple but strict email regex.
# Allows standard addresses; rejects plain words like "abc".
# ---------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}$")

_CANCEL_KEYWORDS_RE = re.compile(
    r"\b(cancel|cancell?ation|remove|delete)\b", re.I
)
_EMAIL_INTENT_RE = re.compile(
    r"\b(email|mail|send|notify|confirmation)\b", re.I
)


class ValidationError(Exception):
    """Raised when a request or plan fails a pre-execution check."""
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------------------
# Request-level checks (run before planning)
# ---------------------------------------------------------------------------

def validate_request(user_request: str) -> None:
    """
    Raises ValidationError if the raw request is structurally invalid.

    Case covered: email intent with no order action.
      "Send confirmation email to test@test.com" has no cancel keyword,
      so it is not a valid order-processing request.
    """
    has_email_intent  = bool(_EMAIL_INTENT_RE.search(user_request))
    has_cancel_intent = bool(_CANCEL_KEYWORDS_RE.search(user_request))

    if has_email_intent and not has_cancel_intent:
        raise ValidationError(
            "Invalid request: an email was requested but no order action "
            "(cancel / remove / delete) was found. This agent only sends "
            "emails as confirmation of an order action."
        )


# ---------------------------------------------------------------------------
# Plan-level checks (run after planning, before execution)
# ---------------------------------------------------------------------------

def validate_plan(tasks: List[Task]) -> None:
    """
    Raises ValidationError if any task in the plan contains invalid data.

    Case covered: malformed email addresses.
      Collects ALL invalid addresses across all send_email tasks and
      reports them together so the user can fix everything at once.
    """
    bad_emails: List[str] = []

    for task in tasks:
        if task.tool == "send_email":
            email = task.args.get("email", "")
            if not _EMAIL_RE.match(email):
                bad_emails.append(repr(email))

    if bad_emails:
        plural = "addresses are" if len(bad_emails) > 1 else "address is"
        raise ValidationError(
            f"Invalid email {plural} invalid and cannot be used: "
            f"{', '.join(bad_emails)}. Please provide properly formatted "
            f"email addresses (e.g. user@example.com)."
        )