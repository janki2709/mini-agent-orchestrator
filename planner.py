"""
Planner module.

Responsibility: turn a free-text user request into an ordered list of
Task objects that the orchestrator can execute.

Two modes:
  1. OpenAI mode  - sends a structured prompt to gpt-4o-mini and parses
                    the JSON response into Task objects.
  2. Mock mode    - regex-based fallback used when OPENAI_API_KEY is not set.
                    Handles the canonical "cancel order + send email" pattern.

Why JSON-prompt over function-calling?
  Function calling returns structured tool calls directly, but requires the
  model to map user intent onto pre-defined schemas. A JSON-prompt approach
  is simpler to inspect, test, and mock without an API key, and still
  produces a deterministic machine-readable plan.
"""

import json
import logging
import os
import re
from typing import List

import httpx

from models import Task

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a task-planning assistant for an order management agent.

Given a user request, extract an ordered list of tool calls needed to fulfil it.
Respond ONLY with a JSON array (no markdown, no commentary).

Available tools:
- cancel_order(order_id: str)
- send_email(email: str, message: str)

Rules:
1. send_email must always come AFTER cancel_order when both are present.
2. The "message" for send_email must be a human-readable confirmation
   referencing the order ID and the action taken.
3. If the request does not map to any tool, return an empty array [].
4. If multiple email addresses are present, emit one send_email task
   per address. All send_email tasks come after cancel_order.
5. Include every email address exactly as written by the user. Do not
   correct or guess addresses; pass them through verbatim so the
   validator can check them.

Example output for two recipients:
[
  {"tool": "cancel_order", "args": {"order_id": "9921"}},
  {"tool": "send_email",   "args": {"email": "a@example.com",
                                    "message": "Your order #9921 has been cancelled."}},
  {"tool": "send_email",   "args": {"email": "b@example.com",
                                    "message": "Your order #9921 has been cancelled."}}
]"""


# ---------------------------------------------------------------------------
# OpenAI planner
# ---------------------------------------------------------------------------

async def _openai_plan(user_request: str) -> List[Task]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set")

    payload = {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_request},
        ],
    }

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()

    raw = resp.json()["choices"][0]["message"]["content"].strip()
    logger.debug("LLM raw plan: %s", raw)

    tasks_data: list = json.loads(raw)
    return [Task(**t) for t in tasks_data]


# ---------------------------------------------------------------------------
# Mock / regex planner (no API key required)
# ---------------------------------------------------------------------------

def _mock_plan(user_request: str) -> List[Task]:
    """
    Regex-based planner.

    Handles:
    - Single recipient:    one send_email task.
    - Multiple recipients: one send_email task per address, preserving order.
    - Invalid addresses:   passed through verbatim so the validator can reject
                           them with a clear error. The old bug was that tokens
                           without "@" (e.g. "abc", "notanemail") were silently
                           dropped here, so the validator never saw them and the
                           cancel step succeeded alone. Fixed by three-stage
                           recipient extraction (see below).
    - Email-only requests: validate_request() catches these before _mock_plan
                           is ever called, so no special case needed here.

    Recipient extraction strategy
    ------------------------------
    Stage 1 - tokens containing "@": always proper email attempts.
      e.g. "user@example.com", "bad@"

    Stage 2 - tokens after the prepositions "to" or "at": the user is
      naming a recipient but may have typed a bare word instead of an
      email address.
      e.g. "email confirmation to abc" -> captures "abc"

    Stage 3 - tokens after "and" or "," when Stage 1 already found at
      least one "@" token: the user is listing recipients and one of
      them is malformed.
      e.g. "email both valid@test.com and notanemail" -> captures "notanemail"

    All captured tokens are deduplicated and passed to the validator,
    which decides whether they are acceptable.
    """
    # Words that should never be treated as email recipients
    STOPWORDS = {
        "me", "us", "them", "him", "her", "you", "the", "a", "an",
        "my", "your", "both", "all", "confirmation", "email", "mail",
        "send", "notify", "cancel", "order", "and", "or",
    }

    tasks: List[Task] = []

    order_match    = re.search(r"#?(\d+)", user_request)
    order_id       = order_match.group(1) if order_match else None
    cancel_keywords = re.search(r"\b(cancel|cancell?ation|remove|delete)\b", user_request, re.I)
    email_keywords  = re.search(r"\b(email|mail|send|notify|confirmation)\b", user_request, re.I)

    # ------------------------------------------------------------------ #
    # Stage 1: tokens that contain "@"
    # ------------------------------------------------------------------ #
    at_tokens: List[str] = re.findall(r"[\w.+-]+@[\w.+-]+", user_request)

    # ------------------------------------------------------------------ #
    # Stage 2: bare tokens after "to" or "at" (recipient prepositions)
    # ------------------------------------------------------------------ #
    prep_candidates = re.findall(r"\b(?:to|at)\s+([\w.+-]+(?:@[\w.+-]+)?)", user_request, re.I)
    prep_tokens = [
        t for t in prep_candidates
        if t.lower() not in STOPWORDS and t not in at_tokens
    ]

    # ------------------------------------------------------------------ #
    # Stage 3: tokens after "and" or "," when a list of recipients exists
    # ------------------------------------------------------------------ #
    and_tokens: List[str] = []
    if at_tokens:
        # Capture full token including "@..." so "b@test.com" after "and" is
        # taken as one unit and deduplicated against at_tokens, rather than
        # being split into "b" + "@test.com" by stopping at the "@" character.
        and_candidates = re.findall(
            r"(?:,|and)\s+([\w.+-]+(?:@[\w.+-]+)?)", user_request, re.I
        )
        and_tokens = [
            t for t in and_candidates
            if t.lower() not in STOPWORDS and t not in at_tokens
        ]

    # Merge, deduplicate, preserve order
    seen: set = set()
    email_tokens: List[str] = []
    for t in at_tokens + prep_tokens + and_tokens:
        if t not in seen:
            seen.add(t)
            email_tokens.append(t)

    if cancel_keywords and order_id:
        tasks.append(Task(tool="cancel_order", args={"order_id": order_id}))

    if email_keywords and email_tokens and order_id:
        for email in email_tokens:
            tasks.append(Task(
                tool="send_email",
                args={
                    "email":   email,
                    "message": f"Your order #{order_id} has been successfully cancelled.",
                },
            ))

    logger.debug("Mock plan produced %d tasks", len(tasks))
    return tasks


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

async def plan(user_request: str) -> List[Task]:
    """
    Returns an ordered list of Task objects derived from the user request.

    Tries OpenAI first; falls back to the regex mock on any error.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if api_key:
        try:
            logger.info("Using OpenAI planner")
            return await _openai_plan(user_request)
        except Exception as exc:
            logger.warning("OpenAI planner failed (%s). Falling back to mock.", exc)

    logger.info("Using mock (regex) planner")
    return _mock_plan(user_request)