"""
Planner module.

Responsibility: turn a free-text user request into an ordered list of
Task objects that the orchestrator can execute.

Two modes:
  1. OpenAI mode  - sends a structured prompt to gpt-4o-mini and parses
                    the JSON response into Task objects.
  2. Mock mode    - regex-based fallback used when OPENAI_API_KEY is not set.

Feature 3 change: the mock planner now extracts ALL order IDs from the
request and emits one cancel_order task per order ID. The OpenAI system
prompt has been updated with the same rule.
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
1. If multiple order IDs are mentioned, emit one cancel_order task per order ID.
   All cancel_order tasks come BEFORE any send_email tasks.
2. If multiple email addresses are present, emit one send_email task per address.
   All send_email tasks come AFTER all cancel_order tasks.
3. The "message" for send_email must be a human-readable confirmation listing
   ALL cancelled order IDs.
4. If the request does not map to any tool, return an empty array [].
5. Include every email address exactly as written by the user. Do not correct
   or guess addresses; pass them through verbatim so the validator can check them.

Example for two orders and two recipients:
[
  {"tool": "cancel_order", "args": {"order_id": "1001"}},
  {"tool": "cancel_order", "args": {"order_id": "1002"}},
  {"tool": "send_email",   "args": {"email": "a@example.com",
                                    "message": "Your orders #1001 and #1002 have been cancelled."}},
  {"tool": "send_email",   "args": {"email": "b@example.com",
                                    "message": "Your orders #1001 and #1002 have been cancelled."}}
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

    Feature 3: extracts ALL order IDs and emits one cancel_order task per ID.
    The orders are independent so the orchestrator can run them in parallel.

    Order ID extraction:
      - Prefer #-prefixed numbers: #1001, #1002
      - Fall back to numbers after the word "order": "order 1001"
      - Deduplicate preserving left-to-right order

    Email extraction (three-stage, unchanged from original):
      Stage 1: tokens containing "@"
      Stage 2: bare tokens after prepositions "to" / "at"
      Stage 3: tokens after "and" / "," when Stage 1 found at least one "@"

    Confirmation message references ALL cancelled order IDs.
    """
    STOPWORDS = {
        "me", "us", "them", "him", "her", "you", "the", "a", "an",
        "my", "your", "both", "all", "confirmation", "email", "mail",
        "send", "notify", "cancel", "order", "and", "or",
    }

    tasks: List[Task] = []

    cancel_keywords = re.search(
        r"\b(cancel|cancell?ation|remove|delete)\b", user_request, re.I
    )
    email_keywords = re.search(
        r"\b(email|mail|send|notify|confirmation)\b", user_request, re.I
    )

    # ------------------------------------------------------------------ #
    # Order ID extraction (Feature 3: find ALL IDs)
    # ------------------------------------------------------------------ #
    hash_ids = re.findall(r"#(\d+)", user_request)
    if hash_ids:
        raw_ids = hash_ids
    else:
        raw_ids = re.findall(r"\border\s+(\d+)", user_request, re.I)

    # Deduplicate preserving order
    seen_ids: set = set()
    order_ids: List[str] = []
    for oid in raw_ids:
        if oid not in seen_ids:
            seen_ids.add(oid)
            order_ids.append(oid)

    # ------------------------------------------------------------------ #
    # Email extraction (three stages, unchanged)
    # ------------------------------------------------------------------ #
    at_tokens: List[str] = re.findall(r"[\w.+-]+@[\w.+-]+", user_request)

    prep_candidates = re.findall(
        r"\b(?:to|at)\s+([\w.+-]+(?:@[\w.+-]+)?)", user_request, re.I
    )
    prep_tokens = [
        t for t in prep_candidates
        if t.lower() not in STOPWORDS and t not in at_tokens
    ]

    and_tokens: List[str] = []
    if at_tokens:
        and_candidates = re.findall(
            r"(?:,|and)\s+([\w.+-]+(?:@[\w.+-]+)?)", user_request, re.I
        )
        and_tokens = [
            t for t in and_candidates
            if t.lower() not in STOPWORDS and t not in at_tokens
        ]

    seen_emails: set = set()
    email_tokens: List[str] = []
    for t in at_tokens + prep_tokens + and_tokens:
        if t not in seen_emails:
            seen_emails.add(t)
            email_tokens.append(t)

    # ------------------------------------------------------------------ #
    # Build task list
    # ------------------------------------------------------------------ #

    # One cancel_order task per order ID (orchestrator runs them in parallel)
    if cancel_keywords and order_ids:
        for oid in order_ids:
            tasks.append(Task(tool="cancel_order", args={"order_id": oid}))

    # Confirmation message references all order IDs
    if len(order_ids) == 1:
        confirm_msg = f"Your order #{order_ids[0]} has been successfully cancelled."
    elif order_ids:
        ids_str = ", ".join(f"#{oid}" for oid in order_ids[:-1])
        ids_str += f" and #{order_ids[-1]}"
        confirm_msg = f"Your orders {ids_str} have been successfully cancelled."
    else:
        confirm_msg = "Your order has been successfully cancelled."

    if email_keywords and email_tokens and order_ids:
        for email in email_tokens:
            tasks.append(Task(
                tool="send_email",
                args={"email": email, "message": confirm_msg},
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
            logger.warning(
                "OpenAI planner failed (%s). Falling back to mock.", exc
            )

    logger.info("Using mock (regex) planner")
    return _mock_plan(user_request)