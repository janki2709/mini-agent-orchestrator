# Mini Agent Orchestrator

A lightweight, event-driven order processing agent built with **FastAPI** and **Python asyncio**.

## Branches

| Branch | Description |
|---|---|
| `main` | Original spec implementation: single endpoint, two tools, guardrail |
| `enhanced-features` | Extends main with retry, async job queue, parallel execution, and audit log |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Set your OpenAI key
# Without it, the agent uses the built-in regex mock planner
export OPENAI_API_KEY=sk-...

# 3. Run
python main.py
# Server starts at http://localhost:8000
```

---

## API

### Submit a request

```bash
POST /process
```

Accepts a natural language instruction. Returns `202 Accepted` immediately
with a `request_id`. The pipeline runs in the background.

```bash
curl -X POST http://localhost:8000/process \
     -H "Content-Type: application/json" \
     -d '{"request": "Cancel orders #1001 and #1002 and email me at user@example.com"}'
```

Response:

```json
{
  "request_id": "a1b2c3d4-...",
  "status": "queued",
  "poll_url": "/status/a1b2c3d4-..."
}
```

---

### Poll for the result

```bash
GET /status/{request_id}
```

Returns the job record. Once `status == done`, the full execution report
is in the `result` field.

```bash
curl http://localhost:8000/status/a1b2c3d4-...
```

#### Success response (all tasks completed)

```json
{
  "request_id": "a1b2c3d4-...",
  "status": "done",
  "result": {
    "request_id": "a1b2c3d4-...",
    "success": true,
    "started_at": "2025-01-01T10:00:00Z",
    "completed_at": "2025-01-01T10:00:02Z",
    "duration_ms": 2041.5,
    "message": "All tasks completed successfully.\n  [1] cancel_order: OK\n  [2] cancel_order: OK (attempt 2)\n  [3] send_email: OK",
    "tasks": [
      {
        "tool": "cancel_order",
        "args": {"order_id": "1001"},
        "status": "success",
        "attempts": 1,
        "started_at": "2025-01-01T10:00:00Z",
        "completed_at": "2025-01-01T10:00:00.2Z",
        "duration_ms": 200.1,
        "result": {"success": true, "order_id": "1001", "message": "Order #1001 has been successfully cancelled."},
        "error": null
      },
      {
        "tool": "cancel_order",
        "args": {"order_id": "1002"},
        "status": "success",
        "attempts": 2,
        "started_at": "2025-01-01T10:00:00Z",
        "completed_at": "2025-01-01T10:00:01.2Z",
        "duration_ms": 1200.3,
        "result": {"success": true, "order_id": "1002", "message": "Order #1002 has been successfully cancelled."},
        "error": null
      },
      {
        "tool": "send_email",
        "args": {"email": "user@example.com", "message": "Your orders #1001 and #1002 have been successfully cancelled."},
        "status": "success",
        "attempts": 1,
        "started_at": "2025-01-01T10:00:01.2Z",
        "completed_at": "2025-01-01T10:00:02.2Z",
        "duration_ms": 1000.0,
        "result": {"success": true, "recipient": "user@example.com", "status": "Email delivered to user@example.com."},
        "error": null
      }
    ]
  }
}
```

#### Failure response (cancel exhausted all retries)

```json
{
  "request_id": "a1b2c3d4-...",
  "status": "done",
  "result": {
    "request_id": "a1b2c3d4-...",
    "success": false,
    "duration_ms": 7041.2,
    "message": "Pipeline did not complete successfully.\n  [1] cancel_order: FAILED - Order #1001 could not be cancelled\n  [2] send_email: SKIPPED",
    "tasks": [
      {
        "tool": "cancel_order",
        "args": {"order_id": "1001"},
        "status": "failed",
        "attempts": 3,
        "error": "Order #1001 could not be cancelled (already shipped or invalid ID)."
      },
      {
        "tool": "send_email",
        "args": {"email": "user@example.com", "message": "..."},
        "status": "skipped",
        "attempts": 0,
        "error": "Skipped due to earlier failure."
      }
    ]
  }
}
```

---

### Other endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe. Returns `{"status": "ok", "jobs_in_store": N}` |
| `GET` | `/docs` | Auto-generated Swagger UI |

---

## Architecture

```
POST /process  (returns 202 + request_id immediately)
      │
      ▼
  BackgroundTask
      │
      ├── Validator (validator.py)
      │     Step 0: reject email-only requests before any LLM call
      │
      ├── Planner (planner.py)
      │     Converts natural language → List[Task]
      │     OpenAI gpt-4o-mini with JSON prompt, falls back to regex mock
      │
      ├── Validator (plan-level)
      │     Step 1b: reject malformed email addresses before any tool call
      │
      └── Orchestrator (orchestrator.py)
            │
            ├── cancel_order tasks ──► asyncio.gather (PARALLEL, with retry)
            │
            └── send_email tasks ────► sequential (only if all cancels passed)

GET /status/{request_id}
      │
      └── Returns Job from in-memory store (queued | running | done)
```

---

## Additional Features (beyond the original spec)

### Feature 1: Retry with exponential backoff

`cancel_order` has a 20% random failure rate. Rather than treating the first
failure as final, the orchestrator retries up to 3 times with delays of
`1s → 2s → 4s` between attempts.

```
Attempt 1: fails  → wait 1s
Attempt 2: fails  → wait 2s
Attempt 3: fails  → pipeline fails, send_email skipped
```

Key design decisions:

- `TypeError` (wrong arguments from the planner) is **not retried**. It is a
  programming error, not a transient failure. Retrying it would just repeat
  the same error 3 times.
- `max_retries` and `retry_base_delay` are constructor parameters on
  `Orchestrator`, making them easy to override in tests without sleeping.
- If a task succeeds on attempt 2 or 3, the summary message notes it:
  `[1] cancel_order: OK (attempt 2)`.

---

### Feature 2: Async job queue (POST /process + GET /status)

The original spec returned a synchronous response after the full pipeline
finished. With `send_email` sleeping for 1 second per recipient, a 5-recipient
request would block the client for 5+ seconds.

The new model:

1. `POST /process` stores a `Job` record in the job store and hands the
   pipeline to FastAPI's `BackgroundTasks`. It returns `202` with a
   `request_id` in under 1ms.
2. The client polls `GET /status/{request_id}` until `status == done`.
3. The full `AgentResponse` is in the `result` field of the returned `Job`.

The job store is an in-memory dict. The production replacement would be Redis
(persistence across restarts, multi-process support, TTL for old jobs).

---

### Feature 3: Parallel order cancellation (true DAG)

The original spec handled one order at a time. Multiple independent orders
have no data dependency between them, so running them sequentially is wasteful.

The orchestrator now splits the task list into phases:

1. All `cancel_order` tasks run concurrently with `asyncio.gather`.
2. `send_email` tasks run sequentially, but only after **all** cancel tasks
   have succeeded.

If any one cancel task fails (after exhausting retries), all email tasks are
skipped. This maintains the guardrail from the original spec at the phase
level rather than the individual-task level.

The planner was also updated: the mock planner now extracts all order IDs from
the request and emits one `cancel_order` task per ID. The confirmation email
message references all cancelled order IDs.

Example:

```
"Cancel orders #1001, #1002 and #1003 and email user@example.com"

Plan:
  cancel_order(order_id="1001")  ─┐
  cancel_order(order_id="1002")  ─┤─ run in parallel
  cancel_order(order_id="1003")  ─┘
  send_email(email="user@example.com", message="Your orders #1001, #1002 and #1003 have been cancelled.")
```

---

### Feature 4: Per-task audit log

Every task now records:

| Field | Type | Description |
|---|---|---|
| `attempts` | `int` | How many times the tool was called (>1 means retries fired) |
| `started_at` | `datetime` | Wall-clock time the tool was first invoked |
| `completed_at` | `datetime` | Wall-clock time it returned or was marked failed |
| `duration_ms` | `float` | Elapsed milliseconds from first call to completion |

The `AgentResponse` itself also records `started_at`, `completed_at`, and
`duration_ms` for the entire pipeline.

Skipped tasks have no timing fields (`null`) because they were never executed.

This data is immediately useful for:
- Debugging slow tools or unexpectedly long retries
- SLA monitoring (e.g. alert if `duration_ms > 5000`)
- Identifying which specific order in a multi-order batch caused the delay

---

## Architectural decisions

### State management

State lives directly on `Task` objects. Each request instantiates a fresh
`List[Task]`, so concurrent requests cannot share or corrupt each other's
state. The `Job` model wraps the task list and tracks the background
execution lifecycle independently.

### Async execution

Every layer is `async`. FastAPI runs on uvicorn/asyncio. The OpenAI HTTP call
uses `httpx.AsyncClient`. All tool coroutines use `asyncio.sleep` rather than
`time.sleep`. Cancel tasks use `asyncio.gather` for true concurrency. Email
tasks are sequential because they are independent of each other but all depend
on the cancel phase completing first.

### LLM unreliability

Three layers of defence:

| Layer | Mechanism |
|---|---|
| Graceful fallback | OpenAI failures fall back to the regex mock parser |
| Prompt discipline | `temperature=0` and strict JSON-only system prompt |
| Argument validation | `TypeError` on wrong args surfaces as a clean `FAILED` task |

### Guardrail design

Enforced at the **phase boundary**, not inside the tools. After all cancel
tasks complete, the orchestrator checks if any failed before proceeding to
email tasks. This keeps tools as pure functions with no policy logic.

### Tool registry

Tools are looked up in a `TOOL_REGISTRY` dict rather than via `getattr`.
This prevents a hallucinated tool name from the LLM from triggering arbitrary
Python callables.

---

## Project layout

```
mini-agent-orchestrator/
├── main.py            # FastAPI app, /process and /status endpoints
├── planner.py         # LLM + mock task planner (multi-order support)
├── orchestrator.py    # Parallel executor, retry logic, audit log
├── tools.py           # Mock async tool implementations
├── models.py          # Pydantic schemas including Job and timing fields
├── validator.py       # Request and plan-level validation
├── requirements.txt
├── README.md
└── tests/
    └── test_orchestrator.py   # 73 tests across 10 test classes
```

---

## Running tests

```bash
pip install pytest pytest-asyncio
pytest tests/ -v
# 73 passed
```