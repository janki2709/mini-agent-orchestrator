# Mini Agent Orchestrator

A lightweight, event-driven order processing agent built with **FastAPI** and **Python asyncio**.

It exposes a single HTTP endpoint that accepts a natural-language user request,
plans it into discrete tool calls using an LLM (or a regex-based mock), executes
the tools asynchronously, enforces guardrails between steps, and returns a
structured execution report.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Set your OpenAI key — the agent works without it using the mock planner
export OPENAI_API_KEY=sk-...

# 3. Run
python main.py
# Server starts at http://localhost:8000
```

### Example request

```bash
curl -X POST http://localhost:8000/process \
     -H "Content-Type: application/json" \
     -d '{"request": "Cancel my order #9921 and email me the confirmation at user@example.com"}'
```

### Example success response

```json
{
  "success": true,
  "tasks": [
    {
      "tool": "cancel_order",
      "args": {"order_id": "9921"},
      "status": "success",
      "result": {"success": true, "order_id": "9921", "message": "Order #9921 has been successfully cancelled."},
      "error": null
    },
    {
      "tool": "send_email",
      "args": {"email": "user@example.com", "message": "Your order #9921 has been cancelled."},
      "status": "success",
      "result": {"success": true, "recipient": "user@example.com", "status": "Email delivered to user@example.com."},
      "error": null
    }
  ],
  "message": "All tasks completed successfully.\n  [1] cancel_order: OK\n  [2] send_email: OK"
}
```

### Example failure response (cancel_order hit the 20 % failure path)

```json
{
  "success": false,
  "tasks": [
    {
      "tool": "cancel_order",
      "args": {"order_id": "9921"},
      "status": "failed",
      "result": {"success": false, "order_id": "9921", "reason": "Order #9921 could not be cancelled (already shipped or invalid ID)."},
      "error": "Order #9921 could not be cancelled (already shipped or invalid ID)."
    },
    {
      "tool": "send_email",
      "args": {"email": "user@example.com", "message": "Your order #9921 has been cancelled."},
      "status": "skipped",
      "result": null,
      "error": "Skipped due to earlier failure."
    }
  ],
  "message": "Pipeline did not complete successfully.\n  [1] cancel_order: FAILED - Order #9921 could not be cancelled\n  [2] send_email: SKIPPED"
}
```

---

## Architecture

```
POST /process
      │
      ▼
  Planner (planner.py)
      │  Takes the raw natural-language string.
      │  Sends it to gpt-4o-mini with a JSON-output system prompt.
      │  Falls back to regex mock if no API key or OpenAI fails.
      │  Returns: List[Task]
      │
      ▼
  Orchestrator (orchestrator.py)
      │  Iterates through the task list sequentially.
      │  Looks up each tool in the TOOL_REGISTRY (tools.py).
      │  Awaits the tool coroutine.
      │  Inspects the result dict for application-level failure.
      │  Guardrail: on failure, marks all subsequent tasks SKIPPED and stops.
      │  Returns: AgentResponse
      │
      ▼
  FastAPI response (main.py)
```

---

## Architectural decisions

### 1. State management

State lives directly on the `Task` objects (a `status` enum plus `result` / `error` fields).
Each request instantiates a fresh list of `Task` objects, so there is no shared mutable
state between concurrent requests.

A dedicated state machine class would be over-engineering for a two-task DAG.
If the workflow grows to many interdependent nodes, replacing the list with a
proper DAG data structure (e.g. networkx) and a persistent store (Redis) would be
the natural next step.

### 2. Async execution

Every layer is `async`:

- FastAPI runs on an async ASGI server (uvicorn + asyncio).
- The OpenAI HTTP call uses `httpx.AsyncClient`, so it never blocks the event loop.
- Both tool coroutines (`cancel_order`, `send_email`) use `asyncio.sleep` rather than
  `time.sleep`, so concurrent requests can run simultaneously on a single thread.

The two tasks are **executed sequentially** (not with `asyncio.gather`) because
`send_email` is data-dependent on the outcome of `cancel_order`. Parallelising
them would require a two-phase design with no performance benefit for a two-node DAG.

### 3. LLM unreliability

Three layers of defence:

| Layer | Mechanism |
|---|---|
| Graceful fallback | If the OpenAI call fails for any reason (network error, rate limit, bad JSON), the planner catches the exception and re-runs with the regex mock parser. |
| Prompt discipline | `temperature=0` and a strict JSON-only system prompt minimise the chance of malformed output. |
| Argument validation | The orchestrator catches `TypeError` when calling a tool, so a badly-formed plan from the LLM surfaces as a clear `FAILED` task rather than an unhandled exception. |

### 4. Guardrail design

The guardrail is enforced **at the boundary between tasks**, not inside the tools.
This keeps each tool a pure function with no knowledge of what comes after it.
The orchestrator inspects `result["success"]` after every tool call; on `False` it
marks all downstream tasks `SKIPPED` and returns immediately.

### 5. Tool registry

Tools are looked up in a `TOOL_REGISTRY` dict rather than via `getattr(module, name)`.
This prevents the LLM from triggering arbitrary Python callables if it produces a
malicious or hallucinated tool name.

### 6. LLM choice (JSON prompt vs function-calling)

OpenAI function-calling is an alternative that would return structured tool calls
natively. A JSON system prompt was chosen instead because:
- It is simpler to inspect and test.
- It is trivially replaceable with a mock (no schema registration needed).
- For a fixed, small tool set, the added complexity of function schemas is not worth it.

---

## Running tests

```bash
pip install pytest pytest-asyncio
pytest tests/
```

---

## Project layout

```
mini-agent-orchestrator/
├── main.py            # FastAPI app and /process endpoint
├── planner.py         # LLM + mock task planner
├── orchestrator.py    # Sequential executor with guardrails
├── tools.py           # Mock async tool implementations
├── models.py          # Pydantic schemas
├── requirements.txt
└── README.md
```
