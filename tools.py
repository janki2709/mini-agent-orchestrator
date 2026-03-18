"""
Mock async tool implementations.

cancel_order : simulates a 20 % random failure rate.
send_email   : simulates network latency with asyncio.sleep(1).

Neither function performs real I/O; they are stubs that let the
orchestrator test the full execution pipeline safely.
"""

import asyncio
import random


async def cancel_order(order_id: str) -> dict:
    """
    Simulates cancelling an order.

    Returns {"success": True, "order_id": ...} on success.
    Returns {"success": False, "reason": ...} on the 20 % failure path.
    """
    # 20 % failure rate as required by the spec
    await asyncio.sleep(0.2)  # brief simulated latency
    if random.random() < 0.20:
        return {
            "success": False,
            "order_id": order_id,
            "reason": f"Order #{order_id} could not be cancelled (already shipped or invalid ID).",
        }
    return {
        "success": True,
        "order_id": order_id,
        "message": f"Order #{order_id} has been successfully cancelled.",
    }


async def send_email(email: str, message: str) -> dict:
    """
    Simulates sending a confirmation email.

    Sleeps for 1 second to mimic SMTP/API latency.
    Always succeeds (real failure modes are out of scope for this mock).
    """
    await asyncio.sleep(1)
    return {
        "success": True,
        "recipient": email,
        "message_sent": message,
        "status": f"Email delivered to {email}.",
    }


# Registry: maps tool name strings to callables.
# The orchestrator looks tools up here rather than using getattr(),
# which avoids arbitrary code execution from LLM output.
TOOL_REGISTRY: dict = {
    "cancel_order": cancel_order,
    "send_email": send_email,
}
