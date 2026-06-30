"""
concierge_runner.py — Bridges the FastAPI layer to the ADK multi-agent
system, with our own security and resilience wrapped around it.

Why this file exists instead of calling the ADK Runner directly from
main.py: ADK's Runner expects a session to already exist and returns a
stream of low-level Events, not a single chat-shaped response. This
module owns that translation, plus the two failure modes ADK itself
won't handle for us — sanitizing untrusted input *before* it reaches
the agent, and turning "the local model isn't running" into a clear
message instead of a stack trace reaching the browser.
"""

import logging
import uuid

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

import sanitizer
from adk_agents.agent import root_agent

log = logging.getLogger("concierge.runner")

APP_NAME = "concierge"

_session_service = InMemorySessionService()
_runner = Runner(
    app_name=APP_NAME,
    agent=root_agent,
    session_service=_session_service,
)

# One conversational session per server process is enough for a
# single-user local assistant — there's no multi-tenant requirement
# here, since the whole point is "your own machine, your own agent".
_USER_ID = "local_user"
_SESSION_ID = "local_session"
_session_ready = False


async def _ensure_session() -> None:
    """Create the ADK session on first use. Idempotent."""
    global _session_ready
    if _session_ready:
        return
    await _session_service.create_session(
        app_name=APP_NAME, user_id=_USER_ID, session_id=_SESSION_ID
    )
    _session_ready = True


async def handle(raw_input: str) -> dict:
    """Sanitize input, run it through the ADK agent graph, return a
    chat-shaped response. This is the single entry point main.py calls.
    """
    clean = sanitizer.sanitize(raw_input)
    if not clean:
        return _reply("Please enter a message.")

    await _ensure_session()

    message = types.Content(role="user", parts=[types.Part(text=clean)])

    final_text = ""
    responding_agent = "ConciergeAgent"
    try:
        async for event in _runner.run_async(
            user_id=_USER_ID,
            session_id=_SESSION_ID,
            new_message=message,
        ):
            text = _extract_text(event)
            if text:
                final_text = text
                responding_agent = getattr(event, "author", responding_agent) or responding_agent
    except Exception as e:
        return _handle_runner_failure(e)

    if not final_text:
        return _reply(
            "I wasn't able to put together a response — try rephrasing?",
            intent="chat",
        )
    return _reply(final_text, intent=_intent_from_agent(responding_agent))


def _extract_text(event) -> str:
    """Pull plain text out of an ADK Event, if it has any.

    ADK events can carry tool calls, tool results, or partial/final
    model text. We only want the model's final natural-language reply
    for the chat UI — tool plumbing stays internal.
    """
    content = getattr(event, "content", None)
    if not content or not getattr(content, "parts", None):
        return ""
    chunks = [p.text for p in content.parts if getattr(p, "text", None)]
    return "".join(chunks).strip()


def _intent_from_agent(agent_name: str) -> str:
    """Map the sub-agent that produced the final reply to a UI intent
    tag, so the frontend's existing badge styling keeps working
    unchanged even though the routing logic moved into ADK."""
    return {
        "TaskAgent": "task",
        "NotesAgent": "notes",
        "PlannerAgent": "plan",
        "ConciergeAgent": "chat",
    }.get(agent_name, "chat")


def _handle_runner_failure(error: Exception) -> dict:
    """Translate the two failure modes we actually expect — local LLM
    down, or the MCP subprocess failing to start — into a message a
    non-technical user can act on, instead of leaking a stack trace.
    """
    message = str(error)
    log.warning("ADK runner failed: %s: %s", type(error).__name__, message)

    if "11434" in message or "Ollama" in message or "Connect call failed" in message:
        return _reply(
            "I can't reach the local Qwen model right now. Make sure "
            "Ollama is running (`ollama serve`) and the model is "
            "pulled (`ollama pull qwen2.5:1.5b`), then try again.",
            intent="error",
        )
    return _reply(
        "Something went wrong processing that request. Check the "
        "server logs for details.",
        intent="error",
    )


def _reply(text: str, intent: str = "chat", sources: list | None = None) -> dict:
    """Same response envelope the old agent.py used, so main.py and
    the existing frontend don't need to change shape."""
    return {
        "reply": text,
        "intent": intent,
        "sources": sources or [],
    }
