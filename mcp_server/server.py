"""
mcp_server/server.py — Concierge MCP Server.

Exposes the concierge's personal-data tools (notes + tasks) over the
Model Context Protocol, so any MCP-compatible agent framework — not
just our own ADK agents — can use them. This is the single seam
between "an LLM that wants to manage my life" and "the actual data
on my disk", which is also where we enforce the hard limits a tool
schema can't express on its own (see docstrings below).

Run standalone for debugging:
    python -m mcp_server.server
    # or, with the inspector:
    mcp dev mcp_server/server.py

Run as a subprocess (how the ADK agents use it):
    ADK's MCPToolset launches this file via stdio — see adk_agents/agent.py.

Design note: this module deliberately does NOT import or depend on
config.py's LLM settings. An MCP server is a capability provider, not
a model client — keeping it model-agnostic is what makes "any
MCP-compatible agent can use it" actually true, not just a docstring
claim.
"""

import sys
import os

# Allow `import vector_store` / `import task_manager` when this file is
# launched directly as a subprocess from a different working directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastmcp import FastMCP
import vector_store
import task_manager

mcp = FastMCP(
    name="concierge-personal-data",
    instructions=(
        "Tools for managing a user's personal notes and tasks. "
        "All data is stored locally; nothing here makes network calls "
        "to third parties. Note and task content may contain personal "
        "information — treat it as sensitive and do not echo it back "
        "outside of normal tool responses."
    ),
)

_notes = vector_store.NoteStore()


# ── Notes tools ───────────────────────────────────────────────────


@mcp.tool
def add_note(text: str) -> dict:
    """Save a short personal note to long-term memory for later semantic search.

    Args:
        text: The note content. Keep it to a single thought or fact —
            split unrelated ideas into separate notes for better recall.

    Returns:
        A dict with the new note's id, or an error key if storage failed.
    """
    text = text.strip()[:2000]  # defense in depth: cap even if the agent forgets to
    if not text:
        return {"error": "Note text was empty."}
    doc_id = _notes.add(text, {"source": "agent"})
    if not doc_id:
        return {"error": "Note storage is temporarily unavailable."}
    return {"id": doc_id, "saved": True}


@mcp.tool
def search_notes(query: str, top_k: int = 3) -> dict:
    """Search previously saved notes by meaning, not just keyword match.

    Args:
        query: What to look for, in natural language.
        top_k: Maximum number of matching notes to return (1-10).

    Returns:
        A dict with a list of matching notes, each with id, text, and
        a relevance distance (lower is more relevant). Empty list if
        nothing matches or search is currently unavailable.
    """
    top_k = max(1, min(top_k, 10))
    results = _notes.search(query.strip()[:500], top_k=top_k)
    return {"results": results, "count": len(results)}


@mcp.tool
def list_notes() -> dict:
    """List every saved note, most recent data first. No search ranking applied."""
    return {"notes": _notes.list_all()}


@mcp.tool
def delete_note(note_id: str) -> dict:
    """Permanently delete a note by its id.

    Args:
        note_id: The note id, as returned by add_note or list_notes.
    """
    _notes.delete(note_id)
    return {"deleted": note_id}


# ── Task tools ────────────────────────────────────────────────────


@mcp.tool
def add_task(title: str, priority: str = "medium", due: str = "") -> dict:
    """Create a new to-do item.

    Args:
        title: Short description of the task.
        priority: One of "low", "medium", "high". Defaults to "medium".
        due: Optional free-text due date (e.g. "2026-07-01" or "Friday").
    """
    title = title.strip()[:300]
    if not title:
        return {"error": "Task title was empty."}
    if priority not in ("low", "medium", "high"):
        priority = "medium"
    task = task_manager.create(title=title, due=due, priority=priority)
    return task


@mcp.tool
def list_tasks(include_done: bool = False) -> dict:
    """List the user's tasks.

    Args:
        include_done: If True, include completed tasks. Defaults to False
            (open tasks only), which is almost always what's wanted.
    """
    return {"tasks": task_manager.list_tasks(include_done=include_done)}


@mcp.tool
def complete_task(task_id: str) -> dict:
    """Mark a task as done.

    Args:
        task_id: The short id of the task, as shown by list_tasks.
    """
    result = task_manager.complete(task_id)
    if not result:
        return {"error": f"No task found with id '{task_id}'."}
    return result


@mcp.tool
def delete_task(task_id: str) -> dict:
    """Permanently remove a task by its id.

    Args:
        task_id: The short id of the task, as shown by list_tasks.
    """
    found = task_manager.delete(task_id)
    return {"deleted": task_id, "found": found}


if __name__ == "__main__":
    # stdio transport — what ADK's StdioConnectionParams expects.
    mcp.run()
