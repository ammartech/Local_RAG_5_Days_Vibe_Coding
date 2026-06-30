"""
main.py — FastAPI entry point.

Routes:
    POST /api/chat    — main conversation endpoint (Google ADK multi-agent system)
    GET  /api/tasks   — list open tasks
    GET  /api/notes   — list all notes
    GET  /api/health  — liveness check (local LLM reachability)
    GET  /            — web UI

Architecture note: /api/chat is the only route that goes through the
agent system (concierge_runner -> ADK Runner -> ConciergeAgent ->
TaskAgent/NotesAgent/PlannerAgent -> MCP server). The other data
routes talk to vector_store/task_manager directly, since listing what
already exists for the UI's Memory drawer doesn't need an LLM in the
loop — that would just add latency and a failure point for no benefit.
"""

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
import httpx
import uvicorn
import os

import config
import concierge_runner
import rate_limiter
import task_manager
from vector_store import NoteStore

app = FastAPI(title="Concierge Agent", version="2.0.0")

_notes = NoteStore()


# ── Request / Response schemas ───────────────────────────────────


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    reply: str
    intent: str
    sources: list = []


# ── Endpoints ────────────────────────────────────────────────────


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    """Handle a user message through the ADK multi-agent system."""
    client_ip = request.client.host if request.client else "unknown"
    if not rate_limiter.is_allowed(client_ip):
        return JSONResponse(
            status_code=429,
            content={"detail": "Too many requests. Please wait a moment."},
        )
    result = await concierge_runner.handle(req.message)
    return result


@app.get("/api/tasks")
async def get_tasks():
    """Return open tasks."""
    return task_manager.list_tasks()


@app.get("/api/notes")
async def get_notes():
    """Return all stored notes."""
    return _notes.list_all()


@app.delete("/api/notes/{doc_id}")
async def delete_note(doc_id: str):
    """Delete a single note by ID."""
    _notes.delete(doc_id)
    return {"deleted": doc_id}


@app.delete("/api/tasks/{task_id}")
async def delete_task(task_id: str):
    """Delete a single task by ID."""
    found = task_manager.delete(task_id)
    return {"deleted": task_id, "found": found}


@app.post("/api/tasks/{task_id}/complete")
async def complete_task(task_id: str):
    """Mark a task as done."""
    result = task_manager.complete(task_id)
    if result:
        return result
    return JSONResponse(status_code=404, content={"detail": "Task not found."})


@app.get("/api/health")
async def health():
    """Check whether the local Ollama server and Qwen model are reachable."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{config.LLM.base_url}/api/tags")
            models = [m["name"] for m in resp.json().get("models", [])]
            available = any(config.LLM.model in m for m in models)
    except httpx.HTTPError:
        available = False
    return {"status": "ok" if available else "llm_unavailable", "model": config.LLM.model}


@app.get("/", response_class=HTMLResponse)
async def ui():
    """Serve the single-page web UI."""
    html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    with open(html_path) as f:
        return f.read()


# ── Run ──────────────────────────────────────────────────────────


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    print("🏨 Concierge Agent starting on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

