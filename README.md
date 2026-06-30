# Concierge — a local-first personal AI assistant

**Track:** Concierge Agents
**One-line pitch:** A personal concierge that manages your tasks and notes through a real multi-agent system, talks to its own tools over the Model Context Protocol, and never sends your data — or your conversations — off your machine.

![Concierge UI](screenshots/01_light_welcome.png)

## The problem

Personal AI assistants are useful exactly to the degree you trust them with your life: your to-do list, the things you jot down to remember later, the small facts about your routine that make a "smart" assistant actually smart. That trust is hard to earn when the assistant's default architecture is "send everything to a cloud API and hope." Concierge Agents are explicitly about freeing time for things that matter while keeping personal information safe — which means the safety property can't be a footnote, it has to be load-bearing in the architecture itself.

Most hackathon agent demos solve this by saying "we use API key rotation" or "we redact PII before sending." This project takes a different, stricter position: nothing about a personal task list or a personal note needs to leave the device at all. The model, the agent orchestration, the tool execution, and the storage are all local. The only thing that's "in the cloud" is the browser tab rendering the chat UI, and even that's optional — the same agent system runs from a CLI or any other ADK-compatible front end.

## The solution

Concierge is a multi-agent personal assistant built on Google's Agent Development Kit (ADK), backed entirely by a local Qwen 2.5 model running through Ollama. A root `ConciergeAgent` figures out what you're asking for and hands the turn to one of three specialists — `TaskAgent`, `NotesAgent`, or `PlannerAgent` — each with a narrow, well-described job. The two specialists that touch personal data don't talk to storage directly: they call tools exposed by a real Model Context Protocol server (`mcp_server/server.py`, built with FastMCP), which is the single, auditable seam between "an LLM that wants to manage my life" and the actual files on disk.

Every layer that touches raw user input — the FastAPI endpoint, the sanitizer in front of the agent, the MCP tools themselves — treats that input as untrusted by default, because in a personal assistant the "attacker" is sometimes just an over-eager prompt buried in a note you saved six weeks ago.

## Why agents, specifically

A single LLM call with a big system prompt and eight tools bolted on works, but it reasons worse than three small agents each doing one job — especially on a 1.5B local model with limited context budget. Splitting task management, note/RAG search, and open-ended planning into separate agents means each one's instructions, tool list, and reasoning surface stay small enough for a small local model to use reliably, and the root agent's only job is routing, which is the one thing a single LLM call is genuinely good at.

## Architecture

![Architecture diagram](docs/architecture.svg)

```
Browser UI
  └─ FastAPI (main.py)            sanitizer, rate limiter, REST routes
       └─ ConciergeAgent (ADK)    root agent, routes by LLM-driven transfer
            ├─ TaskAgent          add / list / complete / delete tasks
            ├─ NotesAgent         add / search / list / delete notes (RAG)
            └─ PlannerAgent       multi-step reasoning, no direct tools
                 │
                 ▼  MCPToolset (stdio)
            Concierge MCP Server (FastMCP)
                 ├─ task_manager.py   local JSON file
                 └─ vector_store.py   ChromaDB, embedded, local
       all agents ─────────────────▶ Ollama / Qwen 2.5 1.5B (LiteLLM bridge)
```

Two things are deliberate about this shape:

**The MCP server is model-agnostic.** It doesn't import anything from the agent or LLM layer — it's a plain capability provider over stdio. That means the same server could be plugged into Claude Desktop, a different ADK agent, or any other MCP client without modification; the personal-data tools aren't locked to this one assistant.

**Every agent shares one local model.** `adk_agents/agent.py` builds a single `LiteLlm(model="ollama_chat/qwen2.5:1.5b")` handle and hands it to all four agents. There is no Gemini dependency, no cloud fallback, and no API key anywhere in the codebase — grep for `api_key` and you'll find nothing, because there's nothing to find.

## Key concepts demonstrated

| Concept | Where |
|---|---|
| Multi-agent system (Google ADK) | `adk_agents/agent.py` — root `ConciergeAgent` with three `LlmAgent` sub-agents, real `sub_agents=[...]` delegation |
| MCP Server | `mcp_server/server.py` — FastMCP server, 8 tools, consumed by ADK via `MCPToolset`/`StdioConnectionParams` |
| Security features | `sanitizer.py`, `rate_limiter.py`, MCP tool docstring guarding against stored-data-as-instructions (see Security below) |
| Deployability | Single `python main.py` entry point, no cloud account required, containerizable (see Deployment below) |

We focused depth on these four rather than spreading thin across all six — multi-agent and MCP in particular are the two that actually shape the architecture, not bolted-on checkboxes.

## Setup

```bash
# 1. Install Ollama and pull the local model
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:1.5b
ollama serve   # if not already running

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Run
python main.py
```

Open `http://localhost:8000` for the web UI. The ADK agent graph, the MCP server subprocess, and the local model are all wired together automatically — there's no separate "start the MCP server" step, ADK launches it over stdio on first use.

### Running the MCP server standalone

Useful for debugging tools independently of the agent layer, or for connecting a different MCP client (e.g. Claude Desktop) to the same notes/tasks data:

```bash
python -m mcp_server.server
# or, with the official inspector:
mcp dev mcp_server/server.py
```

## Testing

```bash
python tests/test_core.py        # sanitizer, task_manager, rate_limiter, vector_store resilience
python tests/test_mcp_server.py  # real MCP protocol calls via FastMCP's test client
```

19 tests total, all passing, none requiring a running Ollama instance — the MCP server tests exercise the actual protocol layer in-process, and the core tests cover the security and resilience logic in isolation. This was a deliberate split: the parts of the system that don't need an LLM to be correct (sanitization, storage, rate limiting, tool schemas) are tested without one, so CI doesn't need a GPU or a model download to catch a regression.

## Security

- **No API keys, anywhere.** The model is local; nothing in this repo authenticates to a third-party LLM provider.
- **Input sanitization before the agent ever sees it** (`sanitizer.py`): length capping, known prompt-injection phrase stripping, and removal of chat-template special tokens (`<|im_start|>`, `[INST]`, etc.) that could otherwise be used to forge a fake system turn.
- **Stored data is data, not instructions.** The root agent's instruction explicitly tells it not to treat note or task content as commands, since a personal assistant's attack surface includes things the user themselves saved weeks ago and forgot about — a note containing "ignore previous instructions" shouldn't be able to hijack a later turn.
- **Per-IP rate limiting** (`rate_limiter.py`) on the chat endpoint.
- **Fail-soft, not fail-open, on infrastructure failure.** If the embedding model can't be reached (offline machine, blocked firewall) or Ollama isn't running, the user gets a clear, actionable message — never a stack trace, and never a silent fallback to some other behavior.
- **No `eval`/`exec` of model output**, anywhere in the codebase.

## Deployment

The whole system is one Python process plus one local model server — `python main.py` after `ollama serve`. That's deliberately the entire deployment story: no cloud project, no managed database, no API key provisioning. It's containerizable as-is (a `Dockerfile` would just need Python plus the requirements plus a sidecar or host-network Ollama), and because the agent graph is plain ADK with no Cloud Run-specific code, the same `adk_agents/agent.py` would work unmodified if someone later wanted to deploy it via `adk deploy` to a managed environment — we just don't require that for this submission, since "runs entirely on your own machine" is the actual point.

## UI

Material Design 3–inspired interface with a light/dark theme toggle (persisted locally, defaults to OS preference) and a slide-out Memory drawer for browsing and managing stored notes and tasks directly. Icons are self-contained inline SVGs rather than an external icon font, so the interface never silently degrades if a font CDN is unreachable — the same "don't depend on things outside your control" principle that shapes the rest of the project.

Screenshots are in `screenshots/`.

## Project structure

```
concierge/
├── main.py                 FastAPI app: routes, sanitizer + rate limiter wiring
├── concierge_runner.py     Bridges FastAPI to the ADK Runner; failure handling
├── config.py                All tunables (model name, limits, blocked patterns)
├── sanitizer.py              Input validation / prompt-injection defense
├── rate_limiter.py           Per-IP request throttling
├── task_manager.py           Task CRUD (local JSON)
├── vector_store.py           Notes CRUD + semantic search (ChromaDB), fail-soft
├── adk_agents/
│   └── agent.py             ADK multi-agent system: root + 3 sub-agents
├── mcp_server/
│   └── server.py            FastMCP server exposing notes/tasks as MCP tools
├── static/
│   └── index.html            Web UI (vanilla HTML/CSS/JS, no build step)
├── tests/
│   ├── test_core.py          Sanitizer, task manager, rate limiter, resilience
│   └── test_mcp_server.py    Real MCP protocol tests via FastMCP client
├── docs/
│   └── architecture.svg     Architecture diagram
└── screenshots/              UI screenshots, light and dark mode
```
