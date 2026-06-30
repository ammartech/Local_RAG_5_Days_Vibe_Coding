"""
tests/test_mcp_server.py — Exercises the Concierge MCP server through
the actual Model Context Protocol, using FastMCP's in-process test
client (no subprocess, no LLM, no network). This is what proves the
MCP server is real and protocol-compliant, not just a wrapper module
that happens to share function names with one.

Run with: python -m pytest tests/test_mcp_server.py -v
Or standalone: python tests/test_mcp_server.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastmcp import Client

_SERVER_PATH = os.path.join(
    os.path.dirname(__file__), "..", "mcp_server", "server.py"
)


async def _list_tool_names() -> list[str]:
    async with Client(_SERVER_PATH) as client:
        tools = await client.list_tools()
        return [t.name for t in tools]


def test_all_expected_tools_are_registered():
    names = asyncio.run(_list_tool_names())
    expected = {
        "add_note", "search_notes", "list_notes", "delete_note",
        "add_task", "list_tasks", "complete_task", "delete_task",
    }
    assert expected.issubset(set(names)), f"Missing tools: {expected - set(names)}"


async def _add_and_list_task() -> dict:
    async with Client(_SERVER_PATH) as client:
        add_result = await client.call_tool(
            "add_task", {"title": "MCP test task", "priority": "high"}
        )
        list_result = await client.call_tool("list_tasks", {})
        return {"added": add_result.data, "listed": list_result.data}


def test_add_task_then_appears_in_list_tasks():
    result = asyncio.run(_add_and_list_task())
    added = result["added"]
    assert added["title"] == "MCP test task"
    assert added["priority"] == "high"
    assert added["done"] is False

    titles = [t["title"] for t in result["listed"]["tasks"]]
    assert "MCP test task" in titles

    # cleanup via the same protocol path
    asyncio.run(_delete_task(added["id"]))


async def _delete_task(task_id: str) -> dict:
    async with Client(_SERVER_PATH) as client:
        result = await client.call_tool("delete_task", {"task_id": task_id})
        return result.data


def test_delete_task_removes_it():
    async def _flow():
        async with Client(_SERVER_PATH) as client:
            added = await client.call_tool(
                "add_task", {"title": "Temp task to delete"}
            )
            task_id = added.data["id"]
            deleted = await client.call_tool("delete_task", {"task_id": task_id})
            listed = await client.call_tool("list_tasks", {})
            return deleted.data, listed.data

    deleted, listed = asyncio.run(_flow())
    assert deleted["found"] is True
    titles = [t["title"] for t in listed["tasks"]]
    assert "Temp task to delete" not in titles


def test_complete_task_marks_done_and_drops_from_open_list():
    async def _flow():
        async with Client(_SERVER_PATH) as client:
            added = await client.call_tool(
                "add_task", {"title": "Task to complete"}
            )
            task_id = added.data["id"]
            completed = await client.call_tool(
                "complete_task", {"task_id": task_id}
            )
            listed = await client.call_tool("list_tasks", {})
            await client.call_tool("delete_task", {"task_id": task_id})
            return completed.data, listed.data

    completed, listed = asyncio.run(_flow())
    assert completed["done"] is True
    titles = [t["title"] for t in listed["tasks"]]
    assert "Task to complete" not in titles


def test_complete_task_with_unknown_id_returns_error_not_exception():
    async def _flow():
        async with Client(_SERVER_PATH) as client:
            result = await client.call_tool(
                "complete_task", {"task_id": "doesnotexist"}
            )
            return result.data

    result = asyncio.run(_flow())
    assert "error" in result


def test_add_task_rejects_empty_title():
    async def _flow():
        async with Client(_SERVER_PATH) as client:
            result = await client.call_tool("add_task", {"title": "   "})
            return result.data

    result = asyncio.run(_flow())
    assert "error" in result


def test_list_notes_returns_empty_list_shape_even_with_no_notes():
    async def _flow():
        async with Client(_SERVER_PATH) as client:
            result = await client.call_tool("list_notes", {})
            return result.data

    result = asyncio.run(_flow())
    assert "notes" in result
    assert isinstance(result["notes"], list)


# ── manual runner (no pytest required) ────────────────────────────

if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR {t.__name__}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed out of {len(tests)} tests")
    sys.exit(1 if failed else 0)
