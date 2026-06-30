"""
task_manager.py — Simple file-backed task store.

Tasks are kept in a local JSON file. No database needed.
"""

import json
import os
import uuid
from datetime import datetime, timezone

TASK_FILE = "./data/tasks.json"


def _load() -> list[dict]:
    """Read tasks from disk."""
    if not os.path.exists(TASK_FILE):
        return []
    with open(TASK_FILE, "r") as f:
        return json.load(f)


def _save(tasks: list[dict]) -> None:
    """Write tasks to disk."""
    os.makedirs(os.path.dirname(TASK_FILE), exist_ok=True)
    with open(TASK_FILE, "w") as f:
        json.dump(tasks, f, indent=2, default=str)


def create(title: str, due: str = "", priority: str = "medium") -> dict:
    """Add a new task and return it."""
    task = {
        "id": str(uuid.uuid4())[:8],
        "title": title,
        "due": due,
        "priority": priority,
        "done": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tasks = _load()
    tasks.append(task)
    _save(tasks)
    return task


def list_tasks(include_done: bool = False) -> list[dict]:
    """Return open tasks (optionally include completed ones)."""
    tasks = _load()
    if include_done:
        return tasks
    return [t for t in tasks if not t["done"]]


def complete(task_id: str) -> dict | None:
    """Mark a task as done. Returns the task or None if not found."""
    tasks = _load()
    for task in tasks:
        if task["id"] == task_id:
            task["done"] = True
            _save(tasks)
            return task
    return None


def delete(task_id: str) -> bool:
    """Remove a task by ID. Returns True if found."""
    tasks = _load()
    filtered = [t for t in tasks if t["id"] != task_id]
    if len(filtered) == len(tasks):
        return False
    _save(filtered)
    return True
