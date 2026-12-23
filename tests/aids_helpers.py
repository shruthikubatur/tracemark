"""Shared builders for the reading-aids tests."""
from __future__ import annotations

from typing import Any


def trace(**extra: Any) -> dict[str, Any]:
    return {
        "episode_id": "e1",
        "dataset_name": "demo",
        "task_id": "t1",
        "goal": "Put a cup in the desk.",
        "final_outcome": "failure",
        "metadata": {},
        "events": [
            {"step_index": 0, "tool_args": {"command": "go to desk 1"}, "observation": "A cup."},
            {"step_index": 1, "tool_args": {"command": "take cup 1"}, "observation": "Taken."},
            {"step_index": 2, "tool_args": {"command": "open drawer"}, "observation": "Open."},
        ],
        **extra,
    }


def aids(**extra: Any) -> dict[str, Any]:
    return {
        "segments": [
            {"start_step": 0, "end_step": 1, "summary": "The agent went to the desk and took a cup."},
            {"start_step": 2, "end_step": 2, "summary": "The agent opened a drawer."},
        ],
        "changes": [
            {"step": 0, "note": "The agent went to desk 1, and a cup was listed."},
            {"step": 1, "note": "The agent now holds cup 1."},
            {"step": 2, "note": "The drawer is now open."},
        ],
        "links": [{"step": 1, "source_step": 0, "item": "location of cup 1"}],
        **extra,
    }
