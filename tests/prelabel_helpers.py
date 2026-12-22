"""Shared builders for the pre-labeling tests."""
from __future__ import annotations

import json
from typing import Any

from tracemark.labels import default_label_document


def step_label(step: int, primitive: str, subtype: str, tag: str = "", **extra: Any) -> dict[str, Any]:
    return {
        "step": step,
        "primitive": primitive,
        "subtype": subtype,
        "tag": tag,
        "explanation": "Because the trace shows it.",
        "confidence": "high",
        "is_root_cause": True,
        "is_secondary": False,
        **extra,
    }


def reply(*step_labels: dict[str, Any], failure: bool = True, **extra: Any) -> str:
    return json.dumps(
        {
            "is_failure_trace": failure,
            "step_labels": list(step_labels),
            "propagation_events": [],
            "looping": {"present": False},
            "external_system": {"present": False},
            "notes": "",
            **extra,
        }
    )


def record(model: str, *step_labels: dict[str, Any], episode_id: str = "e1", **extra: Any) -> dict[str, Any]:
    label = default_label_document(episode_id)
    label["is_failure_trace"] = extra.pop("failure", True)
    label["looping"] = {"present": extra.pop("looping", False)}
    label["step_labels"] = list(step_labels)
    return {
        "episode_id": episode_id,
        "run_id": "run_test",
        "provider": "fake",
        "model": model,
        "sample_index": 0,
        "status": "valid",
        "label": label,
        "errors": [],
        **extra,
    }


def invalid_record(model: str, episode_id: str = "e1") -> dict[str, Any]:
    return record(model, episode_id=episode_id) | {
        "status": "invalid",
        "label": None,
        "errors": ["missing keys: notes"],
    }
