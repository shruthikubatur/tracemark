"""Turn selected parts of a trace into text for a model."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterator

_MIN_DUPLICATE_CHARS = 40
_MIN_FIELD_CHARS = 40


class TraceTooLongError(ValueError):
    """The trace does not fit the budget even with every long field cut."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def view_sha256(view: dict[str, Any]) -> str:
    return sha256_text(json.dumps(view, sort_keys=True, ensure_ascii=False))


def _replace_in_strings(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, dict):
        return {k: _replace_in_strings(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_in_strings(v, old, new) for v in value]
    return value


def events_view(trace: dict[str, Any], fields: tuple[str, ...]) -> list[dict[str, Any]]:
    """The named fields of each event. Empty ones are left out.

    Repeated text is replaced with a pointer to where it first appears.
    """
    events: list[dict[str, Any]] = []
    last_observation, last_step = "", None
    for raw in trace.get("events") or []:
        step = int(raw.get("step_index", 0))
        event: dict[str, Any] = {"step": step}
        for name in fields:
            value = raw.get(name)
            if value not in (None, "", {}, []):
                event[name] = value
        observation = event.get("observation")
        if isinstance(observation, str) and len(observation) >= _MIN_DUPLICATE_CHARS:
            if "action_payload" in event:
                event["action_payload"] = _replace_in_strings(
                    event["action_payload"], observation, "[same as observation]"
                )
            if observation == last_observation:
                event["observation"] = f"[same as observation at step {last_step}]"
            else:
                last_observation, last_step = observation, step
        events.append(event)
    return events


def _clip(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    tail = cap // 3
    head = cap - tail
    return f"{text[:head]}[... {len(text) - cap} characters cut ...]{text[len(text) - tail:]}"


def _clip_strings(value: Any, cap: int) -> Any:
    if isinstance(value, str):
        return _clip(value, cap)
    if isinstance(value, dict):
        return {k: _clip_strings(v, cap) for k, v in value.items()}
    if isinstance(value, list):
        return [_clip_strings(v, cap) for v in value]
    return value


def _strings(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(v, f"{path}.{k}" if path else str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _strings(v, f"{path}[{i}]")


def render_view(view: dict[str, Any]) -> str:
    """One event per line, so step boundaries are easy to see."""
    head = {k: v for k, v in view.items() if k != "events"}
    lines = [json.dumps(head, ensure_ascii=False), "Events:"]
    lines.extend(json.dumps(event, ensure_ascii=False) for event in view["events"])
    return "\n".join(lines)


def fit_view(
    view: dict[str, Any], max_chars: int | None = None
) -> tuple[str, list[dict[str, Any]]]:
    """Return the view as text and a record of every field that was cut.

    Every text field gets the same limit: the largest one that fits the budget.
    Short fields stay whole and only the longest ones lose text. The start and
    the end of a cut field are kept.
    """
    text = render_view(view)
    if not max_chars or len(text) <= max_chars:
        return text, []

    fields = list(_strings(view))
    low = _MIN_FIELD_CHARS
    high = max((len(value) for _, value in fields), default=low)
    text = render_view(_clip_strings(view, low))
    if len(text) > max_chars:
        raise TraceTooLongError(
            f"trace needs at least {len(text)} characters but max_trace_chars is {max_chars}"
        )
    while high - low > 1:
        middle = (low + high) // 2
        candidate = render_view(_clip_strings(view, middle))
        if len(candidate) <= max_chars:
            low, text = middle, candidate
        else:
            high = middle
    truncated = [
        {"field": path, "original_chars": len(value), "kept_chars": low}
        for path, value in fields
        if len(value) > low
    ]
    return text, truncated
