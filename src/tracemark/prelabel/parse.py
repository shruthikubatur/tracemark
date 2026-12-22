"""Turn a model reply into a label document, or explain why it is not one."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from tracemark.labels import (
    build_external_system_payload,
    build_looping_payload,
    default_label_document,
    propagation_from_rows,
    step_labels_from_rows,
    validate_failure_root_causes,
)
from tracemark.ontology import CONFIDENCE_LEVELS
from tracemark.prelabel.prompt import retry_prompt
from tracemark.prelabel.providers import Prompt, Provider

_REQUIRED_KEYS = (
    "is_failure_trace",
    "step_labels",
    "propagation_events",
    "looping",
    "external_system",
    "notes",
)


@dataclass
class LabelResult:
    status: str  # "valid" or "invalid"
    label: dict[str, Any] | None
    raw_response: str
    errors: list[str] = field(default_factory=list)
    attempts: int = 1
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None
    served_model: str | None = None


def _extract_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None, "The reply does not contain a JSON object."
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        return None, f"The reply is not valid JSON: {exc}"
    if not isinstance(value, dict):
        return None, "The reply is not a JSON object."
    return value, None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_steps(name: str, values: list[Any], valid_steps: set[int]) -> list[str]:
    bad = [v for v in values if not _is_int(v) or v not in valid_steps]
    return [f"{name}: {bad!r} not in the trace's step numbers"] if bad else []


def _check_flag(name: str, value: Any) -> list[str]:
    return [] if isinstance(value, bool) else [f"{name} must be true or false, not {value!r}"]


def _check_confidence(name: str, value: Any) -> list[str]:
    if value in CONFIDENCE_LEVELS:
        return []
    return [f"{name} must be one of {', '.join(CONFIDENCE_LEVELS)}, not {value!r}"]


def _check_text(name: str, value: Any, *, required: bool = False) -> list[str]:
    if value is None and not required:
        return []
    if not isinstance(value, str) or (required and not value.strip()):
        return [f"{name} must be {'non-empty ' if required else ''}text"]
    return []


def _check_shape(data: dict[str, Any], valid_steps: set[int]) -> list[str]:
    """Strict type checks.

    The UI helpers coerce types and skip empty rows, which is right for a form.
    For model output that would hide mistakes, such as the text "false" read as true.
    """
    missing = [k for k in _REQUIRED_KEYS if k not in data]
    if missing:
        return [f"missing keys: {', '.join(missing)}"]
    errors = _check_flag("is_failure_trace", data["is_failure_trace"])
    errors += _check_text("notes", data["notes"])

    for key in ("step_labels", "propagation_events"):
        rows = data[key]
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            errors.append(f"{key} must be a list of objects")
    for key in ("looping", "external_system"):
        if not isinstance(data[key], dict):
            errors.append(f"{key} must be an object")
    if errors:
        return errors

    for i, row in enumerate(data["step_labels"]):
        name = f"step_labels[{i}]"
        errors += _check_steps(f"{name}.step", [row.get("step")], valid_steps)
        errors += _check_flag(f"{name}.is_root_cause", row.get("is_root_cause"))
        errors += _check_flag(f"{name}.is_secondary", row.get("is_secondary"))
        errors += _check_confidence(f"{name}.confidence", row.get("confidence"))
        errors += _check_text(f"{name}.explanation", row.get("explanation"), required=True)
        errors += _check_text(f"{name}.primitive", row.get("primitive"), required=True)
        errors += _check_text(f"{name}.subtype", row.get("subtype"), required=True)
        errors += _check_text(f"{name}.tag", row.get("tag"))
    for i, row in enumerate(data["propagation_events"]):
        name = f"propagation_events[{i}]"
        errors += _check_steps(f"{name}.source_step", [row.get("source_step")], valid_steps)
        errors += _check_confidence(f"{name}.confidence", row.get("confidence"))
        errors += _check_text(f"{name}.source_primitive", row.get("source_primitive"), required=True)
        errors += _check_text(f"{name}.source_subtype", row.get("source_subtype"), required=True)
        affected = row.get("affected_steps")
        if not isinstance(affected, list) or not affected:
            errors.append(f"{name}.affected_steps must be a non-empty list of step numbers")
        else:
            errors += _check_steps(f"{name}.affected_steps", affected, valid_steps)

    for key in ("looping", "external_system"):
        value = data[key]
        errors += _check_flag(f"{key}.present", value.get("present"))
        if value.get("present") is True:
            errors += _check_confidence(f"{key}.confidence", value.get("confidence"))
            errors += _check_text(f"{key}.pattern", value.get("pattern"))
            errors += _check_text(f"{key}.explanation", value.get("explanation"))
            steps = value.get("steps") or []
            if not isinstance(steps, list):
                errors.append(f"{key}.steps must be a list of step numbers")
            else:
                errors += _check_steps(f"{key}.steps", steps, valid_steps)
    return errors


def parse_label(
    text: str, *, episode_id: str, valid_steps: set[int]
) -> tuple[dict[str, Any] | None, list[str]]:
    """Return (label document, []) or (None, errors)."""
    data, error = _extract_object(text)
    if data is None:
        return None, [error or "The reply could not be read."]
    errors = _check_shape(data, valid_steps)
    if errors:
        return None, errors

    step_labels, step_errors = step_labels_from_rows(data["step_labels"])
    propagation, propagation_errors = propagation_from_rows(
        [
            {**row, "affected_steps": ", ".join(str(s) for s in row["affected_steps"])}
            for row in data["propagation_events"]
        ]
    )
    errors = step_errors + propagation_errors
    errors += validate_failure_root_causes(step_labels, is_failure=data["is_failure_trace"])
    if errors:
        return None, errors

    looping, external = data["looping"], data["external_system"]
    label = default_label_document(episode_id)
    label.update(
        is_failure_trace=data["is_failure_trace"],
        step_labels=step_labels,
        propagation_events=propagation,
        looping=build_looping_payload(
            looping["present"],
            ", ".join(str(s) for s in looping.get("steps") or []),
            looping.get("pattern") or "",
            looping.get("confidence") or "",
        ),
        external_system=build_external_system_payload(
            external["present"],
            external.get("explanation") or "",
            external.get("confidence") or "",
        ),
        notes=(data["notes"] or "").strip(),
    )
    return label, []


def request_label(
    provider: Provider, prompt: Prompt, *, episode_id: str, valid_steps: set[int]
) -> LabelResult:
    """Ask for a label. On an invalid reply, ask once more with the errors."""
    reply = provider.complete(prompt)
    label, errors = parse_label(reply.text, episode_id=episode_id, valid_steps=valid_steps)
    attempts, tokens_in, tokens_out = 1, reply.input_tokens, reply.output_tokens
    if errors and reply.stop_reason != "refusal":
        reply = provider.complete(retry_prompt(prompt, reply.text, errors))
        label, errors = parse_label(reply.text, episode_id=episode_id, valid_steps=valid_steps)
        attempts = 2
        tokens_in += reply.input_tokens
        tokens_out += reply.output_tokens
    return LabelResult(
        status="invalid" if errors else "valid",
        label=label,
        raw_response=reply.text,
        errors=errors,
        attempts=attempts,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        stop_reason=reply.stop_reason,
        served_model=reply.served_model,
    )
