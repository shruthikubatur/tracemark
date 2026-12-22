"""The label document: its shape and its validation.

The annotation UI and the pre-labeling parser both use these functions, so a
human label and a pre-label always follow the same rules.
"""

from __future__ import annotations

import math
import re
from typing import Any

from tracemark.ontology import (
    CONFIDENCE_LEVELS,
    PROPAGATION_SOURCE_PRIMITIVES,
    SCHEMA_VERSION,
    subtypes_for_primitive,
    validate_step_label,
)


def default_label_document(episode_id: str) -> dict[str, Any]:
    return {
        "annotation_key": episode_id,
        "schema_version": SCHEMA_VERSION,
        "trace_id": episode_id,
        "episode_id": episode_id,
        "is_failure_trace": False,
        "step_labels": [],
        "propagation_events": [],
        "looping": {"present": False},
        "external_system": {"present": False},
        "notes": "",
    }


def strip_optional_str(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = str(value).strip()
    return s if s else None


def parse_int_list_field(raw: Any, field_name: str) -> tuple[list[int] | None, str | None]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return [], None
    s = str(raw).strip()
    if not s:
        return [], None
    out: list[int] = []
    for part in re.split(r"[,;\s]+", s):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            return None, f"{field_name}: invalid integer token {part!r}"
    return out, None


def step_labels_from_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    rows_out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        try:
            step = int(row.get("step", 0))
        except (TypeError, ValueError):
            errors.append(f"Row {i}: invalid step")
            continue
        prim = strip_optional_str(row.get("primitive"))
        if not prim:
            continue
        subtype = strip_optional_str(row.get("subtype")) or ""
        tag = strip_optional_str(row.get("tag")) or ""
        row_errors = validate_step_label(primitive=prim, subtype=subtype, tag=tag)
        for msg in row_errors:
            errors.append(f"Row {i}: {msg}")
        if row_errors:
            continue
        conf = strip_optional_str(row.get("confidence")) or "medium"
        if conf not in CONFIDENCE_LEVELS:
            errors.append(f"Row {i}: confidence must be one of {CONFIDENCE_LEVELS}")
            continue
        rec: dict[str, Any] = {
            "step": step,
            "primitive": prim,
            "subtype": subtype,
            "confidence": conf,
            "is_root_cause": bool(row.get("is_root_cause", False)),
            "is_secondary": bool(row.get("is_secondary", False)),
        }
        if tag:
            rec["tag"] = tag
        expl = strip_optional_str(row.get("explanation"))
        if expl:
            rec["explanation"] = expl
        rows_out.append(rec)
    return rows_out, errors


def validate_failure_root_causes(
    step_labels: list[dict[str, Any]],
    *,
    is_failure: bool,
) -> list[str]:
    if not is_failure:
        return []
    if not any(bool(sl.get("is_root_cause")) for sl in step_labels):
        return ["Failure traces require at least one step label with Root cause = Yes."]
    return []


def propagation_from_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        try:
            source_step = int(row.get("source_step", 0))
        except (TypeError, ValueError):
            errors.append(f"Propagation row {i}: invalid source_step")
            continue
        sp = strip_optional_str(row.get("source_primitive"))
        if not sp:
            continue
        if sp not in PROPAGATION_SOURCE_PRIMITIVES:
            errors.append(f"Propagation row {i}: source_primitive must be one of {PROPAGATION_SOURCE_PRIMITIVES}")
            continue
        sst = strip_optional_str(row.get("source_subtype")) or ""
        if sst and sst not in subtypes_for_primitive(sp):
            errors.append(
                f"Propagation row {i}: source_subtype {sst!r} not valid for {sp!r}; "
                f"expected one of: {', '.join(subtypes_for_primitive(sp))}"
            )
            continue
        aff_raw = row.get("affected_steps")
        affected, err = parse_int_list_field(aff_raw, "affected_steps")
        if err:
            errors.append(f"Propagation row {i}: {err}")
            continue
        if not affected:
            continue
        conf = strip_optional_str(row.get("confidence")) or "medium"
        if conf not in CONFIDENCE_LEVELS:
            errors.append(f"Propagation row {i}: invalid confidence")
            continue
        out.append(
            {
                "source_step": source_step,
                "source_primitive": sp,
                "source_subtype": sst,
                "affected_steps": affected,
                "confidence": conf,
            }
        )
    return out, errors


def build_looping_payload(present: bool, steps_raw: str, pattern: str, confidence: str) -> dict[str, Any]:
    out: dict[str, Any] = {"present": bool(present)}
    if not present:
        return out
    steps, _ = parse_int_list_field(steps_raw, "steps")
    if steps:
        out["steps"] = steps
    pat = (pattern or "").strip()
    if pat:
        out["pattern"] = pat
    if confidence in CONFIDENCE_LEVELS:
        out["confidence"] = confidence
    return out


def build_external_system_payload(
    present: bool, explanation: str, confidence: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {"present": bool(present)}
    if not present:
        return out
    expl = (explanation or "").strip()
    if expl:
        out["explanation"] = expl
    if confidence in CONFIDENCE_LEVELS:
        out["confidence"] = confidence
    return out
