"""The rules a reading aid must pass. They run on generation and again on display."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from tracemark.ontology import (
    LEGACY_PRIMITIVES,
    LEGACY_SUBTYPES,
    LEGACY_TAGS,
    STEP_PRIMITIVES,
    TRAJECTORY_LABEL_DEFINITIONS,
    all_step_subtypes,
    all_tags,
)

MAX_SEGMENT_STEPS = 10
MAX_CHARS = {"summary": 400, "note": 240, "item": 80}

_SHAPE = {
    "segments": {"start_step": int, "end_step": int, "summary": str},
    "changes": {"step": int, "note": str},
    "links": {"step": int, "source_step": int, "item": str},
}

_LABEL_WORDS = r"""
    states? stated stating boundar(?:y|ies) decisions? decid\w* decisive primitives?
    propagat\w* loop\w* root\ causes? secondary\ causes? caus(?:e|es|ed|ing)
    commit(?:s|ted|ting|ment|ments)? detect\w* diagnos\w* label\w* annotat\w*
"""
_JUDGMENT_WORDS = r"""
    errors? erroneous\w* err(?:s|ed)? mistak\w* wrong\w* fail\w* fault\w* flaw\w* defect\w*
    should shouldn ought incorrect\w* correct\w* inaccura\w* accura\w* invalid\w*
    improper\w* inappropriate\w* success\w* unsuccessful\w* succeed\w* problem\w* bugs? buggy
    unfortunately misunder\w* misinterpret\w* misread\w* misguid\w* mislead\w* misle(?:d|ads?)
    hallucinat\w* fabricat\w* unnecessar\w* needless\w* redundan\w* prematur\w* unsupported
    overlook\w* ignor\w* neglect\w* omit\w* omission\w* miss(?:ed|es|ing)? forg[eo]t\w*
    mismatch\w* inconsisten\w* contradict\w* poor(?:ly)? bad(?:ly)? careless\w*
"""
_HINT_WORDS = r"""
    not cannot (?:don|doesn|didn|isn|wasn|aren|weren|hasn|haven|hadn|couldn|wouldn|won|can)\ t
    never without unable only merely again repeat\w* retr(?:y|ies|ied|ying) still
    but yet however although though despite nonetheless nevertheless instead rather\ than
    contrary supposed too\ (?:early|late|soon) differ(?:s|ed|ent)?\ from actually
"""


def _words(block: str) -> list[str]:
    # "\ " keeps a multi-word entry together.
    return [w.replace("\\ ", " ") for w in re.findall(r"(?:\\ |\S)+", block)]


def _plain(text: str) -> str:
    """Lower case, with punctuation, underscores and invisible characters flattened."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return re.sub(r"[\W_]+", " ", text).strip()


def _label_names() -> list[str]:
    names = [
        *STEP_PRIMITIVES,
        *all_step_subtypes(),
        *all_tags(),
        *TRAJECTORY_LABEL_DEFINITIONS,
        *LEGACY_PRIMITIVES,
        *LEGACY_SUBTYPES,
        *LEGACY_TAGS,
    ]
    return sorted({re.escape(_plain(n)) for n in names})


_BANNED = re.compile(
    r"\b(?:"
    + "|".join(
        [*_words(_LABEL_WORDS), *_words(_JUDGMENT_WORDS), *_words(_HINT_WORDS), *_label_names()]
    )
    + r")\b"
)


def banned_words(text: str) -> list[str]:
    """Label-like, evaluative or hinting words in `text`, in order, without repeats."""
    return list(dict.fromkeys(m.group(0) for m in _BANNED.finditer(_plain(text))))


def aid_texts(aids: dict[str, Any]) -> list[tuple[str, str]]:
    """Every piece of free text in an aid, with its place."""
    return [
        (f"{section}[{i}].{key}", row[key])
        for section, fields in _SHAPE.items()
        for i, row in enumerate(aids[section])
        for key, kind in fields.items()
        if kind is str
    ]


def _check_shape(data: Any, steps: set[int]) -> list[str]:
    if not isinstance(data, dict) or set(data) != set(_SHAPE):
        return [f"use exactly these keys: {', '.join(_SHAPE)}"]
    errors = []
    for section, fields in _SHAPE.items():
        if not isinstance(data[section], list):
            errors.append(f"{section} must be a list")
            continue
        for i, row in enumerate(data[section]):
            name = f"{section}[{i}]"
            if not isinstance(row, dict) or set(row) != set(fields):
                errors.append(f"{name} must have exactly these keys: {', '.join(fields)}")
                continue
            for key, kind in fields.items():
                value = row[key]
                if kind is str:
                    if not isinstance(value, str) or not value.strip():
                        errors.append(f"{name}.{key} must be non-empty text")
                    elif len(value) > MAX_CHARS[key]:
                        errors.append(f"{name}.{key} is longer than {MAX_CHARS[key]} characters")
                elif type(value) is not int or value not in steps:
                    errors.append(f"{name}.{key} must be a step number from the trace")
    return errors


def _check_steps(data: dict[str, Any], steps: set[int]) -> list[str]:
    errors = []
    covered: list[int] = []
    for i, seg in enumerate(data["segments"]):
        inside = [s for s in sorted(steps) if seg["start_step"] <= s <= seg["end_step"]]
        if not inside:
            errors.append(f"segments[{i}] ends before it starts")
        elif len(inside) > MAX_SEGMENT_STEPS:
            errors.append(f"segments[{i}] covers more than {MAX_SEGMENT_STEPS} steps")
        covered += inside
    if covered != sorted(steps):
        errors.append("segments must cover every step exactly once, in order")
    noted = [c["step"] for c in data["changes"]]
    if noted != sorted(set(noted)):
        errors.append("changes must be in step order, with at most one note per step")
    for i, link in enumerate(data["links"]):
        if link["source_step"] >= link["step"]:
            errors.append(f"links[{i}].source_step must be earlier than its step")
    return errors


def check_aids(data: Any, steps: set[int]) -> list[str]:
    """Return every reason to reject this aid. An empty list means it passed."""
    errors = _check_shape(data, steps)
    if errors:
        return errors
    errors = _check_steps(data, steps)
    for place, text in aid_texts(data):
        found = banned_words(text)
        if found:
            errors.append(f"{place} uses words that are not allowed: {', '.join(found)}")
    return errors
