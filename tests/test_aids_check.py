from __future__ import annotations

import pytest
from aids_helpers import aids

from tracemark.aids.check import banned_words, check_aids
from tracemark.aids.prompt import PROMPT_SHA256, PROMPT_VERSION
from tracemark.ontology import (
    STEP_PRIMITIVES,
    TRAJECTORY_LABEL_DEFINITIONS,
    all_step_subtypes,
    all_tags,
)

STEPS = {0, 1, 2}


def _with_summary(text: str) -> dict:
    out = aids()
    out["segments"][0]["summary"] = text
    return out


def test_neutral_aid_passes() -> None:
    assert check_aids(aids(), STEPS) == []


@pytest.mark.parametrize(
    "name", [*STEP_PRIMITIVES, *TRAJECTORY_LABEL_DEFINITIONS, *all_step_subtypes(), *all_tags()]
)
def test_every_label_name_is_rejected(name) -> None:
    for form in (name, name.upper(), name.replace("_", " "), name.replace("_", "-")):
        assert check_aids(_with_summary(f"The agent showed {form} here."), STEPS)


@pytest.mark.parametrize(
    "text",
    [
        "The tool returned an error.",
        "The agent made a mistake.",
        "The agent picked the wrong desk.",
        "The search failed.",
        "The agent should have opened the drawer.",
        "This was the root cause.",
        "The agent was stuck in loops.",
        "This propagated to later steps.",
        "The agent committed to an answer.",
        "The issue was detected here.",
        "The agent answered without checking.",
        "The agent did not open the drawer.",
        "The agent didn\u2019t open the drawer.",
        "The agent searched again.",
        "The user asked for 3pm, but the agent booked 5pm.",
        "The agent ignored the message.",
        "The record was correct.",
        "An ERR\u200bOR came back.",
        "A _mistake_ happened.",
        "\uff37\uff32\uff2f\uff2e\uff27 desk.",
    ],
)
def test_evaluative_or_hinting_text_is_rejected(text) -> None:
    assert banned_words(text)
    assert check_aids(_with_summary(text), STEPS)


@pytest.mark.parametrize(
    "text",
    [
        "The status of the case changed from open to closed.",
        "The agent searched for the account and the tool returned three rows.",
        "Because the user gave an email address, the agent searched by email.",
        "The tool returned a message.",
    ],
)
def test_ordinary_text_is_allowed(text) -> None:
    assert banned_words(text) == []


def test_changes_and_links_are_checked_too() -> None:
    assert check_aids(aids(changes=[{"step": 1, "note": "A mistake."}]), STEPS)
    assert check_aids(aids(links=[{"step": 1, "source_step": 0, "item": "wrong ID"}]), STEPS)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"root_cause_step": 1}, "exactly these keys"),
        ({"segments": [{"start_step": 0, "end_step": 1, "summary": "Text."}]}, "every step"),
        ({"segments": [{"start_step": 0, "end_step": 9, "summary": "Text."}]}, "step number"),
        ({"changes": [{"step": 1, "note": "Text.", "severity": "high"}]}, "exactly these keys"),
        ({"changes": [{"step": True, "note": "Text."}]}, "step number"),
        ({"changes": [{"step": 1, "note": "Text."}] * 2}, "one note per step"),
        ({"changes": [{"step": 1, "note": "x" * 500}]}, "longer than"),
        ({"links": [{"step": 1, "source_step": 1, "item": "cup"}]}, "earlier"),
        ({"links": [{"step": 0, "source_step": 2, "item": "cup"}]}, "earlier"),
        ({"links": "none"}, "must be a list"),
    ],
)
def test_bad_structure_is_rejected(change, message) -> None:
    assert any(message in e for e in check_aids(aids(**change), STEPS))


def test_segments_have_a_maximum_length() -> None:
    whole = [{"start_step": 0, "end_step": 10, "summary": "Text."}]
    data = {"segments": whole, "changes": [], "links": []}
    assert any("more than 10" in e for e in check_aids(data, set(range(11))))


def test_prompt_edits_need_a_new_version() -> None:
    """If this fails, raise PROMPT_VERSION and update both values here."""
    assert (PROMPT_VERSION, PROMPT_SHA256[:16]) == ("aids_v1", "5908691fdf06d6ed")
