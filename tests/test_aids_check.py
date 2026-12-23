from __future__ import annotations

import pytest
from aids_helpers import aids, trace

from tracemark.aids.check import banned_words, check_aids
from tracemark.aids.prompt import PROMPT_SHA256, PROMPT_VERSION
from tracemark.aids.view import TraceFacts, trace_facts
from tracemark.ontology import (
    STEP_PRIMITIVES,
    TRAJECTORY_LABEL_DEFINITIONS,
    all_step_subtypes,
    all_tags,
)

FACTS = trace_facts(trace())


def _with_summary(text: str) -> dict:
    out = aids()
    out["segments"][0]["summary"] = text
    return out


def test_neutral_aid_passes() -> None:
    assert check_aids(aids(), FACTS) == []


@pytest.mark.parametrize(
    "name", [*STEP_PRIMITIVES, *TRAJECTORY_LABEL_DEFINITIONS, *all_step_subtypes(), *all_tags()]
)
def test_every_label_name_is_rejected(name) -> None:
    for form in (name, name.upper(), name.replace("_", " "), name.replace("_", "-")):
        assert check_aids(_with_summary(f"The agent showed {form} here."), FACTS)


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
        "The agent's thought named the stage as \"Negotiation\".",
        "The agent assumed the stage was Negotiation.",
        "The agent gave the stage from memory.",
        "A _mistake_ happened.",
        "\uff37\uff32\uff2f\uff2e\uff27 desk.",
    ],
)
def test_evaluative_or_hinting_text_is_rejected(text) -> None:
    assert banned_words(text)
    assert check_aids(_with_summary(text), FACTS)


@pytest.mark.parametrize(
    "text",
    [
        "The status of the case changed from open to closed.",
        "The user gave the reason for the return.",
        "The agent searched for the account and the tool returned three rows.",
        "Because the user gave an email address, the agent searched by email.",
        "The tool returned a message.",
    ],
)
def test_ordinary_text_is_allowed(text) -> None:
    assert banned_words(text) == []


def _trace_with_statuses() -> dict:
    out = trace()
    out["events"][0]["observation"] = "[{'Id': '1', 'Status': 'Not Started'}, {'Status': 'Failed'}]"
    out["events"][1]["tool_args"] = {"query": "SELECT Id FROM Case WHERE Stage__c = 'Not Yet Open'"}
    out["events"][2]["state_snapshot"] = {"order_status": "never shipped", "note": "Not a value"}
    return out


def test_status_values_come_from_status_and_stage_fields() -> None:
    assert trace_facts(_trace_with_statuses()).status_values == {
        "Not Started", "Failed", "Not Yet Open", "never shipped",
    }
    hidden = trace(metadata={"status": "Not Sent"}, final_outcome="Not Done")
    assert trace_facts(hidden).status_values == frozenset()


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("The user asked for tasks with status 'Not Started'.", []),
        ('The query returned "Not Started" for the agent\'s tasks.', []),
        ("The status was \u2018Not Started\u2019, then \u201cNot Yet Open\u201d.", []),
        ("The tasks were Not Started.", ["not"]),
        ("The user asked for 'not started' tasks.", ["not"]),
        ("The value was 'Not a value'.", ["not"]),
        ("The status 'Not Started' was not changed.", ["not"]),
        ("The status was 'Failed'.", ["failed"]),
    ],
)
def test_only_quoted_status_values_may_hold_a_hint_word(text, found) -> None:
    facts = trace_facts(_trace_with_statuses())
    assert banned_words(text, facts.status_values) == found
    assert bool(check_aids(_with_summary(text), facts)) == bool(found)


def test_tool_steps_are_the_steps_with_a_tool_result() -> None:
    events = [
        {"step_index": 0, "action_type": "message", "observation": "Hello."},
        {"step_index": 1, "action_type": "tool", "tool_name": "sql", "observation": "3 rows"},
        {"step_index": 2, "action_type": "tool", "tool_name": "sql", "observation": ""},
        {"step_index": 3, "action_type": "tool_result", "observation": "4 rows"},
    ]
    assert trace_facts({"events": events}).tool_steps == {1, 3}


def test_every_tool_result_needs_a_note() -> None:
    errors = check_aids(aids(changes=aids()["changes"][:1]), FACTS)
    assert errors == ["changes must have a note for every tool result. Add: [1, 2]"]


def test_links_must_start_at_a_tool_result() -> None:
    message = trace()
    message["events"][0] = {"step_index": 0, "action_type": "message", "observation": "Hi."}
    errors = check_aids(aids(), trace_facts(message))
    assert errors == ["links[0].source_step must be a step with a tool result"]


def test_changes_and_links_are_checked_too() -> None:
    assert check_aids(aids(changes=[{"step": 1, "note": "A mistake."}]), FACTS)
    assert check_aids(aids(links=[{"step": 1, "source_step": 0, "item": "wrong ID"}]), FACTS)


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
    assert any(message in e for e in check_aids(aids(**change), FACTS))


def test_segments_have_a_maximum_length() -> None:
    whole = [{"start_step": 0, "end_step": 10, "summary": "Text."}]
    data = {"segments": whole, "changes": [], "links": []}
    assert any("more than 10" in e for e in check_aids(data, TraceFacts(frozenset(range(11)), frozenset(), frozenset())))


def test_prompt_edits_need_a_new_version() -> None:
    """If this fails, raise PROMPT_VERSION and update both values here."""
    assert (PROMPT_VERSION, PROMPT_SHA256[:16]) == ("aids_v2", "ceed33b7894e7d17")
