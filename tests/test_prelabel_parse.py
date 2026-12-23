from __future__ import annotations

import json

import pytest
from prelabel_helpers import reply, step_label

from tracemark.ontology import SUBTYPES_BY_PRIMITIVE, all_tags, validate_step_label
from tracemark.prelabel.parse import parse_label, request_label
from tracemark.prelabel.prompt import (
    build_prompt,
    render_trace,
    taxonomy_text,
    trace_view,
)
from tracemark.llm.providers import Completion, FakeProvider, Prompt
from tracemark.llm.trace_text import TraceTooLongError
from tracemark.prelabel.runner import fake_label

GOOD = step_label(1, "Boundary", "semantic", "goal_misinterpretation")
PROMPT = Prompt("prefix ", "suffix")


def _parse(text: str):
    return parse_label(text, episode_id="e1", valid_steps={0, 1, 2})


def _trace(**extra):
    return {
        "episode_id": "e1",
        "goal": "Do the thing.",
        "final_outcome": "failure",
        "events": [
            {"step_index": 0, "observation": "a" * 5000, "agent_thought": "short"},
            {"step_index": 1, "observation": "b" * 300},
        ],
        **extra,
    }


def test_valid_reply_becomes_a_label_document() -> None:
    label, errors = _parse("```json\n" + reply(GOOD) + "\n```")
    assert errors == []
    assert label["episode_id"] == "e1"
    assert label["step_labels"][0]["tag"] == "goal_misinterpretation"
    assert label["step_labels"][0]["explanation"]


def test_propagation_and_trajectory_labels_are_kept() -> None:
    label, errors = _parse(
        reply(
            GOOD,
            propagation_events=[
                {
                    "source_step": 0,
                    "source_primitive": "State",
                    "source_subtype": "unused_context",
                    "affected_steps": [1, 2],
                    "confidence": "low",
                }
            ],
            looping={"present": True, "steps": [1, 2], "pattern": "retry_loop", "confidence": "low"},
        )
    )
    assert errors == []
    assert label["propagation_events"][0]["affected_steps"] == [1, 2]
    assert label["looping"]["steps"] == [1, 2]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("no json here", "JSON object"),
        ('{"is_failure_trace": true', "JSON object"),
        ('{"is_failure_trace": true}', "missing keys"),
        (reply(step_label(1, "Recovery", "no_retry")), "legacy primitive"),
        (reply(step_label(1, "Boundary", "semantic")), "tag is required"),
        (reply(step_label(9, "Boundary", "temporal")), "step numbers"),
        (reply(step_label(1, "Boundary", "temporal", is_root_cause="false")), "true or false"),
        (reply(step_label(1, "Boundary", "temporal", explanation="")), "explanation"),
        (reply(step_label(1, "Boundary", "temporal", confidence="sure")), "confidence"),
        (reply(step_label(1, "Boundary", "temporal", is_root_cause=False)), "Root cause = Yes"),
        (reply(GOOD, looping={"present": "no"}), "looping.present"),
    ],
)
def test_invalid_replies_are_rejected(text: str, message: str) -> None:
    label, errors = _parse(text)
    assert label is None
    assert message in "\n".join(errors)


def test_retry_sends_the_errors_and_can_succeed() -> None:
    provider = FakeProvider(["not json", reply(GOOD)])
    result = request_label(provider, PROMPT, episode_id="e1", valid_steps={1})
    assert (result.status, result.attempts) == ("valid", 2)
    assert "does not contain a JSON object" in provider.prompts[1].text
    assert result.input_tokens == 200


def test_second_invalid_reply_keeps_the_raw_text() -> None:
    provider = FakeProvider(["not json", "still not json"])
    result = request_label(provider, PROMPT, episode_id="e1", valid_steps={1})
    assert (result.status, result.label) == ("invalid", None)
    assert result.raw_response == "still not json"
    assert len(provider.prompts) == 2


def test_refusal_is_not_retried() -> None:
    class Refuses(FakeProvider):
        def complete(self, prompt):
            self.prompts.append(prompt)
            return Completion(text="", stop_reason="refusal")

    provider = Refuses([])
    result = request_label(provider, PROMPT, episode_id="e1", valid_steps={1})
    assert result.status == "invalid"
    assert len(provider.prompts) == 1


def test_taxonomy_text_covers_the_ontology() -> None:
    text = taxonomy_text()
    for primitive, subtypes in SUBTYPES_BY_PRIMITIVE.items():
        assert primitive in text
        assert all(s in text for s in subtypes)
    assert all(t in text for t in all_tags())


def test_prompt_holds_guide_and_trace_but_no_unknown_keys() -> None:
    trace = _trace(answer_key="SECRET", metadata={"source_file": "/Users/me/x", "reward": 0})
    prompt, truncated = build_prompt(trace, guide="Use {{trace}} with care.")
    assert "Use {{trace}} with care." in prompt.prefix
    assert "Do the thing." in prompt.suffix
    assert '"reward": 0' in prompt.suffix
    assert "SECRET" not in prompt.text
    assert "/Users/me" not in prompt.text
    assert truncated == []


def test_truncation_is_deterministic_and_recorded() -> None:
    text, truncated = render_trace(_trace(), 1500)
    assert (text, truncated) == render_trace(_trace(), 1500)
    assert len(text) <= 1500
    assert [t["field"] for t in truncated] == ["events[0].observation"]
    assert truncated[0]["original_chars"] == 5000
    assert "b" * 300 in text


def test_trace_with_too_many_steps_is_refused() -> None:
    with pytest.raises(TraceTooLongError):
        render_trace(_trace(), 50)


def test_repeated_text_is_replaced_by_a_pointer() -> None:
    long = "result " * 20
    view = trace_view(
        {
            "events": [
                {"step_index": 3, "observation": long},
                {"step_index": 4, "observation": long, "action_payload": {"user": f"Out: {long}"}},
            ]
        }
    )
    assert view["events"][1]["observation"] == "[same as observation at step 3]"
    assert view["events"][1]["action_payload"] == {"user": "Out: [same as observation]"}


def test_default_fake_reply_is_valid() -> None:
    prompt, _ = build_prompt(_trace(), guide="Guide.")
    label, errors = _parse(FakeProvider(fake_label).complete(prompt).text)
    assert errors == []
    sl = label["step_labels"][0]
    assert validate_step_label(primitive=sl["primitive"], subtype=sl["subtype"]) == []
    json.dumps(label)
