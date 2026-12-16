"""Regression coverage for unusual step-1 empty ALFWorld actions."""
import json
import pytest
from tracemark.datasets.whowhen_pro_alfworld import WhoWhenProAlfworldAdapter


def record(first_action):
    return {
        "id": "source_id_NOT_PUBLIC", "framework": "alfagent", "benchmark": "alfworld",
        "task": json.dumps({"query": "Put an apple on the table", "answer": "PRIVATE_REFERENCE"}),
        "trajectory": json.dumps([
            {"kind": "user", "content": "Put an apple on the table"},
            first_action,
            {"kind": "action", "step_number": 2, "action": "go to table 1",
             "reasoning": "Go to table", "observation": "You are at table 1", "is_final_answer": False},
        ]),
        "ground_truth": json.dumps({"step": 1, "error_type": "GOLD_SENTINEL"}),
    }


def test_empty_step_one_action_is_preserved_without_inventing_a_command():
    raw = record({
        "kind": "action", "step_number": 1, "action": "", "reasoning": "I should look around",
        "observation": "You are in a room", "is_final_answer": False,
    })
    trace = WhoWhenProAlfworldAdapter().normalize_episode(raw)
    assert len(trace.events) == 2
    event = trace.events[0]
    assert event.step_index == 0
    assert event.metadata["native_step_number"] == 1
    assert event.metadata["empty_action"] is True
    assert event.action_type == "missing_action"
    assert event.action_name == "missing_action"
    assert event.tool_name is None
    assert event.tool_args == {"command": ""}
    assert event.agent_thought == "I should look around"
    assert event.observation == "You are in a room"
    assert trace.events[1].metadata["empty_action"] is False
    assert "GOLD_SENTINEL" not in trace.model_dump_json()
    assert "PRIVATE_REFERENCE" not in trace.model_dump_json()


def test_blank_action_without_observation_is_not_silently_accepted():
    raw = record({
        "kind": "action", "step_number": 1, "action": "",
        "reasoning": "I should look around", "observation": "", "is_final_answer": False,
    })
    with pytest.raises(ValueError, match="Action content missing"):
        WhoWhenProAlfworldAdapter().normalize_episode(raw)


def test_blank_action_in_later_step_is_not_silently_accepted():
    raw = record({
        "kind": "action", "step_number": 1, "action": "look",
        "reasoning": "I should look around", "observation": "You are in a room", "is_final_answer": False,
    })
    events = json.loads(raw["trajectory"])
    events[2]["action"] = ""
    raw["trajectory"] = json.dumps(events)
    with pytest.raises(ValueError, match="Action content missing"):
        WhoWhenProAlfworldAdapter().normalize_episode(raw)
