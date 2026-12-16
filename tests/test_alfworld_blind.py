"""Synthetic fixture tests; run in the real tracemark repository."""
import json
from pathlib import Path
import pytest

from tracemark.datasets.whowhen_pro_alfworld import WhoWhenProAlfworldAdapter
from tracemark.datasets.agenterrorbench_alfworld import AgentErrorBenchAlfworldAdapter


def pro_record(i: int) -> dict:
    return {
        "id": f"alfworld_alfagent_{i:04}",
        "framework": "alfagent", "benchmark": "alfworld",
        "task": json.dumps({"query": "Your task is to: put a cup in desk", "answer": "PRIVATE_ANSWER"}),
        "trajectory": json.dumps([
            {"kind": "user", "content": "Your task is to: put a cup in desk"},
            {"kind": "action", "step_number": 1, "content": "go to desk 1", "reasoning": "Explore"},
            {"kind": "observation", "content": "Desk is closed"},
            {"kind": "action", "step_number": 2, "content": "open desk 1", "reasoning": "Open it"},
            {"kind": "observation", "content": "Desk opened"},
        ]),
        "ground_truth": json.dumps({"agent": None, "step": 2, "mode": "GOLD_SENTINEL_MODE"}),
        "extras": {"secret": "GOLD_SENTINEL_EXTRA"},
    }


def aeb_record(i: int) -> dict:
    return {"source_id": f"AEB_{i}", "payload": {
        "metadata": {"environment": "alfworld", "secret": "GOLD_SENTINEL_METADATA"},
        "messages": [
            {"role": "user", "content": "Your task is: put a cup in desk.\nInitial room."},
            {"role": "assistant", "content": "<plan>look around</plan><action>go to desk 1</action>"},
            {"role": "user", "content": "You are now at step 2 and your current observation is: desk is closed"},
            {"role": "assistant", "content": "<plan>open desk</plan><action>open desk 1</action>"},
        ],
    }}


def test_pro_native_step_mapping_and_blindness():
    trace = WhoWhenProAlfworldAdapter().normalize_episode(pro_record(1))
    assert [e.step_index for e in trace.events] == [0, 1]
    assert [e.metadata["native_step_number"] for e in trace.events] == [1, 2]
    assert trace.events[0].observation == "Desk is closed"
    assert trace.events[-1].is_terminal
    public = trace.model_dump_json()
    for secret in ["GOLD_SENTINEL", "PRIVATE_ANSWER", "alfworld_alfagent_0001", "Who&When Pro"]:
        assert secret not in public


def test_agenterrorbench_extraction_and_blindness():
    trace = AgentErrorBenchAlfworldAdapter().normalize_episode(aeb_record(1))
    assert [e.step_index for e in trace.events] == [0, 1]
    assert [e.metadata["native_step_number"] for e in trace.events] == [1, 2]
    assert trace.events[0].tool_args["command"] == "go to desk 1"
    assert "desk is closed" in trace.events[0].observation
    assert "GOLD_SENTINEL" not in trace.model_dump_json()
    assert trace.events[-1].is_terminal


def test_pro_unknown_kind_fails_closed():
    data = pro_record(1)
    data["trajectory"] = json.dumps([{"kind": "action", "step_number": 1, "content": "look"}, {"kind": "unknown"}])
    with pytest.raises(ValueError, match="Unrecognized"):
        WhoWhenProAlfworldAdapter().normalize_episode(data)


def test_anon_ids_differ_between_conversions():
    a = WhoWhenProAlfworldAdapter().normalize_episode(pro_record(1))
    b = WhoWhenProAlfworldAdapter().normalize_episode(pro_record(1))
    assert a.episode_id != b.episode_id
    assert "alfworld_alfagent" not in a.episode_id
