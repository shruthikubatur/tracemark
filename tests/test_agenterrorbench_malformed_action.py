"""Regression tests for malformed AgentErrorBench <action> tags."""
import json
from pathlib import Path
import pytest

from tracemark.datasets.agenterrorbench_alfworld import AgentErrorBenchAlfworldAdapter


def aeb_record(action_text):
    return {"source_id": "SECRET_AEB_ID", "payload": {"messages": [
        {"role": "user", "content": "Your task is: put the apple on the table"},
        {"role": "assistant", "content": action_text},
        {"role": "user", "content": "You move to the cabinet"},
        {"role": "assistant", "content": "<action>look</action>"},
    ]}}


def test_unclosed_action_tag_preserves_command_and_original_text():
    thought = "<memory>some thought</memory>\n<action>go to cabinet 1\n"
    trace = AgentErrorBenchAlfworldAdapter().normalize_episode(aeb_record(thought))
    ev = trace.events[0]
    assert ev.tool_args == {"command": "go to cabinet 1"}
    assert ev.agent_thought == thought
    assert ev.observation == "You move to the cabinet"
    assert ev.metadata["action_parse_status"] == "unclosed_action_tag"
    assert len(trace.events) == 2
    assert trace.events[-1].is_terminal


def test_unclosed_empty_tag_is_preserved_without_inventing_command():
    trace = AgentErrorBenchAlfworldAdapter().normalize_episode(aeb_record("<plan>test</plan>\n<action>"))
    ev = trace.events[0]
    assert ev.action_type == "missing_action"
    assert ev.tool_args == {"command": ""}
    assert ev.metadata["action_parse_status"] == "unclosed_tag_empty"


def test_closed_tag_still_parses_normally():
    trace = AgentErrorBenchAlfworldAdapter().normalize_episode(aeb_record("<action>go to fridge 1</action>"))
    assert trace.events[0].tool_args["command"] == "go to fridge 1"
    assert trace.events[0].metadata["action_parse_status"] == "closed_action_tag"


def test_other_xml_after_unclosed_tag_not_swallowed():
    trace = AgentErrorBenchAlfworldAdapter().normalize_episode(aeb_record("<action>open fridge 1\n<reflection>later</reflection>"))
    assert trace.events[0].tool_args["command"] == "open fridge 1"


def test_missing_tag_is_not_disguised_as_command():
    trace = AgentErrorBenchAlfworldAdapter().normalize_episode(aeb_record("There is no action at all"))
    assert trace.events[0].tool_args == {"command": ""}
    assert trace.events[0].metadata["action_parse_status"] == "missing_action_tag"
