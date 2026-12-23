"""Reference labels, outcomes and stripped reasoning must never reach the aid model."""
from __future__ import annotations

import ast
import builtins
import importlib.util
import io
import json
import os
from pathlib import Path

import pytest
from aids_helpers import trace

from tracemark.aids import runner
from tracemark.aids.view import SealedDataError, aid_view, check_input_path, check_trace
from tracemark.llm.providers import FakeProvider

REPO_ROOT = Path(__file__).resolve().parent.parent
MARK = "SEALED_MARKER"

spec = importlib.util.spec_from_file_location(
    "generate_aids", REPO_ROOT / "scripts" / "generate_aids.py"
)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    provider = FakeProvider(runner.fake_aid)
    monkeypatch.setitem(
        runner.execute_plan.__kwdefaults__, "provider_factory", lambda **_: provider
    )
    Path("config.json").write_text(
        json.dumps(
            {
                "max_trace_chars": 5000,
                "model": {"provider": "fake", "model": "fake-1", "max_output_tokens": 100},
            }
        )
    )
    return provider


def _run(source: str, *rows: dict) -> int:
    path = Path(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    output = "outputs/run/aids/a.jsonl"
    return script.main(["--input", source, "--config", "config.json", "--output", output, "--yes"])


def _marked_trace() -> dict:
    """A marker in every field that is not on the allowed list."""
    t = trace(final_outcome=MARK, metadata={"ground_truth_answer": MARK, "reward": MARK}, notes=MARK)
    t["dataset_name"] = t["task_id"] = MARK
    for ev in t["events"]:
        ev.update(
            reward=MARK, step_outcome=MARK, final_outcome=MARK, unknown_extra=MARK, goal=MARK,
            metadata={"native_step_number": MARK, "empty_action": MARK},
        )
    return t


def test_only_listed_fields_reach_the_model(workspace) -> None:
    assert _run("outputs/run/normalized.jsonl", _marked_trace()) == 0
    assert len(workspace.prompts) == 2
    assert all(MARK not in p.text for p in workspace.prompts)
    assert "go to desk 1" in workspace.prompts[0].text


def test_the_second_check_never_sees_the_trace(workspace) -> None:
    _run("outputs/run/normalized.jsonl", trace())
    assert "go to desk 1" not in workspace.prompts[1].text


@pytest.mark.parametrize(
    "name",
    ["mistake_agent", "mistake_step", "mistake_reason", "reference_label", "reference_ui_step",
     "reference_native_step", "critical_failure_step", "injected_step", "root_cause_step",
     "decisive_error_step", "gold_step", "native_to_ui_step"],
)
def test_a_trace_with_a_reference_field_is_refused(workspace, name) -> None:
    in_event = trace(episode_id="e3")
    in_event["events"][0]["action_payload"] = {"nested": [{name: 1}]}
    in_text = trace(episode_id="e4")
    in_text["events"][0]["observation"] = json.dumps({name: 1})
    rows = [trace(**{name: MARK}), trace(episode_id="e2", metadata={name: MARK}), in_event, in_text]
    _run("outputs/run/normalized.jsonl", *rows)
    assert workspace.prompts == []


def test_reasoning_that_stops_partway_is_refused(workspace) -> None:
    """The Who&When Pro artifact: the last thought sits right before the injected step."""
    t = trace(events=[{"step_index": i, "observation": "Seen."} for i in range(10)])
    for ev in t["events"][:5]:
        ev["agent_thought"] = "I will look around."
    _run("outputs/run/normalized.jsonl", t)
    assert workspace.prompts == []
    for ev in t["events"]:
        ev["agent_thought"] = None
    check_trace(t)
    for ev in t["events"][::2]:
        ev["agent_thought"] = "I will look around."
    check_trace(t)


@pytest.mark.parametrize(
    "source",
    ["data/private/alfworld_pilot_gold.jsonl", "data/private/normalized.jsonl",
     "data/raw/whowhen/x.jsonl", "outputs/run/annotations/x.jsonl",
     "outputs/run/prelabels/run_001.jsonl", "outputs/run/labels_v0.jsonl"],
)
def test_sealed_files_are_refused(workspace, source) -> None:
    assert _run(source, trace()) == 1
    assert workspace.prompts == []


def test_a_link_to_a_sealed_file_is_refused(workspace) -> None:
    Path("data/private").mkdir(parents=True)
    Path("data/private/x.jsonl").write_text(json.dumps(trace()))
    Path("normalized.jsonl").symlink_to(Path("data/private/x.jsonl").absolute())
    with pytest.raises(SealedDataError):
        check_input_path(Path("normalized.jsonl"))


def test_a_run_opens_no_sealed_file(workspace, monkeypatch) -> None:
    """Sealed files sit next to the trace. The run must not open any of them."""
    for name in ("data/private/gold.jsonl", "outputs/run/annotations/labels_v0.jsonl",
                 "outputs/run/prelabels/run_001.jsonl"):
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_text(json.dumps({"episode_id": "e1", "reference_label": MARK}))
    opened: list[str] = []
    real = io.open

    def spy(file, *args, **kwargs):
        opened.append(os.path.abspath(file) if isinstance(file, (str, os.PathLike)) else "")
        return real(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", spy)
    monkeypatch.setattr(builtins, "open", spy)
    assert _run("outputs/run/normalized.jsonl", trace()) == 0
    assert any(p.endswith("normalized.jsonl") for p in opened)
    assert not [p for p in opened if "private" in Path(p).parts[-3:]
                or "annotations" in p or "prelabels" in p]
    assert all(MARK not in p.text for p in workspace.prompts)


def test_aids_code_never_imports_prelabel_code() -> None:
    files = [REPO_ROOT / "scripts/generate_aids.py", *(REPO_ROOT / "src/tracemark/aids").glob("*.py"),
             *(REPO_ROOT / "src/tracemark/llm").glob("*.py")]
    assert len(files) > 8
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not [n for n in names if n.startswith(("tracemark.prelabel", "tracemark.labels"))]


def test_view_keeps_what_the_annotator_reads() -> None:
    view = aid_view(trace())
    assert set(view) == {"goal", "events"}
    assert [e["step"] for e in view["events"]] == [0, 1, 2]
