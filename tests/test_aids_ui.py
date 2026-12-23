"""The reading-aids setting, panel and saved block."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tracemark.aids.view import aid_trace_sha256, trace_facts

REPO_ROOT = Path(__file__).resolve().parent.parent
APP = REPO_ROOT / "scripts" / "annotation_ui.py"
LABELS = Path("outputs/examples/annotations/labels_v0.jsonl")
EXPOSURE = Path("outputs/examples/annotations/labels_v0.aids_exposure.jsonl")
NOTE = "The agent opened the calendar."


@pytest.fixture(autouse=True)
def _empty_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["annotation_ui.py"])


def _write_aids(**extra) -> None:
    trace = json.loads((REPO_ROOT / "examples/normalized.jsonl").read_text().splitlines()[0])
    steps = [e["step_index"] for e in trace["events"]]
    row = {
        "episode_id": trace["episode_id"],
        "aid_id": "aid1",
        "trace_sha256": aid_trace_sha256(trace),
        "status": "valid",
        "provenance": {"model": "m", "model_version": "m-1", "prompt_version": "aids_v1"},
        "segments": [{"start_step": steps[0], "end_step": steps[-1], "summary": NOTE}],
        "changes": [
            {"step": s, "note": "The tool returned a value."}
            for s in sorted(trace_facts(trace).tool_steps)
        ],
        "truncated_fields": [],
        **extra,
    }
    folder = Path("outputs/examples/aids")
    folder.mkdir(parents=True)
    (folder / "a.jsonl").write_text(json.dumps(row) + "\n")


def _run(at: AppTest) -> AppTest:
    at.run()
    assert not at.exception
    return at


def _open() -> AppTest:
    return _run(AppTest.from_file(str(APP), default_timeout=60))


def _toggle(at: AppTest, label: str, value: bool = True) -> AppTest:
    next(t for t in at.toggle if t.label == label).set_value(value)
    return _run(at)


def _save(at: AppTest) -> dict:
    next(b for b in at.button if b.label == "Save labels to JSONL").click()
    _run(at)
    return json.loads(LABELS.read_text().splitlines()[0])["reading_aids"]


def _page(at: AppTest) -> str:
    return " ".join(m.value for m in [*at.markdown, *at.caption]).replace("\\", "")


def test_aids_start_off_and_the_label_says_so() -> None:
    _write_aids()
    at = _open()
    assert [t.label for t in at.toggle] == ["Reading aids"]
    assert NOTE not in _page(at)
    assert _save(at) == {"setting": "off", "available": False, "shown": False, "opened": False}
    assert not EXPOSURE.exists()


def test_a_closed_panel_counts_as_shown_but_not_opened() -> None:
    _write_aids()
    at = _toggle(_open(), "Reading aids")
    assert NOTE not in _page(at)
    block = _save(at)
    assert (block["setting"], block["available"], block["shown"], block["opened"]) == (
        "on", True, True, False,
    )


def test_opening_the_panel_is_recorded_for_good() -> None:
    _write_aids()
    at = _toggle(_toggle(_open(), "Reading aids"), "Open")
    assert NOTE in _page(at)
    block = _save(at)
    assert (block["opened"], block["aid_id"]) == (True, "aid1")
    assert block["provenance"]["model_version"] == "m-1"
    assert block["label_saved_before_opening"] is False

    later = _save(_open())  # A new session, with aids off.
    assert (later["setting"], later["opened"], later["aid_id"]) == ("off", True, "aid1")
    assert later["label_saved_before_opening"] is False
    assert len(EXPOSURE.read_text().splitlines()) == 2


def test_links_in_an_older_aids_file_are_not_shown() -> None:
    _write_aids(links=[{"step": 1, "source_step": 0, "item": "calendar entry"}])
    page = _page(_toggle(_toggle(_open(), "Reading aids"), "Open"))
    assert NOTE in page
    assert "calendar entry" not in page


def test_a_label_saved_before_opening_is_marked() -> None:
    _write_aids()
    at = _open()
    _save(at)
    at = _toggle(_toggle(at, "Reading aids"), "Open")
    assert _save(at)["label_saved_before_opening"] is True


@pytest.mark.parametrize(
    "change",
    [
        {"trace_sha256": "old"},
        {"status": "rejected"},
        {"segments": [{"start_step": 0, "end_step": 1, "summary": "A mistake."}]},
    ],
)
def test_unusable_aids_are_not_shown(change) -> None:
    _write_aids(**change)
    at = _toggle(_open(), "Reading aids")
    assert "No reading aids for this episode." in _page(at)
    block = _save(at)
    assert (block["setting"], block["available"], block["shown"]) == ("on", False, False)


def test_on_without_any_aids_file() -> None:
    at = _toggle(_open(), "Reading aids")
    assert "generate_aids.py" in _page(at)
    assert _save(at)["available"] is False
