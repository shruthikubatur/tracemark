"""Smoke tests for the Streamlit app, with pre-labels Off and shown."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from prelabel_helpers import invalid_record, record, step_label
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "scripts" / "annotation_ui.py"
LABELS = Path("outputs/examples/annotations/labels_v0.jsonl")
EXPOSURE = Path("outputs/examples/annotations/labels_v0.exposure.jsonl")
EP = "example-001"
GOAL = ("Boundary", "semantic", "goal_misinterpretation")
ENTITY = ("Boundary", "semantic", "entity_misinterpretation")


@pytest.fixture(autouse=True)
def _empty_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["annotation_ui.py", "--prelabels"])


def _write_run(*records) -> None:
    folder = Path("outputs/examples/prelabels")
    folder.mkdir(parents=True)
    (folder / "run_test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def _agreeing_run() -> None:
    _write_run(
        record("a", step_label(1, *GOAL), episode_id=EP),
        record("b", step_label(1, *GOAL), episode_id=EP),
    )


def _open() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    return at


def _by_label(elements, label):
    return next(e for e in elements if e.label == label)


def _labels(elements) -> list[str]:
    return [e.label for e in elements]


def _run(at: AppTest) -> AppTest:
    at.run()
    assert not at.exception
    return at


def _show(at: AppTest, *, reveal_after_save: bool = False) -> AppTest:
    _by_label(at.selectbox, "Pre-labels").select("Show")
    _run(at)
    assert "Use as starting point" not in _labels(at.button)
    assert not EXPOSURE.exists()
    if reveal_after_save:
        _by_label(at.checkbox, "Reveal after first save").check()
        _run(at)
    _by_label(at.selectbox, "Pre-label run").select_index(0)
    return _run(at)


def _click(at: AppTest, label: str) -> AppTest:
    _by_label(at.button, label).click()
    return _run(at)


def _saved() -> dict:
    return json.loads(LABELS.read_text().splitlines()[0])


def test_without_the_flag_there_are_no_prelabel_controls(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["annotation_ui.py"])
    _agreeing_run()
    at = _open()
    names = _labels(at.selectbox) + _labels(at.checkbox) + _labels(at.text_input)
    assert not [n for n in names if "pre-label" in n.lower()]
    assert "Pre-labels" not in [s.value for s in at.subheader]
    _click(at, "Save labels to JSONL")
    assert _saved()["assistance"] == {"mode": "blind"}


def test_seen_prelabels_still_count_without_the_flag(monkeypatch) -> None:
    _agreeing_run()
    _show(_open())
    monkeypatch.setattr(sys, "argv", ["annotation_ui.py"])
    _click(_open(), "Save labels to JSONL")
    assert _saved()["assistance"]["mode"] == "assisted"


def test_off_shows_no_trace_of_the_prelabels() -> None:
    _agreeing_run()
    at = _open()
    assert [(m.label, m.value) for m in at.metric] == [
        ("Episodes", "2"),
        ("Failures", "1"),
        ("Successes", "1"),
    ]
    assert _by_label(at.selectbox, "Pre-labels").value == "Off"
    assert "Use as starting point" not in _labels(at.button)
    assert "Pre-label run" not in _labels(at.selectbox)
    _click(at, "Save labels to JSONL")
    assert _saved()["assistance"] == {"mode": "blind"}
    assert not EXPOSURE.exists()


def test_older_label_file_still_loads() -> None:
    LABELS.parent.mkdir(parents=True)
    old = record("human", step_label(1, *GOAL), episode_id=EP)["label"]
    LABELS.write_text(json.dumps(old) + "\n")
    at = _open()
    assert _by_label(at.checkbox, "Failure trace (`is_failure_trace`)").value is True
    _click(at, "Save labels to JSONL")
    assert _saved()["assistance"] == {"mode": "blind", "prior_mode": "unknown"}
    assert _saved()["step_labels"] == [old["step_labels"][0]]


def test_show_without_run_files() -> None:
    at = _open()
    _by_label(at.selectbox, "Pre-labels").select("Show")
    _run(at)
    assert "Pre-label run" not in _labels(at.selectbox)


def test_show_prefills_and_saves_the_assistance_block() -> None:
    _agreeing_run()
    at = _show(_open())
    _click(at, "Use as starting point")
    assert _by_label(at.checkbox, "Failure trace (`is_failure_trace`)").value is True
    assert not LABELS.exists()
    _click(at, "Save labels to JSONL")
    saved = _saved()
    assert (saved["step_labels"][0]["step"], saved["step_labels"][0]["tag"]) == (1, GOAL[2])
    assert "explanation" not in saved["step_labels"][0]
    block = saved["assistance"]
    assert (block["mode"], block["prelabel_run_id"]) == ("assisted", "run_test")
    assert block["used_as_starting_point"] is True
    assert set(block["per_field"].values()) == {"accepted"}

    # Off again: the annotator has already seen them, so this is still not blind.
    _by_label(at.selectbox, "Pre-labels").select("Off")
    _click(_run(at), "Save labels to JSONL")
    assert _saved()["assistance"]["mode"] == "assisted"


def test_seen_prelabels_are_remembered_in_a_new_session() -> None:
    _agreeing_run()
    _show(_open())
    at = _click(_open(), "Save labels to JSONL")
    assert not at.exception
    assert _saved()["assistance"]["mode"] == "assisted"


def test_tied_tag_must_be_chosen_before_saving() -> None:
    _write_run(
        record("a", step_label(1, *GOAL), episode_id=EP),
        record("b", step_label(1, *ENTITY), episode_id=EP),
    )
    at = _show(_open())
    assert any("tag (tied)" in w.value for w in at.warning)
    _click(at, "Use as starting point")
    _click(at, "Save labels to JSONL")
    assert not LABELS.exists()
    _by_label(at.selectbox, "tag").select(ENTITY[2])
    _click(_run(at), "Save labels to JSONL")
    assert _saved()["assistance"]["per_field"]["tag"] == "added"


def test_reveal_after_first_save_keeps_both_versions() -> None:
    _agreeing_run()
    at = _show(_open(), reveal_after_save=True)
    assert "Use as starting point" not in _labels(at.button)
    assert not EXPOSURE.exists()

    _click(at, "Save labels to JSONL")
    assert _saved()["assistance"] == {"mode": "blind"}
    assert "Use as starting point" in _labels(at.button)

    _click(at, "Use as starting point")
    _click(at, "Save labels to JSONL")
    saved = _saved()
    assert saved["assistance"]["mode"] == "assisted"
    assert saved["is_failure_trace"] is True
    before = saved["assistance"]["version_before_assistance"]
    assert before["is_failure_trace"] is False
    assert before["assistance"] == {"mode": "blind"}


def _filter_on(at: AppTest) -> AppTest:
    _by_label(at.checkbox, "Only pre-labeled episodes").check()
    return _run(at)


def test_filter_keeps_only_validly_prelabeled_episodes_without_showing_labels() -> None:
    _write_run(
        invalid_record("a", episode_id=EP),
        record("a", step_label(1, *GOAL), episode_id="example-002"),
    )
    at = _open()
    assert "Only pre-labeled episodes" not in _labels(at.checkbox)
    _by_label(at.selectbox, "Pre-labels").select("Show")
    _run(at)
    assert _by_label(at.selectbox, "Episode").options == [EP, "example-002"]
    _filter_on(at)
    assert _by_label(at.selectbox, "Episode").options == ["example-002"]
    assert "Use as starting point" not in _labels(at.button)
    assert not EXPOSURE.exists()

    _by_label(at.selectbox, "Pre-labels").select("Off")
    _run(at)
    assert _by_label(at.selectbox, "Episode").options == [EP, "example-002"]


def test_filter_uses_the_chosen_run_and_stays_on_the_episode() -> None:
    _write_run(record("a", step_label(1, *GOAL), episode_id="example-002"))
    other = Path("outputs/examples/prelabels/run_z.jsonl")
    other.write_text(json.dumps(record("a", step_label(1, *GOAL), episode_id=EP)) + "\n")
    at = _open()
    _by_label(at.selectbox, "Episode").select("example-002")
    _run(at)
    _by_label(at.selectbox, "Pre-labels").select("Show")
    _filter_on(_run(at))
    assert _by_label(at.selectbox, "Episode").options == [EP, "example-002"]
    _by_label(at.selectbox, "Pre-label run").select_index(0)
    _run(at)
    episode = _by_label(at.selectbox, "Episode")
    assert (episode.options, episode.value) == (["example-002"], "example-002")
    assert list(json.loads(line)["episode_id"] for line in EXPOSURE.read_text().splitlines()) == [
        "example-002"
    ]
