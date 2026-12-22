from __future__ import annotations

import json

from prelabel_helpers import invalid_record, record, step_label

from tracemark.prelabel.aggregate import build_consensus, build_report, main, proposal
from tracemark.prelabel.assistance import build_assistance, compare_with_consensus

GOAL = ("Boundary", "semantic", "goal_misinterpretation")
ENTITY = ("Boundary", "semantic", "entity_misinterpretation")


def test_majority_wins_and_reports_its_share() -> None:
    c = build_consensus(
        [
            record("a", step_label(2, *GOAL)),
            record("b", step_label(2, *GOAL), looping=True),
            record("c", step_label(3, "State", "unused_context")),
        ]
    )
    step = c["fields"]["root_cause_step"]
    assert (step["value"], step["votes"], step["voters"]) == (2, 2, 3)
    assert step["within_one_step"] is True
    assert [v["value"] for v in step["per_model"]] == [2, 2, 3]
    assert c["fields"]["primitive"]["value"] == "Boundary"
    assert c["fields"]["primitive"]["voters"] == 2
    assert c["fields"]["looping.present"]["value"] is False


def test_ties_keep_every_option() -> None:
    c = build_consensus([record("a", step_label(1, *GOAL)), record("b", step_label(5, *GOAL))])
    step = c["fields"]["root_cause_step"]
    assert (step["status"], step["value"], step["options"]) == ("tied", None, [1, 5])
    assert step["within_one_step"] is False
    assert c["fields"]["primitive"]["status"] == "no_votes"
    assert proposal(c)["root_cause_step"] is None


def test_tag_tie_at_an_agreed_step() -> None:
    c = build_consensus([record("a", step_label(1, *GOAL)), record("b", step_label(1, *ENTITY))])
    assert c["fields"]["subtype"]["value"] == "semantic"
    assert c["fields"]["tag"]["status"] == "tied"
    assert proposal(c)["tag"] is None


def test_field_winners_that_do_not_fit_together_are_not_proposed() -> None:
    c = build_consensus(
        [
            record("a", step_label(1, "Boundary", "temporal")),
            record("b", step_label(1, "Boundary", "arithmetic")),
            record("c", step_label(1, *GOAL)),
            record("d", step_label(1, "State", "unused_context")),
            record("e", step_label(1, "State", "unused_context")),
        ]
    )
    assert c["fields"]["primitive"]["value"] == "Boundary"
    assert c["fields"]["subtype"]["value"] == "unused_context"
    assert proposal(c)["primitive"] == "Boundary"
    assert proposal(c)["subtype"] is None


def test_success_majority_proposes_no_root_cause() -> None:
    c = build_consensus(
        [record("a", failure=False), record("b", failure=False), record("c", step_label(1, *GOAL))]
    )
    step = c["fields"]["root_cause_step"]
    assert (step["votes"], step["voters"]) == (1, 3)
    assert proposal(c)["root_cause_step"] is None


def test_invalid_and_missing_models_are_reported() -> None:
    c = build_consensus(
        [record("a", step_label(1, *GOAL)), invalid_record("b")],
        all_models=["fake/a", "fake/b", "fake/c"],
    )
    assert (c["valid_outputs"], c["invalid_outputs"]) == (1, 1)
    assert c["models_without_valid_output"] == ["fake/b", "fake/c"]
    only_invalid = build_consensus([invalid_record("b")])
    assert only_invalid["fields"]["is_failure_trace"]["status"] == "no_votes"


def test_report_covers_agreement_and_invalid_rate(tmp_path, capsys) -> None:
    records = [
        record("a", step_label(1, *GOAL)),
        record("b", step_label(1, *ENTITY)),
        record("a", step_label(1, *GOAL), episode_id="e2"),
        invalid_record("b", episode_id="e2"),
    ]
    report = build_report(records)
    assert report["models"]["fake/b"]["invalid_rate"] == 0.5
    assert report["fields"]["primitive"]["traces_compared"] == 1
    assert report["fields"]["primitive"]["model_pair_agreement"] == 1.0
    assert report["fields"]["tag"]["model_pair_agreement"] == 0.0
    assert report["fields"]["tag"]["tied"] == 1

    run = tmp_path / "run_test.jsonl"
    run.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert main(["--input", str(run)]) == 0
    assert "Invalid outputs per model" in capsys.readouterr().out
    lines = (tmp_path / "consensus" / "run_test.consensus.jsonl").read_text().splitlines()
    assert len(lines) == 2


def _label(*step_labels, **extra):
    return record("human", *step_labels, **extra)["label"]


def test_per_field_comparison() -> None:
    c = build_consensus([record("a", step_label(1, *GOAL)), record("b", step_label(1, *ENTITY))])
    same_step = compare_with_consensus(_label(step_label(1, *GOAL)), c)
    assert same_step["root_cause_step"] == "accepted"
    assert same_step["tag"] == "added"
    edited = compare_with_consensus(_label(step_label(2, "State", "unused_context")), c)
    assert (edited["root_cause_step"], edited["primitive"]) == ("edited", "edited")
    rejected = compare_with_consensus(_label(failure=False), c)
    assert (rejected["is_failure_trace"], rejected["root_cause_step"]) == ("edited", "rejected")


def test_assistance_mode_rules() -> None:
    label = _label(step_label(1, *GOAL))
    assert build_assistance(label, existing=None, shown_run_ids=[]) == {"mode": "blind"}

    old = {**label}
    assert build_assistance(label, existing=old, shown_run_ids=[]) == {
        "mode": "blind",
        "prior_mode": "unknown",
    }

    blind = {**label, "assistance": {"mode": "blind"}}
    first = build_assistance(label, existing=blind, shown_run_ids=["run_1"], run_id="run_1")
    assert first["mode"] == "assisted"
    assert first["version_before_assistance"] == blind

    # Hiding the pre-labels later does not make the label blind again.
    again = build_assistance(label, existing={**label, "assistance": first}, shown_run_ids=[])
    assert (again["mode"], again["prelabel_run_id"]) == ("assisted", "run_1")
    assert again["version_before_assistance"] == blind
