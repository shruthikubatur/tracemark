"""Combine the pre-labels of several models into one consensus per trace.

Labels are categories, so nothing is averaged. Each valid model output has one
vote per field and the most common value wins. Ties stay ties.

Example:
    python -m tracemark.prelabel.aggregate --input outputs/crmarena/prelabels/run_001.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

from tracemark.ontology import tag_required, validate_step_label

ROOT_LABEL_FIELDS = ("primitive", "subtype", "tag")
CONSENSUS_FIELDS = (
    "is_failure_trace",
    "root_cause_step",
    *ROOT_LABEL_FIELDS,
    "looping.present",
    "external_system.present",
)


def model_name(record: dict[str, Any]) -> str:
    return f"{record['provider']}/{record['model']}"


def root_cause_label(label: dict[str, Any]) -> dict[str, Any] | None:
    """The earliest root-cause step label. A label document may mark more than one."""
    roots = [sl for sl in label.get("step_labels") or [] if sl.get("is_root_cause")]
    return min(roots, key=lambda sl: sl["step"]) if roots else None


def _vote(values: list[tuple[dict[str, Any], Any]], *, voters: int | None = None) -> dict[str, Any]:
    """Vote over (record, value) pairs. A value of None is listed but is not a choice."""
    counts = Counter(value for _, value in values if value is not None)
    total = len(values) if voters is None else voters
    top = max(counts.values(), default=0)
    options = [value for value, n in counts.items() if n == top] if counts else []
    status = "no_votes" if not options else "tied" if len(options) > 1 else "agreed"
    return {
        "status": status,
        "value": options[0] if status == "agreed" else None,
        "options": options,
        "agreement": top / total if options and total else None,
        "votes": top,
        "voters": total,
        "per_model": [
            {"model": model_name(r), "sample_index": r["sample_index"], "value": value}
            for r, value in values
        ],
    }


def build_consensus(
    records: list[dict[str, Any]], *, all_models: Iterable[str] | None = None
) -> dict[str, Any]:
    """Consensus for one trace. `records` are the run records of that trace.

    `all_models` names every model in the run, so that missing ones are reported.
    """
    valid = [r for r in records if r["status"] == "valid"]
    roots = [(r, root_cause_label(r["label"])) for r in valid]

    fields: dict[str, dict[str, Any]] = {}
    fields["is_failure_trace"] = _vote([(r, bool(r["label"]["is_failure_trace"])) for r in valid])

    step_vote = _vote([(r, root["step"] if root else None) for r, root in roots])
    chosen = [root["step"] for _, root in roots if root]
    step_vote["within_one_step"] = (
        any(all(abs(step - option) <= 1 for step in chosen) for option in step_vote["options"])
        if chosen
        else None
    )
    fields["root_cause_step"] = step_vote

    # Without a single agreed step there is no step whose labels could be compared.
    at_step = [
        (r, root) for r, root in roots if root and root["step"] == step_vote["value"]
    ]
    for name in ROOT_LABEL_FIELDS:
        fields[name] = _vote([(r, root.get(name) or "") for r, root in at_step])

    for name in ("looping", "external_system"):
        fields[f"{name}.present"] = _vote([(r, bool(r["label"][name]["present"])) for r in valid])

    seen = {model_name(r) for r in valid}
    expected = set(all_models) if all_models is not None else {model_name(r) for r in records}
    return {
        "episode_id": records[0]["episode_id"] if records else None,
        "run_id": records[0]["run_id"] if records else None,
        "valid_outputs": len(valid),
        "invalid_outputs": len(records) - len(valid),
        "models_without_valid_output": sorted(expected - seen),
        "fields": fields,
    }


def proposal(consensus: dict[str, Any]) -> dict[str, Any]:
    """What the consensus actually proposes. None means it has no single value.

    Fields are voted on one by one, so the winners may not form a valid label
    together. In that case the subtype or tag is dropped rather than guessed.
    """
    out = {name: consensus["fields"][name]["value"] for name in CONSENSUS_FIELDS}
    if out["is_failure_trace"] is False or out["root_cause_step"] is None:
        out.update(root_cause_step=None, primitive=None, subtype=None, tag=None)
        return out
    primitive, subtype, tag = out["primitive"], out["subtype"], out["tag"]
    if primitive is None or subtype is None:
        out.update(subtype=None, tag=None)
    elif not tag_required(primitive, subtype):
        if validate_step_label(primitive=primitive, subtype=subtype):
            out.update(subtype=None, tag=None)
        else:
            out["tag"] = ""
    elif tag is None or validate_step_label(primitive=primitive, subtype=subtype, tag=tag):
        out["tag"] = None
    return out


def consensus_by_episode(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["episode_id"]].append(record)
    models = {model_name(r) for r in records}
    return {
        episode_id: build_consensus(rows, all_models=models) for episode_id, rows in grouped.items()
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def build_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    consensus = consensus_by_episode(records)
    fields: dict[str, dict[str, Any]] = {}
    for name in CONSENSUS_FIELDS:
        votes = [c["fields"][name] for c in consensus.values()]
        # One vote always agrees with itself, so it says nothing about agreement.
        compared = [v for v in votes if v["voters"] >= 2 and v["options"]]
        pairs = [
            a["value"] == b["value"]
            for v in compared
            for a, b in combinations(v["per_model"], 2)
            if a["model"] != b["model"] and a["value"] is not None and b["value"] is not None
        ]
        fields[name] = {
            "traces_compared": len(compared),
            "mean_agreement_share": _mean([v["agreement"] for v in compared]),
            "tied": sum(v["status"] == "tied" for v in compared),
            "model_pairs": len(pairs),
            "model_pair_agreement": _mean([float(p) for p in pairs]),
        }
    steps = [c["fields"]["root_cause_step"] for c in consensus.values()]
    close = [
        s["within_one_step"]
        for s in steps
        if sum(v["value"] is not None for v in s["per_model"]) >= 2
    ]
    fields["root_cause_step"]["within_one_step_share"] = _mean([float(c) for c in close])

    models = {}
    for name in sorted({model_name(r) for r in records}):
        rows = [r for r in records if model_name(r) == name]
        invalid = sum(r["status"] != "valid" for r in rows)
        models[name] = {
            "outputs": len(rows),
            "invalid": invalid,
            "invalid_rate": invalid / len(rows),
        }
    return {
        "run_ids": sorted({r["run_id"] for r in records}),
        "traces": len(consensus),
        "fields": fields,
        "models": models,
    }


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def format_report(report: dict[str, Any]) -> str:
    lines = [f"Traces: {report['traces']}", "", "Agreement per field (traces with 2 or more votes)"]
    lines.append(f"  {'field':<26}{'traces':>8}{'mean share':>12}{'model pairs':>13}{'tied':>6}")
    for name, row in report["fields"].items():
        lines.append(
            f"  {name:<26}{row['traces_compared']:>8}{_percent(row['mean_agreement_share']):>12}"
            f"{_percent(row['model_pair_agreement']):>13}{row['tied']:>6}"
        )
    close = report["fields"]["root_cause_step"]["within_one_step_share"]
    lines.append(f"  All root-cause steps within 1 step: {_percent(close)} of traces")
    lines += ["", "Invalid outputs per model"]
    for name, row in report["models"].items():
        lines.append(f"  {name}: {row['invalid']} of {row['outputs']} ({row['invalid_rate']:.0%})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path, help="A pre-label run file")
    parser.add_argument(
        "--output-dir", type=Path, help="Default: a consensus folder beside the run file"
    )
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"no file at {args.input}")
    with args.input.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if not records:
        parser.error(f"{args.input} is empty")

    out_dir = args.output_dir or args.input.parent / "consensus"
    out_dir.mkdir(parents=True, exist_ok=True)
    consensus_path = out_dir / f"{args.input.stem}.consensus.jsonl"
    report_path = out_dir / f"{args.input.stem}.report.json"
    report = build_report(records)
    with consensus_path.open("w", encoding="utf-8") as f:
        for row in consensus_by_episode(records).values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_report(report))
    print(f"\nWrote {consensus_path}\nWrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
