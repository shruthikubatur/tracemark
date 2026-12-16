"""Produce blind Tracemark pilot traces and a PRIVATE reference file.

Run from the Tracemark repository root. The private file must never be shared
with annotators or placed in the annotation UI's outputs directory.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tracemark.datasets.whowhen_pro_alfworld import WhoWhenProAlfworldAdapter
from tracemark.datasets.agenterrorbench_alfworld import AgentErrorBenchAlfworldAdapter
from tracemark.datasets.alfworld_utils import decoded
from tracemark.validators import validate_trace


def _load_labels(root: Path) -> dict[str, dict]:
    label_path = root / "Label" / "alfworld_labels.json"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing private label file: {label_path}")
    content = json.loads(label_path.read_text(encoding="utf-8"))
    if not isinstance(content, list):
        raise ValueError("Expected list in AgentErrorBench label file")
    labels = {str(row["trajectory_id"]): row for row in content}
    if len(labels) != len(content):
        raise ValueError("Duplicate AgentErrorBench label IDs")
    return labels


def _sample(items: list, count: int, seed: int) -> list:
    if len(items) < count:
        raise ValueError(f"Requested {count} but found only {len(items)}")
    return sorted(random.Random(seed).sample(items, count), key=lambda x: x[0])


def prepare(pro_path: Path, aeb_root: Path, n: int, seed: int,
            blind_path: Path, reference_path: Path) -> tuple[int, int]:
    if blind_path.resolve() == reference_path.resolve():
        raise ValueError("Blind output and private reference MUST be separate")
    if "outputs" in reference_path.parts:
        raise ValueError("Private labels must not be stored beneath outputs/")
    pro_adapter = WhoWhenProAlfworldAdapter()
    aeb_adapter = AgentErrorBenchAlfworldAdapter()
    labels = _load_labels(aeb_root)
    pro_raw = list(pro_adapter.load_raw(pro_path))
    aeb_raw = list(aeb_adapter.load_raw(aeb_root))
    # Ensure source IDs are unique before sampling.
    pro_pairs = [(str(row["id"]), row) for row in pro_raw]
    aeb_pairs = [(str(row["source_id"]), row) for row in aeb_raw]
    if len(set(k for k, _ in pro_pairs)) != len(pro_pairs):
        raise ValueError("Duplicate Who&When Pro source IDs")
    if len(set(k for k, _ in aeb_pairs)) != len(aeb_pairs):
        raise ValueError("Duplicate AgentErrorBench source IDs")
    # Conservative: refuse unlabeled raw trajectories rather than silently
    # creating unmatched records during the pilot.
    aeb_pairs = [(k, v) for k, v in aeb_pairs if k in labels]
    selected = [("pro", sid, row) for sid, row in _sample(pro_pairs, n, seed)]
    selected += [("aeb", sid, row) for sid, row in _sample(aeb_pairs, n, seed + 1)]
    random.Random(seed + 2).shuffle(selected)

    blind = []
    private = []
    seen_public = set()
    for source, source_id, raw in selected:
        adapter = pro_adapter if source == "pro" else aeb_adapter
        trace = adapter.normalize_episode(raw)
        if trace.episode_id in seen_public:
            raise ValueError("Anonymized episode ID collision")
        seen_public.add(trace.episode_id)
        for ev in trace.events:
            command = (ev.tool_args or {}).get("command")
            # Preserve documented empty step-1 actions from Who&When Pro.
            # An empty command is accepted ONLY when the adapter explicitly
            # marks it as such. Do not let arbitrary missing/unparsed commands
            # slip into the blind pilot.
            accepted_empty = (
                source == "pro"
                and command == ""
                and ev.action_type == "missing_action"
                and ev.action_name == "missing_action"
                and ev.metadata.get("empty_action") is True
            )
            # AgentErrorBench may contain an unclosed <action> tag. Preserve
            # any extractable one-line command and the raw assistant message.
            # If the tag is truly empty, retain the step as a missing action.
            # Completely missing tags and unknown formats still fail closed.
            aeb_parse_status = ev.metadata.get("action_parse_status")
            accepted_aeb_malformed = (
                source == "aeb"
                and aeb_parse_status in {"unclosed_action_tag", "unclosed_tag_empty"}
                and "<action>" in (ev.agent_thought or "").lower()
                and (
                    (aeb_parse_status == "unclosed_action_tag" and bool(command))
                    or (aeb_parse_status == "unclosed_tag_empty"
                        and command == ""
                        and ev.action_type == "missing_action")
                )
            )
            if (not command or command == "unparsed_agent_action") and not (accepted_empty or accepted_aeb_malformed):
                raise ValueError(f"Unparsed or missing action in {source_id} step {ev.step_index}; fix schema alignment before pilot")
            if source == "aeb" and aeb_parse_status not in {
                "closed_action_tag", "unclosed_action_tag", "unclosed_tag_empty"
            }:
                raise ValueError(f"Unsupported AgentErrorBench action format in {source_id} step {ev.step_index}")
        warnings = validate_trace(trace)
        if warnings:
            raise ValueError(f"Validation failed for {source_id}: {warnings}")
        public_data = trace.model_dump(mode="json")
        # Adapter parsing diagnostics are held in the private reference only;
        # exposing them in the UI could bias a blind annotator toward a step.
        format_diagnostics = [
            {"ui_step": ev.step_index, "status": ev.metadata.get("action_parse_status")}
            for ev in trace.events
            if source == "aeb" and ev.metadata.get("action_parse_status") != "closed_action_tag"
        ]
        for public_event in public_data["events"]:
            public_event["metadata"].pop("action_parse_status", None)
        public_data["validation_warnings"] = warnings
        native_map = {str(e.metadata["native_step_number"]): e.step_index for e in trace.events}
        if source == "pro":
            gold = decoded(raw.get("ground_truth"))
            if not isinstance(gold, dict) or not isinstance(gold.get("step"), int):
                raise ValueError("Who&When Pro ground_truth.step absent or malformed")
            gold_step = gold["step"]
        else:
            gold = labels[source_id]
            if not isinstance(gold.get("critical_failure_step"), int):
                raise ValueError("AgentErrorBench critical_failure_step absent")
            gold_step = gold["critical_failure_step"]
        # Do not equate native reference steps with our root-cause labels.
        # This is a lookup only, for post-annotation comparison.
        if str(gold_step) not in native_map:
            raise ValueError(f"Gold step {gold_step} not in native action steps for {source_id}; inspect alignment")
        blind.append(public_data)
        private.append({
            "episode_id": trace.episode_id,
            "source_dataset": "Who&When Pro" if source == "pro" else "AgentErrorBench",
            "source_id": source_id,
            "native_to_ui_step": native_map,
            "reference_native_step": gold_step,
            "reference_ui_step": native_map[str(gold_step)],
            "reference_label": gold,
            "adapter_format_diagnostics": format_diagnostics,
        })
    blind_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    # Two distinct files are intentional. The public file has no source label,
    # gold label, injected-step data or native IDs.
    with blind_path.open("w", encoding="utf-8") as f:
        for row in blind:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with reference_path.open("w", encoding="utf-8") as f:
        for row in private:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    try:
        reference_path.chmod(0o600)
    except OSError:
        pass  # On Windows, use NTFS permissions and don't share this file.
    return n, n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pro", required=True, type=Path, help="Raw Who&When Pro JSONL")
    parser.add_argument("--agenterrorbench", required=True, type=Path, help="Official AgentErrorBench folder")
    parser.add_argument("--per-source", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blind-output", type=Path, default=Path("outputs/alfworld_blind/normalized.jsonl"))
    parser.add_argument("--private-output", type=Path, default=Path("data/private/alfworld_pilot_gold.jsonl"))
    args = parser.parse_args()
    counts = prepare(args.pro, args.agenterrorbench, args.per_source,
                     args.seed, args.blind_output, args.private_output)
    print(f"Wrote {sum(counts)} blind traces ({counts[0]} injected, {counts[1]} natural).")
    print(f"Annotator file: {args.blind_output}")
    print("Private reference written separately: NEVER send to annotators or load in Streamlit.")


if __name__ == "__main__":
    main()
