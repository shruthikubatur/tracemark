"""Audit Who&When Pro normalization across every raw record without printing labels."""
import json
from collections import Counter
from pathlib import Path
from tracemark.datasets.whowhen_pro_alfworld import WhoWhenProAlfworldAdapter
from tracemark.validators import validate_trace

path = Path("data/raw/whowhen_alfworld.jsonl")
adapter = WhoWhenProAlfworldAdapter()
stats = Counter()
issues = []

with path.open(encoding="utf-8") as f:
    for line_no, line in enumerate(f, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            trajectory = row["trajectory"]
            if isinstance(trajectory, str):
                trajectory = json.loads(trajectory)
            acts = [item for item in trajectory if item.get("kind") == "action"]
            norm = adapter.normalize_episode(row)
            assert len(acts) == len(norm.events), "Action count mismatch"
            assert sum(bool(item.get("observation")) for item in acts) == sum(bool(ev.observation) for ev in norm.events), "Observation mismatch"
            assert [ev.step_index for ev in norm.events] == list(range(len(norm.events))), "Step index mismatch"
            assert not validate_trace(norm), "Schema warnings"
            stats["traces"] += 1
            stats["actions"] += len(acts)
            stats["observations"] += sum(bool(ev.observation) for ev in norm.events)
            stats["empty_actions"] += sum(ev.metadata.get("empty_action") is True for ev in norm.events)
        except Exception as exc:
            issues.append((line_no, type(exc).__name__, str(exc)[:100]))

print("Traces:", stats["traces"])
print("Actions:", stats["actions"])
print("Preserved observations:", stats["observations"])
print("Explicit empty actions:", stats["empty_actions"])
print("Issues:", len(issues))
if issues:
    print("First issues:", issues[:5])
    raise SystemExit(1)
