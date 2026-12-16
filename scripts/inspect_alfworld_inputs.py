"""Validate basic shape of ALFWorld raw inputs without printing any gold labels."""
import argparse
import json
from collections import Counter
from pathlib import Path


def decode(v):
    return json.loads(v) if isinstance(v, str) else v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pro", type=Path, required=True)
    parser.add_argument("--agenterrorbench", type=Path, required=True)
    args = parser.parse_args()
    pro = []
    with args.pro.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("benchmark") == "alfworld" and r.get("framework") == "alfagent":
                    pro.append(r)
    kinds = Counter()
    action_counts = []
    for r in pro:
        traj = decode(r.get("trajectory"))
        if not isinstance(traj, list):
            raise ValueError("Who&When Pro trajectory is not a list")
        kinds.update(str(m.get("kind")) for m in traj if isinstance(m, dict))
        action_counts.append(sum(m.get("kind") == "action" for m in traj if isinstance(m, dict)))
    path = args.agenterrorbench / "Original_Failure_Trajectory" / "ALFWorld"
    labels = args.agenterrorbench / "Label" / "alfworld_labels.json"
    files = sorted(path.glob("*.json"))
    num_assistant = []
    for f in files:
        p = json.loads(f.read_text(encoding="utf-8"))
        messages = p.get("messages")
        if not isinstance(messages, list):
            raise ValueError("AgentErrorBench messages missing")
        num_assistant.append(sum(m.get("role") == "assistant" for m in messages if isinstance(m, dict)))
    print("Who&When Pro ALFWorld rows:", len(pro))
    print("Who&When Pro event kinds:", dict(kinds))
    print("Who&When Pro action counts (min/max):", (min(action_counts), max(action_counts)) if action_counts else None)
    print("AgentErrorBench ALFWorld trajectory files:", len(files))
    print("AgentErrorBench assistant turns (min/max):", (min(num_assistant), max(num_assistant)) if num_assistant else None)
    print("AgentErrorBench label file present:", labels.is_file())
    print("No gold labels or source IDs printed.")


if __name__ == "__main__":
    main()
