"""Who&When Pro / ALFWorld adapter (single agent; blind export only).

Input: a JSONL export of the public Hugging Face `text` split; fields are
id, framework, benchmark, task, trajectory, ground_truth and extras.
The gold labels are deliberately never copied into a Trace.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from tracemark.datasets.base import BaseDatasetAdapter
from tracemark.schema import FinalOutcome, NormalizedEvent, Trace
from tracemark.datasets.alfworld_utils import anonymous_id, decoded, text_value


class WhoWhenProAlfworldAdapter(BaseDatasetAdapter):
    dataset_name = "alfworld_blind"

    def discover(self, source: Path) -> list[Path]:
        if source.is_file():
            return [source]
        return sorted(source.glob("*.jsonl"))

    def load_raw(self, source: Path) -> Iterable[dict[str, Any]]:
        for path in self.discover(source):
            with path.open(encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("benchmark", "").lower() != "alfworld":
                        continue
                    if row.get("framework", "").lower() != "alfagent":
                        continue
                    yield row

    def normalize_episode(self, raw_episode: dict[str, Any]) -> Trace:
        # Anonymize even when someone runs the generic normalizer directly.
        episode_id = anonymous_id()
        task = decoded(raw_episode.get("task"))
        trajectory = decoded(raw_episode.get("trajectory"))
        if not isinstance(trajectory, list):
            raise ValueError("Who&When Pro trajectory must be a list")
        if not isinstance(task, dict):
            raise ValueError("Who&When Pro task must decode to a dictionary")
        goal = text_value(task.get("query"))
        events = []
        last_action = None
        seen_native_steps: set[int] = set()
        for item in trajectory:
            if not isinstance(item, dict):
                raise ValueError("Unexpected non-dict item in trajectory")
            kind = str(item.get("kind", "")).lower()
            if kind == "action":
                native_step = item.get("step_number")
                if not isinstance(native_step, int) or native_step < 1:
                    raise ValueError("Action requires positive step_number; inspect raw schema")
                if native_step in seen_native_steps:
                    raise ValueError("Duplicate native step_number")
                seen_native_steps.add(native_step)
                # Display contiguous 0-based UI indices; retain native numbers
                # only to map gold to UI after annotation is finished.
                raw_action = text_value(item.get("action", item.get("content")))
                # In a subset of real Who&When Pro ALFWorld traces, step 1
                # contains an explicitly empty action while retaining both
                # reasoning and an environment observation. Preserve that
                # step faithfully; never invent a command or discard it.
                empty_action = (
                    isinstance(item.get("action"), str)
                    and not item["action"].strip()
                    and native_step == 1
                    and not item.get("is_final_answer", False)
                    and bool(text_value(item.get("reasoning")))
                    and bool(text_value(item.get("observation")))
                )
                if not raw_action or not raw_action.strip():
                    if not empty_action:
                        raise ValueError("Action content missing; inspect Who&When Pro raw schema")
                    raw_action = ""  # Exact source value; not a synthetic tool call.
                reasoning = text_value(item.get("reasoning"))
                event = NormalizedEvent(
                    episode_id=episode_id, dataset_name=self.dataset_name,
                    task_id="alfworld", step_index=len(events), goal=goal,
                    action_type="missing_action" if empty_action else "tool",
                    action_name="missing_action" if empty_action else "alfworld_action",
                    tool_name=None if empty_action else "alfworld",
                    tool_args={"command": raw_action},
                    # Who&When Pro ALFWorld stores the environment response
                    # directly on each action event (not necessarily as a
                    # separate kind="observation" event).
                    agent_thought=reasoning,
                    observation=text_value(item.get("observation")),
                    final_outcome=FinalOutcome.FAILURE,
                    metadata={"native_step_number": native_step, "empty_action": empty_action},
                )
                events.append(event)
                last_action = event
            elif kind in {"observation", "tool", "environment", "tool_result"}:
                if last_action is not None:
                    # Some releases may contain multiple observations per action.
                    txt = text_value(item.get("content", item.get("observation")))
                    if txt:
                        last_action.observation = (last_action.observation + "\n" if last_action.observation else "") + txt
            elif kind in {"user", "system"}:
                # Original prompt/context is in task.query; unknown record types
                # fail closed rather than silently discard meaningful content.
                if kind == "user" and not goal:
                    goal = text_value(item.get("content"))
            else:
                raise ValueError(f"Unrecognized Who&When Pro kind {kind!r}; inspect sample")
        if not events:
            raise ValueError("Who&When Pro trace has no action steps")
        events[-1].is_terminal = True
        for event in events:
            event.goal = goal
        return Trace(
            episode_id=episode_id, dataset_name=self.dataset_name,
            task_id="alfworld", goal=goal,
            events=events, final_outcome=FinalOutcome.FAILURE,
            metadata={"environment": "ALFWorld"},
        )
