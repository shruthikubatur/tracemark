"""AgentErrorBench / ALFWorld adapter.

Input: official Original_Failure_Trajectory/ALFWorld/*.json files.
Reference labels are read ONLY by the separate pilot-preparation script.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from tracemark.datasets.base import BaseDatasetAdapter
from tracemark.schema import FinalOutcome, NormalizedEvent, Trace
from tracemark.datasets.alfworld_utils import anonymous_id, task_from_user


# The public trajectories sometimes contain malformed agent output: an opening
# <action> tag without a matching closing tag. That is evidence in the trace,
# not a reason to discard the episode or hallucinate a corrected action.
_ACTION_COMPLETE = re.compile(r"<action\s*>\s*(.*?)\s*</action\s*>", re.I | re.S)
_ACTION_OPEN = re.compile(r"<action\s*>", re.I)
_NEXT_TAG = re.compile(r"<[/!]?[A-Za-z][^>]*>")


def _read_agent_action(content: str) -> tuple[str, str]:
    """Return (command, parsing_status), preserving malformed outputs distinctly.

    Only a *single line* after an unclosed <action> is used as a possible
    command. The full original content remains available in agent_thought.
    """
    complete = _ACTION_COMPLETE.search(content)
    if complete:
        command = complete.group(1).strip()
        return command, "closed_action_tag" if command else "closed_tag_empty"

    opening = _ACTION_OPEN.search(content)
    if opening:
        tail = content[opening.end():]
        # Avoid swallowing later XML-like markup or narrative as an action.
        tail = _NEXT_TAG.split(tail, maxsplit=1)[0]
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        command = lines[0] if lines else ""
        return command, "unclosed_action_tag" if command else "unclosed_tag_empty"

    return "", "missing_action_tag"


class AgentErrorBenchAlfworldAdapter(BaseDatasetAdapter):
    dataset_name = "alfworld_blind"

    def discover(self, source: Path) -> list[Path]:
        if source.is_file():
            return [source]
        nested = source / "Original_Failure_Trajectory" / "ALFWorld"
        directory = nested if nested.exists() else source
        return sorted(directory.glob("*.json"))

    def load_raw(self, source: Path) -> Iterable[dict[str, Any]]:
        for path in self.discover(source):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
                raise ValueError(f"Invalid AgentErrorBench trajectory: {path}")
            yield {"source_id": path.stem, "payload": payload}

    def normalize_episode(self, raw_episode: dict[str, Any]) -> Trace:
        episode_id = anonymous_id()
        messages = raw_episode["payload"]["messages"]
        if not messages or str(messages[0].get("role", "")).lower() != "user":
            raise ValueError("First AgentErrorBench message must be user context")
        goal = task_from_user(str(messages[0].get("content", "")))
        events = []
        for i, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError("Malformed message")
            role = str(message.get("role", "")).lower()
            if role != "assistant":
                if role not in {"user", "system"}:
                    raise ValueError(f"Unsupported AgentErrorBench role: {role}")
                continue
            content = str(message.get("content", ""))
            action, parse_status = _read_agent_action(content)
            following = messages[i + 1] if i + 1 < len(messages) else {}
            if following and following.get("role") not in {"user", "system"}:
                raise ValueError("Unexpected role following an assistant action")
            event = NormalizedEvent(
                episode_id=episode_id, dataset_name=self.dataset_name,
                task_id="alfworld", step_index=len(events), goal=goal,
                action_type="tool" if action else "missing_action",
                action_name="alfworld_action" if action else "missing_action",
                tool_name="alfworld" if action else None,
                tool_args={"command": action},
                agent_thought=content,
                # The NEXT user message contains the environment observation
                # after this action, albeit wrapped in the original prompt.
                observation=str(following.get("content", "")) if following else None,
                final_outcome=FinalOutcome.FAILURE,
                metadata={"native_step_number": len(events) + 1,
                          "action_parse_status": parse_status},
            )
            events.append(event)
        if not events:
            raise ValueError("AgentErrorBench trace contains no assistant steps")
        events[-1].is_terminal = True
        return Trace(
            episode_id=episode_id, dataset_name=self.dataset_name,
            task_id="alfworld", goal=goal,
            events=events, final_outcome=FinalOutcome.FAILURE,
            metadata={"environment": "ALFWorld"},
        )
