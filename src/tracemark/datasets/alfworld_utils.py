"""Private, conservative helpers shared by ALFWorld dataset adapters.

Do not copy gold labels, source IDs, provenance, or source metadata into the
annotator-facing Trace objects.
"""
from __future__ import annotations

import json
import re
import secrets
from typing import Any


def decoded(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
    return value


def anonymous_id() -> str:
    return "alf_" + secrets.token_hex(12)


def action_from_markup(content: str) -> str:
    match = re.search(r"<action>\s*(.*?)\s*</action>", content, flags=re.I | re.S)
    return match.group(1).strip() if match else "unparsed_agent_action"


def task_from_user(text: str) -> str:
    match = re.search(r"(?:Your task is(?: to)?|Your task):\s*([^\n]+)", text, re.I)
    return match.group(1).strip() if match else text[:1000]


def text_value(value: Any) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
