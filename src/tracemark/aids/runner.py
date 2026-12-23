"""Plan and execute a reading-aids run. Used by scripts/generate_aids.py."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from tracemark.aids.check import aid_texts, check_aids
from tracemark.aids.prompt import (
    CHECK_PROMPT,
    PROMPT_SHA256,
    PROMPT_VERSION,
    check_prompt,
    write_prompt,
)
from tracemark.aids.view import (
    SealedDataError,
    TraceFacts,
    aid_trace_sha256,
    check_trace,
    trace_facts,
)
from tracemark.llm.config import (
    ModelConfig,
    cost_lines,
    parse_model,
    positive_int,
    read_config,
    reject_unknown,
)
from tracemark.llm.files import load_records, read_cache, write_text
from tracemark.llm.providers import (
    Prompt,
    Provider,
    ProviderError,
    extract_object,
    make_provider,
    redact_keys,
    retry_prompt,
)
from tracemark.llm.trace_text import TraceTooLongError, sha256_text

MAX_ATTEMPTS = 3
MAX_CONSECUTIVE_FAILURES = 3


@dataclass(frozen=True)
class AidConfig:
    model: ModelConfig
    max_trace_chars: int


def load_config(path: Path) -> AidConfig:
    data = read_config(path, example="aids_config.example.yaml")
    reject_unknown("config", data, {"model", "max_trace_chars"})
    return AidConfig(
        model=parse_model("model", data.get("model")),
        max_trace_chars=positive_int("max_trace_chars", data.get("max_trace_chars")),
    )


def fake_aid(prompt: Prompt) -> str:
    """Placeholder aids that pass every check."""
    if prompt.prefix == CHECK_PROMPT:
        return json.dumps({"flagged": []})
    lines = re.findall(r'^\{"step": .*$', prompt.suffix, re.MULTILINE)
    events = [{**e, "step_index": e["step"]} for e in map(json.loads, lines)]
    facts = trace_facts({"events": events})
    return json.dumps(
        {
            "segments": [
                {"start_step": s, "end_step": s, "summary": "Placeholder summary."}
                for s in sorted(facts.steps)
            ],
            "changes": [
                {"step": s, "note": "Placeholder note."} for s in sorted(facts.tool_steps)
            ],
            "links": [],
        }
    )


def make_aid_provider(**settings: Any) -> Provider:
    return make_provider(**settings, fake_reply=fake_aid)


@dataclass(frozen=True)
class Job:
    episode_id: str
    model: ModelConfig
    prompt: Prompt
    trace_sha256: str
    facts: TraceFacts
    truncated_fields: tuple[dict[str, Any], ...]

    @property
    def cache_key(self) -> str:
        return sha256_text(
            json.dumps(
                {
                    "trace_sha256": self.trace_sha256,
                    "request": self.model.request_settings,
                    "prompt_version": PROMPT_VERSION,
                    "prompt_sha256": PROMPT_SHA256,
                    "truncated_fields": self.truncated_fields,
                },
                sort_keys=True,
            )
        )


@dataclass
class Plan:
    jobs: list[Job]
    cached: dict[str, dict[str, Any]]
    trace_count: int
    skipped: dict[str, str]

    @property
    def pending(self) -> list[Job]:
        """One job per cache key, so two copies of a trace are sent once."""
        unique = {j.cache_key: j for j in self.jobs if j.cache_key not in self.cached}
        return list(unique.values())


def make_plan(
    traces: Iterable[dict[str, Any]],
    config: AidConfig,
    cache_dir: Path,
    *,
    retry_rejected: bool = False,
) -> Plan:
    jobs: list[Job] = []
    skipped: dict[str, str] = {}
    cached: dict[str, dict[str, Any]] = {}
    count = 0
    for trace in traces:
        count += 1
        episode_id = str(trace["episode_id"])
        facts = trace_facts(trace)
        if not facts.steps:
            skipped[episode_id] = "trace has no events"
            continue
        try:
            check_trace(trace)
            prompt, truncated = write_prompt(trace, config.max_trace_chars)
        except (SealedDataError, TraceTooLongError) as exc:
            skipped[episode_id] = str(exc)
            continue
        job = Job(
            episode_id, config.model, prompt, aid_trace_sha256(trace), facts, tuple(truncated)
        )
        jobs.append(job)
        stored = read_cache(cache_dir, job.cache_key)
        if stored is None:
            continue
        if stored["status"] == "valid":
            # The word rules can get stricter later, so an old aid must pass them again.
            usable = not check_aids(stored["aids"], facts)
        else:
            usable = not retry_rejected
        if usable:
            cached[job.cache_key] = stored
    return Plan(jobs, cached, count, skipped)


def describe_plan(plan: Plan, config: AidConfig) -> str:
    pending = plan.pending
    shortened = len({j.episode_id for j in plan.jobs if j.truncated_fields})
    lines = [
        "Reading-aids plan",
        f"  Traces: {plan.trace_count} ({len(plan.skipped)} skipped)",
        f"  Traces with shortened fields: {shortened}",
        f"  Traces to send: {len(pending)}. Already cached: {len(plan.jobs) - len(pending)}",
        "  Each trace needs one call to write the aids and one to check them.",
        "  The first call sends the goal and the steps. The second sends only the aids.",
        "  The outcome, reward, correct answer and metadata are never sent.",
    ]
    lines += [f"  Skipped {episode_id}: {why}" for episode_id, why in plan.skipped.items()]
    prompt_chars = [
        n for j in pending for n in (len(j.prompt.text), len(CHECK_PROMPT))
    ]
    lines += cost_lines([(config.model, prompt_chars)])
    lines.append(f"  A rejected aid is written again, up to {MAX_ATTEMPTS} times in total.")
    return "\n".join(lines)


def _second_check(provider: Provider, aids: dict[str, Any]) -> tuple[list[str], int, int]:
    """Ask a model which notes are not neutral. An unreadable answer counts as a rejection."""
    reply = provider.complete(check_prompt(aids))
    data, _ = extract_object(reply.text)
    flagged = data.get("flagged") if data else None
    if not isinstance(flagged, list):
        errors = ["the neutrality check gave no usable answer"]
    else:
        places = {place for place, _ in aid_texts(aids)}
        errors = [
            f"{f if f in places else 'a note'} may judge, contrast or hint. Rewrite it neutrally"
            for f in map(str, flagged)
        ]
    return errors, reply.input_tokens, reply.output_tokens


def write_aids(provider: Provider, job: Job) -> dict[str, Any]:
    """Write aids until one passes both checks, or the attempts run out."""
    prompt, tokens_in, tokens_out = job.prompt, 0, 0
    history: list[dict[str, Any]] = []
    aids = None
    for _ in range(MAX_ATTEMPTS):
        reply = provider.complete(prompt)
        tokens_in += reply.input_tokens
        tokens_out += reply.output_tokens
        data, error = extract_object(reply.text)
        errors = [error] if error else check_aids(data, job.facts)
        if not errors and data is not None:
            errors, more_in, more_out = _second_check(provider, data)
            tokens_in += more_in
            tokens_out += more_out
        history.append({"reply": reply.text, "errors": errors})
        if not errors:
            aids = data
            break
        if reply.stop_reason == "refusal":
            break
        prompt = retry_prompt(job.prompt, reply.text, errors)
    return {
        "status": "valid" if aids else "rejected",
        "aids": aids,
        "history": history,
        "model_version": reply.served_model,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
    }


def _record(job: Job, stored: dict[str, Any]) -> dict[str, Any]:
    """The public record. Rejected text stays in the cache, where the UI never looks."""
    aids = stored["aids"] or {"segments": [], "changes": [], "links": []}
    return {
        "episode_id": job.episode_id,
        "aid_id": sha256_text(job.cache_key + stored["created_at"])[:16],
        "trace_sha256": job.trace_sha256,
        "status": stored["status"],
        "provenance": {
            "provider": job.model.provider,
            "model": job.model.model,
            "model_version": stored["model_version"],
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256": PROMPT_SHA256,
            "created_at": stored["created_at"],
            "attempts": len(stored["history"]),
        },
        **aids,
        "truncated_fields": list(job.truncated_fields),
    }


def execute_plan(
    plan: Plan,
    config: AidConfig,
    *,
    output: Path,
    cache_dir: Path,
    provider_factory: Callable[..., Provider] = make_aid_provider,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Send the pending traces and write the aids file. Return the episodes that failed.

    Each result is cached as soon as it arrives, so a stopped run loses nothing.
    """
    results = dict(plan.cached)
    pending = plan.pending
    failures: list[str] = []
    provider = provider_factory(**config.model.request_settings) if pending else None
    consecutive = 0
    for i, job in enumerate(pending, 1):
        try:
            stored = write_aids(provider, job)
        except ProviderError as exc:
            failures.append(job.episode_id)
            consecutive += 1
            log(redact_keys(f"[{i}/{len(pending)}] {job.episode_id}: {exc}"))
            if consecutive >= MAX_CONSECUTIVE_FAILURES:
                log(f"Stopping after {consecutive} failures in a row.")
                break
            continue
        consecutive = 0
        write_text(cache_dir / f"{job.cache_key}.json", json.dumps(stored, ensure_ascii=False))
        results[job.cache_key] = stored
        log(f"[{i}/{len(pending)}] {job.episode_id}: {stored['status']}")

    records = {r["episode_id"]: r for r in load_records(output)}
    # A trace that is now skipped must not keep an aid from an earlier run.
    for episode_id in plan.skipped:
        records.pop(episode_id, None)
    for job in plan.jobs:
        if job.cache_key in results:
            records[job.episode_id] = _record(job, results[job.cache_key])
    if records or output.is_file():
        write_text(
            output, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values())
        )
    return failures
