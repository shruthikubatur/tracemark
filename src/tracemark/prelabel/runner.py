"""Plan and execute a pre-labeling run. Used by scripts/prelabel_traces.py."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from tracemark.llm.config import (
    ConfigError,
    ModelConfig,
    cost_lines,
    parse_model,
    positive_int,
    read_config,
    read_setting_file,
    reject_unknown,
)
from tracemark.llm.files import load_records, read_cache, write_text
from tracemark.llm.providers import Prompt, Provider, ProviderError, make_provider, redact_keys
from tracemark.llm.trace_text import TraceTooLongError, sha256_text
from tracemark.ontology import SCHEMA_VERSION
from tracemark.prelabel.parse import LabelResult, request_label
from tracemark.prelabel.prompt import DEFAULT_TEMPLATE, build_prompt, check_template, trace_sha256

MAX_CONSECUTIVE_FAILURES = 3


def fake_label(prompt: Prompt) -> str:
    """A valid label on the first step found in the trace. It means nothing."""
    match = re.search(r'"step": (\d+)', prompt.suffix)
    return json.dumps(
        {
            "is_failure_trace": True,
            "step_labels": [
                {
                    "step": int(match.group(1)) if match else 0,
                    "primitive": "Boundary",
                    "subtype": "temporal",
                    "tag": "",
                    "explanation": "Placeholder from the fake provider.",
                    "confidence": "low",
                    "is_root_cause": True,
                    "is_secondary": False,
                }
            ],
            "propagation_events": [],
            "looping": {"present": False},
            "external_system": {"present": False},
            "notes": "Placeholder from the fake provider.",
        }
    )


def make_label_provider(**settings: Any) -> Provider:
    return make_provider(**settings, fake_reply=fake_label)


@dataclass(frozen=True)
class RunConfig:
    models: tuple[ModelConfig, ...]
    guide: str
    max_trace_chars: int
    template: str = DEFAULT_TEMPLATE
    samples_per_model: int = 1

    @property
    def sha256(self) -> str:
        return sha256_text(
            json.dumps(
                {
                    "models": [m.request_settings for m in self.models],
                    "guide": self.guide,
                    "template": self.template,
                    "max_trace_chars": self.max_trace_chars,
                    "samples_per_model": self.samples_per_model,
                    "schema_version": SCHEMA_VERSION,
                },
                sort_keys=True,
            )
        )


def load_config(path: Path) -> RunConfig:
    """Read a YAML or JSON config. Relative paths in it start at the config's folder."""
    data = read_config(path, example="prelabel_config.example.yaml")
    reject_unknown(
        "config",
        data,
        {"models", "guide_path", "prompt_template_path", "samples_per_model", "max_trace_chars"},
    )
    if not isinstance(data.get("models"), list) or not data["models"]:
        raise ConfigError("models must list at least one model.")
    models = tuple(parse_model(f"models[{i}]", m) for i, m in enumerate(data["models"]))
    names = [(m.provider, m.model) for m in models]
    if len(set(names)) != len(names):
        raise ConfigError("Each provider and model pair may appear only once.")

    template = DEFAULT_TEMPLATE
    if data.get("prompt_template_path"):
        template = read_setting_file(path, "prompt_template_path", data["prompt_template_path"])
    try:
        check_template(template)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return RunConfig(
        models=models,
        guide=read_setting_file(path, "guide_path", data.get("guide_path")),
        template=template,
        max_trace_chars=positive_int("max_trace_chars", data.get("max_trace_chars")),
        samples_per_model=positive_int("samples_per_model", data.get("samples_per_model", 1)),
    )


@dataclass(frozen=True)
class Job:
    episode_id: str
    model: ModelConfig
    sample_index: int
    prompt: Prompt
    trace_sha256: str
    valid_steps: frozenset[int]
    truncated_fields: tuple[dict[str, Any], ...]

    @property
    def prompt_sha256(self) -> str:
        return sha256_text(self.prompt.text)

    @property
    def cache_key(self) -> str:
        return sha256_text(
            json.dumps(
                {
                    "trace_sha256": self.trace_sha256,
                    "request": self.model.request_settings,
                    "prompt_sha256": self.prompt_sha256,
                    "sample_index": self.sample_index,
                    "schema_version": SCHEMA_VERSION,
                },
                sort_keys=True,
            )
        )


@dataclass
class Plan:
    jobs: list[Job]
    cached: dict[str, dict[str, Any]]  # cache key to stored result
    datasets: dict[str, int]
    trace_count: int
    skipped: dict[str, str]  # episode id to reason

    @property
    def pending(self) -> list[Job]:
        return [j for j in self.jobs if j.cache_key not in self.cached]


def make_plan(traces: Iterable[dict[str, Any]], config: RunConfig, cache_dir: Path) -> Plan:
    jobs: list[Job] = []
    skipped: dict[str, str] = {}
    datasets: Counter[str] = Counter()
    for trace in traces:
        episode_id = str(trace["episode_id"])
        datasets[str(trace.get("dataset_name") or "unknown")] += 1
        steps = frozenset(int(e.get("step_index", 0)) for e in trace.get("events") or [])
        if not steps:
            skipped[episode_id] = "trace has no events"
            continue
        try:
            prompt, truncated = build_prompt(
                trace,
                guide=config.guide,
                template=config.template,
                max_trace_chars=config.max_trace_chars,
            )
        except TraceTooLongError as exc:
            skipped[episode_id] = str(exc)
            continue
        trace_hash = trace_sha256(trace)
        for model in config.models:
            for sample_index in range(config.samples_per_model):
                jobs.append(
                    Job(
                        episode_id=episode_id,
                        model=model,
                        sample_index=sample_index,
                        prompt=prompt,
                        trace_sha256=trace_hash,
                        valid_steps=steps,
                        truncated_fields=tuple(truncated),
                    )
                )
    cached = {}
    for job in jobs:
        stored = read_cache(cache_dir, job.cache_key)
        if stored is not None:
            cached[job.cache_key] = stored
    return Plan(jobs, cached, dict(datasets), sum(datasets.values()), skipped)


def describe_plan(plan: Plan, config: RunConfig) -> str:
    pending = plan.pending
    lines = [
        "Pre-labeling plan",
        f"  Datasets: {', '.join(f'{k} ({v} traces)' for k, v in sorted(plan.datasets.items()))}",
        f"  Traces: {plan.trace_count} ({len(plan.skipped)} skipped)",
        f"  Traces with shortened fields: "
        f"{len({j.episode_id for j in plan.jobs if j.truncated_fields})}",
        f"  Calls: {len(pending)} to send, {len(plan.jobs) - len(pending)} already cached",
        "  Each call sends the guide, the taxonomy and one trace. That includes the outcome,",
        "  the reward and any ground truth answer in the metadata, as shown in the UI.",
    ]
    for episode_id, reason in plan.skipped.items():
        lines.append(f"  Skipped {episode_id}: {reason}")
    lines += cost_lines(
        [
            (model, [len(j.prompt.text) for j in pending if j.model == model])
            for model in config.models
        ]
    )
    lines.append("  An invalid reply is retried once, which can more than double the cost of that call.")
    return "\n".join(lines)


def _record(job: Job, stored: dict[str, Any], run_id: str, config: RunConfig) -> dict[str, Any]:
    return {
        "episode_id": job.episode_id,
        "run_id": run_id,
        "provider": job.model.provider,
        "model": job.model.model,
        "temperature": job.model.temperature,
        "effort": job.model.effort,
        "max_output_tokens": job.model.max_output_tokens,
        "sample_index": job.sample_index,
        "prompt_sha256": job.prompt_sha256,
        "guide_sha256": sha256_text(config.guide),
        "trace_sha256": job.trace_sha256,
        "config_sha256": config.sha256,
        "schema_version": SCHEMA_VERSION,
        "created_at": stored["created_at"],
        "status": stored["status"],
        "label": stored["label"],
        "errors": stored["errors"],
        "attempts": stored["attempts"],
        "stop_reason": stored["stop_reason"],
        "served_model": stored["served_model"],
        "raw_response": stored["raw_response"],
        "truncated_fields": list(job.truncated_fields),
        "input_tokens": stored["input_tokens"],
        "output_tokens": stored["output_tokens"],
    }


def _record_key(record: dict[str, Any]) -> tuple[Any, ...]:
    return (record["episode_id"], record["provider"], record["model"], record["sample_index"])


def check_output(path: Path, config: RunConfig) -> None:
    """A run file holds one configuration, because saved human labels refer to it by ID."""
    if any(r.get("config_sha256") != config.sha256 for r in load_records(path)):
        raise ConfigError(
            f"{path} was made with a different config, guide or template. Use a new output name."
        )


def execute_plan(
    plan: Plan,
    config: RunConfig,
    *,
    output: Path,
    cache_dir: Path,
    provider_factory: Callable[..., Provider] = make_label_provider,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Send the pending calls and write the run file. Return the calls that failed.

    Each reply is cached as soon as it arrives, so a stopped run loses nothing.
    """
    check_output(output, config)
    results = dict(plan.cached)
    pending = plan.pending
    # Create every client first, so a missing key stops the run before anything is sent.
    providers = {
        model: provider_factory(**model.request_settings)
        for model in config.models
        if any(j.model == model for j in pending)
    }
    failures: list[str] = []
    done = 0
    for model, provider in providers.items():
        consecutive = 0
        for job in (j for j in pending if j.model == model):
            done += 1
            name = f"{job.episode_id} {model.provider}/{model.model} sample {job.sample_index}"
            try:
                result: LabelResult = request_label(
                    provider, job.prompt, episode_id=job.episode_id, valid_steps=set(job.valid_steps)
                )
            except ProviderError as exc:
                failures.append(name)
                consecutive += 1
                log(redact_keys(f"[{done}/{len(pending)}] {name}: {exc}"))
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    log(f"Stopping {model.provider}/{model.model} after {consecutive} failures in a row.")
                    break
                continue
            consecutive = 0
            stored = {
                **asdict(result),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            write_text(cache_dir / f"{job.cache_key}.json", json.dumps(stored, ensure_ascii=False))
            results[job.cache_key] = stored
            log(f"[{done}/{len(pending)}] {name}: {result.status}")

    records = {_record_key(r): r for r in load_records(output)}
    for job in plan.jobs:
        if job.cache_key in results:
            record = _record(job, results[job.cache_key], output.stem, config)
            records[_record_key(record)] = record
    if records:
        write_text(
            output, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values())
        )
    return failures
