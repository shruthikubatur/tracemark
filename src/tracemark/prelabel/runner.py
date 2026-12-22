"""Plan and execute a pre-labeling run. Used by scripts/prelabel_traces.py."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from tracemark.ontology import SCHEMA_VERSION
from tracemark.prelabel.parse import LabelResult, request_label
from tracemark.prelabel.prompt import (
    DEFAULT_TEMPLATE,
    TraceTooLongError,
    build_prompt,
    check_template,
    sha256_text,
    trace_sha256,
)
from tracemark.prelabel.providers import (
    Prompt,
    Provider,
    ProviderError,
    make_provider,
    redact_keys,
)

PROVIDERS = ("anthropic", "openai", "fake")

# Tokenizers differ by model. Three characters per token errs on the high side.
CHARS_PER_TOKEN = 3
MAX_CONSECUTIVE_FAILURES = 3


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model: str
    max_output_tokens: int
    temperature: float | None = None
    effort: str | None = None
    input_price_per_mtok: float | None = None
    output_price_per_mtok: float | None = None

    @property
    def request_settings(self) -> dict[str, Any]:
        """Everything that can change the reply. Prices cannot."""
        return {
            "provider": self.provider,
            "model": self.model,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "effort": self.effort,
        }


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


def _reject_unknown(name: str, data: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        hint = " API keys belong in environment variables." if any("key" in k for k in unknown) else ""
        raise ConfigError(f"{name}: unknown setting(s) {', '.join(unknown)}.{hint}")


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(f"{name} must be a whole number of at least 1.")
    return value


def _optional_number(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        raise ConfigError(f"{name} must be a number of at least 0, or null.")
    return float(value)


def _parse_model(i: int, data: Any) -> ModelConfig:
    name = f"models[{i}]"
    if not isinstance(data, dict):
        raise ConfigError(f"{name} must be a mapping.")
    _reject_unknown(name, data, set(ModelConfig.__dataclass_fields__))
    if data.get("provider") not in PROVIDERS:
        raise ConfigError(f"{name}.provider must be one of: {', '.join(PROVIDERS)}.")
    if not isinstance(data.get("model"), str) or not data["model"].strip():
        raise ConfigError(f"{name}.model is required.")
    temperature = _optional_number(f"{name}.temperature", data.get("temperature"))
    if data["provider"] == "anthropic" and temperature is not None:
        raise ConfigError(
            f"{name}: the current Anthropic API rejects temperature. Set it to null."
        )
    return ModelConfig(
        provider=data["provider"],
        model=data["model"].strip(),
        max_output_tokens=_positive_int(f"{name}.max_output_tokens", data.get("max_output_tokens")),
        temperature=temperature,
        effort=data.get("effort"),
        input_price_per_mtok=_optional_number(
            f"{name}.input_price_per_mtok", data.get("input_price_per_mtok")
        ),
        output_price_per_mtok=_optional_number(
            f"{name}.output_price_per_mtok", data.get("output_price_per_mtok")
        ),
    )


def _read_setting_file(config_path: Path, name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} is required. Point it at a text file.")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    if not path.is_file():
        raise ConfigError(f"{name}: no file at {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ConfigError(f"{name}: {path} is empty.")
    return text


def load_config(path: Path) -> RunConfig:
    """Read a YAML or JSON config. Relative paths in it start at the config's folder."""
    if not path.is_file():
        raise ConfigError(f"No config file at {path}. Start from prelabel_config.example.yaml.")
    text = path.read_text(encoding="utf-8")
    try:
        if path.suffix == ".json":
            data = json.loads(text)
        else:
            try:
                import yaml
            except ImportError as exc:
                raise ConfigError(
                    'YAML configs need PyYAML. Run: pip install -e ".[llm]"'
                ) from exc
            try:
                data = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain settings.")
    _reject_unknown(
        "config",
        data,
        {"models", "guide_path", "prompt_template_path", "samples_per_model", "max_trace_chars"},
    )
    if not isinstance(data.get("models"), list) or not data["models"]:
        raise ConfigError("models must list at least one model.")
    models = tuple(_parse_model(i, m) for i, m in enumerate(data["models"]))
    names = [(m.provider, m.model) for m in models]
    if len(set(names)) != len(names):
        raise ConfigError("Each provider and model pair may appear only once.")

    template = DEFAULT_TEMPLATE
    if data.get("prompt_template_path"):
        template = _read_setting_file(path, "prompt_template_path", data["prompt_template_path"])
    try:
        check_template(template)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return RunConfig(
        models=models,
        guide=_read_setting_file(path, "guide_path", data.get("guide_path")),
        template=template,
        max_trace_chars=_positive_int("max_trace_chars", data.get("max_trace_chars")),
        samples_per_model=_positive_int("samples_per_model", data.get("samples_per_model", 1)),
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


def _read_cache(cache_dir: Path, key: str) -> dict[str, Any] | None:
    try:
        return json.loads((cache_dir / f"{key}.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_text(path: Path, text: str) -> None:
    """Write through a temporary file. Every file a run creates goes through here."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(redact_keys(text), encoding="utf-8")
    tmp.replace(path)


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
        stored = _read_cache(cache_dir, job.cache_key)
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
    total, unknown_price = 0.0, False
    for model in config.models:
        jobs = [j for j in pending if j.model == model]
        tokens_in = sum(len(j.prompt.text) // CHARS_PER_TOKEN + 1 for j in jobs)
        tokens_out = len(jobs) * model.max_output_tokens
        line = (
            f"  {model.provider}/{model.model}: {len(jobs)} calls, about {tokens_in:,} input tokens, "
            f"at most {tokens_out:,} output tokens"
        )
        if model.provider == "fake" or not jobs:
            lines.append(f"{line}, $0.00")
        elif model.input_price_per_mtok is None or model.output_price_per_mtok is None:
            unknown_price = True
            lines.append(f"{line}, cost unknown (add prices to the config)")
        else:
            cost = (
                tokens_in * model.input_price_per_mtok + tokens_out * model.output_price_per_mtok
            ) / 1_000_000
            total += cost
            lines.append(f"{line}, about ${cost:,.2f}")
    lines.append(
        f"  Estimated cost: ${total:,.2f}"
        + (" plus the models with unknown prices" if unknown_price else "")
    )
    lines.append("  This is a rough estimate. It counts characters and assumes full-length replies.")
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


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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
    provider_factory: Callable[..., Provider] = make_provider,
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
            _write_text(cache_dir / f"{job.cache_key}.json", json.dumps(stored, ensure_ascii=False))
            results[job.cache_key] = stored
            log(f"[{done}/{len(pending)}] {name}: {result.status}")

    records = {_record_key(r): r for r in load_records(output)}
    for job in plan.jobs:
        if job.cache_key in results:
            record = _record(job, results[job.cache_key], output.stem, config)
            records[_record_key(record)] = record
    if records:
        _write_text(
            output, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values())
        )
    return failures
