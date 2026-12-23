"""Model settings, config files and cost estimates."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROVIDERS = ("anthropic", "openai", "fake")

# Tokenizers differ by model. Three characters per token errs on the high side.
CHARS_PER_TOKEN = 3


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


def reject_unknown(name: str, data: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        hint = " API keys belong in environment variables." if any("key" in k for k in unknown) else ""
        raise ConfigError(f"{name}: unknown setting(s) {', '.join(unknown)}.{hint}")


def positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(f"{name} must be a whole number of at least 1.")
    return value


def _optional_number(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        raise ConfigError(f"{name} must be a number of at least 0, or null.")
    return float(value)


def parse_model(name: str, data: Any) -> ModelConfig:
    if not isinstance(data, dict):
        raise ConfigError(f"{name} must be a mapping.")
    reject_unknown(name, data, set(ModelConfig.__dataclass_fields__))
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
        max_output_tokens=positive_int(f"{name}.max_output_tokens", data.get("max_output_tokens")),
        temperature=temperature,
        effort=data.get("effort"),
        input_price_per_mtok=_optional_number(
            f"{name}.input_price_per_mtok", data.get("input_price_per_mtok")
        ),
        output_price_per_mtok=_optional_number(
            f"{name}.output_price_per_mtok", data.get("output_price_per_mtok")
        ),
    )


def read_setting_file(config_path: Path, name: str, value: Any) -> str:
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


def read_config(path: Path, *, example: str) -> dict[str, Any]:
    """Read a YAML or JSON file of settings."""
    if not path.is_file():
        raise ConfigError(f"No config file at {path}. Start from {example}.")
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
    return data


def cost_lines(calls: list[tuple[ModelConfig, list[int]]]) -> list[str]:
    """Estimated cost. Each model comes with the prompt length of every call it will get."""
    lines = []
    total, unknown_price = 0.0, False
    for model, prompt_chars in calls:
        tokens_in = sum(chars // CHARS_PER_TOKEN + 1 for chars in prompt_chars)
        tokens_out = len(prompt_chars) * model.max_output_tokens
        line = (
            f"  {model.provider}/{model.model}: {len(prompt_chars)} calls, "
            f"about {tokens_in:,} input tokens, at most {tokens_out:,} output tokens"
        )
        if model.provider == "fake" or not prompt_chars:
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
    return lines
