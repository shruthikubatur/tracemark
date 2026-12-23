"""LLM clients behind one small interface.

The SDKs are optional (`pip install -e ".[llm]"`) and are imported only when a
provider is created. API keys come only from environment variables.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Protocol

API_KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


@dataclass(frozen=True)
class Prompt:
    """`prefix` is the same for every trace in a run, so providers can cache it."""

    prefix: str
    suffix: str

    @property
    def text(self) -> str:
        return self.prefix + self.suffix


def retry_prompt(prompt: Prompt, reply: str, errors: list[str]) -> Prompt:
    problems = "\n".join(f"- {e}" for e in errors)
    return Prompt(
        prefix=prompt.prefix,
        suffix=(
            f"{prompt.suffix}\n\n# Your previous reply\n\n{reply}\n\n"
            f"# Problems with that reply\n\n{problems}\n\n"
            "Return the full corrected JSON object and nothing else."
        ),
    )


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None
    served_model: str | None = None


class ProviderError(RuntimeError):
    """An API call failed. The message never contains an API key."""


class Provider(Protocol):
    name: str

    def complete(self, prompt: Prompt) -> Completion: ...


def redact_keys(text: str) -> str:
    """Remove any API key value found in the environment from `text`."""
    for env_name in API_KEY_ENV.values():
        value = (os.environ.get(env_name) or "").strip()
        if value:
            text = text.replace(value, f"[{env_name} removed]")
    return text


def _require_key(provider: str) -> str:
    env_name = API_KEY_ENV[provider]
    key = (os.environ.get(env_name) or "").strip()
    if not key:
        raise ProviderError(f"{env_name} is not set. Set it in your shell, then run this again.")
    return key


def _missing_sdk(package: str) -> ProviderError:
    return ProviderError(f'The {package} package is not installed. Run: pip install -e ".[llm]"')


def _api_error(provider: str, exc: Exception) -> ProviderError:
    # Authentication errors can echo part of the key, so never repeat their text.
    status = getattr(exc, "status_code", None)
    detail = "" if status in (401, 403) else f": {redact_keys(str(exc))}"
    return ProviderError(f"{provider} call failed ({type(exc).__name__}, status {status}){detail}")


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, *, model: str, max_output_tokens: int, effort: str | None = None) -> None:
        key = _require_key("anthropic")
        try:
            import anthropic
        except ImportError as exc:
            raise _missing_sdk("anthropic") from exc
        self._sdk = anthropic
        self._client = anthropic.Anthropic(api_key=key)
        self._request: dict[str, Any] = {"model": model, "max_tokens": max_output_tokens}
        if effort:
            self._request["output_config"] = {"effort": effort}

    def complete(self, prompt: Prompt) -> Completion:
        content: list[dict[str, Any]] = []
        if prompt.prefix.strip():
            content.append(
                {"type": "text", "text": prompt.prefix, "cache_control": {"type": "ephemeral"}}
            )
        content.append({"type": "text", "text": prompt.suffix})
        try:
            # No server-side fallback model: a run must be labeled by the model it names.
            with self._client.messages.stream(
                messages=[{"role": "user", "content": content}], **self._request
            ) as stream:
                message = stream.get_final_message()
        except self._sdk.APIError as exc:
            raise _api_error(self.name, exc) from None
        usage = message.usage
        return Completion(
            text="".join(b.text for b in message.content if b.type == "text"),
            input_tokens=usage.input_tokens
            + (usage.cache_creation_input_tokens or 0)
            + (usage.cache_read_input_tokens or 0),
            output_tokens=usage.output_tokens,
            stop_reason=message.stop_reason,
            served_model=message.model,
        )


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        *,
        model: str,
        max_output_tokens: int,
        temperature: float | None = None,
        effort: str | None = None,
    ) -> None:
        key = _require_key("openai")
        try:
            import openai
        except ImportError as exc:
            raise _missing_sdk("openai") from exc
        self._sdk = openai
        self._client = openai.OpenAI(api_key=key)
        # store=False: do not keep trace content in the account's response history.
        self._request: dict[str, Any] = {
            "model": model,
            "max_output_tokens": max_output_tokens,
            "store": False,
        }
        if temperature is not None:
            self._request["temperature"] = temperature
        if effort:
            self._request["reasoning"] = {"effort": effort}

    def complete(self, prompt: Prompt) -> Completion:
        try:
            response = self._client.responses.create(input=prompt.text, **self._request)
        except self._sdk.APIError as exc:
            raise _api_error(self.name, exc) from None
        usage = response.usage
        incomplete = getattr(response.incomplete_details, "reason", None)
        return Completion(
            text=response.output_text,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            stop_reason=incomplete or response.status,
            served_model=response.model,
        )


class FakeProvider:
    """Returns fixed replies in order, repeating the last one. Makes no network calls."""

    name = "fake"

    def __init__(self, replies: list[str] | Callable[[Prompt], str]) -> None:
        self._replies = replies
        self.prompts: list[Prompt] = []

    def complete(self, prompt: Prompt) -> Completion:
        self.prompts.append(prompt)
        if callable(self._replies):
            text = self._replies(prompt)
        else:
            text = self._replies[min(len(self.prompts), len(self._replies)) - 1]
        return Completion(text=text, input_tokens=100, output_tokens=20, stop_reason="end_turn")


def make_provider(
    provider: str,
    *,
    model: str,
    max_output_tokens: int,
    temperature: float | None = None,
    effort: str | None = None,
    fake_reply: Callable[[Prompt], str] | None = None,
) -> Provider:
    if provider == "anthropic":
        return AnthropicProvider(model=model, max_output_tokens=max_output_tokens, effort=effort)
    if provider == "openai":
        return OpenAIProvider(
            model=model,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            effort=effort,
        )
    if provider == "fake":
        if fake_reply is None:
            raise ValueError("The fake provider needs a fake_reply.")
        return FakeProvider(fake_reply)
    raise ValueError(f"Unknown provider {provider!r}")


def extract_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None, "The reply does not contain a JSON object."
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        return None, f"The reply is not valid JSON: {exc}"
    if not isinstance(value, dict):
        return None, "The reply is not a JSON object."
    return value, None
