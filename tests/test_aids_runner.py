from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from aids_helpers import aids, trace

from tracemark.aids import runner
from tracemark.aids.prompt import CHECK_PROMPT, PROMPT_VERSION
from tracemark.aids.runner import AidConfig, execute_plan, load_config, make_plan
from tracemark.llm.config import ConfigError, ModelConfig
from tracemark.llm.files import load_records
from tracemark.llm.providers import Completion, FakeProvider

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG = AidConfig(ModelConfig("fake", "fake-1", 100), 5000)
BAD = aids(changes=[{"step": 1, "note": "The agent made a mistake."}])


class Scripted(FakeProvider):
    """Separate replies for writing and for the second check."""

    def __init__(self, written, flagged=()):
        super().__init__([])
        self.written, self.flagged = list(written), list(flagged)

    def complete(self, prompt):
        self.prompts.append(prompt)
        queue = self.flagged if prompt.prefix == CHECK_PROMPT else self.written
        value = queue.pop(0) if queue else {"flagged": []}
        text = value if isinstance(value, str) else json.dumps(value)
        return Completion(text=text, input_tokens=1, output_tokens=1, served_model="fake-1-0101")


def _go(tmp_path, provider, *traces, **options):
    output = tmp_path / "aids" / "a.jsonl"
    cache = tmp_path / "aids" / "cache"
    plan = make_plan(traces or [trace()], CONFIG, cache, **options)
    failures = execute_plan(
        plan, CONFIG, output=output, cache_dir=cache,
        provider_factory=lambda **_: provider, log=lambda _: None,
    )
    assert failures == []
    return load_records(output)


def test_record_has_the_aids_and_their_provenance(tmp_path) -> None:
    [r] = _go(tmp_path, Scripted([aids()]))
    assert (r["episode_id"], r["status"], r["truncated_fields"]) == ("e1", "valid", [])
    assert {k: r[k] for k in aids()} == aids()
    p = r["provenance"]
    assert (p["model"], p["model_version"], p["prompt_version"], p["attempts"]) == (
        "fake-1", "fake-1-0101", PROMPT_VERSION, 1,
    )
    assert p["created_at"].endswith("+00:00")


def test_aids_are_generated_once_per_trace(tmp_path) -> None:
    provider = Scripted([aids()])
    first = _go(tmp_path, provider)
    assert len(provider.prompts) == 2
    assert _go(tmp_path, provider) == first
    assert len(provider.prompts) == 2


def test_a_changed_trace_is_generated_again(tmp_path) -> None:
    _go(tmp_path, Scripted([aids()]))
    provider = Scripted([aids()])
    _go(tmp_path, provider, trace(goal="Another goal."))
    assert len(provider.prompts) == 2


def test_banned_words_cause_a_rewrite(tmp_path) -> None:
    provider = Scripted([BAD, aids()])
    [r] = _go(tmp_path, provider)
    assert (r["status"], r["provenance"]["attempts"]) == ("valid", 2)
    assert "not allowed: mistake" in provider.prompts[1].suffix


@pytest.mark.parametrize("answer", [{"flagged": ["changes[0].note"]}, "no JSON", {"other": 1}])
def test_the_second_check_causes_a_rewrite(tmp_path, answer) -> None:
    [r] = _go(tmp_path, Scripted([aids(), aids()], [answer]))
    assert (r["status"], r["provenance"]["attempts"]) == ("valid", 2)


def test_rejected_aids_leave_no_text_in_the_record(tmp_path) -> None:
    provider = Scripted([BAD] * 3)
    [r] = _go(tmp_path, provider)
    assert (r["status"], r["segments"], r["changes"], r["links"]) == ("rejected", [], [], [])
    assert "mistake" not in json.dumps(r)
    assert len(provider.prompts) == 3
    _go(tmp_path, provider)
    assert len(provider.prompts) == 3
    [r] = _go(tmp_path, Scripted([aids()]), retry_rejected=True)
    assert r["status"] == "valid"


def test_cached_aids_must_pass_the_current_rules(tmp_path) -> None:
    _go(tmp_path, Scripted([aids()]))
    [path] = (tmp_path / "aids" / "cache").glob("*.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "aids": BAD}))
    provider = Scripted([aids()])
    _go(tmp_path, provider)
    assert len(provider.prompts) == 2


def test_a_trace_that_is_now_refused_loses_its_old_aid(tmp_path) -> None:
    assert len(_go(tmp_path, Scripted([aids()]))) == 1
    assert _go(tmp_path, Scripted([]), trace(metadata={"mistake_step": 1})) == []


def test_shortened_fields_are_listed(tmp_path) -> None:
    long = trace()
    long["events"][0]["observation"] = "word " * 5000
    [r] = _go(tmp_path, Scripted([aids()]), long)
    assert [f["field"] for f in r["truncated_fields"]] == ["events[0].observation"]


def test_fake_provider_makes_valid_aids(tmp_path) -> None:
    [r] = _go(tmp_path, FakeProvider(runner.fake_aid))
    assert r["status"] == "valid"


def test_nothing_is_sent_without_yes(tmp_path, capsys) -> None:
    spec = importlib.util.spec_from_file_location("ga", REPO_ROOT / "scripts/generate_aids.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = tmp_path / "c.json"
    config.write_text(
        json.dumps(
            {"max_trace_chars": 9000,
             "model": {"provider": "fake", "model": "f", "max_output_tokens": 9}}
        )
    )
    output = tmp_path / "aids" / "a.jsonl"
    source = str(REPO_ROOT / "examples" / "normalized.jsonl")
    args = ["--input", source, "--config", str(config), "--output", str(output)]
    assert script.main(args) == 0
    assert "Nothing was sent" in capsys.readouterr().out
    assert not output.parent.exists()
    assert script.main([*args, "--yes"]) == 0
    assert len(load_records(output)) == 2


def test_configs(tmp_path) -> None:
    pytest.importorskip("yaml")
    assert load_config(REPO_ROOT / "aids_config.example.yaml").max_trace_chars == 200000
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"max_trace_chars": 1, "api_key": "x"}))
    with pytest.raises(ConfigError, match="environment variables"):
        load_config(path)
