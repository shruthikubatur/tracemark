from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from prelabel_helpers import reply, step_label

from tracemark.prelabel import runner
from tracemark.llm.providers import FakeProvider, ProviderError, make_provider

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = REPO_ROOT / "examples" / "normalized.jsonl"
KEY = "sk-test-do-not-write-me-123456"

spec = importlib.util.spec_from_file_location(
    "prelabel_traces", REPO_ROOT / "scripts" / "prelabel_traces.py"
)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A config for one Anthropic model whose client is replaced by a fake."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("OPENAI_API_KEY", KEY + "-openai")
    provider = FakeProvider(runner.fake_label)
    created = []

    def factory(**settings):
        created.append(settings)
        return provider

    monkeypatch.setitem(runner.execute_plan.__kwdefaults__, "provider_factory", factory)
    (tmp_path / "guide.md").write_text("Label the first mistake.")
    config = {
        "guide_path": "guide.md",
        "max_trace_chars": 5000,
        "models": [
            {
                "provider": "anthropic",
                "model": "test-model",
                "temperature": None,
                "max_output_tokens": 1000,
                "input_price_per_mtok": 1000,
                "output_price_per_mtok": 1000,
            }
        ],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    output = tmp_path / "prelabels" / "run_001.jsonl"
    args = ["--input", str(EXAMPLES), "--config", str(config_path), "--output", str(output)]

    class Workspace:
        pass

    ws = Workspace()
    ws.provider, ws.created, ws.config, ws.config_path = provider, created, config, config_path
    ws.output, ws.args, ws.root = output, args, tmp_path
    return ws


def test_nothing_is_sent_without_yes(workspace, capsys) -> None:
    assert script.main(workspace.args) == 0
    out = capsys.readouterr().out
    assert "example (2 traces)" in out
    assert "2 to send" in out
    assert "Estimated cost: $" in out
    assert "Nothing was sent" in out
    assert workspace.created == []
    assert not workspace.output.exists()


def test_run_writes_records_and_reruns_from_cache(workspace, monkeypatch) -> None:
    assert script.main([*workspace.args, "--yes"]) == 0
    records = runner.load_records(workspace.output)
    assert [r["episode_id"] for r in records] == ["example-001", "example-002"]
    assert {r["status"] for r in records} == {"valid"}
    assert {r["run_id"] for r in records} == {"run_001"}
    assert records[0]["temperature"] is None
    assert (records[0]["input_tokens"], records[0]["output_tokens"]) == (100, 20)
    assert len(workspace.provider.prompts) == 2

    before = workspace.output.read_text()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert script.main([*workspace.args, "--yes"]) == 0
    assert len(workspace.provider.prompts) == 2
    assert workspace.output.read_text() == before


def test_limit_then_full_run_only_sends_the_rest(workspace) -> None:
    script.main([*workspace.args, "--limit", "1", "--yes"])
    assert len(runner.load_records(workspace.output)) == 1
    script.main([*workspace.args, "--yes"])
    assert len(runner.load_records(workspace.output)) == 2
    assert len(workspace.provider.prompts) == 2


def test_no_written_file_contains_the_api_key(workspace, capsys) -> None:
    """Even a model that echoes the key back cannot get it into a file."""
    leaky = reply(step_label(0, "Boundary", "temporal", explanation=f"key {KEY}"))
    workspace.provider._replies = [leaky, f"not json {KEY}-openai"]
    assert script.main([*workspace.args, "--yes"]) == 0
    files = [p for p in workspace.root.rglob("*") if p.is_file()]
    assert workspace.output in files and len(files) >= 5
    assert all(KEY not in p.read_text() for p in files)
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err


def test_invalid_output_is_stored_with_its_raw_text(workspace) -> None:
    workspace.provider._replies = ["nope"]
    script.main([*workspace.args, "--limit", "1", "--yes"])
    [record] = runner.load_records(workspace.output)
    assert (record["status"], record["label"], record["raw_response"]) == ("invalid", None, "nope")


def test_failed_call_is_reported_and_retried_next_time(workspace, capsys) -> None:
    real, calls = workspace.provider.complete, []

    def flaky(prompt):
        calls.append(1)
        if len(calls) == 1:
            raise ProviderError("boom")
        return real(prompt)

    workspace.provider.complete = flaky
    assert script.main([*workspace.args, "--yes"]) == 1
    assert "boom" in capsys.readouterr().out
    assert len(runner.load_records(workspace.output)) == 1
    assert script.main([*workspace.args, "--yes"]) == 0
    assert len(runner.load_records(workspace.output)) == 2


def test_run_file_cannot_mix_configurations(workspace, capsys) -> None:
    script.main([*workspace.args, "--yes"])
    (workspace.root / "guide.md").write_text("A different guide.")
    assert script.main([*workspace.args, "--yes"]) == 1
    assert "Use a new output name" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"api_key": "x"}, "environment variables"),
        ({"guide_path": None}, "guide_path is required"),
        ({"max_trace_chars": 0}, "max_trace_chars"),
        ({"models": []}, "at least one model"),
        (
            {"models": [{"provider": "anthropic", "model": "m", "max_output_tokens": 9, "temperature": 0}]},
            "rejects temperature",
        ),
    ],
)
def test_bad_configs_are_rejected(workspace, change, message) -> None:
    workspace.config_path.write_text(json.dumps({**workspace.config, **change}))
    with pytest.raises(runner.ConfigError, match=message):
        runner.load_config(workspace.config_path)


def test_example_config_loads(tmp_path) -> None:
    pytest.importorskip("yaml")
    path = tmp_path / "prelabel_config.yaml"
    path.write_text((REPO_ROOT / "prelabel_config.example.yaml").read_text())
    (tmp_path / "my_labeling_guide.md").write_text("Guide.")
    assert runner.load_config(path).models[0].provider == "anthropic"


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_missing_key_or_sdk_gives_a_clear_error(provider, monkeypatch) -> None:
    env_name = f"{provider.upper()}_API_KEY"
    monkeypatch.delenv(env_name, raising=False)
    with pytest.raises(ProviderError, match=env_name):
        make_provider(provider, model="m", max_output_tokens=10)
    monkeypatch.setenv(env_name, KEY)
    monkeypatch.setitem(sys.modules, provider, None)
    with pytest.raises(ProviderError, match="not installed"):
        make_provider(provider, model="m", max_output_tokens=10)
