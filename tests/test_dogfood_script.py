"""scripts/dogfood_claude.py drives the real `claude` CLI through a real proxy: it costs money
and never runs here. What can be checked without it is that it runs nothing by default and that
the config it writes is one the core it is run against accepts. The Free core refuses
`session_mode = "per-conversation"` (llm-redact-pro's) at startup, so the script asks for that
only where llm-redact-pro is importable, and says so when it skips the compaction checks."""

import importlib.util
import types
from pathlib import Path
from typing import Any

import pytest

from llm_redact.config import ConfigError, load_config
from llm_redact.sessions import build_session_router

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "dogfood_claude.py"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("dogfood_claude_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dogfood = _load()


def test_it_runs_nothing_without_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        pytest.fail("the dogfood script started a program without LLM_REDACT_DOGFOOD=1")

    monkeypatch.delenv("LLM_REDACT_DOGFOOD", raising=False)
    monkeypatch.setattr(dogfood.subprocess, "Popen", refuse)
    monkeypatch.setattr(dogfood.subprocess, "run", refuse)
    assert dogfood.main() == 2


def test_the_free_config_is_one_the_free_core_accepts(tmp_path: Path) -> None:
    text = dogfood.config_text(
        8791, tmp_path / "vault.db", "opdeny abc123 zulu", per_conversation=False
    )
    config_file = tmp_path / "config.toml"
    config_file.write_text(text, encoding="utf-8")
    config = load_config(config_file)
    assert config.port == 8791
    assert config.vault.backend == "sqlite"
    assert config.vault.path == str((tmp_path / "vault.db").as_posix())
    assert config.vault.session_mode == "static"
    assert [entry.value for entry in config.detection.deny_strings] == ["opdeny abc123 zulu"]
    build_session_router(config.vault)  # the Free core's own check: no refusal


def test_the_per_conversation_config_is_the_one_the_free_core_refuses(tmp_path: Path) -> None:
    # Why the script asks for per-conversation sessions only with llm-redact-pro: the
    # file parses, and the Free core refuses it at startup, naming the package.
    text = dogfood.config_text(
        8791, tmp_path / "vault.db", "opdeny abc123 zulu", per_conversation=True
    )
    assert 'session_mode = "per-conversation"' in text
    config_file = tmp_path / "config.toml"
    config_file.write_text(text, encoding="utf-8")
    config = load_config(config_file)
    assert config.vault.session_mode == "per-conversation"
    with pytest.raises(ConfigError, match="requires the llm-redact-pro package"):
        build_session_router(config.vault)


@pytest.mark.parametrize("found", [True, False])
def test_per_conversation_is_asked_for_only_where_llm_redact_pro_is_importable(
    found: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def find_spec(name: str, package: str | None = None) -> object | None:
        asked.append(name)
        return object() if found else None

    monkeypatch.setattr(dogfood.importlib.util, "find_spec", find_spec)
    assert dogfood.per_conversation_available() is found
    assert "llm_redact_pro" in asked


def test_a_proxy_that_stops_early_says_why(tmp_path: Path) -> None:
    log = tmp_path / "proxy.log"
    log.write_text("starting\nserve did not start: the reason\n", encoding="utf-8")
    proc = types.SimpleNamespace(poll=lambda: 1, returncode=1)
    with pytest.raises(SystemExit) as stopped:
        dogfood.wait_for_status(8791, proc, log=log)
    message = str(stopped.value)
    assert message.startswith("proxy exited early with code 1:\n")
    assert message.endswith("starting\nserve did not start: the reason")
    # No log (or an empty one): the old message, without a dangling colon.
    for missing in (None, tmp_path / "absent.log"):
        with pytest.raises(SystemExit) as bare:
            dogfood.wait_for_status(8791, proc, log=missing)
        assert str(bare.value) == "proxy exited early with code 1"
    log.write_text("", encoding="utf-8")
    assert dogfood.log_tail(log) == ""
