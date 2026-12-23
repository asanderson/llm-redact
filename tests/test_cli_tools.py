"""init / service / completions subcommands (no real launchd/systemd)."""

import argparse
import sys
from pathlib import Path

import pytest

from llm_redact import service_cli
from llm_redact.cli import build_parser
from llm_redact.completions import COMMANDS, script_for
from llm_redact.config import load_config
from llm_redact.init_cli import run_init

# ---- init ----


def _init_args(**overrides) -> argparse.Namespace:
    defaults = dict(tools=None, vault=None, encryption=None, port=None, yes=True, force=False)
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


@pytest.fixture
def xdg_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("LLM_REDACT_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    return tmp_path / "xdg" / "llm-redact" / "config.toml"


def test_init_noninteractive_defaults(
    xdg_home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")  # the export lines (Windows: test_shell_syntax)
    assert run_init(_init_args()) == 0
    config = load_config(xdg_home)
    assert config.port == 8787
    # 3.3: sqlite is the non-interactive default — it is Free (since 3.2) and
    # the memory backend made restarts silently unrestorable for old tokens.
    assert config.vault.backend == "sqlite"
    assert config.vault.encryption == "none"
    out = capsys.readouterr().out
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:8787" in out
    assert "llm-redact serve" in out


def test_init_flags(
    xdg_home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")  # the export lines (Windows: test_shell_syntax)
    args = _init_args(tools="codex,gemini", vault="sqlite", encryption="fernet", port=9000)
    assert run_init(args) == 0
    config = load_config(xdg_home)
    assert config.port == 9000
    assert config.vault.backend == "sqlite"
    assert config.vault.encryption == "fernet"
    out = capsys.readouterr().out
    assert "OPENAI_BASE_URL=http://127.0.0.1:9000/v1 " in out  # OpenAI SDKs need the /v1
    assert "GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:9000" in out
    assert "ANTHROPIC_BASE_URL" not in out
    assert "gen-key" in out


def test_init_refuses_overwrite_without_force(
    xdg_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_init(_init_args()) == 0
    assert run_init(_init_args(port=9999)) == 1
    assert load_config(xdg_home).port == 8787  # untouched
    assert run_init(_init_args(port=9999, force=True)) == 0
    assert load_config(xdg_home).port == 9999
    assert xdg_home.with_name("config.toml.bak").exists()


def test_init_rejects_bad_combos(xdg_home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run_init(_init_args(tools="notepad")) == 2
    assert not xdg_home.exists()


def test_init_accepts_encrypted_memory_vault(xdg_home: Path) -> None:
    # fernet applies to BOTH backends since the encrypted in-memory vault
    # landed (ciphertext in RAM); init must not reject the combination.
    assert run_init(_init_args(vault="memory", encryption="fernet")) == 0
    config = load_config(xdg_home)
    assert config.vault.backend == "memory"
    assert config.vault.encryption == "fernet"


# ---- service ----


def _service_args(command: str, print_only: bool = False) -> argparse.Namespace:
    return argparse.Namespace(service_command=command, print_only=print_only)


@pytest.fixture
def fake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="service units are launchd/systemd; win32 prints the logon task recipe (tests below)",
)
def test_service_print_only_changes_nothing(
    fake_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert service_cli.run_service(_service_args("install", print_only=True)) == 0
    out = capsys.readouterr().out
    assert "llm_redact" in out or "llm-redact" in out
    assert "serve" in out
    assert not list(fake_home.rglob("*.service")) and not list(fake_home.rglob("*.plist"))


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="service units are launchd/systemd; win32 prints the logon task recipe (tests below)",
)
def test_service_install_uninstall_roundtrip(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(service_cli, "_run", lambda cmd: calls.append(cmd) or 0)

    assert service_cli.run_service(_service_args("install")) == 0
    unit = service_cli._unit_path()
    assert unit.exists()
    unit_text = unit.read_text()
    assert "serve" in unit_text
    if sys.platform != "darwin":
        # Linux systemd unit carries the sandboxing directives.
        for directive in ("NoNewPrivileges=yes", "ProtectSystem=strict", "CapabilityBoundingSet="):
            assert directive in unit_text, f"systemd unit missing {directive}"
    assert calls  # the loader was invoked

    calls.clear()
    assert service_cli.run_service(_service_args("status")) == 0
    assert calls

    calls.clear()
    assert service_cli.run_service(_service_args("uninstall")) == 0
    assert not unit.exists()
    assert calls


def test_service_config_env_propagated(fake_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_REDACT_CONFIG", "/etc/custom/config.toml")
    command = service_cli._command_line()
    assert command[-2:] == ["--config", "/etc/custom/config.toml"]


def test_launchd_plist_escapes_xml_metacharacters() -> None:
    # Security review 3.1.1: a config path with &/</> must be XML-escaped so
    # it can't break the plist or inject extra elements.
    plist = service_cli._launchd_plist(["llm-redact", "serve", "--config", "/a & b/<x>.toml"])
    assert "/a & b/<x>.toml" not in plist
    assert "&amp;" in plist and "&lt;x&gt;" in plist


def test_service_unit_rejects_control_chars_in_command() -> None:
    # A newline in the command would terminate the unit-file line and could
    # inject directives; both builders must refuse it.
    with pytest.raises(ValueError, match="control character"):
        service_cli._launchd_plist(["llm-redact", "serve", "--config", "/x\n.toml"])
    with pytest.raises(ValueError, match="control character"):
        service_cli._systemd_unit(["llm-redact", "serve", "--config", "/x\n.toml"])


# ---- completions ----


def test_completions_cover_the_real_parser() -> None:
    parser = build_parser()
    subparsers = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    real = set(subparsers.choices)
    assert set(COMMANDS) == real, "completions.COMMANDS drifted from the argparse parser"
    for name, sub in subparsers.choices.items():
        real_opts = {
            opt
            for action in sub._actions
            for opt in action.option_strings
            if opt.startswith("--") and opt != "--help"
        }
        declared_subs, declared_opts = COMMANDS[name]
        nested = [a for a in sub._actions if isinstance(a, argparse._SubParsersAction)]
        real_subs = set(nested[0].choices) if nested else set()
        # Nested subcommand options (sessions list/prune etc.) are folded
        # into the parent's option list for completion purposes.
        for nested_sub in nested[0].choices.values() if nested else ():
            real_opts |= {
                opt
                for action in nested_sub._actions
                for opt in action.option_strings
                if opt.startswith("--") and opt != "--help"
            }
        positional_choices = {
            str(c)
            for action in sub._actions
            for c in (action.choices or ())
            if not action.option_strings and not isinstance(action, argparse._SubParsersAction)
        }
        assert set(declared_subs) == real_subs | positional_choices, name
        assert set(declared_opts) == real_opts, name


def test_completion_scripts_render() -> None:
    bash = script_for("bash")
    zsh = script_for("zsh")
    fish = script_for("fish")
    assert "complete -F _llm_redact llm-redact" in bash
    assert "#compdef llm-redact" in zsh
    assert "complete -c llm-redact" in fish
    for name in COMMANDS:
        assert name in bash and name in zsh and name in fish
    # Every flag reaches fish too (bash/zsh embed them via the case block).
    assert "-l check" in fish and "-l set-env" in fish
    powershell = script_for("powershell")
    assert "Register-ArgumentCompleter -Native -CommandName 'llm-redact', 'llm-redact.exe'" in (
        powershell
    )
    for name, (subs, opts) in COMMANDS.items():
        assert f"'{name}' = @(" in powershell
        assert all(f"'{word}'" in powershell for word in (*subs, *opts))
    with pytest.raises(ValueError):
        script_for("tcsh")


@pytest.mark.parametrize("shell", ["pwsh", "powershell"])
def test_powershell_completes_commands_and_their_flags(shell: str, tmp_path: Path) -> None:
    # PowerShell 7 everywhere it is installed (GitHub's runners have it), and
    # Windows PowerShell 5.1 on Windows: the completer is asked as the shell
    # asks it on Tab, for a llm-redact found on PATH.
    import os
    import shutil
    import subprocess
    import sys

    program = shutil.which(shell)
    if program is None:
        pytest.skip(f"no {shell}")
    script = tmp_path / "llm-redact.ps1"
    script.write_text(script_for("powershell"), encoding="utf-8", newline="\n")
    found = tmp_path / "bin"
    found.mkdir()
    if sys.platform == "win32":
        (found / "llm-redact.cmd").write_text("@echo off\r\n", encoding="utf-8", newline="")
    else:
        (found / "llm-redact").write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
        (found / "llm-redact").chmod(0o755)

    def completions(line: str) -> list[str]:
        command = (
            f"Get-Content -Raw -LiteralPath '{script}' | Invoke-Expression;"
            f" $found = TabExpansion2 -inputScript '{line}' -cursorColumn {len(line)};"
            " [Console]::Out.Write((@($found.CompletionMatches | ForEach-Object"
            " { $_.CompletionText }) -join ','))"
        )
        env = {**os.environ, "PATH": f"{found}{os.pathsep}{os.environ.get('PATH', '')}"}
        done = subprocess.run(
            [program, "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            timeout=120,
            check=True,
            env=env,
        )
        return done.stdout.decode("utf-8").split(",")

    assert completions("llm-redact se") == ["serve", "service", "sessions"]
    assert completions("llm-redact serve --c") == ["--check", "--config"]
    assert completions("llm-redact completions ") == ["bash", "fish", "powershell", "zsh"]


# The recipe the Windows logon task is registered with, verbatim as it was tested in PowerShell 7
# and Windows PowerShell 5.1: every line parsed and its cmdlets built the objects, with no task
# registered. {pythonw} is the one line that varies with the machine.
_WINDOWS_RECIPE = r"""$me      = "$env:USERDOMAIN\$env:USERNAME"
$pythonw = {pythonw}
$action    = New-ScheduledTaskAction -Execute $pythonw -Argument '-P -m llm_redact serve' -WorkingDirectory (Split-Path $pythonw)
$trigger   = New-ScheduledTaskTrigger -AtLogOn -User $me
$principal = New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive -RunLevel Limited
$settings  = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 99 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName 'llm-redact' -Description 'llm-redact local privacy proxy' -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force"""  # noqa: E501 — the tested recipe, verbatim


def _windows_recipe(pythonw: str) -> str:
    return _WINDOWS_RECIPE.replace("{pythonw}", pythonw)


def _on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, executable: str, *, pythonw: bool = True
) -> Path:
    """Run as the interpreter at ``tmp_path/executable`` on Windows (with the
    ``pythonw.exe`` beside it, unless told not), whose files live in
    ``tmp_path/local``: nothing may be started, registered or written."""
    monkeypatch.setattr(sys, "platform", "win32")
    interpreter = tmp_path / executable
    interpreter.parent.mkdir(parents=True, exist_ok=True)
    interpreter.touch()
    if pythonw:
        interpreter.with_name("pythonw.exe").touch()
    monkeypatch.setattr(sys, "executable", str(interpreter))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)

    def refuse(*args: object, **kwargs: object) -> None:
        pytest.fail("service install on Windows ran a program")

    monkeypatch.setattr(service_cli.subprocess, "run", refuse)
    monkeypatch.setattr(service_cli, "_run", refuse)
    return interpreter


def test_service_windows_prints_the_logon_task_recipe_and_registers_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    interpreter = _on_windows(tmp_path, monkeypatch, "venv/Scripts/python.exe")
    before = sorted(tmp_path.rglob("*"))
    args = argparse.Namespace(service_command="install", print_only=False)
    assert service_cli.run_service(args) == 2  # nothing is written or registered: guidance only
    out = capsys.readouterr().out
    # The tested recipe, with $pythonw the pythonw.exe beside the interpreter.
    pythonw = interpreter.with_name("pythonw.exe")
    recipe = _windows_recipe(f"'{pythonw}'")
    assert "\n".join(f"  {line}" for line in recipe.splitlines()) in out
    assert "schtasks" not in out
    assert "launchd" in out and "systemd" in out
    # What to know before pasting it, and how to start, stop and remove the task.
    log = tmp_path / "local" / "llm-redact" / "logs" / "proxy.log"
    assert f"serve logs by itself to {log} (leave --log-file off)" in out
    assert "so two processes appear" in out
    assert "Keep the task Interactive: `llm-redact reload` reaches only a proxy started" in out
    assert "with its port taken, the task's serve exits with status 3 (on the default" in out
    assert "Stop-ScheduledTask is a hard stop: the vault stays safe" in out
    assert "-Force replaces a task already named 'llm-redact'" in out
    assert "Access is denied, run it again from an elevated PowerShell" in out
    assert "Start-ScheduledTask -TaskName 'llm-redact'" in out
    assert "Unregister-ScheduledTask -TaskName 'llm-redact' -Confirm:$false" in out
    assert "No pythonw.exe" not in out
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("command", ["install", "uninstall", "status"])
@pytest.mark.parametrize("print_only", [False, True])
def test_service_windows_says_the_same_for_every_subcommand(
    command: str,
    print_only: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _on_windows(tmp_path, monkeypatch, "python.exe")
    args = argparse.Namespace(service_command=command, print_only=print_only)
    assert service_cli.run_service(args) == 2
    assert "Register-ScheduledTask -TaskName 'llm-redact'" in capsys.readouterr().out


def test_service_windows_quotes_a_path_for_powershell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # In a PowerShell single-quoted string an apostrophe is written twice.
    interpreter = _on_windows(tmp_path, monkeypatch, "O'Brien/Scripts/python.exe")
    assert service_cli.run_service(_service_args("install")) == 2
    shown = str(interpreter.with_name("pythonw.exe")).replace("'", "''")
    assert f"  $pythonw = '{shown}'\n" in capsys.readouterr().out


@pytest.mark.parametrize("executable", ["Scripts/python.exe", ""])
def test_service_windows_without_a_pythonw_says_to_set_one(
    executable: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # No pythonw.exe beside the interpreter (or no interpreter path at all):
    # the recipe keeps its placeholder and says it must be replaced.
    _on_windows(tmp_path, monkeypatch, executable or "x/python.exe", pythonw=False)
    if not executable:
        monkeypatch.setattr(sys, "executable", "")
    assert service_cli.run_service(_service_args("install")) == 2
    out = capsys.readouterr().out
    assert f"  $pythonw = '{service_cli.PYTHONW_PLACEHOLDER}'\n" in out
    where = "this Python" if not executable else str(tmp_path / executable)
    assert f"No pythonw.exe lies beside {where}: before you run it, set $pythonw" in out


def test_the_windows_recipe_is_the_tested_one() -> None:
    from llm_redact.shell_syntax import powershell_quote

    placeholder = powershell_quote(service_cli.PYTHONW_PLACEHOLDER)
    assert placeholder == "'<path to the tool venv pythonw.exe>'"
    assert "\n".join(service_cli.windows_task_lines(placeholder)) == _windows_recipe(placeholder)
