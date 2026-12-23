"""`llm-redact service`: run the proxy at login via launchd or systemd (on Windows, a recipe).

Opt-in convenience with no magic: install writes a user-level unit file,
loads it, and prints every action plus its undo. --print-only emits the
unit text without touching anything, for people who manage units by hand.
macOS uses a LaunchAgent (not a daemon — the proxy belongs to the user's
session); Linux uses a systemd user unit. Windows registers nothing:
install prints the PowerShell that creates a per-user logon task in Task
Scheduler, for the operator to run (docs/deployment.md, "Windows: start at
logon"), and exits 2.
"""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

LAUNCHD_LABEL = "com.llm-redact"

# The Windows logon task. It starts pythonw.exe (no console window) on the
# interpreter that runs this command; -P keeps the working folder off
# sys.path. The recipe was checked in PowerShell 7 and Windows PowerShell
# 5.1 (its cmdlets and arguments; docs/deployment.md pins the same text).
WINDOWS_TASK_NAME = "llm-redact"
WINDOWS_TASK_DESCRIPTION = "llm-redact local privacy proxy"
WINDOWS_TASK_ARGUMENT = "-P -m llm_redact serve"
# What $pythonw shows when no pythonw.exe lies beside the interpreter.
PYTHONW_PLACEHOLDER = "<path to the tool venv pythonw.exe>"


def _reject_control_chars(command: list[str]) -> None:
    """Refuse to emit a unit file for a command carrying a newline or other
    control character. The only variable part is the operator's own
    LLM_REDACT_CONFIG path; a newline in it would terminate the unit-file
    line and let extra directives be injected (systemd ExecStart) — so we
    fail loudly rather than write a malformed/ambiguous unit."""
    for part in command:
        if any(ord(ch) < 0x20 for ch in part):
            raise ValueError(
                "refusing to write a service unit: the serve command contains a "
                "control character (check LLM_REDACT_CONFIG)"
            )


def _command_line() -> list[str]:
    """The absolute serve command a unit file should run.

    Prefer the installed console script (uv tool / pipx / venv on PATH);
    fall back to the current interpreter's module entry so a bare
    `pip install --user` layout works too.
    """
    binary = shutil.which("llm-redact")
    command = [binary, "serve"] if binary else [sys.executable, "-m", "llm_redact", "serve"]
    config = os.environ.get("LLM_REDACT_CONFIG")
    if config:
        command += ["--config", config]
    return command


def _launchd_plist(command: list[str]) -> str:
    _reject_control_chars(command)
    # XML-escape each argv part: a config path containing &, <, or > would
    # otherwise break the plist or inject extra elements.
    array = "\n".join(f"        <string>{_xml_escape(part)}</string>" for part in command)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{LAUNCHD_LABEL}</string>
    <key>ProgramArguments</key>
    <array>
{array}
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
</dict>
</plist>
"""


def _systemd_unit(command: list[str]) -> str:
    # Hardening: a conservative sandbox that does not break the proxy's need to
    # write the vault/audit under XDG data. ReadWritePaths use the `-` prefix so
    # a not-yet-created data dir does not fail the unit at start. Heavy NER
    # extras (torch) may need MemoryDenyWriteExecute left OFF (it already is).
    _reject_control_chars(command)
    return f"""[Unit]
Description=llm-redact privacy proxy (127.0.0.1)
After=network.target

[Service]
ExecStart={shlex.join(command)}
Restart=on-failure
RestartSec=2

# --- sandboxing (systemd.exec) ---
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=read-only
ReadWritePaths=-%h/.local/share/llm-redact -%h/.config/llm-redact -%h/.local/state
ProtectControlGroups=yes
ProtectKernelModules=yes
ProtectKernelTunables=yes
ProtectKernelLogs=yes
ProtectClock=yes
ProtectHostname=yes
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
RestrictNamespaces=yes
RestrictRealtime=yes
RestrictSUIDSGID=yes
LockPersonality=yes
CapabilityBoundingSet=
SystemCallFilter=@system-service
SystemCallErrorNumber=EPERM

[Install]
WantedBy=default.target
"""


def _unit_path() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    return Path.home() / ".config" / "systemd" / "user" / "llm-redact.service"


def _run(command: list[str]) -> int:
    """Thin wrapper so tests can observe the loader calls without a real
    launchd/systemd."""
    print(f"  $ {shlex.join(command)}")
    return subprocess.run(command, check=False).returncode


def windows_task_lines(pythonw: str) -> list[str]:
    """The PowerShell that registers the logon task: one for the signed-in
    user, in their interactive session, started at logon with no time limit
    (Task Scheduler's default is 72 hours) and started again every minute,
    up to 99 times, while it fails. ``pythonw`` is the literal ``$pythonw``
    is set to: single-quoted, as ``shell_syntax.powershell_quote`` writes it."""
    return [
        r'$me      = "$env:USERDOMAIN\$env:USERNAME"',
        f"$pythonw = {pythonw}",
        "$action    = New-ScheduledTaskAction -Execute $pythonw"
        f" -Argument '{WINDOWS_TASK_ARGUMENT}' -WorkingDirectory (Split-Path $pythonw)",
        "$trigger   = New-ScheduledTaskTrigger -AtLogOn -User $me",
        "$principal = New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive"
        " -RunLevel Limited",
        "$settings  = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries"
        " -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew"
        " -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 99"
        " -RestartInterval (New-TimeSpan -Minutes 1)",
        f"Register-ScheduledTask -TaskName '{WINDOWS_TASK_NAME}'"
        f" -Description '{WINDOWS_TASK_DESCRIPTION}' -Action $action -Trigger $trigger"
        " -Principal $principal -Settings $settings -Force",
    ]


def _windows_pythonw() -> Path | None:
    """The ``pythonw.exe`` beside the interpreter running this command (in a
    virtual environment, the environment's own: what ``uv tool install``
    makes), None when there is none."""
    if not sys.executable:
        return None
    twin = Path(sys.executable).with_name("pythonw.exe")
    return twin if twin.is_file() else None


def _print_windows_guidance() -> None:
    """What ``service install`` (and ``uninstall``, ``status``) say on
    Windows. Guidance, not automation: writing Task Scheduler state on the
    operator's machine deserves an explicit, visible command they run
    themselves (the same never-uninvited stance as plugin install's proxy
    step), so nothing is registered here. The PowerShell is ready to paste."""
    from llm_redact.log import default_log_file
    from llm_redact.shell_syntax import powershell_quote

    pythonw = _windows_pythonw()
    task = f"-TaskName '{WINDOWS_TASK_NAME}'"
    print("service units cover macOS (launchd) and Linux (systemd); nothing is registered here.")
    print("To start the proxy at logon, run this in PowerShell 7 or Windows PowerShell 5.1:")
    print()
    for line in windows_task_lines(powershell_quote(str(pythonw or PYTHONW_PLACEHOLDER))):
        print(f"  {line}")
    print()
    if pythonw is None:
        print(
            f"No pythonw.exe lies beside {sys.executable or 'this Python'}: before you run"
            " it, set $pythonw to your Python's pythonw.exe."
        )
        print()
    print("Notes:")
    print(
        f"  - pythonw.exe has no console, so serve logs by itself to {default_log_file()}"
        " (leave --log-file off)."
    )
    print(
        "  - A virtual environment's pythonw.exe starts the base interpreter's pythonw.exe,"
        " so two processes appear."
    )
    print(
        "  - Keep the task Interactive: `llm-redact reload` reaches only a proxy started in the"
        " same logon session."
    )
    print(
        "  - Stop an `llm-redact serve` running in a terminal first: with its port taken, the"
        " task's serve exits with status 3 (on the default 127.0.0.1 bind) and the task's"
        " restart settings try again every minute."
    )
    print(
        "  - Stop-ScheduledTask is a hard stop: the vault stays safe, but an answer still"
        " streaming is cut."
    )
    print(f"  - -Force replaces a task already named '{WINDOWS_TASK_NAME}'.")
    print(
        "  - If Register-ScheduledTask says Access is denied, run it again from an elevated"
        " PowerShell."
    )
    print()
    print("Afterwards:")
    print(f"  Start-ScheduledTask {task}                  # start it now, without logging off")
    print(f"  Get-ScheduledTaskInfo {task}                # its last run and result")
    print(f"  Stop-ScheduledTask {task}                   # a hard stop (see above)")
    print(f"  Unregister-ScheduledTask {task} -Confirm:$false   # remove it again")
    print("or simply run `llm-redact serve` in a terminal.")


def run_service(args: argparse.Namespace) -> int:
    if sys.platform not in ("darwin", "linux"):
        if sys.platform == "win32":
            _print_windows_guidance()
            return 2
        print(f"unsupported platform {sys.platform!r}: service units cover macOS and Linux")
        return 2

    command = _command_line()
    unit_text = _launchd_plist(command) if sys.platform == "darwin" else _systemd_unit(command)
    path = _unit_path()

    if args.service_command == "install":
        if args.print_only:
            print(f"# would write {path}:\n")
            print(unit_text)
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(unit_text, encoding="utf-8", newline="\n")
        print(f"wrote {path}")
        if sys.platform == "darwin":
            _run(["launchctl", "bootout", f"gui/{os.getuid()}", str(path)])  # idempotent reinstall
            code = _run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(path)])
            print(f"undo with: llm-redact service uninstall  (or launchctl bootout + rm {path})")
        else:
            _run(["systemctl", "--user", "daemon-reload"])
            code = _run(["systemctl", "--user", "enable", "--now", "llm-redact.service"])
            print(
                "undo with: llm-redact service uninstall"
                f"  (or systemctl --user disable + rm {path})"
            )
        return 0 if code == 0 else 1

    if args.service_command == "uninstall":
        if sys.platform == "darwin":
            _run(["launchctl", "bootout", f"gui/{os.getuid()}", str(path)])
        else:
            _run(["systemctl", "--user", "disable", "--now", "llm-redact.service"])
            _run(["systemctl", "--user", "daemon-reload"])
        if path.exists():
            path.unlink()
            print(f"removed {path}")
        else:
            print(f"nothing to remove at {path}")
        return 0

    # status
    print(f"unit file: {path} ({'present' if path.exists() else 'absent'})")
    if sys.platform == "darwin":
        _run(["launchctl", "print", f"gui/{os.getuid()}/{LAUNCHD_LABEL}"])
    else:
        _run(["systemctl", "--user", "--no-pager", "status", "llm-redact.service"])
    return 0
