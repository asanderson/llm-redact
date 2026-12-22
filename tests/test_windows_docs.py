"""The Windows and desktop-app documentation says what the code at this commit does.

The docs state that native Windows 11 is supported (the Free tier plus the agent plugins), give
the logon-task recipe `llm-redact service install` prints, key their Windows troubleshooting rows
by the messages the code emits, and caveat how Claude Code is routed. Each claim that can go
stale when the code or the repository changes is pinned here, in the direction that breaks first.
"""

import re
import tomllib
from pathlib import Path

import pytest

from llm_redact import plugin_assets, service_cli
from llm_redact.config import DetectionConfig, load_config
from llm_redact.shell_syntax import powershell_quote

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SRC = ROOT / "src" / "llm_redact"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _flat(text: str) -> str:
    """``text`` as one line of words (a sentence the docs wrap is one sentence)."""
    return " ".join(text.split())


def _section(text: str, heading: str) -> str:
    """The part of ``text`` from ``heading`` to the next heading of its level or above."""
    start = text.index(heading + "\n")
    level = len(heading) - len(heading.lstrip("#"))
    following = re.compile(rf"^#{{1,{level}}} ", re.MULTILINE)
    match = following.search(text, start + len(heading))
    return text[start : match.start() if match else len(text)]


def _slug(heading: str) -> str:
    """The anchor GitHub gives a heading: lower case, punctuation dropped, spaces to hyphens."""
    words = re.sub(r"[^\w\s-]", "", heading.strip().lstrip("#").strip().lower())
    return re.sub(r"\s", "-", words)


def _anchors(path: Path) -> set[str]:
    return {_slug(line) for line in _text(path).splitlines() if re.match(r"#{1,6} ", line)}


# --- native Windows is supported ----------------------------------------------------------

_STALE_PLATFORM_CLAIMS = re.compile(
    r"Windows\s+is\s+(?:deliberately\s+)?unsupported"
    r"|Supported\s+platforms\s+are\s+Linux\s+and\s+macOS"
    r"|Native\s+Windows\s+Python\s+serving\s+is\s+not\s+supported",
    re.IGNORECASE,
)


def _shipped_texts() -> list[Path]:
    paths = [ROOT / "README.md", ROOT / "CLAUDE.md", ROOT / "config.example.toml"]
    paths += sorted(DOCS.glob("*.md"))
    paths += [path for path in sorted(SRC.rglob("*")) if path.suffix in {".py", ".md", ".html"}]
    return paths


def test_nothing_calls_windows_unsupported() -> None:
    found = {
        str(path.relative_to(ROOT)): match.group(0)
        for path in _shipped_texts()
        if (match := _STALE_PLATFORM_CLAIMS.search(_text(path)))
    }
    assert found == {}


def test_the_classifiers_the_docs_cite_name_windows_11() -> None:
    project = tomllib.loads(_text(ROOT / "pyproject.toml"))["project"]
    assert "Operating System :: Microsoft :: Windows :: Windows 11" in project["classifiers"]
    readme = _flat(_text(ROOT / "README.md"))
    assert "on Linux, macOS or Windows 11; CI runs the test suite on all three" in readme
    assert "with the Free tier and the agent plugins in scope" in readme


def test_the_ci_jobs_the_docs_cite_exist() -> None:
    ci = _text(ROOT / ".github" / "workflows" / "ci.yml")
    contributing = _flat(_text(DOCS / "CONTRIBUTING.md"))
    for job in ("test-windows", "wheel-windows", "plugins-windows"):
        assert re.search(rf"^  {job}:$", ci, re.MULTILINE), job
        assert f"`{job}`" in contributing, job


def test_the_decision_says_the_registration_from_generated_xml_is_not_implemented() -> None:
    decision = _flat(
        _section(
            _text(DOCS / "browser-extension.md"),
            "### Windows: native Windows 11 and WSL 2, chosen by where the agents run",
        )
    )
    assert (
        "`service install` registers a per-user Task Scheduler task from generated XML" in decision
    )
    assert (
        "The registration is not: on Windows `service install` registers nothing and exits 2"
        in decision
    )
    # ... which stays true while nothing in the code generates XML or registers a task. When
    # the registration is implemented, this check and the decision's status note change together.
    code = "".join(_text(path) for path in sorted(SRC.glob("*.py")))
    assert "schtasks" not in code and "<Task " not in code


# --- the logon task ---------------------------------------------------------------------------


def _powershell_block(section: str) -> str:
    match = re.search(r"```powershell\n(.*?)\n```", section, re.DOTALL)
    assert match is not None
    return match.group(1)


def test_the_deployment_guide_carries_the_recipe_service_install_prints() -> None:
    section = _section(_text(DOCS / "deployment.md"), "### Windows: start at logon")
    placeholder = powershell_quote(service_cli.PYTHONW_PLACEHOLDER)
    assert _powershell_block(section) == "\n".join(service_cli.windows_task_lines(placeholder))


def test_the_deployment_guide_gives_the_notes_and_the_commands_that_follow() -> None:
    section = _flat(_section(_text(DOCS / "deployment.md"), "### Windows: start at logon"))
    task = f"-TaskName '{service_cli.WINDOWS_TASK_NAME}'"
    for command in (
        f"Start-ScheduledTask {task}",
        f"Get-ScheduledTaskInfo {task}",
        f"Stop-ScheduledTask {task}",
        f"Unregister-ScheduledTask {task} -Confirm:$false",
    ):
        assert command in section, command
    for fact in (
        "`pythonw.exe`, which has no console window",
        "logs by itself to `%LOCALAPPDATA%\\llm-redact\\logs\\proxy.log` (leave `--log-file` off)",
        "so two processes appear",
        "`llm-redact reload` reaches only a proxy started in the same logon session",
        "exits with status 3 (on the default 127.0.0.1 bind)",
        "is a hard stop",
        "`-Force` replaces a task already named `llm-redact`",
        "If `Register-ScheduledTask` says so, run it again from an elevated PowerShell",
    ):
        assert fact in section, fact


def test_the_service_section_has_a_windows_row_and_says_none_of_the_three_registers() -> None:
    section = _flat(
        _section(_text(DOCS / "deployment.md"), "## Service management (native installs)")
    )
    assert "On Windows none of the three registers anything and each exits 2" in section
    assert "**Task Scheduler (Windows)**" in section


# --- troubleshooting rows are keyed by what the code prints ----------------------------------

# (a fragment of a row's key as docs/troubleshooting.md quotes it, the source file that emits it)
_WINDOWS_MESSAGES = [
    ("cannot listen on", "serving.py"),
    (
        "; Windows may reserve the port for Hyper-V, WSL or Docker (netsh int ipv4 show",
        "serving.py",
    ),
    ("excludedportrange protocol=tcp), or another program holds it", "serving.py"),
    ("cannot be kept private to this account", "vault.py"),
    ("another account owns it", "winacl.py"),
    ("Windows names Everyone as its owner, as on a drive that keeps no access", "winacl.py"),
    ("Windows names no owner for it, so it cannot be kept private", "winacl.py"),
    ("its access control list did not hold (a drive that keeps none, such as", "winacl.py"),
    ("cannot keep the backup", "vault_cli.py"),
    ("cannot write", "init_cli.py"),
    ("lets in", "doctor_cli.py"),
    ("(its NTFS access control list): remove", "doctor_cli.py"),
    ("is private to your account (NTFS access control list", "doctor_cli.py"),
    ("cannot check its NTFS access control list", "doctor_cli.py"),
    ("Windows will not bind port", "doctor_cli.py"),
    ("is in use by something that does not answer", "doctor_cli.py"),
    ("open (an editor, a virus scanner or a sync client)", "config_write.py"),
    ("Windows refused to change", "config_write.py"),
    ("a program holds its files. A running proxy that", "models_cli.py"),
    ("cannot write the model folders to", "models_cli.py"),
    ("no proxy started in this logon session listens on port", "winreload.py"),
    ("cannot reach the proxy on port", "winreload.py"),
    ("another program holds the event", "winreload.py"),
    ("so llm-redact reload will not reach this", "winreload.py"),
    ("serve did not start", "cli.py"),
]


@pytest.mark.parametrize(("fragment", "source"), _WINDOWS_MESSAGES)
def test_a_windows_troubleshooting_key_is_a_message_the_code_emits(
    fragment: str, source: str
) -> None:
    rows = _flat(_text(DOCS / "troubleshooting.md"))
    assert fragment in rows or _flat(fragment) in rows, f"troubleshooting.md lacks {fragment!r}"
    assert _flat(fragment) in _flat(_text(SRC / source)), f"{source} no longer says {fragment!r}"


def test_the_reload_mentions_in_the_guides_name_both_ways_to_reload() -> None:
    quickstart = _flat(_text(DOCS / "quickstart.md"))
    assert "a reload (`kill -HUP`; `llm-redact reload` on Windows)" in quickstart
    troubleshooting = _flat(_text(DOCS / "troubleshooting.md"))
    assert "reload (`kill -HUP`; `llm-redact reload` on Windows) will apply" in troubleshooting


# --- the quickstart ----------------------------------------------------------------------------


def test_the_quickstart_gives_the_windows_config_path_and_powershell_lines() -> None:
    quickstart = _text(DOCS / "quickstart.md")
    flat = _flat(quickstart)
    assert "`%LOCALAPPDATA%\\llm-redact\\config.toml`" in flat
    block = _powershell_block(quickstart)
    assert "$env:ANTHROPIC_BASE_URL = 'http://127.0.0.1:8787'" in block
    assert "$env:OPENAI_BASE_URL = 'http://127.0.0.1:8787/v1'" in block
    assert "export " not in block and "&" not in block


# --- Claude Code routing caveats ---------------------------------------------------------------

_ROUTED = "claude-code-check-that-it-is-routed"


def test_the_caveats_have_one_home_and_the_other_docs_link_to_it() -> None:
    assert _ROUTED in _anchors(DOCS / "providers.md")
    for name in ("quickstart.md", "plugins.md"):
        assert f"providers.md#{_ROUTED}" in _text(DOCS / name), name
    readme = _text(ROOT / "README.md")
    assert f"docs/providers.md#{_ROUTED}" in readme


def test_the_caveats_say_what_the_verification_found() -> None:
    section = _flat(
        _section(_text(DOCS / "providers.md"), "### Claude Code: check that it is routed")
    )
    for fact in (
        "managed settings, where your organization deploys them, come first; then `--settings`,"
        " local, project and user settings, each of which beats the process environment",
        "was observed in December 2026 with Claude Code 2.1.353",
        "can print `routing claude via …` while the traffic goes around the proxy",
        "a key you delete is not dropped until you restart it",
        "`ANTHROPIC_BASE_URL=https://api.anthropic.com`",
        "(`CLAUDE_CODE_ENTRYPOINT=claude-desktop`)",
        "ignores every settings.json, project, local and `--settings` value of that variable",
        "https://claude.com/docs/third-party/claude-desktop/gateway",
        "which is a different way to deploy the app: read what it changes before you switch",
        "start the CLI from a fresh terminal",
        "`NO_PROXY=127.0.0.1,localhost`",
    ):
        assert fact in section, fact


def test_the_routing_table_no_longer_says_the_base_url_is_read_once() -> None:
    plugins = _flat(_text(DOCS / "plugins.md"))
    assert "read once at launch" not in plugins
    assert "(a running session reads such an edit on its next request)" in plugins


def test_the_anchors_the_windows_docs_link_to_exist() -> None:
    assert "windows-start-at-logon" in _anchors(DOCS / "deployment.md")
    for name in ("README.md", "docs/browser-extension.md"):
        assert "deployment.md#windows-start-at-logon" in _text(ROOT / name), name


# --- counts and dates ----------------------------------------------------------------------------

_NUMBER_WORDS = {9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen"}


def test_the_docs_count_the_plugin_commands_there_are() -> None:
    word = _NUMBER_WORDS[len(plugin_assets.COMMANDS)]
    assert f"{word.capitalize()} slash commands put the proxy's CLI workflows" in _flat(
        _text(ROOT / "README.md")
    )
    assert f"carry the SAME {word} commands" in _flat(_text(DOCS / "plugins.md"))
    assert len(list((ROOT / "plugins" / "llm-redact" / "commands").glob("*.md"))) == len(
        plugin_assets.COMMANDS
    )


def test_the_example_config_allowlist_is_the_default_one() -> None:
    # The file says "the values below are the defaults unless noted": its allowlist is the
    # empty default (the entry shown is a comment), as DetectionConfig has it.
    example = load_config(ROOT / "config.example.toml")
    assert example.detection.allowlist == DetectionConfig().allowlist == ()
    assert re.search(
        r'^# allowlist = \["noreply@github.com"\]$', _text(ROOT / "config.example.toml"), re.M
    )


def test_the_wheelhouse_is_described_as_starting_after_the_release_that_lacks_it() -> None:
    airgap = _flat(_text(DOCS / "air-gapped.md"))
    assert "each release after 1.13.1 attaches one ready to install" in airgap
    assert (
        "Each release after 1.13.1 attaches `llm-redact-X.Y.Z-wheelhouse-win_amd64.zip`" in airgap
    )
    assert "(1.13.1 and the releases before it have none)" in airgap
    deployment = _flat(_text(DOCS / "deployment.md"))
    assert "the wheelhouse each release after 1.13.1 attaches instead" in deployment
    assert "(1.13.1 and the releases before it have none; [air-gapped.md" in deployment
    releasing = _flat(_text(DOCS / "RELEASING.md"))
    assert "the first release made with it is the one after 1.13.1" in releasing
    assert "1.13.1 and earlier Releases have none" in releasing
    # ... which is true because the workflow that builds it is not in the 1.13.1 tree.
    assert (ROOT / ".github" / "workflows" / "wheelhouse.yml").is_file()


def test_the_perf_extra_is_said_to_leave_windows_out_from_the_release_after_1_13_1() -> None:
    project = tomllib.loads(_text(ROOT / "pyproject.toml"))["project"]
    assert any("sys_platform != 'win32'" in req for req in project["optional-dependencies"]["perf"])
    for name in ("README.md", "docs/deployment.md"):
        text = _flat(_text(ROOT / name))
        assert "from the release after 1.13.1 the extra installs nothing there" in text, name
        assert "1.13.1's `[perf]` fails to build on Windows" in text, name
    assert "1.13.1's `perf` has none, so installing it on Windows fails to build" in _text(
        DOCS / "dependencies.md"
    )
    assert "(from the release after 1.13.1; 1.13.1's `perf` has no marker)" in _text(
        DOCS / "SBOM.md"
    )
