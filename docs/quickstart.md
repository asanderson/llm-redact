# Quickstart: redacting your first session in five minutes

llm-redact is a local proxy: your agentic tool talks to it, it swaps
private values for `«EMAIL_001»`-style tokens before anything leaves your
machine, and it swaps them back in the responses. The tool never notices.

Prefer a local browser chat? The optional [Open WebUI recipe](openwebui.md)
provides a separate Docker Compose setup and a synthetic no-key demo.
It is for one trusted local user and text chat; WebUI stores raw prompts
and restored answers. The CLI setup below does not require it.

## 1. Install

```bash
pip install llm-redact-proxy          # or: uv tool install llm-redact-proxy
# from a checkout: uv sync, then prefix the commands below with `uv run`
```

Runtime dependencies are exactly httpx, starlette, and uvicorn. Optional
extras (`[crypto]` vault encryption, `[realtime]` WebSocket APIs, NER
backends) can come later — nothing here needs them. NER (person names, and
with a PII model addresses and dates of birth) is opt-in: install a backend's
extra and, for the `hf`, `gliner` and `gliner2` backends, fetch the model once
with `llm-redact models pull` (the proxy downloads nothing on its own) — see
[detection.md](detection.md#person-name-detection-optional-ner), and
[air-gapped.md](air-gapped.md) for a host with no internet route.

## 2. Initialize

```bash
llm-redact init
```

The wizard writes `~/.config/llm-redact/config.toml` (XDG paths; on Windows,
`%LOCALAPPDATA%\llm-redact\config.toml`), picks a vault backend, and prints
the environment lines for the tools you name: `export` lines, or PowerShell
`$env:` lines on Windows.
Non-interactive: `llm-redact init --yes --tools claude --vault sqlite`.

## 3. Run something through it

The one-liner — an ephemeral proxy is started if none is running, the
tool's base-URL variable is injected, and everything is torn down when the
tool exits:

```bash
llm-redact run -- claude -p "say hi"
```

Or run the proxy long-lived and point tools at it yourself:

```bash
llm-redact serve &
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787   # Claude Code
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1   # Codex, OpenCode (the /v1 matters)
# GOOGLE_GEMINI_BASE_URL for Gemini; OLLAMA_HOST for ollama; see init's output
```

In PowerShell (7 or Windows PowerShell 5.1), run the proxy in a terminal of
its own and set the variables in the one the tool runs in; `init` prints these
lines too, with the ones that keep them for new terminals:

```powershell
# terminal 1
llm-redact serve
# terminal 2 (this session only)
$env:ANTHROPIC_BASE_URL = 'http://127.0.0.1:8787'    # Claude Code
$env:OPENAI_BASE_URL = 'http://127.0.0.1:8787/v1'    # Codex, OpenCode (the /v1 matters)
# GOOGLE_GEMINI_BASE_URL for Gemini; OLLAMA_HOST for ollama; see init's output
```

For Claude Code, a `settings.json` `env` entry for the same variable beats
both the shell's and `llm-redact run`'s, `HTTP_PROXY`/`HTTPS_PROXY` need
`NO_PROXY=127.0.0.1,localhost`, and the desktop app's Code tab cannot be
redirected this way: see [providers.md](providers.md#claude-code-check-that-it-is-routed).

For a tool whose variable llm-redact does not know:

```bash
llm-redact run --set-env MY_TOOL_BASE_URL -- my-tool ...
```

## 4. Verify it is actually protecting you

```bash
llm-redact preview --text "mail jane.doe@corp.example about AKIAIOSFODNN7EXAMPLE"
```

shows exactly what the current config would redact — entirely locally, no
proxy, no upstream. Then run `llm-redact status` (or read
`http://127.0.0.1:8787/__llm-redact/status` and `/__llm-redact/recent`)
to watch live traffic: detections and restores by type, and the recent
requests. The browser dashboard (config editor, redaction
preview) is part of llm-redact-pro.

`llm-redact lookup «EMAIL_001»` resolves a token back to its value
(locally; the mapping never leaves the machine).

Agents can verify in-tool, too:
`llm-redact plugin install claude|codex|opencode|cursor` adds
`/llm-redact:status`, `/llm-redact:recent`, and `/llm-redact:preview`
slash commands (Claude Code can instead
`/plugin marketplace add asanderson/llm-redact`); see
[plugins.md](plugins.md).

## 5. Preflight before you change anything

```bash
llm-redact doctor            # read-only diagnostics; add --json for machines
llm-redact serve --check     # serve's full startup minus the socket
llm-redact config show       # the effective config, env overrides named
```

`doctor` dry-runs the detector build, so a config that parses but would
fail serve (an unknown rule name, a bad custom-rule validator) FAILS here
— before a deploy or a reload (`kill -HUP`; `llm-redact reload` on Windows)
quietly rejects it. Run `serve --check` as the gate before every reload.

Something not behaving? [troubleshooting.md](troubleshooting.md) is keyed
by the exact error strings you will see. The full configuration surface is
in the README; production hardening lives in [deployment.md](deployment.md).

## 6. Where to go next

`llm-redact guide` prints the packaged **user guide** — the CLI, the agent
plugin commands, and the llm-redact-pro dashboard, end to end. A running
proxy also serves it at `http://127.0.0.1:8787/__llm-redact/guide`, and agents
with the plugin installed get it as `/llm-redact-guide`. Everything else
is indexed in [docs/README.md](README.md).
