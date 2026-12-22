# llm-redact user guide

llm-redact is a local proxy that sits between your agentic tools (Claude
Code, Codex, Cursor, OpenCode, and anything else that speaks a provider
API) and the LLM providers. On the way out it replaces private values —
emails, keys, national IDs, custom patterns — with placeholder tokens like
`«EMAIL_001»`; on the way back it restores the real values. The mapping
lives in a local vault; the provider only ever sees placeholders.

This guide covers the **command line** and the **agent plugin
commands**, which are part of the free core, and the **web dashboard**
(with its config editor and redaction preview), which is part of the
separately installed llm-redact-pro package. The deeper design documents
live in the repository's `docs/` directory. The optional Open WebUI
text-chat recipe has its own section below.

## Quick start

- `llm-redact init` — interactive setup: writes a starter config and
  prints the environment exports for your tools.
- `llm-redact run -- claude` — run a tool through the proxy (reuses a
  running proxy, or starts an ephemeral one for the command's lifetime).
- `llm-redact serve` — run the proxy in the foreground.
- `llm-redact service install` — run it at login (launchd/systemd; on
  Windows it registers nothing and prints the PowerShell for a Task
  Scheduler logon task, for you to run).
- `llm-redact doctor` — read-only diagnostics: config, extras,
  permissions, ports, and every coverage opt-out.
- `llm-redact status` — the running proxy's counters and coverage
  posture (the JSON behind it is `GET /__llm-redact/status`; Prometheus
  metrics are at `/__llm-redact/metrics`).
- `llm-redact preview` — run text through the configured detectors
  locally and see what would be redacted, warned on, or blocked.

Already running a proxy elsewhere (a team server, another machine)?
Point everything at it with `LLM_REDACT_PROXY_URL` — `run`, `status`, and
the plugin commands all honor it, and
`llm-redact plugin install <tool> --proxy-url URL` sets it up for you.
Plain http is loopback-only; a remote proxy must be https.

## Optional Open WebUI text chat

A separate Docker Compose recipe provides Open WebUI for one trusted local
user's text chat. It is opt-in and does not require llm-redact-pro. See
`docs/openwebui.md` in the repository for the synthetic no-key demo,
provider setup, topology and backend/browser verification commands.

The browser reaches a fixed loopback Caddy frontend; WebUI's internal-only
backend sends model discovery and JSON/SSE chat to the proxy at
`http://proxy:8787/v1`. Browser direct connections and extra integrations
stay disabled. WebUI holds the provider key, raw prompts and restored
answers; its history and backups are sensitive, as is the local vault.
All chats use one static proxy namespace. WebUI account login supplies no
proxy user isolation, and WebUI is separate from the Pro ops dashboard.
Run the synthetic acceptance checks on your machine before adding a real
provider key; CI fixture coverage does not validate your host or account.

## The web dashboard (llm-redact-pro)

The browser dashboard (config editor, redaction preview) is part of
llm-redact-pro. With it installed and a Pro license key, open
`http://127.0.0.1:8787/__llm-redact/` (your host/port may differ).
Without it, that URL answers a short JSON error naming the package and
pointing at the free surfaces: `llm-redact status`,
`/__llm-redact/status`, `/__llm-redact/metrics`, and
`llm-redact preview`. Everything on the page is served by the proxy
itself — self-contained, no external resources, no data leaves your
machine.

A sidebar switches between views (each deep-linkable, e.g.
`/__llm-redact/#config`); the top bar shows whether the live feed is
connected.

- **Overview** — the protection-posture banner (green when every
  enabled rule redacts; an amber list of every coverage opt-out
  otherwise), counters for values redacted, restored, warned (and
  forwarded) and blocked, detections by placeholder type, the runtime
  panel (version, uptime, vault, session mode, license tier — license
  warnings such as an invalid key or expiry grace appear loudly, never
  silently), and each provider's upstream with its state and upstream
  errors.
- **Traffic** — the last 200 requests (path, provider, status,
  duration, detection counts — never values), updated live over a
  server-sent event stream, with a text filter and provider / kind
  picklists. This works without the audit log.
- **Vault sessions** — vault sessions with entry counts and idle times;
  whole idle sessions can be pruned from here (sqlite backend). The
  active session is never pruned.
- **Named users** (Pro+) — invite teammates by email, see seat usage
  against the license cap, revoke access. Named users, per-user keys and
  the `llm-redact users` command all come with llm-redact-pro; its own
  guide covers them.
- **Redaction preview** — paste text and see exactly what the live
  detector set would redact, without sending anything upstream or
  writing anything to the vault. Warn-mode matches are shown unmasked,
  because that is honestly what would be forwarded.
- **Configuration** — the config editor (below), with picklists and
  type-ahead: a searchable, filterable rule grid with per-rule mode
  picklists, a language picker, placeholder-type suggestions, NER
  backend chips and entity suggestions, and a save bar that tracks
  unsaved changes.
- **System** — the restart-required settings and the local endpoints.
- **Routing** — whether rule-based upstream routing is enabled and,
  when it is, one row per upstream: protocol, credential mode (never
  the key itself), state (healthy, in cooldown, or budget exhausted),
  and spend against its monthly budget.

## The config editor (llm-redact-pro)

The dashboard's Configuration view edits the proxy's TOML config file
with guardrails:

- It always merges over **file truth** — environment-variable overrides
  are never baked into the file.
- Every submit is validated by a full parse AND a dry-run detector
  build before anything is written; a rejected edit changes nothing.
- The write is atomic, keeps one `.bak`, and hot-applies without a
  restart. Comments in the file are not preserved.
- Sections that cannot hot-apply (host/port, vault, audit, TLS, log,
  OTel, users, email) are shown read-only; change those in the file and
  restart (a reload keeps their running values). A file edit to the
  other sections applies on a reload: SIGHUP on macOS/Linux, or
  `llm-redact reload` on Windows, where SIGHUP does not exist.
- The routing sections (`[upstreams]`, `[routing]`, `[prices]`) are
  file-only: the editor preserves them untouched and refuses an edit
  that names them. Edit the file, run `llm-redact serve --check`, and
  reload (SIGHUP, or `llm-redact reload` on Windows) — they hot-apply
  without a restart.

The free-core equivalents: `llm-redact config show` prints the
effective config; `llm-redact serve --check` runs the full startup build
without binding a socket — the deploy gate; edit the file and reload
to apply (SIGHUP, or `llm-redact reload` on Windows); and the
**config-edit** plugin command walks that same flow with guardrails.

## Agent plugin commands

`llm-redact plugin install claude|codex|opencode|cursor` installs slash
commands into your agent tool (Claude Code repo checkouts can instead use
`/plugin marketplace add asanderson/llm-redact`). Invocation forms:
Claude Code and Cursor `/llm-redact-<name>`, Codex
`/prompts:llm-redact-<name>`, OpenCode `/llm-redact-<name>`.

- **status** — proxy health, tier, counters, and the honesty posture
  (anything configured to reduce protection is called out).
- **recent** — the recent-requests table, summarized by the agent.
- **sessions** — vault sessions and what pruning would remove.
- **config-show** — the effective configuration as TOML.
- **config-edit** — guided config-file editing with guardrails
  (validate with `serve --check` before a reload; only on your ask).
- **preview** — run text through the live detectors locally.
- **doctor** — the diagnostics report, interpreted.
- **audit** — audit log status, tamper-chain verification, and whether
  the zero-loss `required` mode is on.
- **routes** — the routing rules table, or a dry-run of which rule,
  upstream, and fallback chain a request would take
  (`routes test --protocol anthropic --model claude-* --auth oauth`);
  no upstream is contacted — the live `state` line comes from the
  running proxy's own listener, or reads `not probed`.
- **spend** — per-upstream tokens and USD for the month, how much came
  from fallback re-issues, and the remaining budget. On a subscription
  (passthrough) lane the USD is a list-price equivalent, not a bill —
  the token counts are the real number.
- **guide** — displays this guide.

Every command begins by checking that the `llm-redact` CLI is present
and will never install anything without asking you first. The `lookup`
command (resolving a placeholder back to its secret value) is
deliberately NOT a plugin command: an agent that read a secret would
send it upstream on its next turn.

## Routing, fallback and budgets

Routing, fallback and budgets are supplied by the llm-redact-pro
package; without it the proxy forwards each protocol to its one
provider upstream, `status` shows `routing: disabled`, and a config
with `[routing] enabled = true` refuses to start naming the package.
With it, a `[routing]` section in the config file lets one proxy serve
several upstreams per protocol — your subscription lane forwarded
byte-exact, your own API keys, a local Ollama — chosen by first-match
rules, with fallback chains on configurable statuses, per-upstream
cooldowns, Anthropic plan-limit detection, and monthly budgets metered
from the providers' usage counts. A fallback can only ever reach your
own key or a local model, never a second subscription, and a
conversation that already carries signed thinking blocks is never
swapped mid-conversation (the response says so:
`x-llm-redact-reissue: skipped; reason=stateful`). Every decision is
visible in `llm-redact status`, the `route` field of the
`/__llm-redact/recent` rows shown by the **recent** command (rule,
upstream, hops, class — the llm-redact-pro dashboard's recent table does
not render them), and the **routes** / **spend** commands. The reference, the
policy it respects, and a recommended single-user config are in the
llm-redact-pro package's `docs/routing.md`.

## Overriding a refusal

Refusal overrides are off by default: every refusal is final and carries no
code. An operator opts in with `[overrides] enabled = true` (restart the
proxy). With them on, a request refused by detection (a block-mode value,
values inside a binary upload, a verbatim identifier field, a body the proxy
cannot read) carries a single-use code in its error message: `to allow:
llm-redact override CODE --once | --always` (with `--config PATH` after `override`
when the proxy was started with a config file the command would not find by itself:
`serve --config PATH` or `LLM_REDACT_CONFIG`). Run that yourself in a terminal: it shows what was
refused and waits for you to type `allow` (never read from stdin: a guard
against an accidental approval, not against an agent with a shell, which can
type into a terminal of its own). `--once` lets the next such request through,
`--always` lets those exact values (or that route) through every time until
`llm-redact override revoke ID`; `llm-redact override list` shows pending
codes and rules without values. An overridden value is FORWARDED upstream
unredacted, like warn mode. With llm-redact-pro and a dashboard sign-in the
dashboard offers the same Allow once / Always allow buttons. Access control, request-origin
checks, size caps and anything under a credential the proxy holds are never
overridable. Details: `docs/overrides.md`.

## Local NER models (optional)

With `[detection.ner]` enabled on the `gliner`, `gliner2` or `hf` backend, the proxy
runs a local model on every scanned string. Models load from the local
Hugging Face cache or a local folder, at a pinned revision; nothing is
downloaded unless `allow_download = true`, and then only at startup.

- `llm-redact models pull` — fetch each configured model (and a GLiNER
  model's base model) at its revision into the local cache; `--to DIR`
  also writes portable folders with a SHA-256 manifest for an air-gapped
  install, and prints the config lines that load them (`--as /models`
  for where they will be mounted).
- `llm-redact models list` — each configured model, its revision, catalog
  status, license, and whether its files are there (offline).
- `llm-redact models verify` — exit 1 unless every model is complete at its
  revision; `--dir DIR` checks a folder of portable models against its
  manifest (offline, no config).
- `llm-redact doctor` — the `models` area says the same, with warnings for
  downloads, pickle weights, unpinned and restricted models.

The `llm` backend instead asks a generative model on a server you run
(Ollama, or an OpenAI-compatible server), set in `[detection.ner.llm]`. That
server reads every scanned string unredacted, so it stays on loopback unless
`allow_remote = true` over https; the startup checks it serves the pinned
model, and `doctor` checks the same. Its findings only ever add redactions.
When the server fails a request is refused (503) unless `on_error = "skip"`,
which forwards it without those findings — a coverage opt-out shown in
`llm-redact status`. A server that times out or is down
`breaker_failures` (3) times in a row opens a circuit breaker: for
`breaker_seconds` (30) every string fails at once without asking it, then
one probe; `llm-redact status` shows it while open. A server that requires
a key reads it from the environment variable `api_key_env` names (sent as
a bearer token, never shown). Its `url`, `allow_remote` and `api_key_env`
take a restart: a reload (SIGHUP, the dashboard's editor) keeps their
running values, and starts the backend only at the values the proxy
started with, also on a proxy started without it (a table its startup file
held while the backend did not run — NER off, or "llm" not among
`[detection.ner] backends` —, or the defaults: a reload adding "llm"
switches the backend on there).

Which models exist, what each finds (names; with a PII model also
addresses, dates of birth, usernames and account numbers, best effort) and
how long strings are read: `docs/detection.md` and `docs/ner-landscape.md`.
Carrying models into a network with no internet route: `docs/air-gapped.md`.

## Honesty surfaces

Anything that reduces coverage is surfaced, never silent. Configured
opt-outs — warn-mode rules (matches are observed and FORWARDED),
per-provider detection off, MCP server exemptions, language-scoped-out
national-ID rules, the remote-plaintext vault hatch — appear in
`/__llm-redact/status`, `llm-redact status`'s posture block, `doctor`,
and (with llm-redact-pro) the dashboard. Runtime state — audit-backup
upload failures, routing upstreams in cooldown or over budget — appears
in `/__llm-redact/status`, `llm-redact status`, and the dashboard;
`doctor` checks the routing config and its credentials, never the
running proxy's cooldown or budget state. NER coverage gaps appear the
same way: strings a model never read because they are longer than
`max_chars`, and requested entities no loaded backend can emit, are
counted in `llm-redact status`'s posture block.

## Going deeper

In the repository: `README.md` (overview), `docs/editions.md` (editions
and the tier matrix), `docs/quickstart.md`, `docs/troubleshooting.md`,
`docs/deployment.md`, `docs/openwebui.md`,
`docs/threat-model.md`, and `docs/plugins.md`. Paid-feature guides (server
database vaults, named users, the paid deployment surface, and the
routing guide `docs/routing.md`) and the full licensing reference live
in the `llm-redact-pro` repo's `docs/`.
