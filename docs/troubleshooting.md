# Troubleshooting: what the error means and what to do

Keyed by the exact strings llm-redact emits. First stop, always:

```bash
llm-redact doctor          # read-only diagnostics; --json for machines
llm-redact serve --check   # serve's full startup, minus the socket
```

If doctor is green and `serve --check` exits 0, serve will start and a
reload (`kill -HUP`; `llm-redact reload` on Windows) will apply.

For optional Open WebUI login, missing models, ephemeral admin settings,
container addressing, and browser/streaming checks, start with the
[WebUI operations guide](openwebui.md#operations-and-troubleshooting).
Use its synthetic demo to separate frontend/Compose problems from proxy
or real-provider problems.

## "the {name} provider is disabled in llm-redact config"

A 502 from the proxy itself (never the upstream): the request matched a
provider with `[providers.NAME] enabled = false`. This is fail-closed by
design — a disabled provider must never fall through to unredacted
pass-through. Re-enable the provider or stop sending its traffic.

## "no [providers.custom.NAME] upstream is configured"

A request arrived under `/custom/NAME/` but the config has no matching
`[providers.custom.NAME]` section. Same fail-closed rule as above. Check
the prefix your tool uses against `llm-redact config show`.

## "this path lacks the API's /v1 segment" (HTTP 404)

The tool's OpenAI-compatible base URL is missing `/v1`: the OpenAI SDKs,
Codex and OpenCode append `/responses` or `/chat/completions` to a base
that already includes it. Set `OPENAI_BASE_URL=http://127.0.0.1:8787/v1`
(`llm-redact run` exports that). Nothing was forwarded. An upstream that
serves its OpenAI-compatible API without `/v1` is a
`[providers.custom.NAME]` upstream.

## "is not an API path llm-redact can attribute to a provider" (HTTP 404)

If the message says the request **carries an Anthropic credential**, the client
sent an `sk-ant-…` API key or OAuth token (in `x-api-key` or an
`Authorization: Bearer` header) on a request for another provider's API, and
an Anthropic credential is not attributed to another provider, so nothing was
sent. (A route an adapter recognizes, such as `POST /api/chat`, is not attribution;
[threat-model.md](threat-model.md) says what that leaves open.) `/api/…` is Ollama's path family and also Anthropic's own first-party API
(`/api/hello`, `/api/oauth/…`): such a call from an Anthropic client gets this
404 instead of reaching Ollama. Check the client's environment for a stray key
(`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`) beside another provider's
settings, and use `/custom/NAME/…` for an Anthropic-compatible gateway you
configured; Anthropic's own `/v1/messages`, `/v1/models` and `/v1/files` calls
go to Anthropic.

Otherwise the request matched no route and nothing names its provider: no path
family (`/v1beta/…` is Gemini's, `/api/…` Ollama's, …) and no header only
one provider's clients send (`anthropic-version`, a Google API key, an
`openai-*` header, …) — or headers of two providers at once. The proxy
never forwards such a request to a guessed provider (that would hand one
provider's key and your content to another). Check the tool's base URL
against [providers.md](providers.md); `/recent` shows the path.

## "this path carries an extra prefix" (HTTP 404) / "must be spelled exactly" (HTTP 400) / "must not contain an empty segment" (HTTP 400)

The base URL is off: it repeats the API version (`/v1/v1/messages` —
`ANTHROPIC_BASE_URL` takes no `/v1`), ends in `/` and is joined naively
(`//`), or the tool changed the path's case, added a trailing `/`, a `\`,
a `;param`, trailing spaces or dots, or encoded the path twice. A spelling
the API does not define is never forwarded: an upstream (or a front end
before it) that ignores case or a trailing slash, or normalizes such
spellings, would run it unredacted.

## "the upstream answered a redirect (NNN), which llm-redact does not relay" (HTTP 502)

The upstream answered a 3xx with a `Location` to a request whose repeat
would leak — a body on a route the proxy redacts, a routed or
identity-signed request, a request carrying a credential for the proxy, or
any request to a custom upstream: a following client would re-send your
original, unredacted request — credentials included — to wherever it
points, so the proxy refuses to relay it. Usually `upstream_base_url` is
an `http://` URL whose server redirects to `https://`, or an old path:
set it to the API's final `https` URL. Counted in
`llm_redact_upstream_errors_total`.

## "this proxy does not answer to that host name" / "a web page on another origin sent this request"

A 403 (WebSocket: close 1008) from the proxy itself, before any upstream
contact, counted in `/status` `request_origin_refusals_total`. The proxy
refuses requests a web page in a browser could have sent (CSRF, DNS
rebinding, cross-site WebSockets — see the threat model's "Requests from
web pages"):

- `host`: a browser request, or a request that would spend a credential
  the proxy holds (`auth = "identity"`, a routed operator key) over plain
  HTTP, was addressed to a name other than 127.0.0.1, localhost, ::1, the
  bind host or `allowed_hosts`. If a tool reaches the proxy as a compose
  service, `host.docker.internal` or a Kubernetes Service, list that name
  in `allowed_hosts` and restart
  ([deployment.md](deployment.md#host-names-the-proxy-answers-to-allowed_hosts)).
- `origin` / `fetch_site`: the request carried an `Origin` other than the
  proxy's own or one listed in `allowed_origins`, or a `Sec-Fetch-Site` of
  `cross-site`/`same-site` without an `Origin` to check. A browser app on
  another origin is served only when you list its exact origin in
  `allowed_origins` (`scheme://host[:port]`, then restart) — and a listed
  page can read your restored values back
  ([deployment.md](deployment.md#browser-apps-on-other-origins-allowed_origins)).
  Otherwise run the tool outside the browser.

## "llm-redact config reload changed this connection's …; reconnect"

A realtime (WebSocket) connection closed by the proxy with code 1012
(Service Restart). A config reload (SIGHUP, the config editor) changed
something the connection was admitted with. The reason names what changed:
the provider's `[providers.NAME] settings`, the `upstream authorizer`, or
the `[detection] policy`. Nothing is wrong: reconnect, and the new
connection runs under the new configuration in the same vault session.
Frames the client sent after the reload were not forwarded; resend them on
the new connection. A client that was still writing may see a connection
reset instead of this close frame. A reload that changes nothing a
connection depends on leaves it open
([deployment.md](deployment.md#reloads-and-open-realtime-connections)).

## "an uploaded file is binary (not text llm-redact can redact)"

A 400 on a file upload (`/v1/files` and its Azure/custom twins): the file
is not text — a PDF, an image, an archive, or text in an encoding other
than UTF-8 (UTF-16/32 with a byte-order mark is fine) — so llm-redact
cannot scan it. It is refused when the request would be sent with a
credential the proxy holds (`auth = "identity"`, a routing rule's operator
key), or when `[detection] binary_uploads = "refuse"`. With your own key
and the default `binary_uploads = "forward"` such a file is forwarded
unscanned instead (counted in `/status` `unscanned_uploads_total`).
Convert a Latin-1/Windows-1252 text file to UTF-8 to have it redacted.
With document extraction (`[extraction]`, [extraction.md](extraction.md)) a PDF or Office file read
completely as clean text is sent instead — with your own key always, under
a credential the proxy holds only when `[extraction] proxy_credential =
true` (off by default); one it could not read completely
(a scanned page, an embedded image) keeps this refusal — `/status`
`inspected_uploads_total` counts each part's outcome (`clean` only for a
part of an upload handed to the upstream; `clean_refused` for one that read
clean in an upload refused before that, for another reason).

## "an uploaded binary file holds values it must redact (…, found in the file's extracted text)"

A 400 on a file upload with an upload inspector (the core's document
extraction): the text read out of a PDF or Office file holds values of the
named types that llm-redact would redact — and it cannot redact inside the
file. Remove them from the document (or send its text instead, which is
redacted), allowlist a value that is not sensitive, set that rule's
mode to `warn` if forwarding it is acceptable, or opt in to
`[extraction] convert`, which sends the document's REDACTED text in place
of the file where the route takes a text file (the model then sees text,
not the original).

## "to allow: llm-redact override CODE --once | --always"

Refusal overrides are on for this proxy (`[overrides] enabled = true`; they
are off by default, and then no refusal carries this line, `llm-redact
override CODE` and `override list` exit 1 naming the setting — `override
revoke ID` still revokes, names it on stderr and exits 0 — and
`/__llm-redact/overrides` answers 404). A proxy started with `serve --config PATH` (or
`LLM_REDACT_CONFIG`) on a file the command would not find by itself prints
the line as `llm-redact override --config PATH CODE --once | --always`:
run it as printed. If the command still says overrides are off in another
file (or that it found no config file) — `list`/`revoke`, or a realtime
close reason whose path did not fit — pass it the proxy's `--config PATH`. A detection refusal you may override for your own data: a block-mode value,
values in a binary upload, a verbatim field, a body that is not JSON, or a
binary part under `binary_uploads = "refuse"`. Run the command yourself in
a terminal. It shows what was refused and waits for `allow` typed there. It
never reads stdin, so an agent cannot confirm for you. After that, send the
request again. `--once` covers the next such request within
`[overrides] ttl_minutes` (default 15). `--always` covers every request
until `llm-redact override revoke`. The value is FORWARDED unredacted. The
error "no pending refusal matches (it is unknown, used or expired)" means
the code was already used or is older than the TTL: repeat the request for
a new one. "belongs to a named user" means the refusal is a named user's,
who approves it in the llm-redact-pro dashboard. See
[overrides.md](overrides.md).

## "request body exceeds llm-redact max_body_bytes"

A 413: the redactable body is bigger than the cap (default ~10 MiB), and
forwarding it unscanned is never an option. Batch/file uploads legitimately
exceed chat-sized caps — raise `max_body_bytes` in the config.

## "request body exceeds llm-redact max_body_strings"

A 413 of the same kind: the body carries more strings to redact than the
cap (default 100,000 — JSON string values, form fields, file names, lines
of an uploaded JSONL file) or more multipart parts. Redaction costs per
string on the proxy's event loop, so the cap keeps one request from
stalling the others. Agent conversations stay far below it; a large batch
upload of short prompts can exceed it — raise `max_body_strings` (and
usually `max_body_bytes`) in the config. A realtime connection whose
client frame exceeds it is closed with code 1009.

## "PATH: not UTF-8 text (an invalid byte at offset N); save it as UTF-8"

`serve`, `serve --check`, `doctor`, a SIGHUP reload and every command that
reads the config refuse a config file that is not UTF-8: it is read as UTF-8
on every platform, whatever the system's code page, so a non-ASCII value (a
deny string such as `Müller`) means the same everywhere. The offset is the
first byte that is not UTF-8, counted from the start of the file. Editors on
Windows may save "ANSI" (cp1252) text: save the file as UTF-8 instead (with
or without a byte-order mark; one leading mark is allowed). Nothing of the
file's content is printed.

## "llm-redact lookup: this output's encoding (cp1252) cannot show a value as it is, so nothing was printed"

`lookup` prints secret values, and the output it was sent to (a pipe or a
file, on Windows without `PYTHONUTF8`) is encoded in a code page that lacks a
character of one: printed with that character escaped or replaced, the value
would be a wrong one, so the command prints nothing and exits 2. Run it again
with `PYTHONUTF8=1` set (PowerShell: `$env:PYTHONUTF8 = "1"`; cmd.exe:
`set PYTHONUTF8=1`), or `PYTHONIOENCODING=utf-8`. Every other command shows
such a character as a backslash escape (`\u2192`) instead of failing.

## "cannot listen on HOST:PORT (…)" / "error while attempting to bind on address (…)" (Windows)

`serve` could not bind its port and stopped, before it served anything. Another
program holds the port. With a wildcard `host` (`0.0.0.0`, `::`), which `serve`
binds itself, the line is `cannot listen on 0.0.0.0:8787 (0.0.0.0:8787: Only one
usage of each socket address (protocol/network address/port) is normally
permitted)` and `serve` exits 1. With the default `127.0.0.1`, uvicorn binds and
prints `error while attempting to bind on address ('127.0.0.1', 8787):
[winerror 10048] only one usage of each socket address …`, and `serve` exits 3.
Find the program that listens there with
`Get-NetTCPConnection -State Listen -LocalPort 8787`, then
`Get-Process -Id <OwningProcess>`; stop it, or choose another port (`serve
--port N`, or `port` in the config).

When the `cannot listen on` line ends `; Windows may reserve the port for
Hyper-V, WSL or Docker (netsh int ipv4 show excludedportrange protocol=tcp), or
another program holds it`, Windows will not bind that port at all (WSAEACCES,
10013): choose a port outside the ranges that `netsh int ipv4 show
excludedportrange protocol=tcp` lists. `doctor` says both before you start, under
`proxy`: `port N is in use by something that does not answer
/__llm-redact/status`, or `Windows will not bind port N`. A proxy started by the
logon task (`llm-redact service install` prints it) has no console: the line is
in `proxy.log`.

## "the vault PATH cannot be kept private to this account: …" (Windows)

On Windows a store is private through its NTFS access control list, not a mode
bit: `serve` and `serve --check` give the vault, its `-wal` and `-shm` files and
its folder a protected list that lets in only your account, SYSTEM and
Administrators, and stop with this message when they cannot. `serve --check`
prints it after `serve --check: FAIL:`, `serve` ends with it, and a proxy run
as the logon task logs it as `serve did not start: …` in `proxy.log`. What
follows the colon says why:

- `another account owns it (NAME): its owner may always change who may open it,
  and a handle it opened keeps its access, so it is not taken over; move it aside
  or choose another path`: another account created the file, its folder or a
  `-wal` or `-shm` beside it. llm-redact never takes such a file over. Move it
  aside, or set `[vault] path` elsewhere (the default, under
  `%LOCALAPPDATA%\llm-redact\data`, is private already).
- `Windows names Everyone as its owner, as on a drive that keeps no access
  control lists (FAT32, exFAT) …` and `its access control list did not hold (a
  drive that keeps none, such as FAT32 or exFAT?) …`: the drive keeps no access
  control lists, so nothing there can be private. Choose a path on an NTFS drive.
- `Windows names no owner for it, so it cannot be kept private`: Windows gives
  the file no owner to compare against; move the vault to an NTFS folder of your
  own.
- Windows' own words (`Access is denied`): your account may not change the list
  of that file or folder. `icacls PATH` shows who may.

`vault backup` says the same after `cannot keep the backup PATH private:`, and
`init` after `cannot write PATH (`.

## `doctor`: "PATH lets in NAMES (its NTFS access control list): remove those entries …" / "PATH: another account owns it …" (Windows)

On Windows `doctor` reads the access control list of the vault (with its `-wal`
and `-shm` files and its folder) and of the audit log, since POSIX mode bits
are synthetic there. It FAILs a file another account owns (the owner may always
change who can open it) and a list with an entry that lets in anyone but your
account, SYSTEM and Administrators (`BUILTIN\Users`, for a file under a folder at
the root of a drive), naming them. A vault made by an earlier release can show
this. Run `llm-redact serve --check`: it opens the vault and sets the protected
list, and `doctor` then says `… is private to your account (NTFS access control
list, protected)`. A file `serve --check` leaves alone, and a file another
account owns (which llm-redact never takes over), need the entries changed or the
file moved: `icacls PATH` lists them. `WARN … cannot check its NTFS access
control list (…)` means the list could not be read; the reason follows.

## "another program holds PATH open (an editor, a virus scanner or a sync client): close it and run the command again" / "Windows refused to change PATH: another program may hold it open …" / "cannot replace FOLDER: a program holds its files …" (Windows)

Windows will not rename or delete a file another program has open, and often
answers "Access is denied" for it. Writing the config file (`init`, the
llm-redact-pro config editor), `models pull --to` replacing a model folder and
an assembled GLiNER folder each try such a step again for about two seconds, as
a virus scanner, the search indexer or a sync client often holds a file for a
moment after it is written, and only then say what to do:

- The first form says another program holds the file: close it (an editor with
  the config open, a sync client) and run the command again.
- The second says Windows refused without saying why: the same cause, or your
  account may not change the file (it is read-only, or its access control list
  does not let you in). `icacls PATH` shows the list.
- `cannot replace FOLDER: a program holds its files. A running proxy that loaded
  this model holds them for as long as it runs …` (`models pull --to`): stop the
  proxy and run the command again. The folder stays whole; the old one is put
  back when the new one cannot move in. `FAIL  cannot write the model folders to
  DIR (…)` takes the same advice.

Linux and macOS retry nothing.

## "reload: no proxy started in this logon session listens on port N" / "reload: cannot reach the proxy on port N (…)" / "another program holds the event Local\llm-redact-reload-N …" (Windows)

Windows has no SIGHUP: `llm-redact reload [--port N]` asks the proxy on that
port for the same reload by setting an event named
`Local\llm-redact-reload-<port>`, which the proxy waits on, in the namespace of
the logon session it runs in.

- `no proxy started in this logon session listens on port N` (exit 1): none in
  this session waits on that port. It is not running, it listens on another port
  (`reload --port N`, or `reload --config PATH` for the config it was started
  with), or it runs in another logon session (another account's, a remote
  desktop's, a task that is not `Interactive`).
- `cannot reach the proxy on port N (…)` (exit 1): the event cannot be opened.
  Only the account that started the proxy, SYSTEM and administrators may set it.
- `another program holds the event Local\llm-redact-reload-N, so llm-redact
  reload will not reach this proxy (a restart applies a new configuration)`
  (a WARNING when `serve` starts): the event is already held, most often by
  another `llm-redact serve` on the same port, which this one then fails to
  bind. A proxy that runs on without the event applies a new configuration only
  after a restart.

## "config parses but does not BUILD: …"

From `doctor`: the file is valid TOML but the detector build refuses it —
an unknown rule name in `[detection]`/`[detection.modes]`, an unknown
custom-rule `validator`, or two rules sharing a detector type with
conflicting modes. serve would refuse this config at startup, and a SIGHUP
reload would keep the current one (with only a log line saying so). The
message names the exact offender; fix it and re-run `serve --check`.

## "backend \"NAME\" needs torch, which is not installed" / "needs torch >= 2.6 (CVE-2025-32434), but torch VERSION is installed"

From `doctor`, for an enabled `gliner`, `gliner2`, `stanza` or `hf` NER
backend: these backends run on torch, and their library can be present
without it (transformers imports fine without torch and fails only when a
model loads), so serve could not build the backend. torch older than 2.6 is
refused because CVE-2025-32434 lets a crafted checkpoint run code through
`torch.load(weights_only=True)`, which GLiNER uses for `pytorch_model.bin`
files. Install the backend's extra (`uv sync --extra hf`, or
`pip install 'llm-redact-proxy[hf]'`), which requires `torch>=2.6`; on a
CPU-only host take torch from the PyTorch CPU index first
([dependencies.md](dependencies.md)).

## "[detection.ner] backend = \"hf\" needs transformers >= 4.56 (its pipeline's dtype), but transformers VERSION is installed"

From `serve` / `serve --check`, and from `doctor` for an enabled `hf`
backend: the `hf` backend loads every model in float32 through the
transformers pipeline's `dtype` setting, which transformers has taken
since 4.56; an older one refuses the setting and no model could load. The
`hf` extra asks for 4.56 or newer, but an environment that already held an
older transformers keeps it until the extra is installed again: run
`uv sync --extra hf --upgrade-package transformers` (or
`pip install -U 'llm-redact-proxy[hf]'`).

## "config reload failed; keeping current config" / "changes require restart"

Log lines from a reload (`kill -HUP`; `llm-redact reload` on Windows). The
first means the new file failed to parse
or build — the proxy deliberately keeps serving the old config rather than
crash; fix the file (`serve --check` shows the error) and HUP again. The
second lists sections that only apply on a full restart: host, port,
allowed_hosts, allowed_origins, vault, audit, log, tls, otel, users, email,
extraction, and overrides changes are kept as they were and named in the
"require restart" line — and so are the `llm` backend's `[detection.ner.llm]`
`url`, `allow_remote` and `api_key_env`, named by their dotted path
(`detection.ner.llm.url`); a reload starts that backend only at the values
the proxy started with, also on a proxy started without it (see "a reload
cannot start the llm backend" below).

The reload reads the file and builds what changed (every NER model of a
changed `[detection]`) off the event loop, so the proxy keeps answering
while it runs, and then swaps it in; the "config reloaded" INFO line says
it applied. Until then `/status` describes the configuration before it:
its `config_reload` block (`running`, `requested_total`, `applied_total`,
`failed_total`, `last`) says whether the reload is still building and
how the last one ended, and `llm-redact status` prints a posture line
while one runs and while the last one has failed (until a configuration
applied since — a config editor save — supersedes it). A second `kill -HUP`
while one runs is not lost: one more reload runs right after it and
reads the file again.

## "config reload still running after 120 s; the configuration before it stays live and SIGHUPs meanwhile wait for it"

A WARNING, once per reload: a `kill -HUP` reload is still building two
minutes after it began — far longer than NER models take to load. The
proxy keeps serving the configuration it had (`/healthz` stays green), and
every later SIGHUP waits for this reload to end (`/status`
`config_reload.running` stays true, `running_seconds` grows). Look for
what the build waits on: a model folder on a network volume that stopped
answering, an `llm` backend server that accepted the connection and never
answered the model list (that check gives up after 10 s), or a plugin's
model-load policy or config section that never returns. A restart
applies the file afresh.

## "config reload failed unexpectedly (TYPE)"

A reload failed in a way no configuration error explains — a bug, or a
plugin raising something unexpected while the new configuration was read
or built. Only the exception type is logged (its message could quote the
file). Nothing was swapped: the running configuration stays live and the
proxy keeps serving; the next `kill -HUP` reloads as usual. Check the file
with `serve --check`, and report the type if it repeats.

## "config reload: the configuration changed during 3 builds off the event loop; building on it"

A WARNING from a `kill -HUP`: while the reload built the new configuration
off the event loop, a config editor save (llm-redact-pro) applied another
one — three times in a row. A build made from the file as it was before a
save is never applied (that would undo the save), so the reload started
over each time; now it reads the file and builds on the event loop, holding
requests for that build (seconds when NER models load). Nothing to fix:
avoid saving in the editor and signalling at the same moment.

## "the vault at {path} is encrypted; set [vault] encryption = \"fernet\" …"

The vault was migrated to encrypted form (schema v3, one-way) but the
current config opens it without a cipher. Set `[vault] encryption =
"fernet"` and provide the key (`LLM_REDACT_VAULT_KEY`, key command, or the
OS keychain via `llm-redact vault set-key`).

## "LLM_REDACT_VAULT_KEY does not match the vault at {path}"

The key resolves but is not the one this vault was encrypted under —
fail-closed at open, never at the first request. `llm-redact doctor`
checks key-match without starting anything. If the key was rotated, make
sure the NEW key is what resolves; `llm-redact vault rotate-key` is the
supported way to change it.

## "non-loopback bind … requires mutual TLS" (bind refused at startup)

`host` is set to something other than 127.0.0.1 without the full
`[tls]` trio (certfile + keyfile + client_ca). Non-loopback is fail-closed
behind mutual TLS; keep the proxy on loopback unless you operate a client
certificate PKI (`docs/threat-model.md` explains why). The container's
documented publish spec (`-p 127.0.0.1:8787:8787`) keeps loopback
semantics without any of this.

## "tamper_evident = true but LLM_REDACT_AUDIT_HMAC_KEY not set"

The audit hash-chain needs its HMAC key from the environment (a keyless
chain would be attacker-recomputable, so the proxy refuses to start).
Export the key or disable `tamper_evident`.

## "[audit] required = true needs [audit] enabled = true"

Zero-loss mode is a property OF the audit log, so it cannot be requested
without one. Enable the audit log (`[audit] enabled = true`, Pro) or drop
`required`.

## "[audit] required = true needs a llm-redact-pro version with write-ahead audit support"

The installed `llm-redact-pro` package predates the write-ahead
`begin`/`finalize` pair, and the proxy refuses to run a config that
promises zero loss on a log that cannot deliver it. Upgrade the pro
package (or drop `required` to run the classic fail-open audit log).

## "llm-redact: audit log unavailable and [audit] required is enabled" (HTTP 503)

`[audit] required` is doing its job: the write-ahead audit row could not
be durably committed (typically a full disk or an IO error on the audit
DB), so the request was refused BEFORE contacting the provider — "no
audit row, no service". Free disk space or repair the audit DB path; the
matching CRITICAL log line names the exception type. If availability
matters more than a guaranteed-complete trail, disable `required`.

## "[routing] enabled = true requires the llm-redact-pro package"

Rule-based upstream routing, fallback chains and budgets are an
llm-redact-pro feature; the core parses and validates the
`[upstreams]`/`[routing]`/`[prices]` sections but never runs them. Three
surfaces say so, each naming the package: `serve`, `serve --check`, a
SIGHUP reload (`config reload failed; keeping current config: …`) and
the llm-redact-pro config editor's dry-run (a 400) refuse a config with
`[routing] enabled = true` (`… requires the llm-redact-pro package
(0.3+) …`); `llm-redact routes …` and `llm-redact spend` print
`routing tooling requires the llm-redact-pro package 0.3 or newer …` and
exit 1; and `doctor` FAILs its `routing` line (`… the proxy will refuse to
start …`). An installed llm-redact-pro older than 0.3 has no routing layer
and gets the same messages: upgrade it.
Install the package (see [editions.md](editions.md)) or set
`enabled = false` — `[upstreams]` and `[prices]` are then inert and the
proxy forwards each protocol to its one `[providers.NAME]` upstream, as
`llm-redact status` reports (`routing: disabled`). The routing layer's
own runtime messages are documented in that package's routing guide.

## "[SECTION] KEY must be a finite number (nan/inf are not accepted)"

`serve --check` / `serve` / `doctor` / SIGHUP refuse a routing or price
number that is `nan` or `inf` (TOML spells both natively:
`monthly_budget_usd = inf`, `cooldown_seconds = nan`,
`[prices.override."m"] input = inf`) or an integer literal too large
for a `float` (a `monthly_budget_tokens` of hundreds of digits). Such a value would pass
every other check and then never trip a threshold, break `/status` JSON
and the (llm-redact-pro) config editor's reparse guard; write a real number.

## "edit the file and reload" (HTTP 400 from the config editor)

(llm-redact-pro dashboard only.) The editor POST named `[upstreams]`,
`[routing]` or `[prices]`. Those sections are deliberately file-only
(the editor preserves them from file truth): edit the TOML, run `llm-redact serve --check`, then `kill -HUP`.

## "written to PATH but not applied (…); fix the cause and reload (SIGHUP)" (HTTP 500 from the config editor)

(llm-redact-pro dashboard only.) The POST validated and the TOML was
written (with its `.bak`), but hot-applying it failed after the dry run — a fault only the routing
layer's live swap can hit (the spend table in a locked vault file, say;
the message carries the exception type). The file on disk is the new
config, the running proxy still has the old one; remove the cause, then
`kill -HUP`.

## "on_status KEY never applies: reissue_policy = "never" …" / "on_budget_exhausted never applies: reissue_policy = "never" …"

Parse-time WARNINGs (build log, `routes list`): the rule lists a chain
but `reissue_policy = "never"` means no request ever leaves the primary,
so the chain is dead configuration — `retry-same` still works, it stays
on the same upstream. Drop the chain or set `stateless-only` / `always`.
The sibling `on_budget_exhausted never applies: upstream 'X' has no
monthly budget` means the chain can never be entered because nothing
exhausts.

## `serve --check` refuses `[upstreams]` / `[routing]` / `[prices]`

The message names the section, rule id or key (never a value). The
invariants it enforces: a chain may never contain a passthrough upstream
(no subscription pooling; `is a passthrough upstream: a chain may only
continue to env:/none upstreams`); `inject_system_note = true`,
`monthly_budget_*`, `extra_headers` and `body_defaults` are errors on
passthrough upstreams; a rule's upstream and every chain member and
default must share the rule's protocol; every referenced upstream must
exist; a chain may not name the rule's own upstream
(`names the rule's own upstream 'X'` — use `"retry-same"`) or a member
twice (`lists 'X' twice`); `env:VAR` must resolve in the *proxy's*
environment (a container
needs `-e VAR`); and `enabled = true` requires `default_upstream`
(`[routing] default_upstream is required when enabled = true`). A
metered or passthrough `default_upstream` is a WARNING, not an error.
What it does NOT check is per-protocol coverage: a protocol with neither
a rule nor a default is a runtime 502 `no_route` — the gate cannot know
which protocols your tools will send. Probe each one with `llm-redact
routes test --protocol X` (llm-redact-pro) before traffic arrives. The
full refusal list is in the llm-redact-pro routing guide.

## `[detection.ner] entities: "PER" is emitted as PER now and as PERSON from 2.0.0; write "PERSON" to switch now, or set [detection.ner.labels] PER = "PER" to keep PER`

A deprecation WARNING logged at startup (also by `serve --check`) and shown
as a `doctor` WARN row, one per affected entity; the quoted entity and types
are yours. The entity names a model's own label rather than a placeholder
type, and llm-redact 2.0.0 will fold such labels into the shared type
(`PER` → `PERSON`, `"phone number"` → `PHONE`, `EMAIL_ADDRESS` → `EMAIL`), so
the same value gets the same token whichever backend finds it. Nothing changes
until you upgrade to 2.0.0. Settle it now in one of two ways:

- write the type the message names (`entities = ["PERSON"]`): detections
  switch to that type now (new placeholders such as «PERSON_001»; metrics and
  alerts keyed on the old type move with them);
- or keep today's type for good with the override the message names
  (`[detection.ner.labels] PER = "PER"`). On the `hf` backend this needs a
  model that emits `PER`: the default since 1.13.0 emits none, so name
  `dslim/bert-base-NER` in `[detection.ner.models] hf` too (the next entry).

Either way the warning goes away. See docs/detection.md "Placeholder types
from NER models".

## `[detection.ner] entities: the hf backend's default model changed in 1.13.0 from dslim/bert-base-NER to OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1, which cannot emit "…" (refused rather than redact less): …`

The startup (and `serve --check`, a reload, the config editor's check) refused
the configuration; a reload keeps the running one. `[detection.ner]` runs the
`hf` backend without naming a model for it, so it loads the default model,
which is `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1` since 1.13.0. The
quoted entities are ones the previous default, `dslim/bert-base-NER`, emitted
(its CoNLL-2003 labels `PER`, `ORG`, `LOC` and `MISC`, which keep their own
type while raw entities do not fold, until 2.0.0) and the new default cannot,
so starting would redact less than before. Settle it in one of two ways:

- keep the previous default: name it in `[detection.ner.models]`
  (`hf = "dslim/bert-base-NER"`; with `hf` the only backend,
  `[detection.ner] model = "dslim/bert-base-NER"` works too). It loads at its
  catalog pin, from the cache it already used;
- or ask for types the new default emits: `entities = ["PERSON"]` (the
  default) instead of `["PER"]`. Placeholders then read «PERSON_001» instead
  of «PER_001», and metrics or alerts keyed on `PER` move with them. The new
  default emits no `ORG`, `LOC` or `MISC`: its nearest labels (`company_name`;
  `city`, `state`, `country`) are narrower and, asked for, come with types of
  their own (`COMPANY_NAME`, `CITY`, …); keep the previous default for those.

`llm-redact doctor` shows the same line as a FAIL under `ner` without
loading a model. docs/detection.md, "The `hf` default's change in 1.13.0".

## `[detection.ner.revisions] hf pins the commit the model catalog records for dslim/bert-base-NER, the hf backend's default model before 1.13.0, but no hf model is named, …`

The startup (and `serve --check`, a reload, the config editor's check) refused
the configuration before looking up any file; a reload keeps the running one.
`[detection.ner.revisions] hf` holds the commit the model catalog records for
`dslim/bert-base-NER` (docs/detection.md showed it as the example pin before
1.13.0), but no model is named for the `hf` backend, so it would load the new
default, `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1`, at a commit of
another repository. Settle it in one of two ways:

- keep the previous default at that pin: add `hf = "dslim/bert-base-NER"` to
  `[detection.ner.models]`;
- or load the new default: remove the `hf` entry of
  `[detection.ner.revisions]` (it then loads at its own catalog pin), and
  fetch it once with `llm-redact models pull`.

`llm-redact doctor` shows the same line as a FAIL under `ner`.

## `[detection.ner] entities: "…" can never match: no active backend emits it (…)`

A WARNING logged at startup (also by `serve --check`) and after a reload that
rebuilds the detectors, once per entity; the parentheses name each active
backend and its model. Every loaded model was asked which labels it has
(Hugging Face models through their `id2label` table, spaCy pipelines through
their `ner` component, Presidio through the entities its analyzer supports),
and none of them is ever emitted as this entity's type. GLiNER and GLiNER2
(zero-shot) and Stanza publish no label set, so with any of them active this
never fires.
Common causes:

- a typo (`PERSONS`), or a label this model does not use — check the model
  card (`PER` vs `PERSON` no longer matters: write `PERSON`, the type);
- a type the model was not trained for (`ADDRESS` with a CoNLL-2003 model);
- while raw entities keep their own type (until 2.0.0), a raw entry such as
  `PER` claims the model's `PER` label, which then no longer serves a
  `PERSON` entry beside it — list one of the two;
- a `[detection.ner.labels]` override that maps the type to `""`, or a type
  that cannot be a placeholder (it starts with a digit or is longer than 28
  characters).

Nothing breaks: the entity simply never redacts anything. Fix the entry or
pick a model that covers it. While it stands, `llm-redact status` repeats it
as the posture line `NER entities no backend can emit: … (never detected)`,
and `/status` lists it in `detection.ner.unmatched_entities`.

## "unknown placeholder type(s) […] in [detection.allowlist_by_type]; known types are […]"

From `serve` / `serve --check` / `doctor` (the detector build): a key of
`[detection.allowlist_by_type]` names a type nothing emits, so its allowed
values could never apply. A key is a placeholder type: a built-in rule's
(`EMAIL`, `AWS_KEY`, …, enabled or not), a custom rule's or deny string's, a
type the configured `[detection.ner] entities` are emitted as (`PERSON`,
`ADDRESS`, … — the message lists them with the others), or an entry of
`entities` as written. A typo, a custom-rule or deny type the file does not
define, or an NER type `entities` does not request (an `ADDRESS` key without
`ADDRESS` in `entities`) ends here. Fix the key, or request the type. A key
written as a raw model label that only NER emits (`"job title"`, `PER`) is
read as the type NER emits for it, and the startup log says so once at INFO
level — `[detection.allowlist_by_type] keys read as the types NER emits:
'job title' -> JOB_TITLE` — which needs no action; write the type
(`JOB_TITLE`) to silence it.

## "NER skipped … string(s) longer than max_chars (…) — regex rules still applied"

A `llm-redact status` posture line: since the detectors were built, the named
NER backends were handed strings longer than `[detection.ner] max_chars` and
never read them (`llm_redact_ner_strings_total{outcome="skipped_max_chars"}`
counts them, `/status` `detection.ner` per backend). The regex rules, deny
strings and custom rules still scanned those strings; only names and other
contextual values the models would have found in them were not looked for.
`max_chars` is a latency cap: the time a model takes grows with the length of
what it reads. If your traffic carries long strings that
hold names (pasted documents, large tool results), raise `max_chars`; if the
skipped strings are logs or files you do not need NER on, the line is the
expected cost of the cap.

## "[detection.ner] score_threshold must be a number greater than 0 and at most 1 (leave it out to run each model at its default threshold)"

`serve --check` / `serve` / `doctor` / SIGHUP (and the llm-redact-pro config
editor's save) refuse a `score_threshold` of 0 or below, above 1, `nan` or
`inf`, or one that is not a number. Every confidence backend compares a score
between 0 and 1 with it: at 0 NER redacts every candidate span, and above 1
(or at `nan`) it redacts nothing, silently. Write a value such as `0.5`, or
delete the key: each backend then runs at its model's default threshold (the
model catalog's, else 0.5). Since 1.12.0 an unset threshold is no longer
served as 0.5; the config editor of an llm-redact-pro older than 0.17.0 shows
it as an empty field and saves 0, which this check refuses: upgrade
llm-redact-pro, or edit the file. A file such an editor saved earlier with
`score_threshold = 0` (an emptied field) fails here too: delete the key.

## doctor: "BACKEND: [detection.ner] score_threshold X overrides the model catalog's default Y for MODEL; delete the key to run at the default …" (WARN)

The configuration sets `score_threshold`, so every confidence backend runs at
it, while the model catalog records a different default for this model
(`fastino/gliner2-privacy-filter-PII-multi`: 0.9). Files that `config show` or
the config editor wrote before 1.12.0 carry `score_threshold = 0.5` whether
or not anyone chose it; at 0.5 that model makes about four times the
agent-traffic false positives. Delete the key to run each model at its
default, or keep it if you chose it (a lower value trades false positives
for recall on real text; docs/detection.md).

## "[detection.ner.labels] LABEL: the type must match [A-Z][A-Z0-9_]* and be at most 20 characters, or be "" to drop the label"

A `[detection.ner.labels]` value is not a placeholder type. Write the type in
uppercase letters, digits and `_`, starting with a letter and at most 20
characters (`CITY = "ADDRESS"`), or `""` to drop the label. Related
messages from the same table: "a label needs at least one letter or digit"
(a key such as `"--"`), "… name the same label (X) with different types" (two
spellings of one label, such as `"first name"` and `FIRST_NAME`, mapped to
different types: keep one), and "must be a table of LABEL = TYPE".

## "[detection.ner.revisions] BACKEND must be a full 40-character lowercase hex commit id; branch and tag names (such as main) are refused because they move"

A `[detection.ner.revisions]` value is not a commit id. A pin must name one
commit for good, so write the full 40-character lowercase hex id from the
model's page on the Hugging Face Hub ("Files and versions" → the commit, or
`https://huggingface.co/api/models/ORG/MODEL/revision/main` → `sha`), not
`main`, a tag or a shortened id. Related messages from the same table: "…
BACKEND: a revision pins a Hugging Face Hub model, so only the gliner, gliner2
and hf backends take one" (an entry for `spacy`, `presidio` or `stanza`, whose
models are not Hub snapshots: remove it) and "must be a table of BACKEND =
"<40-character commit id>"". The message names the backend, never the value.

## "[detection.ner] entities […] match no entity the Presidio analyzer supports for language '…'"

From `serve` / `serve --check` with the `presidio` backend: none of the
configured `entities` is something Presidio can find in that language, so
every request would fail. The message lists what the analyzer supports. Name
a placeholder type Presidio covers (`PERSON`, `EMAIL`, `PHONE`, `SSN`, `IBAN`,
`CREDIT_CARD`) or one of the listed Presidio entities (`LOCATION`,
`IP_ADDRESS`, …); `PER` is a spaCy/Hugging Face label Presidio does not use —
write `PERSON`.

## `backend = "hf" but torch is not installed; install the hf extra`

From `serve` / `serve --check` with `[detection.ner]` using the `hf` backend:
the `transformers` package is installed but `torch` is not, so no model can
run. Install the extra, which brings both: `uv sync --extra hf` (or
`pip install 'llm-redact-proxy[hf]'`), then re-run `serve --check`.

## `[detection.ner] backend = "…" but the … extra is not installed; install it: uv sync --extra …` / "[detection.ner] is enabled but spaCy is not installed; install the extra: uv sync --extra ner"

From `serve` / `serve --check` (and a reload that turns the backend on): the
backend's Python packages are not in the environment the proxy runs in. Each
backend has its extra — `hf`, `gliner`, `gliner2`, `presidio`, `stanza`, and
`ner` for spaCy: `uv sync --extra gliner`, or `pip install
'llm-redact-proxy[gliner]'`. `llm-redact doctor` lists under `ner` which
backends are importable. Without network access, install from a wheelhouse
prepared on a connected machine (docs/deployment.md, "Offline installs"), or
run the `-ner` image, which carries the `hf` and `gliner` extras.

## "spaCy model … is not available; download it: …" / "Stanza '…' NER model is not available; download it: …" / "failed to build the Presidio analyzer; is the spaCy model available? …"

The library is installed but its model is not. spaCy (and Presidio, which
runs on spaCy) models are Python packages: install the one named
(`en_core_web_sm` by default) with the command shown, or, without network
access, install its wheel from the spaCy models release page carried in.
Stanza downloads its models into `~/stanza_resources` (`STANZA_RESOURCES_DIR`);
run the command shown on a connected machine and carry that directory in.
These models are not Hugging Face snapshots, so `llm-redact models pull`
does not fetch them; `llm-redact models list` prints their install commands.

## "[detection.ner] hf model '…' has no fast tokenizer; character offsets are required"

Startup (and `serve --check`) refused an `hf` backend model whose tokenizer
is a slow (pure-Python) one. Only a fast tokenizer reports where each entity
sits in the text — without those offsets an entity could never be redacted,
and the pipeline could not read a long string in windows. Most Hub models
ship a fast tokenizer (`tokenizer.json`), and transformers builds one for
many others (from a WordPiece `vocab.txt`, for one). If the model has none,
pick another model, or save a converted fast tokenizer beside the model once
and point `[detection.ner.models] hf` at that local folder.

## "failed to load Hugging Face token-classification model '…': …"

From `serve` / `serve --check`: torch is installed and the model's files are
in place, but loading the named `hf` model failed; the message ends with the
exception type. Common causes: a model that is not a token-classification
model, an architecture the installed transformers does not know, damaged
files in the cache, or a full disk. Load the folder once by hand to see the
library's full error: `uv run python -c "from transformers import pipeline;
pipeline('token-classification', model='/path/to/the/model/folder')"` (the
folder: the Hugging Face cache's `models--ORG--MODEL/snapshots/<revision>`).

## "[detection.ner] hf model '…': its labels mix BIOES (E-, S-) and BILOU (L-, U-) tags" / "… its id2label does not name every logit index 0 to n-1" / "… its id2label keys are not logit indices"

From `serve` / `serve --check`: llm-redact decodes the `hf` model's labels
(`config.json` `id2label`) itself — those of a model that tags spans with
`E-`/`S-` (BIOES) or `L-`/`U-` (BILOU) (docs/detection.md "BIOES and BILOU
taggers"), and those of a `B-`/`I-` (BIO) model whose tokenizer does not
mark word pieces, a SentencePiece or byte-level BPE one (DeBERTa-v3, XLM-R,
RoBERTa, ModernBERT; docs/detection.md "BIO taggers without word-piece
marks") — but they cannot be read: some labels use BIOES tags and others
BILOU ones, or the labels do not name each of the model's outputs by its
position. The checkpoint's configuration is inconsistent; pick another model
or fix its `config.json` in a local copy and point `[detection.ner.models] hf`
at that folder.

## "[detection.ner] hf model '…' … missing: viterbi_calibration.json" / "… lacks what the loader needs: viterbi_calibration.json" / "[detection.ner] hf model '…': … must hold exactly …" / "… must be a number" / "… must be finite"

From `serve` / `serve --check`, `llm-redact doctor` (under `models`) or
`llm-redact models verify`: llm-redact's model catalog lists a calibration
file for this BIOES/BILOU model (the transition biases its spans are decoded
with), and the file is missing from the model's folder or snapshot, or does
not have the expected shape (`{"operating_points": {"default": {"biases":
{...}}}}` with exactly the six `transition_bias_*` keys, each a finite number:
the message names the key). A listed file is part of the model, like its
weights: a model without it is refused rather than decoded greedily. With
downloads off, a snapshot pulled before the file was listed lacks it: run
`llm-redact models pull` again (or set `allow_download = true` for one
startup). A local folder (or one written by an older `models pull --to`)
needs the file copied in beside the weights; pull it again to refresh its
manifest.

## "[detection.ner] hf model '…' has no safetensors weights; set allow_pickle_weights = true to load pytorch_model.bin"

The `hf` model ships its weights only as `pytorch_model.bin`, a Python
pickle — and loading a pickle can run code — so llm-redact loads only
safetensors weights by default. Pick a model that ships `model.safetensors`
(most do), convert the checkpoint once into a local folder and point
`[detection.ner.models] hf` at it, or, if you trust the model's publisher,
set `[detection.ner] allow_pickle_weights = true`. A model that ships both
always loads its safetensors.

## "[detection.ner] … model '…' at revision … is not (completely) in the local Hugging Face cache, and downloads are off …"

The named model (or a GLiNER model's base model) is not in the local Hugging
Face cache at the revision llm-redact loads, and `[detection.ner]
allow_download` is `false` (the default), so nothing is fetched. A copy of
another revision does not count: the pin is the commit the message names
(`[detection.ner.revisions]`, else the model catalog's pin; "no revision
pinned" means the newest cached revision of the default branch). Fetch the
model once with `llm-redact models pull`, or set `allow_download = true` to
let a startup fetch the pinned files (with a `HF_HOME` the proxy can write).
`models pull` also fetches the base model of a GLiNER model configured as a
local folder (one that ships no tokenizer of its own, such as a clone of an
urchade model); the folder itself is never fetched.
A reload (SIGHUP, the dashboard editor) never downloads, whatever
`allow_download` says: after a reload naming a new model, the running
configuration is kept — fetch the model, then reload again, or restart.
After an upgrade to 1.13.0 a configuration that names no `hf` model meets
this for `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1`, the `hf` backend's
new default: run `llm-redact models pull` once (566 MB), or name the previous
default, `dslim/bert-base-NER`, in `[detection.ner.models] hf` to keep it.
"(completely)": the cache holds the revision but not every file the loader
needs, such as after an interrupted download; the message then ends with
`; missing: …`, naming the kinds of files absent (`config.json`, `weights`,
`tokenizer files`, a weight shard's name, a GLiNER2 checkpoint's
`encoder_config/config.json` or `tokenizer_config.json`, or a file the model
catalog lists for the model, such as an `hf` tagger's
`viterbi_calibration.json`). `llm-redact doctor` shows the same
text as a FAIL under `models` before you restart, and `llm-redact models
verify` checks every configured model the same way.

## "[detection.ner] … model '…' is a local directory that lacks what the loader needs: …" / "… its repository lacks what the loader needs: …"

The model's folder, or (with `allow_download = true`) the files its
repository offers at the pinned revision, lack something every load reads:
`config.json` (`gliner_config.json` for GLiNER), the weights (safetensors, or
`pytorch_model.bin` where allowed; every shard a `*.index.json` names), or
the tokenizer (`tokenizer.json` or a vocabulary: `vocab.txt`, `vocab.json`
with `merges.txt`, or a SentencePiece model — plus `tokenizer_config.json` for
GLiNER), or a file the model catalog lists for the model (an `hf` tagger's
calibration file; a `gliner2` checkpoint's `config.json`,
`encoder_config/config.json` and `tokenizer_config.json` — in a local folder
those are named by their own message, below). For a folder, copy the missing
files in, or write the folder again with `llm-redact models pull --to`; for a
repository, pick another model or revision: llm-redact fetches only the files
the loader names (top-level files, plus a GLiNER2 checkpoint's
`encoder_config/config.json`), never other formats a repository may hold.

## "[detection.ner] hf model '…': model.safetensors.index.json does not name its weight files"

The weight index of a sharded model is not a JSON object whose `weight_map`
names plain file names in the same folder (a name with a `/` or `\` is
refused). Re-fetch the model or fix the folder.

## "[detection.ner] … model '…' … could not be fetched from the Hugging Face Hub: …"

`allow_download = true`, but fetching the model's files failed; the message
ends with the exception type. Common causes: no network access to
huggingface.co, a model id or revision that does not exist, a gated model
without a token, a full disk or a cache the proxy cannot write.

## "[detection.ner] … model '…' is a local directory; a revision in [detection.ner.revisions] applies only to a Hugging Face model id"

`[detection.ner.models]` (or `model`) names a local folder, and
`[detection.ner.revisions]` pins that backend too. A folder is whatever it
holds, so a commit id cannot apply to it: remove the backend's revision. This
holds for a folder whose path reads like a model id (`dslim/bert-base-NER`
under the proxy's working directory) too, even when the revision is the one
the model catalog pins for that id. A folder written by `llm-redact models pull
--to` records its model and revision in its `llm-redact-model.json` instead.

## "[detection.ner] … model: …/llm-redact-model.json: …"

A local model folder carries an `llm-redact-model.json` (written by
`llm-redact models pull --to`, or by a model bundle) that cannot be read as
the folder's identity: not a UTF-8 JSON object, larger than 64 KiB, a
`model_id` that is not a Hugging Face model id, or a `revision` that is not a
full 40-character lowercase commit id (or null). The message names the file
and the problem, never its content. The folder is refused rather than loaded
unidentified: write the folder again with `llm-redact models pull --to`, fix
the file, or delete it (the folder then loads as an unidentified model, to
which the model catalog does not apply).

## "[detection.ner] … model '…' is neither a local directory nor a Hugging Face model id"

The model value is not a folder that exists and not of the form `ORG/NAME`.
Check the path (it is read relative to the proxy's working directory unless
absolute) or the model id.

## "[detection.ner] … model '…' is not a directory: a model folder must be in place when the proxy starts (nothing mounted or copied there?); write one on a connected machine with `llm-redact models pull --to DIR`, carry it here, and check it with `llm-redact models verify --dir`"

The model value is written as a path (absolute, `./…`, `~/…`, or with more
than one `/`), so it names a model folder — never a Hugging Face model id —
and nothing is there. In a container or an air-gapped host this is usually a
volume that is not mounted, or mounted empty: mount the folder `llm-redact
models pull --to DIR` wrote (at the path `--as` named), run `llm-redact models
verify --dir` on it, and start again. The same folder shows as `FAIL  BACKEND:
PATH is not a directory: a local model folder that is not there` in
`llm-redact models pull`, which never fetches a value written as a path.

## "[detection.ner] presidio: cannot keep tldextract (which Presidio's email check uses) from fetching the public suffix list over the network (…); reinstall the presidio extra: uv sync --extra presidio"

The presidio backend replaces tldextract's default extractor (which fetches
the Public Suffix List from the internet on first use, on a request) with one
that reads the snapshot the package ships, and this tldextract could not be set
up that way: it is missing, or not laid out as tldextract 5.x is. The startup
stops rather than let a request reach the network. Reinstall the extra (`uv
sync --extra presidio`, which brings a tldextract Presidio supports).

## "[detection.ner] … model '…' needs code from its repository (… names auto_map); llm-redact never runs model code"

The model's `config.json`, `tokenizer_config.json` or `gliner_config.json`
names Python classes to import from the model repository (`auto_map`).
llm-redact never loads with `trust_remote_code`, so such a model cannot be
used; pick one built on an architecture transformers ships.

## "[detection.ner] … model '…': config.json is not a JSON configuration" / "… cannot be read (…)"

A configuration file in the model's folder is not a UTF-8 JSON object (or is
larger than 4 MiB), or cannot be opened. Re-fetch the model
(`llm-redact models pull`) or fix the local folder.

## "failed to load GLiNER model '…': …"

From `serve` / `serve --check`: the model's files are in place, but GLiNER
could not load them; the message ends with the exception type. Common
causes: damaged files in the cache (fetch them again: `llm-redact models
pull`), a checkpoint the installed gliner version cannot read, or too little
memory.

## "[detection.ner] gliner model '…' has no gliner_config.json" / "… names no base model (model_name) for its tokenizer and encoder configuration"

The folder or repository is not a GLiNER checkpoint (`gliner_config.json`
is missing), or its configuration ships no tokenizer and no `encoder_config`
and does not name the base model to take them from. Check the model id or
folder.

## "[detection.ner] gliner … '…': … names a model type transformers does not know; llm-redact never runs model code"

The GLiNER checkpoint's `encoder_config` (or its base model's `config.json`;
for a `gliner2` model, its `encoder_config/config.json`) names an architecture
the installed transformers does not ship. GLiNER (and GLiNER2)
would build that encoder with `trust_remote_code`, which could run code from
the model repository, so it is refused. Upgrade transformers if the type is
newer than your version (`uv sync --extra gliner`), or pick another model.

## "[detection.ner] gliner model '…' … has no ONNX file '…' ([detection.ner.onnx] gliner)" / "[detection.ner.onnx] gliner needs onnxruntime, which the gliner extra installs"

`[detection.ner.onnx] gliner` names a file the model does not ship (check the
model's "Files and versions" page: Knowledgator's GLiNER-PII models ship
`onnx/model.onnx`, `onnx/model_quint8.onnx` and, except `-large`,
`onnx/model_fp16.onnx`), or onnxruntime is missing — reinstall the extra:
`uv sync --extra gliner` (gliner 0.2.29 and later no longer install
onnxruntime themselves; the `gliner` extra lists it, so an environment that
installed only the `gliner` package lacks it; `llm-redact doctor` FAILs the
gliner backend then). Related: "[detection.ner.onnx] BACKEND: only the
gliner backend loads ONNX weights" and "… must be a .onnx file inside the
model" (no wildcard, no `..`, no absolute path).

## "[detection.ner] gliner base model '…' has no config.json"

The base model a GLiNER checkpoint names lacks the configuration llm-redact
embeds into the assembled folder. Check the `model_name` in the checkpoint's
`gliner_config.json`.

## "[detection.ner] gliner model '…' ships no tokenizer or encoder_config, and the model catalog pins no revision of its base model '…': the newest cached revision of its default branch loads"

A startup warning for a GLiNER checkpoint llm-redact's model catalog does
not know (or knows with another base model): its base model's tokenizer and
configuration load at whatever revision of its default branch the cache
holds. Prefer a catalogued model or a self-contained checkpoint (one that
ships its tokenizer and an `encoder_config`), or a folder written by
`llm-redact models pull --to`.

## `llm-redact doctor` under `models`: "allow_download = true: …" / "allow_pickle_weights = true: …" / "… has no pin: the newest cached revision of its default branch loads; …" / "… is not (completely) in the local Hugging Face cache; the proxy's startup will fetch it (allow_download = true)" / "… takes its tokenizer and encoder configuration from its base model …, whose revision the model catalog does not pin: the newest cached revision loads"

The `models` area of `doctor` lists, for the `gliner`, `gliner2` and `hf`
backends, where each model comes from. Its WARN rows are settings worth a
second look, not errors:

- `allow_download = true`: the proxy's startup may fetch a missing model from
  huggingface.co (the model id, revision and file names; never request
  content). Set it back to `false` once the cache holds the models (`llm-redact
  models pull` fills it).
- `allow_pickle_weights = true`: an `hf` model without safetensors weights
  loads `pytorch_model.bin`, a Python pickle; loading a pickle can run code.
- `… has no pin`: the model is neither pinned in `[detection.ner.revisions]`
  nor in the model catalog, so whichever revision of its default branch the
  cache holds loads. Pin the commit you tested: `llm-redact models pull`
  prints the one it fetches.
- `… is not (completely) in the local Hugging Face cache; the proxy's startup
  will fetch it (allow_download = true)`: the model (or a GLiNER model's base
  model) is missing from the cache at its pin, or present only in part.
  With downloads off that is a FAIL row instead (the startup error "… is not
  (completely) in the local Hugging Face cache, and downloads are off …"
  above); with `allow_download = true` the next startup fetches it (a reload
  never does, so a reload naming it is refused). Fetch it now with
  `llm-redact models pull`, then set `allow_download = false`.
- `… whose revision the model catalog does not pin`: the GLiNER model takes
  its tokenizer and encoder configuration from a base model the catalog does
  not pin (the startup warning below says the same).

A FAIL row there is the startup error of the same text (see the entries
above): the startup would stop on it.

## `llm-redact doctor` under `models`: "…: the local Hugging Face cache was not checked: huggingface_hub is not installed (the … extra installs it)" / `llm-redact models list|verify`: "…: huggingface_hub is not installed (the hf, gliner and gliner2 extras install it)"

doctor, `models list` and `models verify` look models up in the local
Hugging Face cache through `huggingface_hub`, which the `hf`, `gliner` and
`gliner2` extras install. Without it, a Hub model's files are reported
`unchecked`, and `verify` exits 1 (it cannot tell that the model is
complete). Install the backend's extra (`uv sync --extra hf`,
`--extra gliner` or `--extra gliner2`); the `ner` area's FAIL row in doctor
says the same. A model configured as a local folder is checked without it
(the Hub base model of a GLiNER folder is not).

## `llm-redact models`: "llm-redact models: cannot read PATH (…)"

`llm-redact models list`, `verify` and `pull` could not read the
configuration file: the one `--config` names, else the one `LLM_REDACT_CONFIG`
names or the default search finds (the per-user `config.toml`, then, on Linux
and macOS, `/etc/llm-redact/config.toml`). It does not exist (`FileNotFoundError`), is
a folder or may not be read; the message ends with the exception type. A file
that is not UTF-8 text is reported as such, with the offset of its first
invalid byte (see "not UTF-8 text" above). The command
exits 2 without looking at any model — exit 1 is kept for a model that is not
complete. Check the path; `llm-redact config show --path` prints the file the
default search finds.

## `llm-redact models pull`: "FAIL  not every model was pulled; nothing was written to DIR"

A model (or a GLiNER model's base model) could not be fetched — the `FAIL`
line above it names which, and the exception type (no network access to
huggingface.co, a gated model without `HF_TOKEN`, a model id or revision that
does not exist, a full disk), or it lacks a file the loader needs. With
`--to`, nothing is written until every model was fetched, so `DIR` never holds
a half-pulled set. Fix the cause and run `pull` again; what was fetched stays
in the Hugging Face cache.

## `llm-redact models pull --to`: "FAIL  DIR/FOLDER exists and is not a folder `llm-redact models pull --to` wrote; remove it or choose another --to" / "cannot write the model folders to DIR (…)"

`pull --to` replaces a model folder only when it wrote it before (the folder
holds an `llm-redact-model.json`); anything else of the same name is left
alone. Remove it or pull into another directory. Every folder it would
replace is checked, and every new folder written beside the old ones, before
any is replaced, so after this refusal `DIR` is as it was. "cannot write":
`DIR` cannot be created or written (a file of that name, no permission, a
full disk); the message ends with the exception type. When that happens
while the old folders are being replaced, `DIR` is left without its
`llm-redact-models.json` (never with one that describes folders it no longer
holds), and `models verify --dir` fails until a `pull --to` completes: fix
the cause and pull again.

## `llm-redact models pull`: "FAIL  pulling needs huggingface_hub, which the hf, gliner and gliner2 extras install; …" / "--as needs --to" / "--as needs an absolute path: where DIR is mounted for the proxy (for example /models)"

Install the backend's extra on the machine that pulls (`uv sync --extra hf`,
`--extra gliner` or `--extra gliner2`; each brings `huggingface_hub`).
`--as PATH` only says
where the folders written by `--to DIR` will be mounted; give both, and give
`--as` as an absolute path (`/models`, or `C:\models` on Windows). A relative
path would be read against the proxy's working directory, and one such as
`models/hf-dslim--bert-base-NER` also reads as a Hugging Face model id:
wherever that directory holds no such folder, the proxy would take the
carried folder for a Hub repository of that name.

## `llm-redact models verify --dir`: "FAIL  …: FOLDER/FILE: SHA-256 differs from the manifest" (or "size differs", "missing", "not listed in the manifest", "the folder is missing", "FOLDER: the manifest lists no llm-redact-model.json", "FOLDER/llm-redact-model.json: names another model or revision than the manifest", "…/llm-redact-model.json: …")

A folder written by `llm-redact models pull --to` no longer holds exactly what
its `llm-redact-models.json` lists: a file was changed, truncated or removed
on the way (a partial copy, a disk error), or a file was added to a model
folder (one a loader could read). Copy the folder again from the machine
that pulled it, or pull again; do not edit the manifest to match. "names
another model or revision than the manifest" means a model folder's
`llm-redact-model.json` and the manifest disagree; "the manifest lists no
llm-redact-model.json" means the manifest leaves out the file that names the
folder's model (every folder `pull --to` writes holds one and lists it), so
nothing would tie the folder to the model the manifest names; a
`…/llm-redact-model.json: …` problem is that file failing to read as a model
identity (see "[detection.ner] … model: …/llm-redact-model.json: …" above).
A folder that matches the manifest but lacks what its loader needs (a
hand-written manifest) fails with the loader's own message.

## `llm-redact models verify --dir`: "no llm-redact-models.json in DIR" / "… cannot be read (…)" / "… is larger than 4194304 bytes" / "… is not a UTF-8 JSON document" / "… is not an llm-redact models manifest" / "schema N is not one this llm-redact reads" / "…: models must be a list" / "…: two models share a folder" / "models[I]…"

The directory holds no manifest, or one this version cannot read: a file it
may not read (the message ends with the exception type), one larger than 4
MiB (a manifest lists tens of files; this is not one `pull --to` wrote), not
a UTF-8 JSON object of kind `llm-redact-models`, a newer schema (upgrade
llm-redact), a `models` value that is not a list, two entries naming the same
model folder, or an entry that is not well formed (`models[I]` that is not
an object, a backend other than `gliner`, `gliner2` or `hf`, a folder name
that is not a single plain name, a file path that is absolute or contains
`..`, a path listed twice, a size or SHA-256 of the wrong shape). Point
`--dir` at the folder `models pull --to` wrote (the one holding
`llm-redact-models.json`), or pull again.

## `[detection.ner] BACKEND model 'ID' has model catalog status "restricted": …`

A startup warning (also a `doctor` WARN under `models`): llm-redact's model
catalog lists the configured model as restricted, and the rest of the line
states the facts it records, with the model card's link and the date they
were checked: a non-commercial or not OSI-approved license, training data
generated with Llama models or released under a restrictive license, a
backbone, or a need for code from the model's repository. llm-redact still
loads the model — the catalog never refuses one — so whether those terms fit
your use is for you to decide. To silence the warning, pick a model the
catalog lists as vetted (docs/detection.md "The model catalog").

## "[detection.ner] BACKEND model '…' refused by the model-load policy: …"

A plugin's model-load policy (llm-redact-pro's `[models]` section, for
example) refused the configured NER model; the rest of the line is the
policy's own reason, such as a license outside its allowed list, a lineage
tag it denies or a file that differs from a verified bundle. The model was
not loaded: `serve` and `serve --check` refuse to start, a reload keeps the
running configuration, and the config editor answers 400. Choose a model the
policy allows, or change the policy (for `[models]`, see llm-redact-pro's
docs/model-bundles.md). docs/detection.md "Model-load policies (plugins)"
says when the policy is asked.

## "[detection.ner] BACKEND model '…': the model-load policy failed (TYPE); the model is not loaded" / "… the model-load policy answered neither None nor a reason (TYPE); the model is not loaded"

The installed plugin's model-load policy raised an exception (TYPE names it)
or answered something other than None or a non-empty reason. A policy never
fails open, so the model is refused as if the policy had said no. This is a
fault in the plugin (or a plugin and core version that do not match):
upgrade llm-redact-pro, or report it with the exception type.

## "[detection.ner] BACKEND: MODEL needs DIST >= VERSION (model catalog), but DIST VERSION is installed; upgrade it: …" / `llm-redact doctor` under `models`: "…: … needs DIST >= VERSION (model catalog), …"

The model catalog records that the configured model needs a newer library
than the one installed — for example `openai/privacy-filter` is a model type
transformers knows from 5.6.0 on, and the Knowledgator `-edge` and `-small`
GLiNER models and `kalyan-ks/ettin-68m-nemotron-pii` are built on ModernBERT
encoders, which transformers knows from 4.48.0 on (the `hf` and `gliner`
extras allow older releases). The startup (`serve`, `serve --check`), a
reload, the config editor's dry run and `llm-redact preview` refuse to build
the backend with the first message, before any weights load; doctor shows
the same line as a FAIL. Upgrade the library as the line says (or with
`pip install -U DIST`), or pick another model.

## "[detection.ner] gliner model '…': cannot assemble its local folder under … (…)"

llm-redact could not write the self-contained GLiNER folder it builds from
the checkpoint and its base model (under `$XDG_DATA_HOME/llm-redact/models/`).
Make that directory writable for the proxy's user (the systemd unit and the
Helm chart already allow the data directory), or free disk space.

## "[detection.ner] gliner2 model '…' has no …; a GLiNER2 checkpoint ships its configuration, its encoder configuration and its tokenizer"

From `serve` / `serve --check`, `llm-redact doctor` (`models`) and
`llm-redact models list|verify|pull` with the `gliner2` backend: the model's
local folder lacks `config.json`, `encoder_config/config.json` or
`tokenizer_config.json`. A GLiNER2 checkpoint (Fastino's, or one trained with
the gliner2 package) ships all three, and llm-redact loads it only from its
own files, so nothing is fetched at load time. Check the folder (a GLiNER
checkpoint belongs to the `gliner` backend), copy the missing files in beside
the weights, or write the folder again with `llm-redact models pull --to`. A
cached snapshot of a Hub model that lacks one of them (an interrupted
download) is not cached instead: the message ends with `; missing: …` and
`llm-redact models pull` fetches it (see "… is not (completely) in the local
Hugging Face cache …" above); with `allow_download = true` the repository
itself lacks it ("… its repository lacks what the loader needs: …").

## `backend = "gliner2" but the gliner2 extra is not installed; install it: uv sync --extra gliner2`

From `serve` / `serve --check` with the `gliner2` backend: the gliner2 package
(or torch or transformers, which it imports, or peft, which it imports when it
loads the model) is missing; `llm-redact doctor` checks gliner2, peft and
torch. Install the
extra: `uv sync --extra gliner2` (or `pip install 'llm-redact-proxy[gliner2]'`;
on a CPU-only host take torch from the PyTorch CPU index first, see
docs/dependencies.md).

## "failed to load GLiNER2 model '…': …"

From `serve` / `serve --check`: the model's files are in place and checked,
but GLiNER2 failed to build the model; the message ends with the exception
type. Common causes: damaged files in the cache (pull the model again), a
checkpoint the installed gliner2 version cannot read (the extra needs gliner2
2.0 or newer), or too little memory.

## "[detection.ner] … model '…' needs huggingface_hub, which the hf, gliner and gliner2 extras install; install the backend's extra" / "backend = \"gliner\" needs transformers, which the gliner extra installs" / "backend = \"gliner2\" needs transformers, which the gliner2 extra installs"

The `huggingface_hub` package (or, for a GLiNER or GLiNER2 model's
configuration check, `transformers`) is missing, although the `hf`, `gliner`
and `gliner2` extras install them. Re-install the backend's extra: `uv sync
--extra hf`, `uv sync --extra gliner` or `uv sync --extra gliner2`.

## "[detection.ner.llm] url is off loopback, and the model server receives the scanned text UNREDACTED; a remote server needs allow_remote = true and https"

From `serve` / `serve --check`, a reload and `llm-redact doctor` with
`[detection.ner.llm]` present: the `llm` backend's server reads every string
it scans unredacted, so `url` must name a loopback host (`127.0.0.1`, `::1`,
`localhost`). A server elsewhere is accepted only with `allow_remote = true`
AND an `https://` URL — plain http off loopback is refused even with
`allow_remote`, as is a URL carrying credentials, a query string or a
fragment, and one ending in `/api` (Ollama) or `/v1` (OpenAI-compatible):
`url` is the server's base URL, the backend adds the API's paths. Any
other host name counts as off loopback (it is never resolved to prove it is
not): write the address.

## "[detection.ner.llm] model is required with the \"llm\" backend" / "[detection.ner.llm] digest is required with api = \"ollama\": …" / "[detection.ner.llm] digest must be the 64-character hex digest /api/tags reports for the model …"

The `llm` backend is enabled without the model its server runs, or, on
Ollama, without the model's digest. Pull the model on the server (`ollama
pull MODEL:TAG`), then read its digest from the server's model list —
`curl -s http://127.0.0.1:11434/api/tags` shows each model's `digest`, 64 hex
characters — and set both in `[detection.ner.llm]` (`sha256:` in front is
accepted). `ollama list` shows only the first 12 characters, which are
refused. An OpenAI-compatible server (`api = "openai"`) reports no digest, so
`digest` is refused there ("… reports no model digest …"): the model name is
checked against its `/v1/models`.

## "[detection.ner.llm] model 'MODEL' at URL: the model server's model list could not be read (…); is the server running?"

From `serve` / `serve --check`, a reload, the editor's dry run, `llm-redact
preview` and `llm-redact doctor` (`llm`): before the `llm` backend is built,
the server must answer its model list (Ollama's `/api/tags`, an
OpenAI-compatible server's `/v1/models`) within 10 seconds (or `timeout_ms`
when that is shorter). The parenthesis names what failed: a connection
fault by its exception type (`ConnectError`: nothing listens at `url`),
`timeout`, `HTTP NNN` (a redirect included: none is followed), or
`unreadable model list`. Start the server, check `url` and `api` (by
default Ollama listens on port 11434, vLLM on 8000, llama.cpp's server on
8080, LM Studio on 1234), and check that no proxy is needed to reach it: the
backend ignores `HTTP_PROXY`/`HTTPS_PROXY` and connects to `url` directly. A
startup stops; a reload keeps the running configuration.

## "[detection.ner.llm] model 'MODEL' at URL: the server does not serve this model (llm-redact never pulls one)" / "… the server's model has a different digest than [detection.ner.llm] digest (re-tagged or updated since the pin was written) …"

The server answered, but its model list lacks `model` (spelled as the
server names it; on Ollama a name without a tag means `:latest`), or — on
Ollama — the model under that name now has another digest: it was pulled
again, updated or re-tagged since the digest was pinned. llm-redact never
pulls a model and never follows a moved tag. Check what the model is now
on the server, then pull the model you meant or pin the digest `/api/tags`
now reports for it.

## "llm-redact: the llm detector could not read this request (…); the request was not forwarded" (HTTP 503)

The `llm` backend's server failed on one of the request's strings with
`on_error = "block"` (the default), so the request was refused before
anything reached the provider (counted under
`llm_redact_local_refusals_total{kind="detector_unavailable"}`; a realtime
connection is closed 1011 with "the llm detector could not read this
frame"). The parenthesis names the failure: `timeout` (the string, every
window of it, took longer than `timeout_ms`; the first string after Ollama
unloaded an idle model also waits for it to load), `HTTP NNN` (`HTTP 401` or
`HTTP 403`: the server requires a key — set `api_key_env` — or refuses the
one it was given), a connection fault by its exception type, `unreadable
answer` (not the JSON the request asked for — a model or server version
without structured output), `encoded answer` (the server compressed it
although asked not to), `answer too large`, `too many entities`, or `circuit
breaker open`: `breaker_failures` (default 3) earlier strings in a row failed
on a timeout, connection fault or HTTP 5xx and opened the backend's circuit
breaker, and until `breaker_seconds` (default 30) have passed every string
that needs the server fails at once without asking it; then the next
string's call probes the server, and an answer closes the breaker (`/status`
`detection.ner.backends.llm.breaker` shows its state, the `failures` in a
row against its `threshold` and `retry_in_seconds`, and `llm-redact status`
a posture line while it is open). The proxy logs one WARNING per outage (`llm NER backend: model
'MODEL' at URL failed (…)`, naming the breaker when it opened) and an INFO
line when the server answers again; `errors` in `/status` `detection.ner`
and `llm_redact_ner_errors_total` count each string (`breaker_opens` and
`breaker_short_circuits` the breaker's part). Fix the server, raise
`timeout_ms` (or `breaker_failures`, when single strings that make the model
time out keep opening it), or set `on_error = "skip"` to forward such requests with the
other detectors' findings — a coverage opt-out, shown by `llm-redact status`
and `doctor`. `llm-redact preview` prints `UNAVAILABLE: …` and exits 1 for
the same failure.

## "[detection.ner.llm] api_key_env: the environment variable NAME is unset or empty" / "… holds a character a bearer token cannot carry (only visible ASCII) …"

From `serve` / `serve --check`, a reload that changes `[detection]`, the
editor's dry run, `llm-redact preview` and `llm-redact doctor` (`llm`):
`api_key_env` names the variable holding the key the model server requires,
and the process building the backend does not have it, has it empty, or has
one with a blank, a control character or a non-ASCII character inside (edge
blanks are trimmed). Export it in the environment `serve` runs in — a
service unit's `Environment=`/`EnvironmentFile=`, a container's `-e` or
Secret — or remove `api_key_env` when the server needs no key. A startup
stops; a reload keeps the running configuration (and the key it was built
with), and since a running proxy's environment cannot change, a variable
exported after the start takes a restart. The message names the variable,
never its value.

## "[detection.ner] a reload cannot start the llm backend …" / "config reload: detection.ner.llm.url changes require restart"

The `llm` backend's `url`, `allow_remote` and `api_key_env` — where it
sends every scanned string unredacted, and which variable's value it sends
there as its key — take a restart, although the rest of `[detection]`
reloads hot. A reload (SIGHUP, the llm-redact-pro config editor) that changed
them keeps their running values — the ones the proxy started with —, applies
the rest and names each kept key (`detection.ner.llm.url`,
`detection.ner.llm.allow_remote`, `detection.ner.llm.api_key_env`) in its
"require restart" warning. A reload starts the backend — `"llm"` added to
`[detection.ner] backends`, NER switched on with it, its table added, or
any of these after a reload stopped it — only at the values the proxy
started with, also on a proxy started without it: there they are those of
a `[detection.ner.llm]` table the startup file held while the backend did
not run (NER off, or `"llm"` not among `[detection.ner] backends`), or the
defaults (Ollama on loopback, no key) when it held none.

`config reload failed; keeping current config: [detection.ner] a reload
cannot start the llm backend at other values than the proxy started with:
detection.ner.llm.url changed (…)` (the editor's 400): this reload would
start the backend with the named keys changed. Set them back to the
values the proxy started with and reload again to start it there, or
restart the proxy (`serve --check` first) to start it at the new ones.

A reload the kept `url` makes invalid is refused too (`url is the server's
base URL, without /v1 … — the running url is kept on a reload`: a changed
`api`); restart the proxy to apply the file as written. Each message names keys,
never a value. A start the reload allows builds as the startup does: an
unset key variable (above), a server that does not answer or no longer
serves the pinned model refuses it with the running configuration kept.

## "[detection.ner.llm] api_key_env must name an environment variable …" / "… must not name an LLM_REDACT_ variable …"

`api_key_env` takes a variable's NAME (letters, digits and `_`, not starting
with a digit), never the key itself — put the key in the environment and
its variable's name here. A name starting with `LLM_REDACT_` is refused:
those variables hold llm-redact's own settings and keys (the vault and
audit keys), which must never reach a model server; use a name of the
server's own, such as `VLLM_API_KEY`.

## Tool sees `«EMAIL_001»`-style tokens in responses

A placeholder reached the tool unrestored. Almost always one of: the
response came through a DIFFERENT session than the request (per-conversation
mode after a history compaction — visible as `compaction_forks` in
`/__llm-redact/status`), or the tool mangled the token beyond the fuzzy
grammar (bracket swaps like `[EMAIL_001]` are deliberately never restored).
An unrestored token is the fail-safe outcome — the value it hides was
never exposed.

## Nothing is being redacted

Check the posture block in `llm-redact status` (or `doctor`): warn-mode
rules, `[providers.NAME] detection = false`, MCP exempt servers, and
language-scoped-out rules all deliberately forward values and are loudly
listed there. If posture is clean, confirm the tool actually points at the
proxy: `llm-redact run -- <tool>` injects the variable for you, and the
recent-request feed (`GET /__llm-redact/recent`, or `/llm-redact:recent`
in an agent) shows whether traffic is arriving at all.

## NER bench: "the NER bench needs [detection.ner] enabled = true in the config it scores"

`python -m llm_redact.bench.ner --config PATH` measures NER models, so the
config it scores must enable them (`[detection.ner] enabled = true`, with
the backends and entities to measure). The regex rules alone are measured by
`python -m llm_redact.bench`. See [ner-bench.md](ner-bench.md).

## NER bench: "no thresholds for [CONFIG.DATASET] in bench/ner_thresholds.toml; record a baseline from this run's report"

`--check` found no recorded floors and ceilings for this configuration and
dataset; a run with nothing recorded fails rather than passing unmeasured.
Record a baseline as [ner-bench.md](ner-bench.md#recording-a-baseline)
describes, or drop `--check` to only print the report.

## NER bench: "TYPE recall X is below the floor Y" / "TYPE type_leak_max: X is above the ceiling Y" / "leak_max: X is above the ceiling Y" / "over_redaction_max: …" / "structured regressions: N gold spans the rules alone find exactly are lost with NER on (allowed M)"

`--check` measured this configuration on this dataset below a recorded floor
or above a recorded ceiling of `bench/ner_thresholds.toml`
(`TYPE exact_recall` is the same gate on exact spans). Something changed what
the model finds: its revision or precision, the decoding, a window, the label
policy or the entities the configuration asks for. Read the report (types,
counts and rates, never text) and run with `--dump-errors` (to a file outside
the repository) to see the misses; then either fix the regression, or — when
the new numbers are the correct ones, after a model or decoder change you
reviewed — record the baseline again as
[ner-bench.md](ner-bench.md#recording-a-baseline) describes, in the same
change and with the reason. Never lower a floor only to get green. The last
form means a model span replaced the exact match of a regex rule (a wider
span won overlap resolution): `--dump-errors` lists them as `regression`
records; narrow the entities, fix the label map, or accept a documented
number with `structured_regressions_max`.

## NER bench: "recall floor for TYPE cannot be checked: the run holds no gold spans of TYPE"

The thresholds entry sets a floor for a type the scored samples never
contain (a `--limit` too small, or a dataset without that type). Raise
`--limit`, or remove the floor from that dataset's entry.

## NER bench: "type_leak_max for TYPE cannot be checked: the run holds no gold characters of TYPE"

The entry sets a per-type leak ceiling for a type the scored samples never
contain, as for a recall floor above: raise `--limit`, or remove that type
from the entry's `type_leak_max`.

## "FAIL  no CPU wheel hash recorded for torch X: add every wheel of it from https://download.pytorch.org/whl/cpu/torch/ to CPU_WHEELS (scripts/cpu_torch.py)"

`scripts/cpu_torch.py requirements` (the `-ner` image build, the release
SBOM, the CI `airgap`, `ner-models` and `ner-eval` jobs through
`scripts/ner_ci_env.sh`, and the offline wheelhouse recipe) installs torch
at the version `uv.lock` pins from the PyTorch CPU index, hash-checked
against the SHA-256 table `CPU_WHEELS` records, and refuses a locked torch
version the table does not cover (after `uv lock` moved torch). Replace the
table with every wheel of the new version as
`https://download.pytorch.org/whl/cpu/torch/` lists them (`sha256sum`
format: digest, two spaces, wheel file name), and check at least one
against the downloaded file. `tests/test_cpu_torch_script.py` fails until
the table matches `uv.lock`. A hash that does not match fails the install:
never remove `--require-hashes` to get past it.

## NER bench: "--dump-errors must name a file outside any git work tree"

`--dump-errors` writes dataset text, so it refuses a path inside a git
repository, where the file could be committed. Write it under `/tmp` or your
home directory, and delete it when done.

## NER bench: "cannot write --dump-errors file: refusing to write the dump through a symlink"

`--dump-errors PATH` truncates and rewrites PATH, so it will not follow a
symbolic link (the link's target could be a file you did not mean to
overwrite). Name the real file, or remove the link, and run again; the run
itself finished, only the dump was refused.

## NER bench: "--fp-corpus DIR is not a directory"

`--fp-corpus` takes the directory of negatives to scan, normally
`bench/fp_corpus` in a checkout of the repository (it is not part of the
installed wheel). Run it from a checkout or pass the path of a directory
that exists.

## NER bench: "dataset 'NAME' holds real data; --dump-errors would write its text to disk: add --allow-real-data-dump to confirm"

The dataset holds real text (real prompts, code or documents). Its errors
are written only when you confirm with `--allow-real-data-dump`; the file is
private (mode 0600) and belongs outside every repository.

## NER bench: "no NER ceilings for [CONFIG] in bench/ner_ceilings.toml; record a baseline from this run's report"

`--fp-corpus … --check` found no section for this configuration in the
ceilings file; a run with nothing recorded fails. Run it without `--check`,
read the per-file counts, and record a section as
[ner-bench.md](ner-bench.md#false-positives-on-agent-traffic---fp-corpus)
describes.

## NER bench: "FILE: TYPE found N, ceiling M (lines …)" / "bench/ner_ceilings.toml [CONFIG] names FILE, which is not in the corpus"

The model adds more detections of that type to that negatives file than
its recorded ceiling allows (a file or type with no ceiling allows none):
read the lines named, decide whether the hits are legitimate (raise the
ceiling, with the reason in the commit) or a regression (fix the
configuration). The second message names a ceiling for a file that no
longer exists: remove the stale entry. A configuration whose model is
int8-quantized and whose counts differ between CPU types can set
`per_file = false` in its section to gate the rate per 100 KB alone
(`per_file = false gates nothing without per_100kb_max` means the rate is
missing; docs/ner-bench.md says when this is warranted).

## NER bench: "downloading a dataset needs huggingface_hub; install the bench-data extra: uv sync --extra bench-data" / "reading a parquet dataset needs pyarrow; …"

Published datasets (`openpii`, `nemotron`, …) are fetched and read with the
`bench-data` extra's packages, which a default install does not carry. Run
`uv sync --extra bench-data` (or `pip install 'llm-redact-proxy[bench-data]'`)
and retry. The generated datasets (`synthetic`, `rules`) need neither.

## NER bench: "could not download FILE of REPO at revision REVISION: ERRORTYPE"

The bench asked the Hugging Face Hub for one file of a dataset at its pinned
revision and the download failed (no network, a proxy refusing the host, a
full disk). Files already in the cache directory are reused, so a machine
without network access can run a dataset whose cache was filled elsewhere:
copy `${XDG_CACHE_HOME:-~/.cache}/llm-redact/bench-datasets` across, or
point `--cache-dir` at the copy. `LocalEntryNotFoundError` means the Hub
client was offline (`HF_HUB_OFFLINE=1` in the environment) and the file is
not in the cache; the bench downloads a dataset before it loads the models,
whose loading switches the process offline.

## NER bench: "--cache-dir must be outside any git work tree"

Downloaded datasets are never committed, so the bench refuses a cache inside
a git repository. Use the default cache or a directory outside the
repository.

## NER bench: "--language: dataset 'NAME' has no language to filter on"

`--language` keeps the rows of one language and works only for datasets that
record one (`--list-datasets` marks them). Drop it for the others.

## NER bench: "privy: cannot read privy-dataset.zip: …" / "privy: a data file …" / "PUPA: cannot read FILE: …"

A downloaded dataset file is not what its pinned revision holds: a truncated
download, a damaged cache entry or a file edited by hand. Delete the
dataset's entry under the cache directory
(`${XDG_CACHE_HOME:-~/.cache}/llm-redact/bench-datasets`, or your
`--cache-dir`) and run again to download it afresh.

## NER bench: "dataset 'creddata' reads a local checkout: pass --data-dir" / "CredData: --data-dir must name a CredData checkout with a meta/ directory"

CredData is not downloaded by the bench: clone it, run its own
`download_data.py`, and pass the checkout with `--data-dir`
([ner-bench.md](ner-bench.md#creddata)). `--data-dir` must point at the
CredData directory itself (the one holding `meta/` and, after the
download, `data/`). Rows whose files the download did not produce are
skipped and counted.

## NER bench: "--data-dir applies only to datasets read from a local checkout"

Only `creddata` reads a local checkout; the other datasets are generated or
downloaded. Drop `--data-dir`, or add `--dataset creddata`.

## NER bench: "CredData: cannot read meta/FILE.csv: …"

A CredData metadata file lacks the columns the adapter reads (`FilePath`,
`LineStart`, `LineEnd`, `GroundTruth`, `ValueStart`, `ValueEnd`) or is not
valid UTF-8 CSV — a checkout of a CredData version whose format changed, or
a damaged file. Check out the commit named in
[ner-bench.md](ner-bench.md#creddata).

## NER bench: "dataset 'agent-eval' reads a local file: pass --path" / "agent-eval: --path must name the frozen set …"

The agent-traffic evaluation set is private and never downloaded: the bench
reads it from the file `scripts/pii_corpus/review.py freeze` wrote
([ner-bench.md](ner-bench.md#the-agent-traffic-evaluation-set)). Pass that
file with `--path` (for example
`--path ~/.local/share/llm-redact/pii-corpus/agent-eval.jsonl`); a path
that does not exist or is a directory is refused the same way.

## NER bench: "--path applies only to datasets read from a local file"

Only `agent-eval` reads a local file; the other datasets are generated,
downloaded or read from a checkout (`--data-dir`). Drop `--path`, or add
`--dataset agent-eval`.

## NER bench: "agent-eval: cannot read FILE.manifest.json …" / "agent-eval: FILE.manifest.json is not a llm-redact-agent-eval/1 manifest"

A frozen set is scored only beside the manifest `review.py freeze` wrote
for it (`FILE.manifest.json`, format `llm-redact-agent-eval/1`). The file
named by `--path` is not a frozen set — a `generate.py` output or a
`review.py` verified file, which have no such manifest — or its manifest was
moved, renamed or replaced. Point `--path` at the frozen file, or freeze the
verified rows again (`review.py freeze VERIFIED.jsonl --out FROZEN.jsonl`).

## NER bench: "agent-eval: FILE does not match the SHA-256 in FILE.manifest.json; a frozen set changes only by freezing it again"

The frozen file changed after it was frozen (an edit by hand, a line-ending
conversion, a partial copy), so scores would no longer describe the set its
manifest records. Restore the frozen file from where you keep it, or freeze
the verified rows again with `review.py freeze … --force`, which writes a
new file and manifest together.

## NER bench: "--fp-corpus and --latency are separate runs; pick one" / "--dump-errors applies to dataset and --fp-corpus runs"

`--latency` times NER; it scores nothing and dumps nothing. Run it on its
own, and run `--fp-corpus` or a dataset (with `--dump-errors` if wanted)
separately.

## NER bench: "p50_ms at N characters: X ms is above the ceiling Y ms"

The full pipeline's median per-string time crossed the ceiling recorded in
`[CONFIG.latency]` of the thresholds file. Latency depends on the CPU the
report names: compare like with like before treating it as a regression,
and raise the ceiling (with the CPU in its `note`) when the machine changed.

## NER bench: "[CONFIG.DATASET] in bench/ner_thresholds.toml: unknown key(s) […]" / "… must be a table of type = floor" / "… must be a number" / "[CONFIG] FILE must be a table of type = maximum" / "unknown latency key(s) […]" / "PATH not found"

A gate file (`bench/ner_thresholds.toml`, `bench/ner_ceilings.toml`, or the
file named by `--thresholds` / `--ceilings`) is not what the bench reads. The
bench refuses to guess: a misspelled key would silently gate nothing. The
message names the section and the key; the keys, their shapes and an example
are in [ner-bench.md](ner-bench.md#the-gate-benchner_thresholdstoml) (recall
and leak gates, latency ceilings) and
[ner-bench.md](ner-bench.md#false-positives-on-agent-traffic---fp-corpus)
(ceilings per file and type). `PATH not found` / `PATH: <TOML error>` is the
file itself missing or not valid TOML. Other shapes it refuses read
`type_leak_max must be a table of type = ceiling`, and in the ceilings file
`[CONFIG] FILE TYPE must be an integer` and
`[CONFIG] per_100kb_max must be a number`, and in the latency table
`p50_ms must be a table of length = milliseconds` (`p95_ms` likewise).

## NER bench: "--config PATH is required (a config with [detection.ner] enabled)"

Every run but `--list-datasets` scores a configuration: pass `--config` with
the llm-redact config to measure (for example a file of `bench/configs/`).

## NER bench: "unknown dataset 'NAME'; known datasets: …" / "dataset 'NAME' has no split 'SPLIT'; its splits: …"

`--dataset` takes `NAME` or `NAME:SPLIT` from the list the message prints
(`--list-datasets` shows each with its splits, license and attribution). The
names are lower case (`openpii`, `nemotron`, `privy`, `pupa`, `mapa`,
`creddata`, `agent-eval`, `synthetic`, `rules`).
