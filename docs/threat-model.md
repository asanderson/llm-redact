# Threat model

What llm-redact defends against, what it deliberately does not, and why.
This is the reference for [SECURITY.md](SECURITY.md)'s scope section.
The request-path gates this model implies — each policy decision point
and enforcement point, mapped to code — are diagrammed in
[security-dataflows.md](security-dataflows.md), and each boundary below
maps to the test that guards it in
[security-testing.md](security-testing.md).

## Purpose and security goal

llm-redact sits between an agentic tool (Claude Code, Codex CLI, and
similar) and an LLM provider's API. Its single security goal:

> **Private values in request bodies must not reach the provider; the
> mapping from placeholder to real value must never leave the machine.**

Everything else — availability, latency, even correctness of responses —
is subordinate to that goal. The proxy fails *closed* wherever the goal is
at stake (oversized bodies are rejected rather than forwarded unredacted;
a wrong vault key aborts startup rather than serving garbage) and fails
*open* only where it is not (unrecognized traffic passes through verbatim
— to the provider it is positively attributed to, never a guessed one —
because breaking the tool teaches users to bypass the proxy; a recognized
route forwards only a request body the proxy read — one it cannot read is
refused, not forwarded unscanned).

## Assets

1. **The secret values themselves** (API keys, emails, PII) — in flight,
   in the vault, and in whatever the proxy writes to disk.
2. **The vault mapping** (placeholder ↔ value). Equivalent in sensitivity
   to the values: anyone holding it can reverse every past redaction.
3. **Optional WebUI state** — raw prompts, restored answers, accounts,
   exports and caches in the separate frontend's storage and backups.
   Provider-bound redaction does not sanitize client-side state.
4. **Traffic metadata** (what tools were used when, which detector types
   fired). Lower sensitivity, still guarded: opt-in audit, counts only.

## Trust boundaries and assumptions

- **The machine is single-user and not already compromised.** The proxy
  runs as the same user as the tools it serves. A same-UID attacker can
  read the vault file, the process memory, and the tool's own credentials
  — no useful boundary exists there, and we do not pretend to provide one.
- **The proxy binds 127.0.0.1 by default, and a wider bind is fail-closed
  behind mutual TLS.** `serve` refuses any non-loopback host unless
  `[tls]` provides certfile, keyfile, AND client_ca — every connecting
  client must present a certificate the CA signed, because a network
  client of the proxy can read rehydrated secrets and edit detection
  config. Server-only TLS (no client_ca) is allowed on loopback, where
  the sniffer it would counter already implies same-UID compromise. In
  containers the bind is 0.0.0.0 *inside the container netns* with a
  documented loopback-only publish spec (`-p 127.0.0.1:8787:8787`); the
  image sets `LLM_REDACT_INSECURE_BIND=1` for exactly that confined case,
  and setting it anywhere else is on the operator.
- **The LLM provider is honest-but-curious.** We keep values away from it;
  we do not defend against a provider actively attacking the client.
- **The agentic tool is trusted.** It holds the API credentials and the
  user's files; the proxy adds privacy, not sandboxing.
- **The `llm` NER backend's model server, when enabled, is trusted with the
  unredacted text** it is asked to read (opt-in, off by default): it is
  the operator's own server, on loopback unless `allow_remote = true` and
  https. Its ANSWERS are not trusted — see "Contextual values" below.
- **The browser is hostile.** Any web page can issue requests to
  127.0.0.1. This is the one boundary where an active network attacker is
  in scope — see "Requests from web pages" and the local ops surface
  below.

### Optional Open WebUI deployment

The [Open WebUI recipe](openwebui.md) remains within the single trusted
local-user assumption. Its browser UI reaches a fixed loopback Caddy
frontend; the WebUI backend has only an internal Docker network and
calls the proxy over HTTP. The proxy additionally joins the provider
egress network. Caddy forwards only to WebUI, including its Socket.IO
WebSocket connection; it is not an outbound forward proxy.

WebUI is a trusted client that holds the provider key and sees originals
and restored answers. Its account login does not identify a proxy user:
all chats share the recipe's static vault namespace. Other containers on
the internal network are trusted too. This is confinement of a local
backend, not remote access authorization or protection from arbitrary
local software. The user's browser is not firewalled by that network.

Direct browser connections, the separate Ollama connector, tools, search,
file/RAG ingestion and audio are disabled or outside supported scope.
`ENABLE_PERSISTENT_CONFIG=false` stops an old database provider URL
replacing the supplied proxy URL at startup; an administrator can still
change runtime settings. Offline mode and UI permission flags are not
network enforcement. The [verification harness](openwebui.md#automated-verification)
checks a seeded direct-provider URL, blocked backend egress, restored UI
text and failure without a live proxy. Its synthetic fixture coverage is
not assurance for untested integrations or a different image.

## Defenses at each boundary

### Requests from web pages (the operator's browser)

The attacker: **a web page the operator's browser visits** — any site, an
ad, a compromised page. It can reach the proxy on 127.0.0.1 even though
the operator never pointed anything at it:

- a "simple" cross-origin request (a `text/plain` POST, a GET) needs no
  CORS preflight, so it is sent without asking;
- a CORS request carrying headers (an API key) used to have its preflight
  forwarded to a CORS-friendly upstream, and the upstream's
  `Access-Control-Allow-Origin` passed back — the page could read the
  answer;
- **DNS rebinding** re-resolves the attacker's own name to 127.0.0.1, so
  the page becomes same-origin with the proxy and reads every answer;
- a **WebSocket** handshake gets no CORS at all: any page can open
  `ws://127.0.0.1:8787/v1/realtime` and read every frame.

What the proxy lends such a request, and why each matters:

- **The vault.** Every rehydrating route restores the operator's values
  into whatever the upstream sends back. A page with its OWN provider key
  that asks a model to repeat `«EMAIL_001»` (or stores a Response
  containing it and fetches it back) would read the operator's secret —
  the vault would leave the machine token by token. This holds for every
  provider and every credential mode.
- **A credential the proxy holds.** Under `auth = "identity"` (Bedrock,
  Vertex AI, Azure OpenAI) or a routed plan spending an operator key
  (llm-redact-pro routing, brokered keys), the page spends it: invocations,
  async jobs, stored objects, realtime sessions.
- **Network access.** A keyless upstream only the proxy should reach (a
  local Ollama, a vLLM or LM Studio server). The proxy also rewrites
  `Host` when forwarding, which defeats Ollama's own DNS-rebinding check.

An access gate with *ambient* credentials (client certificates, Basic
auth, an access proxy's cookie) does not stop any of this: the browser
attaches them to the page's requests by itself.

The defense (`proxy.request_origin_refusal`, applied to every HTTP request
and WebSocket upgrade bound for an upstream, before any credential fetch
or upstream contact):

- A request carrying **browser markers** — `Origin` or any Fetch Metadata
  (`Sec-Fetch-*`) header; page script can neither set nor remove either —
  must be addressed to a host name the proxy answers to (127.0.0.1,
  localhost, ::1, its bind host, `allowed_hosts`, the access gate's public
  origin), carry only its own origin (exact scheme, host and port — API
  routes have no CSRF token to cover a same-host page on another port),
  and a `Sec-Fetch-Site` of `same-origin` or `none`. The one exception is
  the operator's opt-in `allowed_origins`: a page whose `Origin` matches a
  listed origin exactly is served although it is cross-site (its Origin,
  which page script cannot forge, vouches for it) — the Host rule still
  holds, and a request without an `Origin` is never taken for a listed
  one.
- A request that would spend a credential the proxy holds must name such
  a host even without browser markers (a browser lacking Fetch Metadata
  sends none on a same-origin GET) — unless it arrived over **TLS**: a
  browser verifies the proxy's certificate against the name it resolved,
  so a rebound page never reaches a TLS listener, and a team server's
  clients may use any name its certificate covers.
- Refusals are a recorded, provider-shaped **403** over HTTP and an
  accept-then-close **1008** on a WebSocket, counted by kind in `/status`
  `request_origin_refusals_total`; the answer and the log line name the
  kind only, never the Host or Origin the request carried. The WebSocket
  check runs first, so a page learns nothing about the routes behind it.

CLI tools and SDKs send no browser markers, so they are unaffected —
including when they reach the proxy by an alias (a compose service, a
Kubernetes Service, `host.docker.internal`) on their own credential. An
alias that spends a credential the proxy holds over plain HTTP is listed in
`allowed_hosts` ([deployment.md](deployment.md#host-names-the-proxy-answers-to-allowed_hosts)).
By default, a browser-based client served from another origin (a web chat
UI, a browser extension, an Electron renderer) cannot use the proxy: it is
indistinguishable from the attacker above. An operator who trusts one lists
its exact origin in `allowed_origins`
([deployment.md](deployment.md#browser-apps-on-other-origins-allowed_origins)),
knowing what that grants: the page — and any code that runs on its origin
— reads restored values back and spends every credential the proxy holds.
Only http(s) origins can be listed, plain http only on this machine
(anyone on the network path can serve a remote http origin), never the
opaque `null` origin; the reserved `/__llm-redact/*` endpoints never
consult the list, and the proxy stays transparent to CORS (the provider's
own answer decides whether the page may read a response).

### Realtime WebSocket connections

- Same trust story as HTTP: the relay listens on the same loopback/mTLS
  bind, forwards auth (headers, `?key=` queries, subprotocol keys)
  untouched and unlogged, and verifies the upstream wss certificate
  against system CAs.
- Fail-closed edges: unknown WS paths are refused (there is no default
  WS upstream), disabled providers are refused, and without the
  `realtime` extra the server cannot accept upgrades at all — realtime
  traffic can never silently bypass redaction.
- A web page's handshake (browsers send `Origin` on every WebSocket
  upgrade and apply no CORS to it) is refused with close code 1008 before
  anything else — see "Requests from web pages" above.
- A connection never outlives the configuration it was admitted under.
  Realtime sessions run for tens of minutes, so a reload that withdraws the
  proxy's identity or tightens redaction must reach open connections, not
  only new ones. A reload that changes a connection's provider settings,
  its upstream authorizer or the `[detection]` policy closes it with code
  1012 (reconnect). No client frame the relay reads after the reload is
  forwarded under the old configuration
  ([deployment.md](deployment.md#reloads-and-open-realtime-connections)).
- Text modality only. Voice audio is base64 media and is never decoded
  or scanned (the standing media non-goal): what a user SAYS on a
  realtime connection reaches the provider unredacted. The docs say so
  wherever realtime is described.

### Outbound requests (tool → provider)

- Detection runs over **every string value** in the JSON body via a
  generic walk — system prompts, nested content blocks, tool results —
  not a hardcoded schema. Unknown fields forward verbatim by design. The
  walk skips only SCALAR values of structural keys (`model`, `role`,
  `type`, `id`, base64 `data`, …); an object or array under such a name
  is walked, and caller-supplied JSON at known tool-call / tool-result /
  document positions (Gemini `functionCall.args` and
  `functionResponse.response`, Bedrock `toolUse.input` and
  `toolResult.content[].json`, Anthropic `tool_use.input`, Cohere
  `documents`, …) is walked with no skips at all, so a tool result that
  names its own keys `id` or `data` is still redacted. The same holds for
  maps whose keys the caller chooses: `metadata` wherever it appears
  (OpenAI/Azure chat, Responses, batches, conversations, Realtime;
  Anthropic), Bedrock Converse `requestMetadata`, prompt-template
  `prompt.variables` (Responses, Realtime), and a `:predict` body's
  top-level `instances`/`parameters` (arbitrary custom-model input) — a
  metadata label or a feature column named `id`, `name` or `type` is the
  caller's data, not protocol.
  The opt-in `encrypted_content` exemption below adds that name to the
  scalar structural skip policy; the protected caller-data contexts and
  object/array recursion still apply.
- A request path with a `.`/`..` segment or an empty segment (`//`), in
  any spelling, is refused 400 before admission and any upstream contact,
  and another spelling of a recognized route (a trailing `/`, another
  case, or what a normalizing front end reads as the route: `\` for `/`,
  `;params`, trailing whitespace or dots, a second encoding) is a recorded
  400: matching and forwarding must address the same resource, and an
  upstream that ignores case or a trailing slash, or a front end that
  normalizes the path, would otherwise serve the unredacted body as the
  route itself. Routing a path costs time linear in its length.
- A recognized route is read by its request line's method, so a request
  on one that carries an HTTP method override — the
  `X-HTTP-Method-Override`, `X-HTTP-Method` or `X-Method-Override`
  header, or a `_method`/`$httpMethod`-style query parameter, which
  Google's front end and other gateways honor — is a recorded 400 before
  its body is read: a create turned into a listing upstream would be
  restored in the caller's session and its items reported as the
  caller's. Those headers are also never forwarded on a recognized route
  (HTTP and realtime). Unrecognized pass-through traffic, sent with the
  client's own key and never read, forwards them as sent — unless an
  access gate authorizes requests (llm-redact-pro roles): the method it is
  told must be the one the upstream runs, so such a request is refused the
  same way.
- A request no route matches is forwarded only to a provider it can be
  POSITIVELY attributed to — a path family, or the headers only one
  provider's clients send (`anthropic-version`, a Google key, …) — never
  to a guessed default, which would hand one provider's credential and the
  client's unredacted content to another. An unattributable request, a
  recognized route missing its `/v1`, and a recognized route under an
  extra prefix are recorded local 404s ([api-coverage.md](api-coverage.md#requests-no-route-matches)).
- An Anthropic credential — an `sk-ant-…` API key or OAuth token in `x-api-key` or as the
  `Authorization: Bearer` token — is never attributed to another provider's upstream. Claude Code
  2.1.353, signed in with an OAuth login and pointed at the proxy, was seen calling Anthropic's
  first-party API under `/api/…` (`/api/oauth/…`, `/api/claude_cli/…`, `/api/claude_code/…`,
  `/api/event_logging/…`, `/api/hello`) with an OAuth bearer and no `anthropic-version`, and
  `/api` is also Ollama's path family: those calls once went to the Ollama upstream with the token, and `GET /v1/models` with
  the token alone went to the OpenAI upstream. The paths OpenAI shares with Anthropic
  (`/v1/models`, `/v1/files…`, `/v1/batches…`) are now Anthropic's by the credential, and a request
  that carries one and names another provider — by its path family, its markers, or as an OpenAI
  path or key — is a recorded local 404 (`unattributed`) that names the kind of conflict and no
  value. A `/custom/NAME/…` upstream, addressed by name, takes any key. Residual: only attribution
  is checked, and attribution infers the destination of a request no route recognizes. A route an adapter recognizes goes to its
  adapter's provider as configured, so a stray `sk-ant-` header on `POST /api/chat` or
  `POST /v1/chat/completions` still reaches that provider's upstream, as does one on a realtime
  WebSocket upgrade; a credential in another header, a query parameter or a subprotocol, or a
  token that does not start `sk-ant-`, is not recognized; and the check reads a prefix, not who
  owns the token. Setting `[providers.NAME] enabled = false` for the providers a deployment does
  not use closes the first.
- A credential the PROXY holds — its own cloud identity, or a routed
  upstream's operator key (or no key at all) — is lent only to routes the
  proxy recognizes: an unrecognized route under one is a recorded 403
  before its body is read, never forwarded unredacted as the operator.
  Nor does a recognized route hand a client a CAPABILITY minted for such
  a credential whose use would bypass the proxy: the Gemini API's
  resumable upload start (its answer is an upload URL on Google's host,
  to which the data goes directly) is a recorded 403 under one, and an
  upload-session answer header (`X-Goog-Upload-URL`) is never relayed
  under one.
- The proxy never follows an upstream redirect, and relays one only when
  the client's repeat of its original request would carry nothing the
  proxy protects: never for a request with a body on a route it redacts,
  a routed or identity-signed request, a request that presented a proxy
  credential, or a custom upstream — a following client would re-send the
  unredacted body and its credential headers to the `Location` (a
  recorded 502 naming the status only).
- Bodies too large to buffer and redact are rejected **413 fail-closed**.
- Per-rule `block` mode rejects requests before any upstream contact.
- Auth headers pass through untouched and are never logged.
- Batch transports are covered like chat: JSONL lines in batch creation
  and file uploads are redacted per line (and every upload's filename,
  restored on the file objects that echo it), results/output downloads
  are restored per line, and an upload too large to buffer is rejected 413.
  An uploaded file is read by its content: any other TEXT file is
  redacted as one text; a BINARY file (a PDF, an image, an archive, text
  that is not UTF-8) cannot be redacted — see the binary-upload knob below.
- MCP connector configuration (`mcp_servers`, `tools type=mcp`) is
  deliberately NOT redacted: it is addressed to the provider, which must
  hold the real credential to call the MCP server on the model's behalf.
  MCP call content is redacted/restored like any other content.

### Contextual values: rules and models

Some personal values have no grammar a rule can trust: street addresses,
passport and driver's-licence numbers, dates of birth, usernames and
account numbers (and names themselves) look like ordinary words and numbers,
and a rule loose enough to catch them would redact code, logs and prose. They
stay outside the *rules* by design. Optional NER models (`[detection.ner]`,
off by default, and `entities = ["PERSON"]` when on) add **best-effort**
coverage once the operator enables a model and asks for the types
(`entities = ["PERSON", "ADDRESS", "DATE_OF_BIRTH", "USERNAME",
"ACCOUNT_NUMBER"]`; [detection.md](detection.md#pii-models-for-the-hf-backend)).
What that claim rests on, and what it does not:

- **Measured, per model.** The NER bench ([ner-bench.md](ner-bench.md))
  scores each model it measures on a generated corpus shaped like
  coding-agent traffic (seeded, regenerated at every run, never committed)
  and, report only, on 2,000-row slices of two published datasets (OpenPII
  1.5M, Nemotron-PII). On the generated corpus the models measured found
  0.65 to 1.00 of addresses, 0.05 to 1.00 of dates of birth, 0.27 to 0.92 of
  usernames and 0.24 to 1.00 of account numbers, depending on the model, each
  with its character leak beside it
  ([ner-landscape.md](ner-landscape.md#verdicts-at-a-glance)).
- **Not a guarantee.** The generated corpus draws names, streets and handles
  from small embedded lists and is friendlier than real traffic: on the
  published slices the same models find less (the Knowledgator models find
  0.24 to 0.55 of the names in OpenPII's first 2,000 rows, mostly in other
  languages, and 0.36 to 0.71 in Nemotron-PII's test slice). A model misses
  values, and a PII model draws false positives on identifiers (usernames
  above all). The recorded floors catch a model's measured behavior
  regressing; they promise nothing about your traffic.
- **Passport and driver's-licence numbers** can be requested (add
  `PASSPORT` / `DRIVER_LICENSE` to `entities`) from the models whose catalog
  entries list them, but no shipped configuration or bench run does and the
  generated corpus labels neither, so no recorded baseline covers them.
- **Only what is asked for.** A type missing from `entities` is never
  redacted by a model, and with no model enabled (the default) no address,
  date of birth or username is: they reach the provider as typed.
- **Structured values stay with the rules.** A model span longer than a
  rule's match wins overlap resolution (the longest span wins) and replaces
  it (one overlapping a card read inside a run of digit groups, a paper
  IBAN or a value before a run of dots is joined with it into one
  placeholder: [detection.md](detection.md#values-joined-with-the-ones-they-overlap));
  the bench counts such cases as structured regressions (none on the
  generated corpus for any configuration measured; one for ettin and two for
  `openai/privacy-filter` on OpenPII's English slice). The `llm` backend's
  findings never do: they keep only what lies outside every other
  detector's winner.
- **A generative model reads text that can instruct it** (the opt-in `llm`
  backend, [detection.md](detection.md#a-model-server-you-run-the-llm-backend)).
  Its prompt frames the text as data between markers the text cannot forge,
  but a model may still obey the text. What that cannot do: remove or
  shorten another detector's redaction (its findings are additive only,
  pinned by a property test), or make the proxy redact a value the text
  does not hold (only verbatim text is kept, so an "invented" value never
  enters the vault). What it can do: make the model miss values it would
  have listed — the regex rules, deny strings and other NER backends still
  apply — list ordinary words, which are then over-redacted (restored in
  the answer), or make its answer fail (too long, too many values). A
  failing server refuses the request (`on_error = "block"`, the default)
  rather than forward it with less detection than configured — so a text
  that reliably fails the model (a fetched page written to) refuses every
  request carrying it, a conversation's history included, until it leaves
  the history: denial of service by content, never a leak.
- **Gaps are surfaced, not hidden.** An entity no backend can emit warns at
  startup, and what a model did not read is counted (long text, below).

#### Long text and what a model does not read

A model reads a bounded window. The `hf`, `gliner` and `gliner2` backends
read a longer string in overlapping windows, so a name anywhere in it is
found at its exact offsets; a string longer than `[detection.ner]
max_chars` (default 20,000 characters, a latency cap) is read by no model,
while the regex rules, deny strings and custom rules still scan it. Every
skipped string is counted (`/status` `detection.ner`, `llm_redact_ner_strings_total{outcome="skipped_max_chars"}`,
a posture line in `llm-redact status`, the `LlmRedactNerSkippingLongStrings`
alert), and so is a single word longer than the encoder reads (read only
in part: `windows_truncated`), a model entity whose span the string does not
contain (never redacted: `offsets_dropped`) and a label that cannot be a
placeholder type (`labels_dropped`). The residual: a long document pasted as
one string is not read past `max_chars`, so names and other contextual values
in it reach the provider. A second one, for an `hf` model decoded word by
word (SentencePiece and byte-level BPE tokenizers, such as OpenMed's and
ettin's): a span never takes a quote or a bracket in, so one inside a value
(a password holding a double quote) goes upstream between the placeholders of
the value's two parts ([detection.md](detection.md#how-ner-runs)).

### The vault (the mapping at rest)

- Default backend is **in-memory**: nothing on disk, dies with the
  process. Persistence is an explicit opt-in.
- SQLite vaults are created `0600` in a `0700` directory, WAL with
  `synchronous=FULL` (a lost counter write could re-issue a live token
  number and silently rehydrate the wrong secret). Windows ignores those
  modes: there the vault and its folder get a protected access control
  list that lets in only your account, SYSTEM and Administrators, which
  the folder passes on to the `-wal` and `-shm` files. The folder the vault
  is in is made private, as `chmod 700` makes it on POSIX, so give the
  vault a folder of its own. A vault, folder, `-wal` or `-shm` another
  account owns is refused, never taken over (its owner could change the
  list back, and a handle it opened keeps its access), and so is a vault on
  a drive that keeps no lists (FAT32, exFAT).
- Optional **encryption at rest** (`fernet`): HKDF-split key into a
  domain-separated HMAC index key and a Fernet data key; wrong or missing
  key fails closed at open; the encrypt-in-place migration checkpoints
  and VACUUMs so plaintext does not linger in WAL/freelist pages. The
  key lives in `LLM_REDACT_VAULT_KEY`, never in the config file.
- Session isolation is **strict by construction**: token names collide
  across sessions deliberately, so there is no fallback lookup — a
  cross-session hit would silently restore someone else's secret.
  Pruning deletes whole sessions only, and **retires** their numbers: a
  session's new values are numbered above every number it ever held, so
  no deleted token — still in a provider history, another instance's
  cache or an open connection — can ever be restored to a later value.
- Because names collide across sessions, a request can carry tokens its
  own session never issued (a compacted history, a pasted answer). A new
  value is numbered above every such token the request carries — the
  per-type **token floor**, read from the decoded request (canonical,
  fuzzy and JSON-escaped forms; multipart parts; the Bedrock CountTokens
  blob; a realtime connection's every client frame) — so the upstream
  never reads one token name with two meanings and a foreign token's echo
  passes through verbatim. Numbers stop at 999999999: a request needing
  one past it is refused, never wrapped.

### Local ops surface (`/__llm-redact/*`)

- Answered before any routing logic runs; provably never forwarded.
- GET-only, with guarded POST exceptions sharing one guard chain —
  `POST /sessions/prune` in the core, plus llm-redact-pro's dashboard
  `POST /config` and `POST /preview` and its access gate's
  `POST /users/invite|revoke` —
  defended in layers: Host validation (DNS rebinding), Origin validation,
  a per-process CSRF token bound to a custom header (forcing a CORS
  preflight that 405s with no CORS headers), a JSON content-type
  requirement, and a 1 MiB body cap. Prune deletes whole idle sessions
  only and never the active one. The dashboard paths (`/`, `/config`,
  `/preview`) are dispatched to the llm-redact-pro plugin only when it is
  registered — otherwise they answer a local 404 — and are never
  forwarded either way; that package's config editor revalidates every
  edit through the production config parser plus dry-run detector/mode
  builds before anything is written or applied, and its preview runs the
  live detectors on a throwaway vault and writes nothing.
- Every reserved reply also carries browser-hardening response headers —
  a strict `Content-Security-Policy` (`default-src 'none'`, only inline
  script/style and same-origin `connect-src`, `frame-ancestors 'none'`),
  `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and
  `Referrer-Policy: no-referrer` — so a hostile page cannot frame a
  reserved page, run injected remote code, or leak a Referer. These are
  defense-in-depth on top of the Host/Origin/CSRF gates, not a substitute.
- With llm-redact-pro's access gate configured for it, the reserved
  endpoints also pass through the gate's **dashboard admission** before
  they answer (the core's `_admit_reserved`): the monitoring probes
  (`/healthz`, `/readyz`, `/metrics`) and the gate's own sign-in and SCIM
  paths are exempt, a refused browser GET is redirected only to a
  same-proxy `/__llm-redact/…` path (never an open redirect), and anything
  else is a 403. Only a gate that guards the dashboard may widen the Host
  and Origin checks to its one public origin, so a wider Host is never
  accepted without authentication. SCIM requests skip the Origin check
  (identity providers are not browsers) but keep the Host check.
- An access gate admits a connection once, when it opens. A request lives
  for one response, but a realtime WebSocket relay and the `/events` live
  feed can stay open for hours, so the core keeps a record of each open one
  along with the admission it was opened under. The gate can close the
  ones belonging to a user, or opened by a credential or sign-in session
  (an opaque grant the core only compares), the moment it revokes them. On
  top of that, the core re-asks every open connection's admission every
  `recheck_interval` seconds (30 by default) and closes each one that is no
  longer admitted. A check that raises, times out or gives an answer that
  makes no sense closes the connection too (fail closed). A closed relay
  closes the client with 1008 and never forwards a frame it reads after the
  revocation, and a closed feed simply ends. Streaming HTTP responses are
  not cut: each is one answer to a request that was admitted when it was
  made, and the next request is refused.
- An access gate may also AUTHORIZE each request (llm-redact-pro roles): the
  core hands it the facts it resolved itself — provider, matched adapter,
  routing kind, method, path, the model the upstream runs, and whether a
  credential the proxy holds is spent — for every forwarded request and
  realtime upgrade, before the session, redaction, the audit START row and
  any upstream contact (a pass-through request before its body is read, a
  routing layer's local answer before it is given), and refuses (403 / close
  1008) on the gate's reason, an exception, a timeout or a nonsense answer.
  The model is the matched adapter's reading, never a value the upstream
  ignores: a body `model` only where the upstream reads it, the path's where
  the upstream takes it from there (an Azure deployment, Gemini and Vertex,
  Claude on Vertex, a Bedrock model id or ARN), on a realtime upgrade the
  `model` (Azure preview: `deployment`) query parameter, and again for a
  `session.update` that names `session.model` (a non-empty string is put
  to the gate before the frame is forwarded; any other value closes the
  connection with 1008). A Gemini or Vertex
  Live upgrade names no model (its setup frame does), so the gate is asked
  again with the model the setup frame names, before anything of the
  connection is forwarded: the first client frame must be a setup naming a
  model, every later setup is checked alike, and a frame that is not JSON or
  a setup naming none closes the connection (1008), as does a refusal.
  On a custom
  provider the body's model counts only when the client added nothing before
  the OpenAI endpoint but an optional `/v1` (any other segment it chooses
  reaches the upstream and may select the model: a deployment, a router's
  model path); a base path belongs in `upstream_base_url`. It is None —
  unknown — when the request names none or the upstream takes it from where
  the check cannot see it (a pass-through route, whose body is never read
  for it; a multipart body; an OpenAI realtime
  session set up by an `intent` or a SIP `call_id`), so a policy that
  restricts models must treat an unknown model as refused. A gate's
  per-requester DETECTION OVERLAY can only tighten the configured policy (a
  stricter mode per rule, extra deny strings): with it, every character the
  configured policy redacts is still redacted and every configured block
  still refuses. Per detector type the stricter of the configured mode and
  the overlay's applies, so an overlay entry that is not stricter (the
  configured policy was tightened by a reload under it) has no effect and is
  logged — it never refuses requests. An extra deny string is detected apart
  from the configured detectors and taken in on top of what they decided:
  where it overlaps a value the configured policy redacts or denies, the
  UNION of both spans is redacted as one placeholder, so neither leaves in
  part; a value the policy blocks refuses the request as before; it beats
  only a value the policy forwards as sent (warn mode, an approved refusal
  override) — its own span is redacted, the rest goes as it would have (a
  warn-mode value still counted as a warning when part of it goes, not
  when the redacted spans cover it whole — as when a configured deny
  string cuts it). A block the overlay adds is
  final: no refusal override is consulted or used for it and its refusal
  carries no code — an approval would forward as sent a value the
  configured policy redacts. The core refuses the request rather
  than drop an overlay it cannot apply, and an overlay never turns detection
  back on for a provider configured `detection = false`. A gate may also
  decide on what the redaction FOUND (`authorize_content`): after a
  request's redaction and before its audit START row, the upstream
  authorizer and any upstream contact (a realtime frame: after its
  redaction, before its send), it gets the request's facts and its own
  value types and counts — redacted, forwarded as sent under warn mode,
  binary upload parts forwarded unscanned, whether a refusal override was
  used, and whether the content was scanned at all (never a value or a
  placeholder). A refusal is the same 403 / close 1008; the placeholders
  the redaction issued stay in the vault (nothing was forwarded) and a
  one-time override the request used is handed back. A gate that reloads
  its own policy files with a configuration reload (`reload`) and fails or
  keeps its previous policy is logged and counted (bookkeeping stage
  `gate_reload`) — it never fails the reload, so the gate's previous policy
  stays in force; the dashboard editor's dry run asks `validate_reload`
  first and refuses an edit the gate refuses.
- Status/metrics/audit — and the `/events` live feed, which streams the
  same rows `/recent` serves — expose **types and counts only**: never
  values, never placeholder ids, never allowlist contents (the
  llm-redact-pro config editor GET is the documented exception for
  allowlists; it sits behind the same Host/Origin checks, as do
  `/sessions` and `/events`).

### Scan sinks (a plugin reading what the redaction scanned)

A plugin may register scan sinks (`plugin_api.ScanSink`,
`Registry.build_scan_sinks`; the seam exists for llm-redact-pro's opt-in
capture of training text). The Free core registers none, and without a sink nothing is recorded
or queued. A sink receives the strings a request's redaction scanned
**exactly as the client sent them — unredacted** — with each detection's
type, span and the rule or NER backend that found it: the values the proxy
exists to keep from the provider, handed to code running in the proxy's
process. What a sink keeps is outside the vault's protections (and outside
`[vault] encryption`): it is the sink's to protect, and installing one is
the operator's trust decision, like an upload inspector that sends files to
an extraction service. What the core guarantees:

- read-only: a sink sees copies of facts and can change nothing a request,
  its redaction or its answer does; its `capture` runs on one worker
  thread off the event loop, behind a bounded queue (a full queue drops
  and counts — a slow capture costs captures, never a request's time),
  only its `wants`, a synchronous yes or no that must stay cheap, is asked
  on the event loop before each redaction, and its faults are contained
  and logged by exception type only (a sink with an `async def` member is
  refused at startup);
- only what the redaction scanned, only once it succeeded and the request
  is handed to its upstream: a refused request or frame is never captured,
  and nothing the core forwards without scanning it (`detection = false`,
  a pass-through route, an exempt MCP server's blocks, the MCP connector
  configuration and its credentials, a binary part sent unscanned)
  reaches a sink through this seam;
- no vault data: never a placeholder the proxy issued, never a mapping
  (a string the client itself sent holding a placeholder holds it);
- surfaced: `/status` `scan_capture` (the number of sinks and the queue's
  delivered/dropped/fault counts), the `llm_redact_scan_capture*` metrics
  and a `llm-redact status` posture line while any sink is registered.

### Logging posture

- Log lines carry path, status, and detection counts. Never values,
  never headers, never bodies, never URLs with query strings (Gemini
  passes `?key=` — uvicorn access logging is disabled and the httpx
  logger is raised to WARNING for exactly this reason).
- The audit DB (opt-in) stores the same metadata plus durations, with
  `synchronous=NORMAL` — losing an audit row is acceptable, losing a
  vault row is not. `[audit] required = true` (opt-in) inverts exactly
  that stance: the DB flips to `synchronous=FULL`, a write-ahead START
  row is durably committed BEFORE any upstream contact, and a request
  whose row cannot be committed is refused 503 — audit storage joins
  the availability path by explicit choice. An optional per-row HMAC hash-chain
  (`[audit] tamper_evident`, key from `LLM_REDACT_AUDIT_HMAC_KEY` — env
  only) makes deletion or alteration of any row detectable
  (`llm-redact audit verify`); it covers the same metadata, never values,
  and `tamper_evident` without a key fails closed at startup.
- OpenTelemetry export (opt-in, `[otel]`) emits the same metadata-only
  rows as spans and counters. Pointing `endpoint` at a remote collector
  is an explicit trust decision, documented next to the config key.
  Values, headers, and placeholder ids are never attributes.
- The S3 audit sink (opt-in, `[audit.s3]`) ships the same metadata-only
  rows as NDJSON objects to a bucket you name — the same off-machine
  trust decision as a remote OTel collector. Credentials come from
  environment variables or, with `auth = "identity"`, from the
  workload's cloud identity at runtime — never the config file; upload
  failures warn and drop rather than blocking or crashing the proxy
  (under `[audit] required` the sinks instead spool END, interrupted
  and classic rows from the audit DB and retry until the upload is
  confirmed — at-least-once, never drop; the START and AMEND rows they
  also ship travel through a bounded in-memory buffer, so a crash, a kill
  or a failed final upload can lose them, and past 10,000 queued rows they
  drop oldest-first, counted in `rows_dropped`).

### Deliberate protection opt-outs

Warn mode has always been observation-only (the matched value IS
forwarded, and counted in `llm_redact_warnings_total` — also one part of
which something redacts after all, a configured or added deny string, a
value redacted in its place, a value it is joined with: the rest of it is
sent, counted once (a warn-mode `llm` backend finding too, however many
pieces of it are left, and never in another detector's value's place); one
the redacted spans cover whole sends nothing and is not counted, nor one
overlapping another value sent that the overlap sweep reads first, even
sent whole — also where that value is in block mode but lost the overlap
resolution to a value redacted in its place, so its rest goes upstream
counted as neither a warning nor an override,
[detection.md](detection.md#per-rule-modes-redact-warn-block)). Four
configuration knobs and refusal overrides extend that family — each is a
conscious decision, and each is surfaced rather than silent:

- `[providers.NAME] detection = false` forwards that provider's requests
  unredacted (rehydration stays active) — with the client's own key, a
  body llm-redact cannot read included (a gzip or non-JSON body, a PDF
  upload), which a redacting route refuses 400/415 instead (the
  scanned-body rule: a recognized route never forwards a body the proxy
  did not read; under a credential the proxy holds it holds whatever
  `detection` says). Logged per request, listed in
  `/status` `providers_detection_off` and the `status`/`doctor` posture
  output. Meant
  for upstreams you own end to end (a local Ollama).
- `[detection] binary_uploads = "forward"` (the DEFAULT) forwards a
  binary file part of an upload — a PDF, an image, an archive, text that
  is not UTF-8, anything opening with a known binary signature — UNSCANNED
  when the request carries the client's own key: whatever is inside it
  reaches the provider as-is, like base64 media in a chat body (its file
  name is still redacted). Counted per provider (`/status`
  `unscanned_uploads_total`, `llm_redact_unscanned_uploads_total`), logged
  per request (path and count), in the `llm-redact status` posture block,
  and stated by `doctor`. `"refuse"` answers 400 instead. Under a
  credential the proxy holds a binary file part is always refused — the
  proxy vouches only for what it read. With an upload inspector
  (`plugin_api.UploadInspector`, the core's `[extraction]` document extractors) a
  binary part is first read as text and scanned with the live detectors
  (no placeholder issued): a value that would be redacted, or a block-mode
  one, refuses the upload (400, types only); a COMPLETE reading that
  scans clean sends the file byte-identical (with the client's own key
  always, under a credential the proxy holds only when the inspector's
  configuration allows it), counted `clean` in `inspected_uploads_total`
  and a posture line. A clean scan covers the EXTRACTED text only: the
  file goes out as sent, and what the extractor did not read — it must
  report its reading incomplete then — was never scanned; the inspector
  (and any extraction service it uses) sees the file. Anything not read
  completely keeps the rules above. The local extractors run each file in a
  process of its own with limits (on Windows a Job Object): they bound what
  a crafted file can cost, not what a parser it exploits can do. On Windows
  that process runs as the proxy's account, which may open the proxy's own
  process and read its memory, and a Windows service it asks (WMI, the Task
  Scheduler) starts programs outside the job ([extraction.md](extraction.md)).
- `[detection] encrypted_content_passthrough = true` together with
  `acknowledge_encrypted_content_risk = true` exempts scalar
  `encrypted_content` values across supported JSON protocol walks. Both
  default to `false`: without the opt-in, detector collisions can still
  rewrite ciphertext or refuse a request containing it. Enabling preserves
  the opaque field on replay, but also lets plaintext under that name
  bypass regex/NER detection, deny strings, block/warn policy and scan
  capture. The proxy neither authenticates the provider origin of the
  field nor verifies encryption with a key (including Fernet validity).
  Known caller-data contexts (`metadata`, tool results, documents, …)
  remain fully scanned, and an object or array under the name is still
  walked; a nested scalar with the same name outside those protected
  contexts remains exempt. Uploaded DATA retains its full-string scan.
  The warning remains visible at startup, in `/status`, `llm-redact status`
  and `doctor`. `init --encrypted-content-passthrough` requires explicit
  interactive acceptance, or `--accept-encrypted-content-risk` for
  headless setup; `--yes` alone does not accept this risk. See
  [detection.md](detection.md#encrypted-content-passthrough-opt-in).
- `[detection.mcp] exempt_servers` exempts MCP content blocks addressed
  to named servers. Result blocks that cannot be correlated to an exempt
  server stay redacted (fail-closed).
- `[detection] languages` narrows which national-id rules are built;
  universal rules (emails, keys, cards, IBANs, phones) always run, and
  the scoped-out rules are listed in `/status` and by `doctor`.
- `[detection.ner.llm] on_error = "skip"` forwards a request without the
  `llm` backend's findings when its model server times out or fails (the
  default `"block"` refuses it 503): the other detectors still apply, and
  each such string is counted (`errors` in `/status` and
  `llm_redact_ner_errors_total`), with a `status` posture line and a
  `doctor` WARN. While its circuit breaker is open (`breaker_seconds`
  after `breaker_failures` timeouts, transport faults or HTTP 5xx answers
  in a row) that holds for every
  string that needs the server, even once the server has recovered, until
  a probe succeeds — counted the same, with a posture line of its own.
- Refusal overrides (`[overrides]`, OFF by default — an operator opts in
  with `enabled = true`; docs/overrides.md): a detection refusal then
  carries a single-use code, and once a person approves
  it (`llm-redact override CODE`, or a browser sign-in to the
  llm-redact-pro dashboard) the refused value — or the unscanned body or
  binary part — is FORWARDED as sent, once or every time. Never under a
  credential the proxy holds, never for a deny string, access control,
  origin, framing or size refusal. The terminal confirmation guards against
  an ACCIDENTAL approval, not against local software with a shell: an agent
  that can open a pseudo-terminal can type the confirmation itself, so the
  approval is only as strong as the separation between the agent and the
  person's terminal. Surfaced in `/status` `overrides`,
  `llm_redact_overrides_used_total`, the `override` mark on recent, events
  and audit rows, the `status` posture block and a `doctor` WARN. Off (the
  default) every refusal is final: no code, no store write, and approvals a
  store kept from an earlier opt-in are inert (a `doctor` WARN names them,
  since turning overrides back on applies them again).

### Supply chain

- Runtime dependencies are deliberately three: httpx, starlette, uvicorn.
- CI runs a **gating pip-audit** over the exported runtime closure on
  every push/PR and weekly on schedule, and a **dependency-review** job
  fails a PR that adds a high-severity or copyleft-licensed dependency
  (Dependency Graph diff; arms on go-public).
- **OpenSSF Scorecard** runs weekly and on the default branch, publishing
  its supply-chain posture (pinned actions, token permissions, dangerous
  patterns) to the code-scanning dashboard and the public Scorecard log
  (arms on go-public).
- Actions are SHA-pinned; release artifacts carry Sigstore provenance
  attestations that the release job **self-verifies** with
  `gh attestation verify` before publishing (a broken attestation fails
  the release); PyPI uploads carry PEP 740 attestations via trusted
  publishing (no stored secrets).
- The GHCR container image is **cosign keyless-signed over its digest**
  (verifiable against the GitHub Actions OIDC issuer) and ships a BuildKit
  SBOM attestation — signature says who built it, SBOM says what is in it.
- **NER models** (opt-in) are third-party weights the proxy runs on every
  scanned string. They load pinned and local-first (docs/detection.md
  "Model sources"): a Hub model at a full commit id (`[detection.ner.revisions]`,
  else the model catalog's pin), only the files the loader needs, never
  with `trust_remote_code` (a configuration naming `auto_map` is refused),
  `hf` weights only as safetensors unless `allow_pickle_weights`, and a
  GLiNER model's base model resolved at a catalog pin into a self-contained
  folder instead of fetched unpinned at every load. Downloads are off by
  default and, when allowed, happen at startup only. `llm-redact doctor`'s
  `models` area names every model, its pin and whether its files are in the
  local cache, and WARNs on downloads, pickle weights and unpinned models.
  The model catalog records neutral, dated facts about each model (license,
  training data, pin, measured numbers) and the core never refuses a model
  for them; a plugin may (the model-load policy seam, docs/detection.md).

  ![Flowchart of where NER model weights come from: the catalog's pins and the Hugging Face Hub feed models pull or an opt-in startup download into the local cache, checked offline, put to a plugin's model-load policy when one is installed and loaded from local files only; beside it the air-gap path of portable folders with a SHA-256 manifest, verified inside the enclave](diagrams/model-supply-chain.png)

  *Static diagram. [Mermaid source](diagrams/model-supply-chain.mmd).*

### Behavior under fault

The security goal must hold when the network drops mid-stream, the upstream
times out or 5xxs, a frame arrives truncated, or the vault's disk misbehaves.
Under every such fault the proxy **fails closed** and **never rehydrates to the
wrong value**: a buffered upstream fault becomes a recorded 502; a mid-stream
drop cuts the stream after valid bytes and still finalizes; a stream that ends
mid-token flushes the partial placeholder verbatim rather than guessing; a
vault write fault rolls back without wedging the connection or skipping a
counter; a corrupted or wrong-key vault fails closed rather than issuing or
returning a wrong secret. The full catalogue, with the suites that pin each
row, is [resilience.md](resilience.md).

## Explicitly out of scope

| Non-goal | Why |
|---|---|
| Plaintext in process memory / swap | The redactor must hold values to substitute them; encrypted swap is an OS concern |
| Same-UID attackers | No boundary exists: they can read the tool's credentials directly |
| Loopback packet sniffing | Countering it requires same-UID compromise already; loopback server-only TLS is available but optional. Non-loopback binds are supported ONLY under mutual TLS (fail-closed in `serve`) |
| Multi-user machines | Vault modes help, but the design assumes one user |
| Provider-side inference | The provider can guess redacted content from context; only omission fixes that |
| Length/timing side channels | Placeholder lengths differ from originals; smoothing them would break streaming |
| Base64 media contents | Images can't leak through text regexes; PDF parsing would need heavy deps. Media blobs at their known positions (base64 `data`, Bedrock `source.bytes`) are not even scanned — scanning base64 finds nothing real, costs event-loop CPU, and could rewrite a token-shaped run inside an image |
| Binary file uploads | The same non-goal for multipart uploads: a file part that is not text (by its content — a PDF, even an all-ASCII one, an image, an archive, a Latin-1 text) is never rewritten. With the client's own key it is forwarded unscanned by default (`[detection] binary_uploads`, counted and surfaced) or refused; under a credential the proxy holds it is refused. An upload inspector (the core's `[extraction]`) may read it as text first: a value found refuses the upload (or, in opt-in convert mode, replaces the file with its redacted text — the model then sees text, not the file), a complete clean reading lets the file go out byte-identical — the scan covers the extracted text only; a cloud OCR service configured there receives the file (`trusted = true` required) |
| Values a client deliberately encodes | base64 inside a JSON string: the proxy scans the bytes it receives. What the proxy could not read as its plain bytes is refused instead of forwarded wherever redaction applies (and under any credential the proxy holds): a `Content-Encoding` other than identity (415), a declared multipart Content-Transfer-Encoding or charset (400) |
| Structural names | JSON object keys, header names and a multipart part's `name` are protocol, not content; values are scanned — string values, and an upload's `filename` / `filename*` |
| Shapes the rules exclude | Bare-digit phones, street addresses, passport/DL numbers, dates of birth, usernames: collision-prone with no reliable grammar, so no rule matches them. Optional NER models give best-effort, measured coverage of addresses, dates of birth, usernames and account numbers ("Contextual values" above) — never a guarantee |
| SigV4-signed provider traffic (AWS Bedrock via SDK credentials) | Permanent non-goal: the signature covers the payload hash, so a body-rewriting proxy can never transit a signature the CLIENT computed, and it never holds the user's AWS credentials to re-sign. The proxy MAY sign with its OWN identity (`[providers.bedrock] auth = "identity"`, llm-redact-pro): the client's credentials are stripped and the redacted body is signed by credentials the operator gave the proxy (a body the proxy could not redact — non-JSON, a top-level array or scalar, content-encoded in any Content-Encoding header (415), sent with a repeated Content-Type, or multipart on a route it does not scan — is refused 400, never signed verbatim; the same scanned-body rule holds for key-authorized routes wherever redaction applies) — which any client that reaches the proxy can then spend, so pair it with the access gate or a loopback bind. Bearer-token Bedrock (API keys) IS supported: the proxy parses AWS's binary CRC-framed eventstream encoding natively (both CRCs validated per frame; a framing violation degrades to verbatim pass-through, so unrestored placeholders — never corrupted frames — are the worst case), and invoke-route bodies are rewritten only for positively recognized model-native shapes (Claude), with everything else forwarded verbatim |

## Residual risks

| Risk | Mitigation status |
|---|---|
| Novel secret formats the rules miss | User-extensible custom rules; NER extras; fp/recall gates keep the shipped set honest |
| Contextual personal values no rule can match (addresses, passport and driver's-licence numbers, dates of birth, usernames, account numbers, most names) | Outside the rules by design. With a PII model enabled and the types requested, redacted on a best-effort basis: measured per model on a generated corpus and published slices ([ner-landscape.md](ner-landscape.md#verdicts-at-a-glance)), never guaranteed on your traffic; a model misses values and draws false positives; passport and driver's-licence numbers have no recorded baseline; the default configuration asks for names only, and `llm-redact preview` shows what fires on a text |
| The opt-in `llm` NER backend: its model server reads every scanned string, and the text can instruct its model | Loopback by default; a remote server needs `allow_remote = true` and https, its model is pinned by name and (Ollama) digest at every build, and nothing is followed but the configured URL — a key the server requires (`api_key_env`, read from the environment) goes only there, never logged or shown. `url`, `allow_remote` and `api_key_env` take a restart although `[detection]` reloads hot: whoever can change `[detection]` (a file edit and SIGHUP, the llm-redact-pro config editor) can neither move the server nor name another variable as its key — a reload keeps their running values, the ones the proxy started with — nor start the backend anywhere else (a reload starts the backend only at the values the proxy started with, also on a proxy started without it, re-checking the server, its model and the key's variable as the startup does; any other start is refused), so a running proxy never begins to send scanned text or a credential to a destination its startup configuration does not name. Answers are grounded (only verbatim text is kept) and additive only (never displacing another detection); a failing server refuses the request unless `on_error = "skip"` (counted, a posture line). Residual: whoever can change `[detection]` can switch the backend on at the startup values — on a proxy started without it, the `url` and key variable of a `[detection.ner.llm]` table the startup file held while the backend did not run (NER off, or `"llm"` not among `[detection.ner] backends`: a dormant table), or the loopback defaults (Ollama at `http://127.0.0.1:11434`, no key) — and every scanned string then goes to that server, unredacted (with the key the table's variable holds, when it names one; a dormant table is a destination a reload can switch on: leave it out of a configuration that is not to run the backend) — also by a config editor save that only switches NER on while the file's backends hold `"llm"`, which an editor that does not show that backend makes without its user seeing it; a start by reload is logged once applied (a WARNING naming the server's origin), and `llm-redact doctor` WARNs about a dormant table naming a server off loopback or a key variable; a model the text instructs may miss the values it alone would find, over-redact ordinary words, or fail on that text — refusing every request carrying it under `"block"`; `breaker_failures` (default 3) such texts in a row — texts that make the model time out, or the server answer 5xx — open the circuit breaker (`breaker_seconds`, default 30) for every string: every request needing the server refused under `"block"`, forwarded without the backend's findings under `"skip"`, again after each cooldown while that text keeps coming (`breaker_seconds = 0` limits a failure to its own string); a model re-tagged on the server after the build is used until the next build; the server's operator sees the unredacted text |
| Text beyond what an NER model reads | Longer strings are read in overlapping windows (`hf`, `gliner`, `gliner2`); a string over `max_chars` (default 20,000 characters) is read by no model, the rules still scan it, and every skip is counted (`/status`, `/metrics`, a `llm-redact status` posture line, the `LlmRedactNerSkippingLongStrings` alert). Residual: names in such a string reach the provider; a word longer than the encoder reads is read in part (`windows_truncated`); an `hf` model decoded word by word never takes a quote or bracket into a value, so one inside a value goes upstream between the placeholders of its two parts |
| NER model supply chain: weights or a tokenizer from a model repository that changed or was replaced | Models load at a full commit id (the user's pin or the model catalog's; an unpinned model is a `doctor` WARN), with explicit file names, never running repository code (`auto_map` refused, `trust_remote_code` never set) and, for `hf`, safetensors only unless `allow_pickle_weights` (a `doctor` WARN); a GLiNER ONNX export (`[detection.ner.onnx]`) fetches and reads only the one named file; GLiNER base models are pinned and assembled locally; downloads are off by default and startup-only, and with them off the Hugging Face libraries' own offline switches are set before they are imported, so no model load opens a connection (a CI job proves a start inside a network namespace with no route). Models carried into an enclave travel as portable folders checked against a SHA-256 manifest (`llm-redact models verify --dir`); the manifest travels with the folders, so its hash needs a separate channel. The model catalog states neutral facts (license, training data, a pin, measured numbers) and the core refuses nothing for them: a restricted model logs a startup WARNING, and a plugin's model-load policy (llm-redact-pro's `[models]`) may refuse. Residual: a pinned commit is trusted as published (no signature exists to check), a model the catalog does not know loads unpinned unless the operator pins it, GLiNER still loads a `pytorch_model.bin` through torch's `weights_only` loader (torch >= 2.6), a base model the catalog does not pin loads at its newest cached revision (a startup WARNING and a `doctor` WARN name it), and a model, though loaded as data and never as code, reads every scanned string inside the proxy's process |
| A registered scan sink (a plugin's, none in the Free core) keeps the unredacted text it is handed | By design of the seam: the operator installs the plugin and enables its capture. The core hands a sink only what a successful redaction scanned, off the event loop, read-only, and says so (`/status` `scan_capture`, a `llm-redact status` posture line); everything after that — storage, retention, encryption, purge — is the plugin's to get right |
| LLM mangles a placeholder beyond fuzzy repair | Pass-through verbatim (never a wrong value); bracket swaps deliberately unrestored |
| History compaction rewrites the session anchor | Fails safe: fresh session, no cross-session restore — verified by the dogfood compaction probe. The fork never issues a token its summary carries: the summary is the fork's anchor, so every request of it carries the summary's tokens and the token floor numbers new values past them |
| A request carries tokens its session did not issue (a pasted answer, a foreign proxy's token) | The token floor keeps the request (and a realtime connection) that carries them from issuing those names. Residual, documented in [compaction-relink.md](compaction-relink.md): a number the session had already issued before the foreign token arrived, another request sharing the session that does not carry the token, and provider-side history (a `previous_response_id` chain, a realtime model's own output) no request of the session carries — the last is what llm-redact-pro's sealed sessions cover |
| Values pre-escaped inside JSON-source strings | Captured in escaped form; documented limitation |
| An origin listed in `allowed_origins` — or code that runs on it (an XSS, a compromised script it loads) — reads restored values back and spends the proxy's credentials | By design: listing is the operator's explicit grant, off by default. Exact origins only (normalized; no wildcard, no `null`, no non-web scheme), plain http only for this machine, the Host rule and every other rule unchanged, reserved endpoints never consult the list; `doctor` WARNs with the list, `/status` counts it and `llm-redact status` prints it |
| A web page in a browser without Fetch Metadata (older than Chrome 76, Firefox 90, Safari 16.4), after DNS rebinding, reads back a Response or file it stored with its own key through a plain-HTTP route that forwards the client's credential | Such a same-origin GET carries no browser marker, so its foreign Host is not checked (an alias host must keep working for CLI tools); every current browser sends `Sec-Fetch-Site`, which subjects it to the Host check. A request spending a credential the proxy holds is Host-checked with or without markers — over TLS the certificate does that, so a wildcard certificate covering a name the attacker controls would reopen it for such a browser |
| A drifted provider event shape bypasses a rehydration channel | Drift detectors in live tests; unknown shapes pass through rather than corrupt |
| License enforcement circumvented by patching the source | Accepted: signed keys prevent forgery and the single chokepoint makes tampering auditable, but source-available checks are deterrence, not DRM — the license is a legal instrument, never a security boundary (the `llm-redact-pro` repo's `docs/licensing.md`) |
| Vault rows leave the machine on an RDBMS backend | Fail-closed: a non-local DSN (including recognized managed-DBMS hosts and Cloud SQL sockets) refuses startup unless the vault is Fernet-encrypted — only the HMAC index and ciphertext travel. `LLM_REDACT_VAULT_REMOTE_PLAINTEXT=1` is the explicit, surfaced opt-out; the database server and its operator join the trust boundary either way, and `backend = "dbapi"` DSNs are opaque (doctor WARNs that locality is unverifiable). Encryption mode is fixed at schema creation — server-side MVCC keeps old row versions, so an after-the-fact encrypt would be dishonest (the `llm-redact-pro` repo's `docs/vault-rdbms.md`) |
