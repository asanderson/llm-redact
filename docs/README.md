# llm-redact documentation index

Start with the repository [README](../README.md) (what the proxy does, the
full configuration surface, the provider matrix) — then come here to find
the right deep-dive. The packaged **user guide** (CLI and agent plugin
commands, the optional Open WebUI recipe, plus the llm-redact-pro dashboard and config editor) is a
separate document that ships inside the wheel: run `llm-redact guide`, open `/__llm-redact/guide` on a running proxy, or
read [src/llm_redact/user_guide.md](../src/llm_redact/user_guide.md).

## Getting started

| Doc | What it covers |
| --- | --- |
| [quickstart.md](quickstart.md) | Redacting your first session in five minutes: install, init, run, verify. |
| [openwebui.md](openwebui.md) | Optional local Open WebUI text chat: topology, synthetic demo, real-provider setup, sensitive stores, target-machine checks and backend/browser container verification. |
| [how-it-works.md](how-it-works.md) | The mechanism end to end: the round-trip diagrams, a worked example (placeholder body, vault rows, audit row), persistence and fuzzy token restoration, and session isolation. |
| [providers.md](providers.md) | Per-provider setup: Azure/Vertex/Bedrock/Ollama/custom upstreams, embeddings, batch APIs, the realtime relay, and the opt-out switches. |
| [detection.md](detection.md) | The full detection reference: built-in rules, deny strings, per-rule modes, allowlists, and the person-name NER backends — how they run (windows, label policy; the `ner-pipeline` diagram), where their models come from (the `model-supply-chain` diagram) and their coverage counters. |
| [extraction.md](extraction.md) | Document extraction for binary uploads (`[extraction]`): PDFs, Office files and scans read as text (isolated worker processes; Tika, docling-serve, unstructured, AWS Textract, Google Document AI or Azure Document Intelligence for OCR) so the proxy can scan them — a value found refuses the upload or, in convert mode, sends its redacted text; a complete clean reading sends the file as is. |
| [dashboard.md](dashboard.md) | The local ops surface: status/metrics/health endpoints, the recent-request and event feeds, `llm-redact preview`, and the agent plugins (the browser dashboard — config editor, redaction preview — is part of llm-redact-pro). |
| [overrides.md](overrides.md) | Refusal overrides (opt-in, off by default: `[overrides] enabled = true`): the single-use code a detection refusal then carries, approving it once or always on the terminal (or the llm-redact-pro dashboard), what can and cannot be overridden, and where every use is recorded. |
| [troubleshooting.md](troubleshooting.md) | Keyed by the exact error strings you will see, with the fix for each. |
| [plugins.md](plugins.md) | The proxy's status, preview, and config-edit workflows as agent slash commands (Claude Code, Codex, OpenCode, Cursor). |

## Running it in production

| Doc | What it covers |
| --- | --- |
| [deployment.md](deployment.md) | The end-to-end guide: bind policy and mTLS, containers (the `-ner` image), health probes, the Helm chart, SIGHUP reloads, provisioning NER models, offline installs, vault lifecycle, service units (and the Windows logon task), log rotation. |
| [air-gapped.md](air-gapped.md) | Running with NER models in an enclave with no internet route: what to carry in (the `-ner` image or a wheelhouse, `models pull --to` folders, a config), offline verification, the release's Windows wheelhouse and the WSL path, Helm and systemd settings; the only egress left is your LLM provider. |
| [observability.md](observability.md) | Prometheus scrape/alert examples and the Grafana dashboard, mapped to the emitted metrics. |
| [resilience.md](resilience.md) | The failure-mode catalogue: what happens on every upstream fault, stream truncation, and vault write error — and the tests that pin it. |
| [api-coverage.md](api-coverage.md) | The endpoint matrix: every provider route and how the proxy treats it (pinned by test in both directions). |

The paid operational features — the server RDBMS vault, at-rest vault
encryption, the audit log and off-machine sinks, OpenTelemetry, named
users, and per-conversation sessions — will ship in the
separately-installed `llm-redact-pro` package (**coming soon** — not yet
generally available; its operator guides ship with the package).

## Licensing and teams

This repository is **free and open-source software under the GNU
AGPL-3.0** ([LICENSE](../LICENSE)); the paid `llm-redact-pro` package is
proprietary. The plain-language explanation of both — what the AGPL asks
of you (share-alike on distributed or network-served modifications,
nothing for normal self-hosted use), the condensed **tier matrix**, how
license keys resolve and expire, and the open-core package boundary —
is in [editions.md](editions.md); contributions are accepted under the
[CLA](CLA.md). The pro package is **coming soon** — its full licensing
reference and enforcement internals ship with it.

## Security

| Doc | What it covers |
| --- | --- |
| [SECURITY.md](SECURITY.md) | The security policy: how to report a vulnerability (GitHub private reporting) and what counts as one. |
| [privacy.md](privacy.md) | The privacy policy: no telemetry or phone-home; what stays on your machine (vault, metadata-only audit) and what leaves it (redacted provider traffic, opt-outs you configure). |
| [threat-model.md](threat-model.md) | What the proxy defends against, what it deliberately does not, and why loopback is the default — including what a PII model does and does not add for contextual values, long-text coverage and the model supply chain. |
| [security-dataflows.md](security-dataflows.md) | The request-path trust boundaries with each policy decision/enforcement point mapped to code. |
| [security-testing.md](security-testing.md) | The red-team boundary suite, canary leak harness, differential fuzzing, and optional WebUI backend/browser and stale-configuration checks. |
| [security-review.md](security-review.md) | The adversarial security review record and the fixes it produced. |
| [fips.md](fips.md) | FIPS 140-3 posture: approved-algorithm selection, and why validation belongs to the host. |
| [history-hygiene.md](history-hygiene.md) | Auditing all git history with the production detectors. |

## Engineering record

| Doc | What it covers |
| --- | --- |
| [assurance.md](assurance.md) | Proving the suites have teeth: mutation testing, property tests, differential fuzzing, the complexity-coverage gate, and how the NER bench's statistical gates differ from the deterministic rule gate. |
| [ner-bench.md](ner-bench.md) | The NER bench: scoring regex rules plus NER models on labelled datasets — per-type exact and overlap-typed scores, character-leak and over-redaction rates, the structured-regression check, false-positive ceilings and latency, the statistical gates and their recorded baselines, the datasets with their licenses and attributions, the CI jobs that run real models (`ner-models`, weekly `ner-eval`) and the error-dump guard; the `ner-bench` diagram. |
| [dependencies.md](dependencies.md) | What ships and why: the three runtime deps, every extra, and the vendored-code policy (pinned to pyproject by test). |
| [SBOM.md](SBOM.md) | The software bill of materials: every package by install path — runtime closure, extras, dev toolchain — and how to verify the per-release CycloneDX artifact (pinned to pyproject by test). |
| [versioning.md](versioning.md) | SemVer policy: what counts as breaking, deprecation windows, release verification. |
| [ner-landscape.md](ner-landscape.md) | The decision record behind the optional NER backends: the survey and the bar a backend must clear, the verdict on every PII-specific open model the bench measured (license, training data, status, recall, leak, false positives, latency), the `hf` and `gliner` default decisions, and why LLM-based extractors and SaaS PII APIs are rejected as detectors. |
| [compaction-relink.md](compaction-relink.md) | The rejected design record for relinking history-compaction session forks — read before re-attempting — and the token floor that keeps a fork (or any request carrying tokens its session never issued) from giving one token two meanings, with its exact residual. |
| [browser-extension.md](browser-extension.md) | The planned browser extension (planning — nothing is implemented yet): its design, the decision record — gateway read-back modes, extension-origin admission, Windows (natively, through WSL 2 or a container), the Apache-2.0 `extension/` directory — and the spike register. |
| [playground-plan.md](playground-plan.md) | The proposal (not yet built) for public online playgrounds: the real proxy running in the visitor's browser under Pyodide for llm-redact, a private short-lived sandbox per visitor for llm-redact-pro, rule-category toggles, isolation and privacy, hosting, CI and the owner decisions it needs. |

## Contributing and releasing

| Doc | What it covers |
| --- | --- |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development setup, the gates every commit passes, testing conventions, how to add a detection rule, and the CLA sign-off. |
| [CLA.md](CLA.md) | The contributor license agreement: you keep ownership, your work stays AGPL for everyone, and the maintainer gets the relicensing rights the dual-license model needs. |
| [coding-standards.md](coding-standards.md) | The style guide: formatting, typing, the correctness invariants, comment style, and testing style a reviewer holds a change to. |
| [RELEASING.md](RELEASING.md) | The tag-driven release process: preflight checklist, cutting the tag, what the workflow produces, and one-time setup. |

Diagram sources live in [diagrams/](diagrams/) (rendered PNGs, and for the
flow and sequence diagrams an animated SVG + GIF, are committed;
`scripts/render_diagrams.sh` regenerates them) and the
documentation screenshots in [screenshots/](screenshots/) are captured
from fixture traffic only, never real sessions.
