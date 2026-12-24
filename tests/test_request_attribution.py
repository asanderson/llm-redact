"""Where a request goes — and when it goes nowhere (C-R2-01, C-R2-06, C-R2-07).

Every test runs the real app against one recording fake upstream
(``httpx.MockTransport``) and asserts the HOST each request reached, with
which credential, and whether its body was redacted — or that nothing
reached any upstream at all:

- a request no adapter recognizes goes only to a provider the proxy can
  POSITIVELY attribute it to (a path family, or one provider's markers);
  anything else is a recorded local 404, never the old anthropic guess;
- a spelling that is not the API's own (an empty segment, a trailing slash,
  another case) of a route llm-redact recognizes is refused, never
  forwarded unredacted;
- an Anthropic credential (an ``sk-ant-`` key or OAuth token) is never
  forwarded to another built-in provider: the paths
  OpenAI shares with Anthropic are Anthropic's by it, another provider's
  path family or markers refuse it;
- the documented tool setups keep reaching the right provider, redacted.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest

from llm_redact.config import Config, ProviderConfig
from llm_redact.providers.attribution import attribute, provider_markers, unattributed_reason
from llm_redact.proxy import create_app
from local_refusals import refused_once

EMAIL = "jane.doe@corp.example"
OPENAI_KEY = "sk-proj-FAKEFAKEFAKE"
ANTHROPIC_KEY = "sk-ant-api03-FAKEFAKE"
CLAUDE_OAUTH = "sk-ant-oat01-FAKEFAKE"
GOOGLE_KEY = "AIzaFAKEFAKEFAKE"
PROXY = "http://127.0.0.1:8787"

ANTHROPIC = {"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01"}
OPENAI = {"authorization": f"Bearer {OPENAI_KEY}"}
GOOGLE = {"x-goog-api-key": GOOGLE_KEY, "x-goog-api-client": "google-genai-sdk/1.0"}
# Hand-written shapes, not recorded Claude Code requests: an OAuth bearer or an
# API key plus an anthropic-beta header and no anthropic-version, sent to
# Anthropic's first-party paths (/api/oauth/…, /api/claude_cli/…, /api/hello) or
# to model discovery (GET /v1/models). Recorded Claude Code 2.1.353 runs
# (`claude -p`, fake OAuth login) sent none of them to their base URL.
CLAUDE_BEARER = {"authorization": f"Bearer {CLAUDE_OAUTH}", "anthropic-beta": "oauth-2025-04-20"}
CLAUDE_KEY = {"x-api-key": ANTHROPIC_KEY, "anthropic-beta": "oauth-2025-04-20"}

HOSTS = {
    "anthropic": "api.anthropic.com",
    "openai": "api.openai.com",
    "gemini": "generativelanguage.googleapis.com",
    "ollama": "127.0.0.1",
    "cohere": "api.cohere.com",
    "azure": "res.openai.azure.com",
    "bedrock": "bedrock-runtime.us-east-1.amazonaws.com",
    "vertex": "us-central1-aiplatform.googleapis.com",
    "custom:lm": "lm.local",
}


class Recorder:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json={"ok": True})


def _config() -> Config:
    providers = dict(Config().providers)
    providers["azure"] = ProviderConfig("https://res.openai.azure.com")
    providers["bedrock"] = ProviderConfig("https://bedrock-runtime.us-east-1.amazonaws.com")
    providers["vertex"] = ProviderConfig("https://us-central1-aiplatform.googleapis.com")
    providers["custom:lm"] = ProviderConfig("http://lm.local")
    return Config(providers=providers)


def _app(config: Config | None = None) -> tuple[Any, Recorder]:
    recorder = Recorder()
    app = create_app(config or _config(), upstream_transport=httpx.MockTransport(recorder))
    return app, recorder


async def _send(
    app: Any,
    method: str,
    target: str,
    *,
    headers: dict[str, str] | None = None,
    body: Any = None,
) -> httpx.Response:
    """``target`` is sent as the raw request target (full URL form keeps a
    leading ``//`` a path, not a scheme-relative host)."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as client:
        content = None if body is None else json.dumps(body).encode()
        request_headers = dict(headers or {})
        if content is not None:
            request_headers["content-type"] = "application/json"
        return await client.request(
            method, PROXY + target, headers=request_headers, content=content
        )


def _chat(text: str = f"mail {EMAIL}") -> dict[str, Any]:
    return {"model": "m", "messages": [{"role": "user", "content": text}]}


# --- the documented tool setups: each reaches its provider, redacted --------------------

# (tool, method, target, headers, body, provider, redacted?)
TOOL_SHAPES: list[tuple[str, str, str, dict[str, str], Any, str, bool]] = [
    # Claude Code / the Anthropic SDKs (ANTHROPIC_BASE_URL=http://127.0.0.1:8787).
    ("claude", "POST", "/v1/messages?beta=true", ANTHROPIC, _chat(), "anthropic", True),
    (
        "claude",
        "POST",
        "/v1/messages/count_tokens?beta=true",
        ANTHROPIC,
        _chat(),
        "anthropic",
        True,
    ),
    ("claude", "GET", "/v1/models?limit=20", ANTHROPIC, None, "anthropic", False),
    ("claude", "GET", "/v1/models/claude-x", ANTHROPIC, None, "anthropic", False),
    (
        "claude-oauth",
        "GET",
        "/v1/models",
        {"authorization": "Bearer sk-ant-oat01-FAKE", "anthropic-version": "2023-06-01"},
        None,
        "anthropic",
        False,
    ),
    (
        "anthropic-sdk",
        "GET",
        "/v1/messages/batches/msgbatch_1",
        ANTHROPIC,
        None,
        "anthropic",
        False,
    ),
    ("anthropic-sdk", "DELETE", "/v1/files/file_011", ANTHROPIC, None, "anthropic", False),
    ("anthropic-sdk", "GET", "/v1/skills", ANTHROPIC, None, "anthropic", False),
    # An Anthropic credential and no anthropic-version (a hand-written client,
    # a model-discovery probe): the /v1 paths OpenAI shares with Anthropic are
    # Anthropic's by the credential. They went to the OpenAI upstream,
    # credential included.
    ("claude-gateway", "GET", "/v1/models", CLAUDE_BEARER, None, "anthropic", False),
    ("claude-gateway", "GET", "/v1/models/claude-x", CLAUDE_KEY, None, "anthropic", False),
    ("anthropic-key", "GET", "/v1/files", CLAUDE_KEY, None, "anthropic", False),
    ("anthropic-key", "GET", "/v1/files/file_011", CLAUDE_BEARER, None, "anthropic", False),
    ("anthropic-key", "GET", "/v1/files/file_011/content", CLAUDE_KEY, None, "anthropic", False),
    ("anthropic-key", "DELETE", "/v1/files/file_011", CLAUDE_BEARER, None, "anthropic", False),
    # Codex CLI / OpenCode / the OpenAI SDKs (OPENAI_BASE_URL=http://127.0.0.1:8787/v1).
    ("codex", "POST", "/v1/responses", OPENAI, {"model": "m", "input": EMAIL}, "openai", True),
    ("openai-sdk", "POST", "/v1/chat/completions", OPENAI, _chat(), "openai", True),
    ("openai-sdk", "GET", "/v1/models", OPENAI, None, "openai", False),
    ("openai-sdk", "DELETE", "/v1/conversations/conv_123", OPENAI, None, "openai", False),
    ("openai-sdk", "DELETE", "/v1/conversations/conv_1/items/msg_1", OPENAI, None, "openai", False),
    (
        "openai-sdk",
        "GET",
        "/v1/containers/cntr_1/files/cf_1/content",
        OPENAI,
        None,
        "openai",
        False,
    ),
    ("openai-sdk", "GET", "/v1/organization/usage/completions", OPENAI, None, "openai", False),
    ("openai-sdk", "GET", "/v1/evals", OPENAI, None, "openai", False),
    ("openai-sdk", "GET", "/v1/fine_tuning/jobs", OPENAI, None, "openai", False),
    ("openai-sdk", "POST", "/v1/uploads", OPENAI, {"filename": "a.jsonl"}, "openai", False),
    ("openai-key-unknown-path", "GET", "/v1/some_new_resource", OPENAI, None, "openai", False),
    (
        "openai-beta-header",
        "GET",
        "/v1/some_new_resource",
        {"openai-beta": "assistants=v2"},
        None,
        "openai",
        False,
    ),
    # The paths OpenAI shares with Anthropic stay OpenAI's for every OpenAI-style
    # key: sk-proj-, the legacy sk-, OpenRouter's sk-or-.
    ("openai-sdk", "GET", "/v1/files", OPENAI, None, "openai", False),
    ("openai-sdk", "GET", "/v1/batches", OPENAI, None, "openai", False),
    ("openai-sdk", "POST", "/v1/batches", OPENAI, {"input_file_id": "f"}, "openai", False),
    (
        "openai-sdk",
        "GET",
        "/v1/models/gpt-x",
        {"authorization": "Bearer sk-FAKEFAKEFAKE"},
        None,
        "openai",
        False,
    ),
    (
        "openrouter",
        "GET",
        "/v1/models",
        {"authorization": "Bearer sk-or-v1-FAKEFAKE"},
        None,
        "openai",
        False,
    ),
    (
        "openai-sdk",
        "POST",
        "/v1/moderations",
        {"authorization": "Bearer sk-FAKEFAKEFAKE"},
        {"input": "x"},
        "openai",
        False,
    ),
    # Gemini CLI / google-genai (GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787).
    (
        "gemini",
        "POST",
        "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        GOOGLE,
        {"contents": [{"role": "user", "parts": [{"text": f"mail {EMAIL}"}]}]},
        "gemini",
        True,
    ),
    ("gemini", "GET", "/v1beta/models", GOOGLE, None, "gemini", False),
    ("gemini", "GET", f"/v1/models?key={GOOGLE_KEY}", {}, None, "gemini", False),
    ("gemini", "GET", "/v1/models", {"x-goog-api-key": GOOGLE_KEY}, None, "gemini", False),
    ("gemini", "POST", "/upload/v1beta/files", GOOGLE, {"file": {}}, "gemini", False),
    # Vertex AI express mode: a Google API key on Vertex's own path family
    # stays Vertex's, never the Gemini API host's.
    (
        "vertex-express",
        "GET",
        "/v1/projects/p/locations/us-central1/publishers/google/models",
        {"x-goog-api-key": GOOGLE_KEY},
        None,
        "vertex",
        False,
    ),
    (
        "vertex-express",
        "GET",
        f"/v1/projects/p/locations/us-central1/publishers/google/models?key={GOOGLE_KEY}",
        {},
        None,
        "vertex",
        False,
    ),
    # Gemini's OpenAI-compatible surface (base .../v1beta/openai/).
    (
        "gemini-openai",
        "POST",
        "/v1beta/openai/chat/completions",
        {"authorization": f"Bearer {GOOGLE_KEY}"},
        _chat(),
        "gemini",
        True,
    ),
    (
        "gemini-openai",
        "POST",
        "/v1beta/openai/embeddings",
        {"authorization": f"Bearer {GOOGLE_KEY}"},
        {"model": "m", "input": EMAIL},
        "gemini",
        True,
    ),
    # The ollama CLI and native clients (OLLAMA_HOST=http://127.0.0.1:8787).
    ("ollama", "POST", "/api/chat", {}, _chat(), "ollama", True),
    ("ollama", "GET", "/api/tags", {}, None, "ollama", False),
    ("ollama", "POST", "/api/show", {}, {"model": "llama3"}, "ollama", False),
    ("ollama", "POST", "/api/pull", {}, {"model": "llama3"}, "ollama", False),
    (
        "ollama-cloud",
        "GET",
        "/api/me",
        {"authorization": "Bearer FAKE-ollama-key"},
        None,
        "ollama",
        False,
    ),
    # anthropic-version / anthropic-beta alone are no credential: they never
    # conflict with another provider's path family, which wins as before.
    (
        "ollama",
        "POST",
        "/api/pull",
        {"anthropic-version": "2023-06-01", "anthropic-beta": "oauth-2025-04-20"},
        {"model": "llama3"},
        "ollama",
        False,
    ),
    # Cohere (base_url=http://127.0.0.1:8787).
    ("cohere", "POST", "/v2/chat", {"authorization": "Bearer co-key"}, _chat(), "cohere", True),
    ("cohere", "GET", "/v2/models", {"authorization": "Bearer co-key"}, None, "cohere", False),
    (
        "cohere-sdk",
        "GET",
        "/v1/models",
        {"authorization": "Bearer co-key", "x-fern-sdk-name": "cohere"},
        None,
        "cohere",
        False,
    ),
    # Azure / Bedrock / a named custom upstream.
    (
        "azure",
        "POST",
        "/openai/deployments/d/chat/completions?api-version=2024-10-21",
        {"api-key": "az"},
        _chat(),
        "azure",
        True,
    ),
    (
        "bedrock",
        "POST",
        "/model/m/converse",
        {"authorization": "Bearer ABSK"},
        {"messages": [{"role": "user", "content": [{"text": f"mail {EMAIL}"}]}]},
        "bedrock",
        True,
    ),
    ("custom", "POST", "/custom/lm/v1/chat/completions", OPENAI, _chat(), "custom:lm", True),
    # A custom upstream is addressed by name: any key goes there, OpenRouter's
    # and an Anthropic one (an Anthropic-compatible gateway) included.
    (
        "openrouter",
        "POST",
        "/custom/lm/v1/chat/completions",
        {"authorization": "Bearer sk-or-v1-FAKEFAKE"},
        _chat(),
        "custom:lm",
        True,
    ),
    ("custom", "POST", "/custom/lm/v1/chat/completions", CLAUDE_BEARER, _chat(), "custom:lm", True),
    ("custom", "POST", "/custom/lm/v1/some/unknown/tail", CLAUDE_KEY, _chat(), "custom:lm", False),
    ("custom", "GET", "/custom/lm/api/hello", CLAUDE_BEARER, None, "custom:lm", False),
    # Anthropic's SDKs for Vertex and Bedrock send anthropic-* headers to
    # Google's and AWS's paths, with a cloud credential: still theirs.
    (
        "claude-on-vertex",
        "POST",
        "/v1/projects/p/locations/us-central1/publishers/anthropic/models/claude-s:rawPredict",
        {
            "authorization": "Bearer ya29.FAKE",
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "context-1m-2025-08-07",
        },
        {"anthropic_version": "vertex-2023-10-16", **_chat()},
        "vertex",
        True,
    ),
    (
        "claude-on-vertex",
        "GET",
        "/v1/projects/p/locations/us-central1/batchPredictionJobs",
        {"authorization": "Bearer ya29.FAKE", "anthropic-version": "2023-06-01"},
        None,
        "vertex",
        False,
    ),
    (
        "claude-on-bedrock",
        "POST",
        "/model/anthropic.claude-s/invoke",
        {
            "authorization": "Bearer ABSK",
            "anthropic-version": "bedrock-2023-05-31",
            "anthropic-beta": "context-1m-2025-08-07",
        },
        {"anthropic_version": "bedrock-2023-05-31", **_chat()},
        "bedrock",
        True,
    ),
    (
        "claude-on-bedrock",
        "GET",
        "/model/m/unknown-op",
        {"authorization": "Bearer ABSK", "anthropic-version": "bedrock-2023-05-31"},
        None,
        "bedrock",
        False,
    ),
]


@pytest.mark.parametrize(
    ("tool", "method", "target", "headers", "body", "provider", "redacted"),
    TOOL_SHAPES,
    ids=[f"{row[0]}:{row[1]} {row[2]}" for row in TOOL_SHAPES],
)
async def test_documented_tool_requests_reach_their_provider(
    tool: str,
    method: str,
    target: str,
    headers: dict[str, str],
    body: Any,
    provider: str,
    redacted: bool,
) -> None:
    app, upstream = _app()
    response = await _send(app, method, target, headers=headers, body=body)
    assert response.status_code == 200, response.text
    (sent,) = upstream.requests
    assert sent.url.host == HOSTS[provider]
    if redacted:
        assert EMAIL not in sent.content.decode("utf-8") and "«EMAIL_001»" in sent.content.decode()
    # The client's own credential went to the provider it belongs to only.
    if headers is CLAUDE_BEARER or headers is CLAUDE_KEY:
        assert all(sent.headers[name] == value for name, value in headers.items())
    if headers is ANTHROPIC:
        assert sent.headers["x-api-key"] == ANTHROPIC_KEY and sent.url.host == HOSTS["anthropic"]
    if headers is OPENAI:
        assert sent.url.host in (HOSTS["openai"], HOSTS["custom:lm"])


async def test_the_proxy_root_is_answered_locally() -> None:
    """The ollama CLI's heartbeat (HEAD /) — no upstream owns the root."""
    app, upstream = _app()
    for method in ("HEAD", "GET"):
        response = await _send(app, method, "/")
        assert response.status_code == 200
    assert upstream.requests == []
    assert not app.state.proxy.recent


@pytest.mark.parametrize(
    ("headers", "why"),
    [
        ({"sec-fetch-site": "cross-site"}, "fetch_site"),
        ({"origin": "https://evil.example", "sec-fetch-site": "cross-site"}, "origin"),
    ],
)
async def test_the_proxy_root_answers_after_the_request_origin_check(
    headers: dict[str, str], why: str
) -> None:
    """Like every answer outside the reserved prefix, the root's comes after
    the request-origin check: a web page on another site gets the recorded
    refusal, not the proxy's liveness answer."""
    app, upstream = _app()
    response = await _send(app, "GET", "/", headers=headers)
    assert response.status_code == 403
    assert "llm-redact is running" not in response.text
    assert upstream.requests == []
    assert dict(app.state.proxy.request_origin_refusals) == {why: 1}
    (row,) = app.state.proxy.recent
    assert row["status"] == 403 and row["provider"] is None


# --- unattributable: a recorded local 404, nothing forwarded -----------------------------


@pytest.mark.parametrize(
    ("method", "target", "headers"),
    [
        # Codex/OpenAI SDKs with the old base URL (no /v1): /responses was
        # sent to api.anthropic.com with the OpenAI key and the prompt.
        ("POST", "/responses", OPENAI),
        ("POST", "/chat/completions", OPENAI),
        ("POST", "/embeddings", OPENAI),
        ("GET", "/models", OPENAI),
        ("GET", "/fine_tuning/jobs", OPENAI),
    ],
)
async def test_an_openai_path_without_v1_is_refused_with_the_base_url_fix(
    method: str, target: str, headers: dict[str, str]
) -> None:
    app, upstream = _app()
    body = {"model": "m", "input": EMAIL} if method == "POST" else None
    response = await _send(app, method, target, headers=headers, body=body)
    assert response.status_code == 404
    assert "/v1" in response.json()["error"]["message"]
    assert upstream.requests == []
    (row,) = app.state.proxy.recent
    assert row["status"] == 404 and row["path"] == target.split("?")[0]
    assert EMAIL not in response.text


@pytest.mark.parametrize(
    ("method", "target", "headers", "why"),
    [
        ("POST", "/v1/anything/at/all", {}, "no path family"),
        ("GET", "/v1/foo", {"x-api-key": ANTHROPIC_KEY}, "no path family"),
        ("GET", "/somewhere", {}, "no path family"),
        ("POST", "/", {}, "no path family"),
        (
            "GET",
            "/v1/models",
            {"anthropic-version": "2023-06-01", "x-goog-api-key": GOOGLE_KEY},
            "more than one provider (anthropic, gemini)",
        ),
    ],
)
async def test_an_unattributable_request_is_a_recorded_local_404(
    method: str, target: str, headers: dict[str, str], why: str
) -> None:
    app, upstream = _app()
    body = _chat() if method == "POST" else None
    response = await _send(app, method, target, headers=headers, body=body)
    assert response.status_code == 404
    assert why in response.json()["error"]["message"]
    assert upstream.requests == []
    (row,) = app.state.proxy.recent
    assert row["status"] == 404 and row["provider"] is None


# --- an Anthropic credential never follows attribution to another provider's upstream ------

# (method, target, body, the provider the target addresses): routes no adapter
# recognizes. The first eight are Anthropic's own first-party paths — /api/…
# is Ollama's path family too, which once got them, the OAuth bearer and the
# beta header with them; the rest are one route of each other family, and
# an OpenAI resource (which attribution would otherwise hand to OpenAI).
OTHER_PROVIDERS_PATHS: list[tuple[str, str, Any, str]] = [
    ("GET", "/api/oauth/profile", None, "ollama"),
    ("GET", "/api/claude_cli/bootstrap", None, "ollama"),
    ("GET", "/api/oauth/usage", None, "ollama"),
    ("GET", "/api/claude_code/policy_limits", None, "ollama"),
    ("GET", "/api/hello", None, "ollama"),
    ("HEAD", "/api/hello", None, "ollama"),
    ("POST", "/api/event_logging/v2/batch", {"events": []}, "ollama"),
    ("POST", "/api/oauth/claude_cli/create_api_key", {}, "ollama"),
    ("POST", "/api/pull", {"model": "llama3"}, "ollama"),
    ("GET", "/v1beta/models/m:unknownVerb", None, "gemini"),
    ("GET", "/v1/projects/p/locations/l/batchPredictionJobs", None, "vertex"),
    ("GET", "/openai/unknown", None, "azure"),
    ("POST", "/model/m/unknown-op", {}, "bedrock"),
    ("GET", "/v2/datasets", None, "cohere"),
    ("POST", "/v1/moderations", {"input": "x"}, "openai"),
]


@pytest.mark.parametrize("headers", [CLAUDE_BEARER, CLAUDE_KEY], ids=["bearer", "x-api-key"])
@pytest.mark.parametrize(
    ("method", "target", "body", "provider"),
    OTHER_PROVIDERS_PATHS,
    ids=[f"{row[0]} {row[1]}" for row in OTHER_PROVIDERS_PATHS],
)
async def test_an_anthropic_credential_never_reaches_another_providers_upstream(
    method: str,
    target: str,
    body: Any,
    provider: str,
    headers: dict[str, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A recorded local 404 that names the kind of conflict — never the
    credential, in the answer or the log — and nothing reaches any upstream."""
    caplog.set_level(logging.INFO)
    app, upstream = _app()
    response = await _send(app, method, target, headers=headers, body=body)
    assert response.status_code == 404
    assert upstream.requests == []
    (row,) = app.state.proxy.recent
    assert row["status"] == 404 and row["provider"] is None and row["path"] == target
    refused_once(app.state.proxy, "unattributed", "passthrough")
    for secret in (ANTHROPIC_KEY, CLAUDE_OAUTH):
        assert secret not in response.text and secret not in caplog.text
    if method != "HEAD":
        message = response.json()["error"]["message"]
        assert "Anthropic credential" in message and f"for the {provider} API" in message
        assert "so it was not forwarded" in message


async def test_that_refusal_replaces_the_disabled_provider_one() -> None:
    """With Ollama disabled the same call was a recorded 502 naming it; the
    credential's conflict is answered first now: the same local 404."""
    providers = {
        **_config().providers,
        "ollama": ProviderConfig("http://127.0.0.1:11434", enabled=False),
    }
    app, upstream = _app(Config(providers=providers))
    response = await _send(app, "GET", "/api/oauth/profile", headers=CLAUDE_BEARER)
    assert response.status_code == 404 and upstream.requests == []
    refused_once(app.state.proxy, "unattributed", "passthrough")


@pytest.mark.parametrize(
    ("target", "headers", "markers"),
    [
        ("/v1/models", {**CLAUDE_KEY, "x-goog-api-key": GOOGLE_KEY}, "anthropic, gemini"),
        (f"/v1/models?key={GOOGLE_KEY}", CLAUDE_KEY, "anthropic, gemini"),
        ("/v1/models", {**CLAUDE_KEY, "openai-organization": "org-FAKE"}, "anthropic, openai"),
        ("/v1/files", {**CLAUDE_BEARER, "x-goog-api-client": "sdk/1"}, "anthropic, gemini"),
        ("/v1/files", {**CLAUDE_KEY, "x-fern-sdk-name": "cohere"}, "anthropic, cohere"),
    ],
)
async def test_an_anthropic_credential_beside_another_providers_markers_attributes_nothing(
    target: str, headers: dict[str, str], markers: str
) -> None:
    """On the paths OpenAI shares with Anthropic the credential is Anthropic's
    marker, and markers of two providers attribute nothing (the key once went
    to Google's or OpenAI's upstream on the other's marker)."""
    app, upstream = _app()
    response = await _send(app, "GET", target, headers=headers)
    assert response.status_code == 404 and upstream.requests == []
    assert f"more than one provider ({markers})" in response.json()["error"]["message"]
    for secret in (ANTHROPIC_KEY, GOOGLE_KEY):
        assert secret not in response.text
    refused_once(app.state.proxy, "unattributed", "passthrough")


async def test_every_credential_header_entry_is_read() -> None:
    """A repeated header is several entries, and an intermediary may fold them
    into one comma list: an OpenAI key first once hid the Anthropic one behind
    it (the first Authorization decided), and a folded list was one token."""
    app, upstream = _app()
    bearers = [
        ("authorization", f"Bearer {OPENAI_KEY}"),
        ("authorization", f"Bearer {CLAUDE_OAUTH}"),
    ]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as client:
        for headers in (
            bearers,
            bearers[::-1],
            [("authorization", f"Bearer {OPENAI_KEY}, Bearer {CLAUDE_OAUTH}")],
            [("x-api-key", f"other-key, {ANTHROPIC_KEY}")],
        ):
            response = await client.post(
                PROXY + "/v1/moderations", headers=headers, json={"input": "x"}
            )
            assert response.status_code == 404, headers
    assert upstream.requests == []


@pytest.mark.parametrize("headers", [CLAUDE_BEARER, CLAUDE_KEY])
@pytest.mark.parametrize(
    "target",
    [
        "/api/chat",
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/batches",
        "/v1beta/models/m:generateContent",
        "/v1/models/m:generateContent",
        "/v2/chat",
        "/model/anthropic.claude-s/invoke",
        "/v1/projects/p/locations/l/publishers/anthropic/models/m:rawPredict",
    ],
)
async def test_recognized_route_cannot_forward_a_stray_anthropic_credential(
    headers: dict[str, str], target: str
) -> None:
    app, upstream = _app()
    response = await _send(app, "POST", target, headers=headers, body=_chat())
    assert response.status_code == 404 and upstream.requests == []
    assert "Anthropic credential" in response.text
    assert all(value not in response.text for value in headers.values())
    refused_once(app.state.proxy, "unattributed", "passthrough")


@pytest.mark.parametrize("headers", [CLAUDE_BEARER, CLAUDE_KEY, ANTHROPIC])
async def test_anthropic_credential_cannot_hide_a_batch_route_under_a_prefix(
    headers: dict[str, str],
) -> None:
    app, upstream = _app()
    response = await _send(app, "POST", "/v1/messages/v1/batches", headers=headers, body=_chat())
    assert response.status_code == 404 and "prefix" in response.text
    assert upstream.requests == []
    refused_once(app.state.proxy, "misaddressed", "openai")


@pytest.mark.parametrize(
    "headers",
    [
        {**ANTHROPIC, "authorization": "Bearer gateway-token"},
        {**ANTHROPIC, "authorization": "Bearer sk-gateway-token"},
        {**CLAUDE_KEY, "authorization": f"Bearer {OPENAI_KEY}"},
        {**CLAUDE_BEARER, "x-api-key": "other-key"},
        {"authorization": f"Bearer {OPENAI_KEY}, Bearer {CLAUDE_OAUTH}"},
        {"x-api-key": f"other-key, {ANTHROPIC_KEY}"},
        {**CLAUDE_BEARER, "x-goog-api-key": GOOGLE_KEY},
    ],
)
@pytest.mark.parametrize("target", ["/v1/models", "/v1/messages", "/v1/files"])
async def test_conflicting_credentials_never_leave_the_proxy(
    target: str, headers: dict[str, str]
) -> None:
    app, upstream = _app()
    method = "GET" if target == "/v1/models" else "POST"
    response = await _send(app, method, target, headers=headers, body=_chat())
    assert response.status_code == 404
    assert upstream.requests == []
    assert all(
        secret not in response.text
        for secret in (ANTHROPIC_KEY, CLAUDE_OAUTH, OPENAI_KEY, GOOGLE_KEY, "gateway-token")
    )
    refused_once(app.state.proxy, "unattributed", "passthrough")


@pytest.mark.parametrize("headers", [CLAUDE_KEY, ANTHROPIC])
async def test_openai_batch_metadata_is_never_passed_through_to_anthropic(
    headers: dict[str, str],
) -> None:
    app, upstream = _app()
    for method in ("GET", "POST"):
        response = await _send(
            app, method, "/v1/batches", headers=headers, body={"metadata": {"email": EMAIL}}
        )
        assert response.status_code == 404
    assert upstream.requests == []


async def test_a_path_under_an_extra_prefix_is_refused() -> None:
    """ANTHROPIC_BASE_URL=http://127.0.0.1:8787/v1 sends /v1/v1/messages —
    once forwarded (anthropic-version) unredacted to Anthropic, which 404s."""
    app, upstream = _app()
    for target, headers in (
        ("/v1/v1/messages", ANTHROPIC),
        ("/v1/v1/chat/completions", OPENAI),
        ("/v1beta/v1beta/models/m:generateContent", GOOGLE),
        ("/api/api/chat", {}),
    ):
        response = await _send(app, "POST", target, headers=headers, body=_chat())
        assert response.status_code == 404, target
        assert "prefix" in response.text
    assert upstream.requests == []


# --- spellings of a recognized route (C-R2-07) ---------------------------------------------


@pytest.mark.parametrize(
    ("target", "headers"),
    [
        ("/v1//chat/completions", OPENAI),
        ("//v1/chat/completions", OPENAI),
        ("/v1//responses", OPENAI),
        ("//api/chat", {}),
        (f"//v1beta/models/m:generateContent?key={GOOGLE_KEY}", {}),
        ("/custom/lm/v1//chat/completions", OPENAI),
        ("/custom/lm//v1/chat/completions", OPENAI),
        ("/v1/%2F/chat/completions", OPENAI),
    ],
)
async def test_an_empty_path_segment_is_refused_before_anything(
    target: str, headers: dict[str, str]
) -> None:
    app, upstream = _app()
    response = await _send(app, "POST", target, headers=headers, body=_chat())
    assert response.status_code == 400
    assert "empty segment" in response.json()["error"]
    assert upstream.requests == []
    assert not app.state.proxy.recent  # the path may still carry an identity key


@pytest.mark.parametrize(
    ("target", "headers"),
    [
        ("/v1/chat/completions/", OPENAI),
        ("/v1/responses/", OPENAI),
        ("/v1/messages/", ANTHROPIC),
        ("/V1/chat/completions", OPENAI),
        ("/v1/Chat/Completions", OPENAI),
        ("/V1/messages", ANTHROPIC),
        ("/api/chat/", {}),
        ("/openai/deployments/d/chat/completions/?api-version=1", {"api-key": "az"}),
        ("/openai/deployments/d/Chat/Completions?api-version=1", {"api-key": "az"}),
        ("/model/m/converse/", {"authorization": "Bearer ABSK"}),
        ("/model/m/Converse", {"authorization": "Bearer ABSK"}),
        ("/custom/lm/v1/chat/completions/", OPENAI),
        ("/custom/lm/v1/Chat/Completions", OPENAI),
        ("/custom/lm/chat/completions/", OPENAI),
    ],
)
async def test_another_spelling_of_a_recognized_route_is_refused(
    target: str, headers: dict[str, str]
) -> None:
    app, upstream = _app()
    response = await _send(app, "POST", target, headers=headers, body=_chat())
    assert response.status_code == 400, response.text
    assert "spelled exactly" in response.text
    assert EMAIL not in response.text
    assert upstream.requests == []
    (row,) = app.state.proxy.recent
    assert row["status"] == 400


# A recognized route as a front end that normalizes paths reads it: '\' (and
# %5C) as '/' (IIS, Azure API Management, Envoy), ';params' dropped per segment
# (Tomcat, Jetty, Spring), trailing spaces, tabs and dots trimmed per segment
# (IIS: Windows file-name rules), %uXXXX escapes (IIS), a second
# percent-decoding (a gateway in front of an app server), Unicode
# compatibility forms, and case folded the way .NET's OrdinalIgnoreCase
# does (dotless 'ı' is 'I'). Each went out unredacted.
NORMALIZED_SPELLINGS: list[tuple[str, dict[str, str], str]] = [
    ("/v1/chat%5Ccompletions", OPENAI, "openai"),
    ("/v1/chat%5ccompletions", OPENAI, "openai"),
    ("/v1/chat\\completions", OPENAI, "openai"),
    ("/openai/deployments/d/chat%5Ccompletions?api-version=1", {"api-key": "az"}, "azure"),
    ("/openai/deployments/d/chat/completions;x?api-version=1", {"api-key": "az"}, "azure"),
    ("/v1/chat/completions;jsessionid=abc", OPENAI, "openai"),
    ("/v1/chat;v=1/completions", OPENAI, "openai"),
    ("/v1/chat/completions%20", OPENAI, "openai"),
    ("/v1/chat/completions%09", OPENAI, "openai"),
    ("/v1/chat/completions%20%09%20", OPENAI, "openai"),
    ("/v1/chat/completions.", OPENAI, "openai"),
    ("/v1/chat/completions%20/", OPENAI, "openai"),
    ("/V1/CHAT/COMPLETIONS;X", OPENAI, "openai"),
    ("/v1/chat%255Ccompletions", OPENAI, "openai"),
    ("/v1/chat/%u0063ompletions", OPENAI, "openai"),
    ("/v1/chat/complet%C4%B1ons", OPENAI, "openai"),
    ("/v1/chat/%EF%BD%83ompletions", OPENAI, "openai"),
    ("/v1/responses%20", OPENAI, "openai"),
    ("/v1/messages;x", ANTHROPIC, "anthropic"),
    ("/v1/messages%20", ANTHROPIC, "anthropic"),
    ("/api/chat;x", {}, "ollama"),
    ("/model/m/converse%20", {"authorization": "Bearer ABSK"}, "bedrock"),
    ("/custom/lm/v1/chat/completions;x", OPENAI, "custom:lm"),
    ("/custom/lm/chat%5Ccompletions", OPENAI, "custom:lm"),
    (f"/v1beta/models/m:generateContent%20?key={GOOGLE_KEY}", {}, "gemini"),
    ("/v1beta/openai/chat/completions;x", {"authorization": f"Bearer {GOOGLE_KEY}"}, "gemini"),
]


@pytest.mark.parametrize(("target", "headers", "provider"), NORMALIZED_SPELLINGS)
async def test_a_spelling_a_normalizing_front_end_serves_as_the_route_is_refused(
    target: str, headers: dict[str, str], provider: str
) -> None:
    app, upstream = _app()
    response = await _send(app, "POST", target, headers=headers, body=_chat())
    assert response.status_code == 400, response.text
    assert "spelled exactly" in response.text
    assert EMAIL not in response.text
    assert upstream.requests == []
    (row,) = app.state.proxy.recent
    assert row["status"] == 400 and row["provider"] == provider


@pytest.mark.parametrize(
    ("target", "why"),
    [
        ("/v1/v1/chat%5Ccompletions", "extra prefix"),
        ("/v1/v1/chat/completions;x", "extra prefix"),
        ("/chat%5Ccompletions", "/v1"),
        ("/chat/completions%20", "/v1"),
    ],
)
async def test_a_normalized_spelling_is_checked_for_a_prefix_and_version_too(
    target: str, why: str
) -> None:
    app, upstream = _app()
    response = await _send(app, "POST", target, headers=OPENAI, body=_chat())
    assert response.status_code == 404, response.text
    assert why in response.json()["error"]["message"]
    assert upstream.requests == []


ARN = (
    "arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Ainference-profile"
    "%2Fus.anthropic.claude-3-5-sonnet-20240620-v1%3A0"
)


@pytest.mark.parametrize(
    ("target", "headers", "provider", "redacted"),
    [
        # Recognized as sent: Gemini method names, Bedrock's encoded ARNs.
        (f"/v1beta/models/gemini-2.0-flash:generateContent?key={GOOGLE_KEY}", {}, "gemini", True),
        (f"/model/{ARN}/converse", {"authorization": "Bearer ABSK"}, "bedrock", True),
        # No normalization makes these a recognized route: pass-through as before.
        (f"/model/{ARN}/unknown-op", {"authorization": "Bearer ABSK"}, "bedrock", False),
        (f"/v1beta/models/m:unknownVerb?key={GOOGLE_KEY}", {}, "gemini", False),
        ("/v1/assistants;x", OPENAI, "openai", False),
        ("/v1/moderations%20", OPENAI, "openai", False),
    ],
)
async def test_only_a_spelling_that_normalizes_to_a_route_is_refused(
    target: str, headers: dict[str, str], provider: str, redacted: bool
) -> None:
    app, upstream = _app()
    response = await _send(app, "POST", target, headers=headers, body=_chat())
    assert response.status_code == 200, response.text
    (sent,) = upstream.requests
    assert sent.url.host == HOSTS[provider]
    assert sent.url.raw_path.split(b"?")[0] == target.split("?")[0].encode()
    assert (EMAIL not in sent.content.decode("utf-8")) is redacted


# --- OpenAI-compatible bases without a /v1 segment (C-R2-06) -------------------------------


@pytest.mark.parametrize(
    "inner",
    [
        "/v1beta/openai/chat/completions",  # Gemini's OpenAI-compatible base
        "/inference/chat/completions",  # GitHub Models
        "/models/chat/completions",  # Azure AI model inference
        "/v1/acct/gw/openai/chat/completions",  # Cloudflare AI Gateway
        "/api/paas/v4/chat/completions",  # a /v4 base
        "/openai/v1/chat/completions",  # Groq (already re-anchored)
        "/chat/completions",  # /v1 baked into upstream_base_url
    ],
)
async def test_custom_upstream_chat_under_any_base_path_is_redacted(inner: str) -> None:
    app, upstream = _app()
    response = await _send(app, "POST", "/custom/lm" + inner, headers=OPENAI, body=_chat())
    assert response.status_code == 200
    (sent,) = upstream.requests
    assert sent.url.host == "lm.local"
    assert sent.url.raw_path == inner.encode()  # the stripped path, byte-for-byte
    body = sent.content.decode("utf-8")
    assert EMAIL not in body and "«EMAIL_001»" in body


async def test_custom_upstream_tail_matching_keeps_unknown_tails_pass_through() -> None:
    app, upstream = _app()
    response = await _send(
        app, "POST", "/custom/lm/v1/some/unknown/tail", headers=OPENAI, body=_chat()
    )
    assert response.status_code == 200
    (sent,) = upstream.requests
    assert sent.url.host == "lm.local"
    assert EMAIL in sent.content.decode("utf-8")  # pass-through, as documented


async def test_gemini_openai_compat_streams_are_rehydrated() -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        token = body["messages"][-1]["content"].split()[-1]
        chunk = {"choices": [{"index": 0, "delta": {"content": f"hi {token}"}}]}
        done = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        payload = (
            f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(done)}\n\ndata: [DONE]\n\n"
        ).encode()
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    app = create_app(_config(), upstream_transport=httpx.MockTransport(upstream))
    response = await _send(
        app,
        "POST",
        "/v1beta/openai/chat/completions",
        headers={"authorization": f"Bearer {GOOGLE_KEY}"},
        body={**_chat(), "stream": True},
    )
    assert response.status_code == 200
    assert f"hi {EMAIL}" in response.text


# --- the attribution rules themselves --------------------------------------------------------


def test_markers_name_one_provider_each() -> None:
    assert provider_markers({"Anthropic-Version": "x"}) == {"anthropic"}
    assert provider_markers({"X-Goog-User-Project": "p"}) == {"gemini"}
    assert provider_markers({}, "alt=sse&%24key=AIza") == {"gemini"}
    assert provider_markers({"OpenAI-Organization": "org"}) == {"openai"}
    assert provider_markers({"x-fern-sdk-name": "cohere-ai"}) == {"cohere"}
    assert provider_markers({"x-fern-sdk-name": "other"}) == frozenset()
    assert provider_markers(None) == frozenset()


def test_attribution_prefers_families_then_markers_then_openai() -> None:
    # An explicit family wins over any marker (express-mode Vertex keys).
    assert attribute("/v1/projects/p/x", {"x-goog-api-key": "k"}) == "vertex"
    assert attribute("/v1beta/files", {"anthropic-version": "1"}) == "gemini"
    assert attribute("/custom/lm/x", {}) == "custom:lm"
    # Segment-aware: Anthropic's Admin API is not OpenAI's.
    assert attribute("/v1/organizations/users", {}) == "anthropic"
    assert attribute("/v1/organization/users", {}) == "openai"
    assert attribute("/v1/embed", {}) is None  # not /v1/embeddings
    # A bearer key: OpenAI's, never Anthropic's OAuth token.
    assert attribute("/x", {"Authorization": "Bearer sk-abc"}) == "openai"
    assert attribute("/x", {"authorization": "Bearer sk-ant-oat01-x"}) is None
    assert attribute("/x", {"authorization": "Basic sk-abc"}) is None
    assert attribute("/x", {"authorization": "Bearer"}) is None
    # Two providers' markers: nothing.
    assert attribute("/v1/files", {"anthropic-version": "1", "openai-beta": "x"}) is None
    assert "more than one provider (anthropic, openai)" in unattributed_reason(
        {"anthropic-version": "1", "openai-beta": "x"}
    )
    assert unattributed_reason({}) == "no path family or provider marker names its provider"


# --- the Anthropic credential rules ---------------------------------------------------------

KEY = {"x-api-key": ANTHROPIC_KEY}
BEARER = {"authorization": f"Bearer {CLAUDE_OAUTH}"}
# One path of each family that is not Anthropic's, and the provider it names.
OTHER_FAMILIES = {
    "/v1beta/models": "gemini",
    "/upload/v1beta/files": "gemini",
    "/download/v1beta/files/f": "gemini",
    "/v1/projects/p/locations/l/x": "vertex",
    "/v1/publishers/google/models": "vertex",
    "/v1beta1/x": "vertex",
    "/openai/deployments/d/x": "azure",
    "/model/m/x": "bedrock",
    "/guardrail/g1": "bedrock",
    "/async-invoke": "bedrock",
    "/api/oauth/profile": "ollama",
    "/api/hello": "ollama",
    "/v2/datasets": "cohere",
}
# The /v1 paths OpenAI's clients and Anthropic's both use.
SHARED = ("/v1/models", "/v1/files")


def test_an_anthropic_credential_never_follows_a_path_family_to_another_provider() -> None:
    for credential in (KEY, BEARER, {**KEY, **BEARER}):
        for path, family in OTHER_FAMILIES.items():
            assert attribute(path, credential) is None, path
            # anthropic-version beside it changes nothing: the credential is the conflict.
            assert attribute(path, {**credential, "anthropic-version": "2023-06-01"}) is None, path
            # Without it the family is its provider's — whatever Anthropic markers say.
            assert attribute(path, {}) == family
            assert attribute(path, {"anthropic-version": "2023-06-01", "anthropic-beta": "b"}) == (
                family
            ), path
        # Anthropic's own families keep it; a custom upstream is addressed by name.
        for path in ("/v1/messages", "/v1/messages/batches", "/v1/complete", "/v1/organizations/u"):
            assert attribute(path, credential) == "anthropic", path
        assert attribute("/custom/lm/api/hello", credential) == "custom:lm"
        assert attribute("/custom/nowhere/x", credential) == "custom:nowhere"
    # Express-mode Vertex: a Google key on Vertex's family stays Vertex's.
    assert attribute("/v1/projects/p/x", {"x-goog-api-key": GOOGLE_KEY}) == "vertex"
    assert attribute("/v1/projects/p/x", {}, f"key={GOOGLE_KEY}") == "vertex"


def test_an_anthropic_credential_decides_the_paths_openai_shares() -> None:
    from llm_redact.providers.attribution import OPENAI_PREFIXES

    for prefix in SHARED:
        for path in (prefix, prefix + "/x", prefix + "/x/content"):
            assert attribute(path, KEY) == attribute(path, BEARER) == "anthropic", path
            assert attribute(path, {}) == "openai"
            assert attribute(path, {"authorization": f"Bearer {OPENAI_KEY}"}) == "openai"
    # An OpenAI-only resource is never handed to OpenAI with it ...
    for prefix in set(OPENAI_PREFIXES) - set(SHARED):
        assert attribute(prefix + "/x", KEY) is None, prefix
        assert attribute(prefix + "/x", BEARER) is None, prefix
        # ... while the version marker still identifies newer Anthropic endpoints.
        assert attribute(prefix + "/x", {"anthropic-version": "2023-06-01"}) == "anthropic"
    assert attribute("/x", {**KEY, "anthropic-version": "2023-06-01"}) == "anthropic"
    # A key alone says nothing about a path nobody claims, as before.
    for path in ("/v1/foo", "/x", "/v1/embed", "/somewhere"):
        assert attribute(path, KEY) is None and attribute(path, BEARER) is None, path


def test_attribute_refuses_an_anthropic_credential_beside_another_providers_markers() -> None:
    others = (
        {"x-goog-api-key": GOOGLE_KEY},
        {"openai-beta": "assistants=v2"},
        {"x-fern-sdk-name": "cohere"},
    )
    for path in (*SHARED, "/v1/foo", "/x"):
        for other in others:
            assert attribute(path, {**KEY, **other}) is None, (path, other)
            # anthropic-version beside them does not turn the conflict into a vote.
            assert attribute(path, {**KEY, **other, "anthropic-version": "1"}) is None
        assert attribute(path, KEY, f"key={GOOGLE_KEY}") is None
    # Without the credential the pre-existing rules stand.
    assert attribute("/v1/models", {**OPENAI, "openai-beta": "x"}) == "openai"
    # A second credential might belong to another provider.
    assert attribute("/v1/models", {**KEY, "authorization": "Bearer gateway-token"}) is None
    assert attribute("/v1/models", {**KEY, "authorization": "Bearer sk-gateway"}) is None


def test_the_refusal_names_the_kind_of_conflict_and_no_value() -> None:
    on_path = unattributed_reason(BEARER, "", "/api/oauth/profile")
    assert on_path == (
        "it carries an Anthropic credential on a request for the ollama API, and an Anthropic"
        " credential is not attributed to another provider"
    )
    assert "for the gemini API" in unattributed_reason(KEY, "", "/v1beta/models/m:x")
    assert "for the vertex API" in unattributed_reason(KEY, "", "/v1/projects/p/x")
    assert "for the openai API" in unattributed_reason(KEY, "", "/v1/moderations")
    # On a marker's word, not a path's.
    assert "for the gemini API" in unattributed_reason(
        {**KEY, "x-goog-api-key": GOOGLE_KEY}, "", "/x"
    )
    # Two providers' markers, the credential's counted on the shared paths.
    both = {**KEY, "x-goog-api-key": GOOGLE_KEY}
    assert unattributed_reason(both, "", "/v1/models").endswith("provider (anthropic, gemini)")
    assert unattributed_reason(KEY, f"key={GOOGLE_KEY}", "/v1/files").endswith(
        "provider (anthropic, gemini)"
    )
    # No value in any of them, and the unchanged texts stand without a conflict.
    for reason in (on_path, unattributed_reason(both, "", "/v1/models")):
        for secret in (ANTHROPIC_KEY, CLAUDE_OAUTH, GOOGLE_KEY):
            assert secret not in reason
    for path in ("/v1/foo", "/custom/lm/x", ""):
        assert unattributed_reason(KEY, "", path) == (
            "no path family or provider marker names its provider"
        )


def test_custom_tails_never_cross_into_a_nested_resource() -> None:
    """A tail below an OpenAI resource is that resource's sub-resource, not
    an endpoint under a base path: a container's file download restored as
    a Files API download would read a code interpreter's output in the
    wrong session."""
    from llm_redact.providers.base import RouteKind
    from llm_redact.providers.custom import CustomOpenAIAdapter

    adapter = CustomOpenAIAdapter("lm")
    for method, path in (
        ("GET", "/custom/lm/v1/chat/completions/c_1/messages"),
        ("POST", "/custom/lm/v1/threads/th_1/messages"),
    ):
        assert adapter.matches(method, path) is RouteKind.NONE, path
    # A vector store's files are that store's route, never the Files API's.
    nested = "/custom/lm/base/v1/vector_stores/vs_1/files"
    assert adapter.matches("GET", nested) is RouteKind.CHAT
    assert adapter._canonical(nested, method="GET") == "/v1/vector_stores/vs_1/files"
    assert not adapter.lists_objects("GET", nested)
    # A container's file download is the container's route: never the
    # Files API's download (the wrong session's restore).
    download = "/custom/lm/base/v1/containers/cntr_1/files/cf_1/content"
    assert adapter.matches("GET", download) is RouteKind.CHAT
    assert adapter._canonical(download, method="GET") == "/v1/containers/cntr_1/files/cf_1/content"
    for method, path, kind in (
        ("GET", "/custom/lm/v1/files/f_1/content", RouteKind.CHAT),
        ("POST", "/custom/lm/openai/deployments/d/chat/completions", RouteKind.CHAT),
        ("POST", "/custom/lm/models/embeddings", RouteKind.REDACT_ONLY),
        ("GET", "/custom/lm/inference/models", RouteKind.REDACT_ONLY),
    ):
        assert adapter.matches(method, path) is kind, path
    assert adapter.matches("POST", "/elsewhere/chat/completions") is RouteKind.NONE
    # The tail is chosen for the request's method (and, from the note hook,
    # for the matched kind): POST /models/completions is legacy completions
    # — no note, its body has no messages — not a GET of a model.
    assert adapter.matches("POST", "/custom/lm/models/completions") is RouteKind.CHAT
    assert adapter.matches("GET", "/custom/lm/models/completions") is RouteKind.REDACT_ONLY
    assert not adapter.wants_system_note(RouteKind.CHAT, "/custom/lm/models/completions")
    assert adapter.wants_system_note(RouteKind.CHAT, "/custom/lm/models/chat/completions")
    assert not adapter.wants_system_note(RouteKind.REDACT_ONLY, "/custom/lm/models/embeddings")


async def test_gemini_openai_compat_responses_restores_only_its_own_answer() -> None:
    """A Responses create on Gemini's OpenAI-compatible prefix is redacted and
    its answer restored in the request's session; a stored response read by
    id is left as the provider sends it (no session is known to hold its
    tokens), and still reaches the Gemini upstream."""
    from llm_redact.providers.base import RouteKind
    from llm_redact.providers.custom import GeminiOpenAIAdapter, GeminiOpenAIResponsesAdapter

    responses = GeminiOpenAIResponsesAdapter()
    assert responses.matches("POST", "/v1beta/openai/responses") is RouteKind.CHAT
    assert responses.matches("GET", "/v1beta/openai/responses/resp_1") is RouteKind.NONE
    assert GeminiOpenAIAdapter().matches("GET", "/v1beta/openai/responses/resp_1") is RouteKind.NONE
    app, upstream = _app()
    headers = {"authorization": f"Bearer {GOOGLE_KEY}"}
    created = await _send(
        app, "POST", "/v1beta/openai/responses", headers=headers, body={"input": EMAIL}
    )
    read = await _send(app, "GET", "/v1beta/openai/responses/resp_1", headers=headers)
    assert created.status_code == read.status_code == 200
    first, second = upstream.requests
    assert first.url.host == second.url.host == HOSTS["gemini"]
    assert EMAIL not in first.content.decode("utf-8")
