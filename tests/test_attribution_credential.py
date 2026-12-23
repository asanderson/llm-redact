"""The Anthropic-credential rules of ``providers.attribution``: the API's own
shape, and generated requests (deadline=None: none of it is about speed).

``test_request_attribution.py`` pins the documented request shapes end to
end; these check the claims over every combination of path family, marker
header, key and query the generators reach:

- a request WITHOUT an Anthropic credential is attributed exactly as it was
  before the credential rules (a differential against ``attribute_at_82456b4``,
  the decision function and the bearer parser as they stood at 82456b4; the
  path families, markers and prefixes they read are the live ones, so a new
  provider moves both sides together);
- a request WITH one is attributed to Anthropic, to a custom upstream its
  path names, or to nobody — never to another provider;
- on the paths OpenAI and Anthropic share, no adapter but Anthropic's
  recognizes a request that carries one.
"""

from __future__ import annotations

from collections.abc import Mapping

from hypothesis import given, settings
from hypothesis import strategies as st
from starlette.datastructures import Headers

from llm_redact.providers import ALL_ADAPTERS, RouteKind
from llm_redact.providers.attribution import (
    ANTHROPIC_SHARED_PATHS,
    OPENAI_PREFIXES,
    PATH_FAMILIES,
    anthropic_credential,
    attribute,
    path_family,
    provider_markers,
    unattributed_reason,
    under,
)

ANTHROPIC_KEY = "sk-ant-api03-FAKEFAKE"
CLAUDE_OAUTH = "sk-ant-oat01-FAKEFAKE"
OPENAI_KEY = "sk-proj-FAKEFAKE"
GOOGLE_KEY = "AIzaFAKEFAKE"
SECRETS = (ANTHROPIC_KEY, CLAUDE_OAUTH, OPENAI_KEY, GOOGLE_KEY)


def _openai_bearer_at_82456b4(headers: Mapping[str, str] | None) -> bool:
    for name, value in (headers or {}).items():
        if name.lower() == "authorization":
            scheme, _, token = value.strip().partition(" ")
            token = token.strip()
            if scheme.lower() == "bearer" and token.startswith("sk-"):
                return not token.startswith("sk-ant-")
    return False


def attribute_at_82456b4(
    path: str, headers: Mapping[str, str] | None, query: str = ""
) -> str | None:
    family = path_family(path)
    if family is not None:
        return family
    markers = provider_markers(headers, query)
    if markers:
        return next(iter(markers)) if len(markers) == 1 else None
    if _openai_bearer_at_82456b4(headers) or any(under(path, prefix) for prefix in OPENAI_PREFIXES):
        return "openai"
    return None


def test_the_credential_is_judged_by_its_value_in_two_headers() -> None:
    # The two channels Anthropic's own API reads: an x-api-key value and an
    # Authorization Bearer token, "sk-ant-" first.
    for headers in (
        {"x-api-key": ANTHROPIC_KEY},
        {"authorization": f"Bearer {CLAUDE_OAUTH}"},
        {"X-API-Key": f"  {ANTHROPIC_KEY} "},  # names fold, values trim
        {"Authorization": f"bearer   {CLAUDE_OAUTH}"},
        {"Authorization": f"BEARER\t{CLAUDE_OAUTH}"},
        # Any one of several, and a list an intermediary folded into one value.
        {"authorization": f"Bearer {OPENAI_KEY}", "x-api-key": ANTHROPIC_KEY},
        {"authorization": f"Bearer {OPENAI_KEY}, Bearer {CLAUDE_OAUTH}"},
        {"x-api-key": f"other-key,{ANTHROPIC_KEY}"},
        {"authorization": CLAUDE_OAUTH},  # no scheme: still the credential
    ):
        assert anthropic_credential(headers), headers
    for headers in (
        None,
        {},
        # Other providers' keys, other schemes, a prefix that is not a start.
        {"authorization": f"Bearer {OPENAI_KEY}"},
        {"authorization": "Bearer sk-or-v1-FAKE"},
        {"authorization": "Bearer ya29.FAKE, Bearer ABSK"},
        {"authorization": f"Basic {CLAUDE_OAUTH}"},
        {"authorization": "Bearer"},
        {"authorization": ""},
        {"x-api-key": "FAKE-key-without-the-prefix"},
        {"x-api-key": f"x{ANTHROPIC_KEY}"},
        # What Anthropic's SDKs for Vertex and Bedrock send to other
        # providers' paths: markers, never credentials.
        {"anthropic-version": "2023-06-01", "anthropic-beta": "oauth-2025-04-20"},
        # Only the two channels above: a key in another provider's own header
        # is read as that provider's.
        {"api-key": ANTHROPIC_KEY},
        {"x-goog-api-key": ANTHROPIC_KEY},
    ):
        assert not anthropic_credential(headers), headers


def test_every_entry_of_a_repeated_header_is_read() -> None:
    # Starlette's Headers yields a repeated field as several entries; the OpenAI
    # key first once hid the Anthropic one behind it (the first Authorization
    # decided), whichever comes first.
    raw = [
        (b"authorization", f"Bearer {OPENAI_KEY}".encode()),
        (b"authorization", f"Bearer {CLAUDE_OAUTH}".encode()),
    ]
    for entries in (raw, raw[::-1]):
        headers = Headers(raw=entries)
        assert len(headers.items()) == 2
        assert anthropic_credential(headers)
        assert attribute("/v1/moderations", headers) is None  # OpenAI's path: refused
        assert attribute("/v1/models", headers) == "anthropic"  # the credential decides


def test_the_credential_is_a_marker_only_on_the_paths_openai_shares() -> None:
    key = {"x-api-key": ANTHROPIC_KEY}
    assert ANTHROPIC_SHARED_PATHS == ("/v1/models", "/v1/files", "/v1/batches")
    for shared in ANTHROPIC_SHARED_PATHS:
        for path in (shared, shared + "/x", shared + "/x/y"):
            assert provider_markers(key, "", path) == {"anthropic"}, path
            assert provider_markers({}, "", path) == frozenset()
            assert provider_markers({"x-goog-api-key": "k"}, "", path) == {"gemini"}
            assert provider_markers({**key, "x-goog-api-key": "k"}, "", path) == {
                "anthropic",
                "gemini",
            }
            assert provider_markers({**key, "anthropic-version": "1"}, "", path) == {"anthropic"}
    # Elsewhere an Anthropic key says nothing: markers are what only one
    # provider's clients send — and anthropic-beta alone is none.
    for path in ("", "/", "/v1/foo", "/v1/modelsX", "/x/v1/models", "/v1/messages", "/api/hello"):
        assert provider_markers(key, "", path) == provider_markers(key) == frozenset(), path
    assert provider_markers({"anthropic-beta": "oauth-2025-04-20"}, "", "/v1/models") == frozenset()
    # The same value in another provider's header is that provider's, not ours.
    assert provider_markers({"api-key": ANTHROPIC_KEY}, "", "/v1/models") == frozenset()


_PREFIXES = [
    *(prefix for prefix, _ in PATH_FAMILIES),
    *OPENAI_PREFIXES,
    "/custom/lm",
    "/custom/other",
    "/v1",
    "/v1/embed",
    "/somewhere",
    "",
]
_TAILS = ["", "/x", "/x/y", "/models", "/files", "/chat/completions", ":verb", "1"]
_MARKERS = {
    "anthropic-version": "2023-06-01",
    "anthropic-beta": "oauth-2025-04-20",
    "x-goog-api-key": GOOGLE_KEY,
    "x-goog-api-client": "sdk",
    "openai-beta": "assistants=v2",
    "openai-organization": "org-FAKE",
    "x-fern-sdk-name": "cohere",
}
# Authorization values without / with an Anthropic token, x-api-key likewise.
_PLAIN_AUTHORIZATIONS = [
    None,
    f"Bearer {OPENAI_KEY}",
    f"Bearer\t{OPENAI_KEY}",
    "Bearer sk-FAKE",
    "Bearer sk-or-v1-FAKE",
    "Bearer ya29.FAKE",
    "Basic abc",
    "Bearer",
    f"Basic {CLAUDE_OAUTH}",
    f"Bearer {OPENAI_KEY}, Bearer ya29.FAKE",
]
_KEYED_AUTHORIZATIONS = [
    f"Bearer {CLAUDE_OAUTH}",
    f"bearer   {ANTHROPIC_KEY}",
    f"Bearer {OPENAI_KEY}, Bearer {CLAUDE_OAUTH}",
]
_PLAIN_API_KEYS = [None, "FAKE-key", OPENAI_KEY, f"x{ANTHROPIC_KEY}"]
_KEYED_API_KEYS = [ANTHROPIC_KEY, f"  {CLAUDE_OAUTH} ", f"other,{ANTHROPIC_KEY}"]
_QUERIES = ["", "alt=sse", f"key={GOOGLE_KEY}", f"%24key={GOOGLE_KEY}", "a=b&key=k", "keyx=1"]


@st.composite
def requests(draw: st.DrawFn, *, keyed: bool) -> tuple[str, dict[str, str], str]:
    """A (path, headers, query) request: every path family and OpenAI prefix,
    any subset of the marker headers, and an Authorization / x-api-key pair
    that does (``keyed``) or does not hold an Anthropic credential."""
    path = draw(st.sampled_from(_PREFIXES)) + draw(st.sampled_from(_TAILS))
    headers = {name: value for name, value in _MARKERS.items() if draw(st.booleans())}
    authorization: str | None = draw(st.sampled_from(_PLAIN_AUTHORIZATIONS))
    api_key: str | None = draw(st.sampled_from(_PLAIN_API_KEYS))
    if keyed:
        where = draw(st.sampled_from(["authorization", "api-key", "both"]))
        if where in ("authorization", "both"):
            authorization = draw(st.sampled_from(_KEYED_AUTHORIZATIONS))
        if where in ("api-key", "both"):
            api_key = draw(st.sampled_from(_KEYED_API_KEYS))
    if authorization is not None:
        headers[draw(st.sampled_from(["authorization", "Authorization"]))] = authorization
    if api_key is not None:
        headers[draw(st.sampled_from(["x-api-key", "X-API-Key"]))] = api_key
    return path or "/", headers, draw(st.sampled_from(_QUERIES))


@settings(deadline=None, max_examples=600)
@given(requests(keyed=False))
def test_without_an_anthropic_credential_attribution_is_what_it_was(
    sample: tuple[str, dict[str, str], str],
) -> None:
    path, headers, query = sample
    assert not anthropic_credential(headers)
    assert attribute(path, headers, query) == attribute_at_82456b4(path, headers, query)
    # The two adapters that share paths read nothing but the markers, so they
    # route as they did too.
    assert provider_markers(headers, query, path) == provider_markers(headers, query)


@settings(deadline=None, max_examples=600)
@given(requests(keyed=True))
def test_an_anthropic_credential_goes_to_anthropic_a_custom_upstream_or_nobody(
    sample: tuple[str, dict[str, str], str],
) -> None:
    path, headers, query = sample
    assert anthropic_credential(headers)
    provider = attribute(path, headers, query)
    assert provider in (None, "anthropic") or (
        provider is not None and provider.startswith("custom:") and path.startswith("/custom/")
    ), (path, provider)
    if provider is None:
        reason = unattributed_reason(headers, query, path)
        assert reason and not any(secret in reason for secret in SECRETS)


_SHARED_ROUTES = [
    "/v1/models",
    "/v1/models/m",
    "/v1/files",
    "/v1/files/f",
    "/v1/files/f/content",
    "/v1/batches",
    "/v1/batches/b",
    "/v1/batches/b/cancel",
]


@settings(deadline=None, max_examples=400)
@given(
    requests(keyed=True),
    st.sampled_from(_SHARED_ROUTES),
    st.sampled_from(["GET", "POST", "DELETE"]),
)
def test_no_adapter_but_anthropics_recognizes_a_shared_route_with_its_credential(
    sample: tuple[str, dict[str, str], str], path: str, method: str
) -> None:
    _, headers, query = sample
    adapters = [cls() for cls in ALL_ADAPTERS]
    matched = [
        adapter.name
        for adapter in adapters
        if adapter.matches_request(method, path, headers, query) is not RouteKind.NONE
    ]
    # The first match is the route (ProxyState.route): never OpenAI's.
    assert matched[:1] in ([], ["anthropic"]), (method, path, matched)
    # And what no adapter recognizes is attributed to Anthropic or nobody.
    if not matched:
        assert attribute(path, headers, query) in (None, "anthropic")
