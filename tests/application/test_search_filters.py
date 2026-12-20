"""Search filters (kind, since, until) and ``view``/``as_of`` parity on every surface.

``kind`` is one of the stored memory kinds. ``since``/``until`` are inclusive bounds compared with when the
memory's turn was SAID (``message_time`` of its source, falling back to ``created_at``), not event time. Filters
are applied before the top-k cut and can only narrow. Omitted filters leave every surface's output unchanged.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from severian.api.app import create_app
from severian.application.searchfilters import MEMORY_KINDS, parse_bound, parse_kind
from severian.application.worker import DerivationWorker
from severian.cli.app import cli
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import PERSON, PROGRAM, Scope
from severian.integrations.hermes import SeverianMemoryProvider
from severian.mcp.server import SeverianMCPServer

SCOPE_ARGS = {"tenant_id": "kensei", "profile_id": "octacon", "collection_id": "profile",
              "agent_id": "octacon", "session_id": "shared"}
SCOPE = Scope(**SCOPE_ARGS)
BEFORE = "2026-05-01T09:00:00Z"
MIDDLE = "2026-06-01T09:00:00Z"
AFTER = "2026-07-01T09:00:00Z"


class _KindGateway:
    model_id = "test/kinds"
    prompt_version = "kinds-v1"
    is_cloud = False

    def __init__(self, kind: str) -> None:
        self.kind = kind

    def derive(self, content: str, *, policy: dict[str, object]) -> list[dict[str, object]]:
        return [{"kind": self.kind, "content": content.strip(), "confidence": 0.9}]


def _scope(*, tenant: str | None = None) -> Scope:
    tag = uuid.uuid4().hex[:8]
    return Scope(**{**SCOPE_ARGS, "tenant_id": tenant or f"t-filters-{tag}", "collection_id": f"c-{tag}"})


def _make(backend: str, tmp_path: Path) -> ServiceBundle:
    if backend == "postgresql":
        dsn = os.environ.get("SEVERIAN_PG_DSN", "")
        if not dsn:
            pytest.skip("SEVERIAN_PG_DSN not set")
        return build_bundle(backend="postgresql", dsn=dsn)
    return build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")


@pytest.fixture(params=["sqlite", "postgresql"])
def built(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ServiceBundle]:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_") and n != "SEVERIAN_PG_DSN"]:
        monkeypatch.delenv(name, raising=False)
    made = _make(request.param, tmp_path)
    yield made
    made.close()


def say(built: ServiceBundle, scope: Scope, when: str, text: str, *, kind: str = "fact",
        origin: str | None = None) -> None:
    built.service.ingest_observation(scope, content=text, source={"session_id": "chat-1", "timestamp": when},
                                     origin=origin)
    summary = DerivationWorker(built.repository, built.derivation, built.projection).drain(
        gateway=_KindGateway(kind))
    assert summary.failed == 0 and summary.projection_failed == 0


def seeded(built: ServiceBundle, scope: Scope) -> None:
    say(built, scope, BEFORE, "harbour meeting alpha", kind="fact")
    say(built, scope, MIDDLE, "harbour meeting beta", kind="user_fact")
    say(built, scope, AFTER, "harbour meeting gamma", kind="episode")


def hits(built: ServiceBundle, scope: Scope, **kwargs: Any) -> list[str]:
    return [hit.content for hit in built.service.search(scope, query="harbour meeting", limit=10, **kwargs)]


# -- the filters, on both backends ----------------------------------------------------------------


def test_each_filter_alone_and_combined(built: ServiceBundle) -> None:
    scope = _scope()
    seeded(built, scope)
    assert set(hits(built, scope)) == {"harbour meeting alpha", "harbour meeting beta", "harbour meeting gamma"}
    assert hits(built, scope, kind="fact") == ["harbour meeting alpha"]
    assert hits(built, scope, kind="user_fact") == ["harbour meeting beta"]
    assert hits(built, scope, kind="episode") == ["harbour meeting gamma"]
    assert set(hits(built, scope, since="2026-06-01")) == {"harbour meeting beta", "harbour meeting gamma"}
    assert set(hits(built, scope, until="2026-06-01")) == {"harbour meeting alpha", "harbour meeting beta"}
    assert hits(built, scope, since="2026-05-15", until="2026-06-15") == ["harbour meeting beta"]
    assert hits(built, scope, kind="fact", since="2026-04-01", until="2026-05-02") == ["harbour meeting alpha"]
    assert hits(built, scope, kind="fact", since="2026-06-01") == []


def test_filters_are_applied_before_the_top_k_cut(built: ServiceBundle) -> None:
    scope = _scope()
    seeded(built, scope)
    assert [hit.content for hit in built.service.search(scope, query="harbour meeting", limit=1,
                                                        kind="episode")] == ["harbour meeting gamma"]
    assert [hit.content for hit in built.service.search(scope, query="harbour meeting", limit=1,
                                                        since="2026-07-01")] == ["harbour meeting gamma"]
    assert [hit.content for hit in built.service.search(scope, query="harbour meeting", limit=1,
                                                        until="2026-05-02")] == ["harbour meeting alpha"]
    assert [hit.content for hit in built.service.search(scope, query="*", limit=1,
                                                        kind="episode")] == ["harbour meeting gamma"]


def test_bounds_are_inclusive_and_a_bare_date_covers_its_whole_day(built: ServiceBundle) -> None:
    scope = _scope()
    say(built, scope, "2026-06-01T00:00:00Z", "harbour meeting midnight")
    say(built, scope, "2026-06-01T09:00:00Z", "harbour meeting morning")
    say(built, scope, "2026-06-01T23:59:59Z", "harbour meeting late")
    say(built, scope, "2026-06-02T00:00:00Z", "harbour meeting next")
    assert "harbour meeting morning" in hits(built, scope, since="2026-06-01T09:00:00Z")
    assert "harbour meeting morning" not in hits(built, scope, since="2026-06-01T09:00:01Z")
    assert "harbour meeting morning" in hits(built, scope, until="2026-06-01T09:00:00Z")
    assert "harbour meeting morning" not in hits(built, scope, until="2026-06-01T08:59:59Z")
    assert set(hits(built, scope, since="2026-06-01", until="2026-06-01")) == {
        "harbour meeting midnight", "harbour meeting morning", "harbour meeting late"}
    assert set(hits(built, scope, since="2026-06-02")) == {"harbour meeting next"}


def test_parse_helpers_and_invalid_values(built: ServiceBundle) -> None:
    assert set(MEMORY_KINDS) >= {"fact", "user_fact", "episode", "message_unit"}
    assert parse_kind("fact") == "fact"
    with pytest.raises(ValueError, match="invalid kind"):
        parse_kind("nonsense")
    assert parse_bound("2026-06-01", end_of_day=False, name="since") == datetime(2026, 6, 1, tzinfo=UTC)
    assert parse_bound("2026-06-01", end_of_day=True, name="until") == datetime(
        2026, 6, 1, 23, 59, 59, 999999, tzinfo=UTC)
    assert parse_bound(date(2026, 6, 1), end_of_day=False, name="since") == datetime(2026, 6, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="invalid since"):
        parse_bound("soon", end_of_day=False, name="since")

    scope = _scope()
    seeded(built, scope)
    with pytest.raises(ValueError, match="invalid kind"):
        built.service.search(scope, query="harbour meeting", kind="nonsense")
    with pytest.raises(ValueError, match="invalid since"):
        built.service.search(scope, query="harbour meeting", since="soon")
    with pytest.raises(ValueError, match="invalid until"):
        built.service.search(scope, query="harbour meeting", until="2026-13-40")
    with pytest.raises(ValueError, match="since must not be after until"):
        built.service.search(scope, query="harbour meeting", since="2026-06-02", until="2026-06-01")


def test_scope_program_visibility_origin_labels_and_mask_stay_intact(
    built: ServiceBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope = _scope()
    other = _scope()
    say(built, scope, BEFORE, "harbour meeting person words", kind="fact", origin=PERSON)
    say(built, scope, BEFORE, "harbour meeting program notice", kind="fact", origin=PROGRAM)
    say(built, other, BEFORE, "harbour meeting other scope secret", kind="fact")
    key = "sk-A1b2C3d4E5f6G7h8I9j0K1l2"
    say(built, scope, MIDDLE, f"harbour meeting with key {key}", kind="fact")
    monkeypatch.setenv("SEVERIAN_MASK_SECRETS", "1")
    found = built.service.search(scope, query="harbour meeting", limit=20, kind="fact")
    texts = [hit.content for hit in found]
    assert "harbour meeting program notice" not in texts
    assert "harbour meeting other scope secret" not in texts
    assert any("[key hidden]" in text for text in texts) and all(key not in text for text in texts)
    assert not [text for text in texts if "program notice" in text]
    block = built.service.assemble_context(scope, found, max_chars=8000)
    assert "[from person]" in block  # origin labels unchanged with a filter set
    assert "[from program]" not in block


# -- the Hermes tool ------------------------------------------------------------------------------


def provider(built: ServiceBundle) -> SeverianMemoryProvider:
    instance = SeverianMemoryProvider(service=built.service, gateway=built.gateway)
    instance.initialize("chat-1", platform="discord", hermes_home="/hermes/profiles/octacon",
                        agent_context="primary", agent_identity="octacon", agent_workspace="hermes")
    return instance


def hermes_call(instance: SeverianMemoryProvider, **args: Any) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(
        instance.handle_tool_call("severian_search", {**SCOPE_ARGS, "query": "harbour meeting", **args}))
    return result


def test_the_hermes_tool_filters_refuses_bad_values_and_is_unchanged_when_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_")]:
        monkeypatch.delenv(name, raising=False)
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    try:
        seeded(built, SCOPE)
        instance = provider(built)
        assert [hit["content"] for hit in hermes_call(instance, kind="episode")["hits"]] == [
            "harbour meeting gamma"]
        assert [hit["content"] for hit in hermes_call(instance, since="2026-06-01",
                                                     until="2026-06-30")["hits"]] == ["harbour meeting beta"]
        assert [hit["content"] for hit in hermes_call(instance, kind="fact", since="2026-04-01",
                                                     until="2026-05-02")["hits"]] == ["harbour meeting alpha"]
        assert hermes_call(instance, kind="nonsense") == {"error": "invalid kind"}
        assert hermes_call(instance, since="soon") == {"error": "invalid since"}
        assert hermes_call(instance, until="2026-13-40") == {"error": "invalid until"}
        plain = hermes_call(instance)
        assert plain["hits"] and all(
            set(hit) == {"memory_id", "content", "source_observation_ids", "fused_score"} for hit in plain["hits"])
        (schema,) = [s for s in SeverianMemoryProvider().get_tool_schemas() if s["name"] == "severian_search"]
        assert {"kind", "since", "until", "view", "as_of"} <= set(schema["parameters"]["properties"])
        assert "event time" in schema["description"] and "turn was said" in schema["description"]
    finally:
        built.close()


# -- the MCP server -------------------------------------------------------------------------------


class _Mcp:
    def __init__(self, built: ServiceBundle) -> None:
        self.server = SeverianMCPServer(service=built.service, gateway=built.gateway)
        self.server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        self.server.handle_message(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.next_id = 10

    def call(self, name: str, **arguments: Any) -> tuple[bool, dict[str, Any]]:
        self.next_id += 1
        response = self.server.handle_message(
            json.dumps({"jsonrpc": "2.0", "id": self.next_id, "method": "tools/call",
                        "params": {"name": name, "arguments": {**SCOPE_ARGS, **arguments}}})
        )
        assert response is not None
        content = response["result"]["content"][0]["text"]
        return bool(response["result"].get("isError")), json.loads(content)


def mcp_search(mcp: _Mcp, **args: Any) -> tuple[bool, dict[str, Any]]:
    return mcp.call("severian_search", query="harbour meeting", **args)


def test_the_mcp_search_filters_refuses_bad_values_and_is_unchanged_when_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_")]:
        monkeypatch.delenv(name, raising=False)
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    try:
        seeded(built, SCOPE)
        mcp = _Mcp(built)
        is_error, payload = mcp_search(mcp, kind="episode")
        assert not is_error and [hit["content"] for hit in payload["hits"]] == ["harbour meeting gamma"]
        is_error, payload = mcp_search(mcp, since="2026-06-01", until="2026-06-30")
        assert not is_error and [hit["content"] for hit in payload["hits"]] == ["harbour meeting beta"]
        is_error, payload = mcp_search(mcp, kind="nonsense")
        assert is_error and payload == {"error": "invalid kind"}
        is_error, payload = mcp_search(mcp, since="soon")
        assert is_error and payload == {"error": "invalid since"}
        is_error, payload = mcp_search(mcp, until="2026-13-40")
        assert is_error and payload == {"error": "invalid until"}
        is_error, plain = mcp_search(mcp)
        assert not is_error and plain["hits"] and all(
            set(hit) == {"memory_id", "content", "source_observation_ids", "lexical_score", "vector_score",
                         "fused_score", "scope"} for hit in plain["hits"])
        tools = mcp.server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list"}))
        assert tools is not None
        (schema,) = [t for t in tools["result"]["tools"] if t["name"] == "severian_search"]
        assert {"view", "as_of", "kind", "since", "until"} <= set(schema["inputSchema"]["properties"])
        assert "event time" in schema["description"]
    finally:
        built.close()


def test_mcp_view_and_as_of_match_the_hermes_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_")]:
        monkeypatch.delenv(name, raising=False)
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    try:
        say(built, SCOPE, BEFORE, "The meeting is on Tuesday")
        say(built, SCOPE, MIDDLE, "The meeting is now on Thursday")
        mcp = _Mcp(built)
        is_error, now = mcp.call("severian_search", query="meeting")
        assert not is_error and all("truth_state" not in hit for hit in now["hits"])
        is_error, history = mcp.call("severian_search", query="meeting", view="history")
        assert not is_error
        assert {hit["content"]: hit["truth_state"] for hit in history["hits"]} == {
            "The meeting is on Tuesday": "historical", "The meeting is now on Thursday": "transition"}
        is_error, changes = mcp.call("severian_search", query="meeting", view="changes")
        assert not is_error and [hit["previous"] for hit in changes["hits"]] == [["The meeting is on Tuesday"]]
        is_error, refused = mcp.call("severian_search", query="meeting", view="soon")
        assert is_error and refused == {"error": "invalid view"}
        is_error, then = mcp.call("severian_search", query="meeting", as_of="2026-05-15")
        assert not is_error and [hit["content"] for hit in then["hits"]] == ["The meeting is on Tuesday"]
        is_error, day_of = mcp.call("severian_search", query="meeting", as_of="2026-06-01")
        assert not is_error and "The meeting is now on Thursday" in [hit["content"] for hit in day_of["hits"]]
        is_error, refused = mcp.call("severian_search", query="meeting", as_of="soon")
        assert is_error and refused == {"error": "invalid as_of"}
    finally:
        built.close()


# -- the HTTP API ---------------------------------------------------------------------------------


def test_the_http_api_filters_refuses_bad_values_and_is_unchanged_when_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_")]:
        monkeypatch.delenv(name, raising=False)
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    try:
        seeded(built, SCOPE)
        with TestClient(create_app(service=built.service, gateway=lambda: built.gateway)) as client:
            def post(**extra: Any) -> Any:
                return client.post("/api/v1/search", json={"scope": SCOPE_ARGS, "query": "harbour meeting", **extra})

            response = post(kind="episode")
            assert response.status_code == 200
            assert [hit["content"] for hit in response.json()["hits"]] == ["harbour meeting gamma"]
            response = post(since="2026-06-01", until="2026-06-30")
            assert [hit["content"] for hit in response.json()["hits"]] == ["harbour meeting beta"]
            for bad in ({"kind": "nonsense"}, {"since": "soon"}, {"until": "2026-13-40"}):
                response = post(**bad)
                assert response.status_code == 422
            assert post(kind="nonsense").json()["detail"] == "invalid kind"
            assert post(since="soon").json()["detail"] == "invalid since"
            plain = post()
            assert plain.status_code == 200
            assert set(plain.json()) == {"hits"} and plain.json()["hits"] and all(
                set(hit) == {"memory_id", "content", "source_observation_ids", "lexical_score", "vector_score",
                             "fused_score", "scope"} for hit in plain.json()["hits"])
    finally:
        built.close()


def test_http_api_view_and_as_of_match_the_hermes_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_")]:
        monkeypatch.delenv(name, raising=False)
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    try:
        say(built, SCOPE, BEFORE, "The meeting is on Tuesday")
        say(built, SCOPE, MIDDLE, "The meeting is now on Thursday")
        with TestClient(create_app(service=built.service, gateway=lambda: built.gateway)) as client:
            def post(**extra: Any) -> Any:
                return client.post("/api/v1/search", json={"scope": SCOPE_ARGS, "query": "meeting", **extra})

            now = post()
            assert now.status_code == 200 and all("truth_state" not in hit for hit in now.json()["hits"])
            history = post(view="history")
            assert history.status_code == 200
            assert {hit["content"]: hit["truth_state"] for hit in history.json()["hits"]} == {
                "The meeting is on Tuesday": "historical", "The meeting is now on Thursday": "transition"}
            changes = post(view="changes")
            assert [hit["previous"] for hit in changes.json()["hits"]] == [["The meeting is on Tuesday"]]
            assert post(view="soon").status_code == 422
            assert post(view="soon").json()["detail"] == "invalid view"
            then = post(as_of="2026-05-15")
            assert [hit["content"] for hit in then.json()["hits"]] == ["The meeting is on Tuesday"]
            day_of = post(as_of="2026-06-01")
            assert "The meeting is now on Thursday" in [hit["content"] for hit in day_of.json()["hits"]]
            assert post(as_of="soon").status_code == 422
            assert post(as_of="soon").json()["detail"] == "invalid as_of"
    finally:
        built.close()


# -- the CLI --------------------------------------------------------------------------------------


def cli_flags(tmp_path: Path) -> list[str]:
    return ["--database", str(tmp_path / "s.db"), "--fts", str(tmp_path / "s.fts"),
            "--vectors", str(tmp_path / "s.vec"), "--tenant", SCOPE.tenant_id, "--profile", SCOPE.profile_id,
            "--collection", SCOPE.collection_id, "--agent", SCOPE.agent_id, "--session", SCOPE.session_id]


def test_the_cli_filters_refuses_bad_values_and_is_unchanged_when_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_")]:
        monkeypatch.delenv(name, raising=False)
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    seeded(built, SCOPE)
    built.close()  # the CLI opens the store itself

    def run(*extra: str) -> Any:
        return CliRunner().invoke(cli, ["search", *cli_flags(tmp_path), "--query", "harbour meeting", *extra])

    result = run("--kind", "episode")
    assert result.exit_code == 0, result.output
    assert [hit["content"] for hit in json.loads(result.output.strip().splitlines()[-1])["hits"]] == [
        "harbour meeting gamma"]
    result = run("--since", "2026-06-01", "--until", "2026-06-30")
    assert [hit["content"] for hit in json.loads(result.output.strip().splitlines()[-1])["hits"]] == [
        "harbour meeting beta"]
    for extra in (("--kind", "nonsense"), ("--since", "soon"), ("--until", "2026-13-40")):
        assert run(*extra).exit_code == 2
    plain = json.loads(run().output.strip().splitlines()[-1])
    assert plain["hits"] and all(
        set(hit) == {"memory_id", "content", "source_observation_ids", "lexical_score", "vector_score",
                     "fused_score", "scope"} for hit in plain["hits"])
