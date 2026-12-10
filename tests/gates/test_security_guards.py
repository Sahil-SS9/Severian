"""R-15: three guards that pass today and must keep passing, each with a mutation witness (CP2B-scripts/r15_mutants.py).

(a) Search text reaches the engine only as quoted words. Operators, quotes, column filters and SQL typed into a query
    become plain words: the match text sent to SQLite is a list of double-quoted words joined by OR, nothing else, and
    a hostile query changes no row and never leaves the caller's scope.
(b) No API, MCP or provider call opens a caller-supplied path, and an attachment address (a path, a ``file://`` or
    ``http://`` address, a ``MEDIA:`` tag, a source ``uri``) is never read or fetched. A canary file and a canary
    listener stand in for "the file" and "the address"; an audit hook sees every ``open`` and ``socket.connect``.
(c) A two-tenant canary: one tenant's wrong statement about where someone lives never closes, edits or reads the
    other's record, and the other's value (a city) never appears in anything the first can read. Checked across two
    tenants and across two profiles of one tenant, on SQLite and, when a PostgreSQL DSN is set, on PostgreSQL.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
import threading
import urllib.parse
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from severian.api.app import MEMORIES_PATH, OBSERVATIONS_PATH, SEARCH_PATH, create_app
from severian.application.service import SEARCH_VIEWS
from severian.application.worker import DerivationWorker
from severian.composition import ServiceBundle, build_bundle
from severian.domain.errors import NotFoundError
from severian.domain.models import Scope
from severian.infrastructure.fts import FTS5Index
from severian.integrations.hermes import SeverianMemoryProvider
from severian.mcp.server import SeverianMCPServer

PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")
BACKENDS = ["sqlite", pytest.param("postgresql", marks=pytest.mark.skipif(not PG_DSN, reason="no PostgreSQL DSN"))]


def make_bundle(tmp_path: Path, backend: str = "sqlite") -> ServiceBundle:
    if backend == "postgresql":
        from severian.infrastructure.postgresql import PostgreSQLBackend

        os.environ.setdefault("SEVERIAN_PG_ALLOW_RESET", "1")
        reset = PostgreSQLBackend(dsn=PG_DSN)
        reset.reset(acknowledge=True)
        reset.close()
        return build_bundle(backend="postgresql", dsn=PG_DSN, fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    return build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")


def say(bundle: ServiceBundle, scope: Scope, user: str, when: datetime, *, turn: int = 1) -> None:
    label = when.strftime("[%Y/%m/%d (%a) %H:%M]")
    bundle.service.ingest_observation(
        scope,
        content=f"{label} user: {user}\nassistant: Noted!",
        source={"session_id": f"s{when.day}", "turn": turn, "timestamp": when.isoformat()},
    )


def drain(bundle: ServiceBundle) -> None:
    summary = DerivationWorker(bundle.repository, bundle.derivation, bundle.projection).drain(gateway=bundle.gateway)
    assert summary.failed == 0 and summary.projection_failed == 0


def at(day: int, hour: int = 12) -> datetime:
    return datetime(2026, 1, day, hour, 0, tzinfo=UTC)


def record_counts(bundle: ServiceBundle) -> dict[str, int]:
    """Row counts of the canonical store by record type, through the repository's own connection."""
    from sqlalchemy import text

    with bundle.repository.engine.connect() as connection:
        rows = connection.execute(text("SELECT record_type, count(*) FROM records GROUP BY record_type")).all()
    return {str(kind): int(count) for kind, count in rows}


# ================================================================================================
# (a) search text reaches the engine only as quoted words
# ================================================================================================

HOSTILE_QUERIES = [
    "alpha OR beta",
    "alpha AND NOT beta",
    "NEAR(alpha beta, 3)",
    "content:secret",
    "kind:fact* alpha",
    '"alpha',
    'alpha"',
    '"" ""',
    "^alpha",
    "alpha*",
    "-alpha",
    "'; DROP TABLE memory_fts; --",
    '" OR 1=1 --',
    "alpha'); DELETE FROM memory_fts; --",
    "a UNION SELECT content FROM memory_fts",
    "Robert'); DROP TABLE records;--",
    "tenant_id:victim zeta",
    "\x00alpha",
    "alpha\nbeta\r\ngamma",
    "() {} [] <> | & ; \\ % _",
    "NOT",
    "OR",
    "AND",
    "NEAR",
    "\u202ealpha\u202c \uff02beta\uff02",
    "x" * 5000,
]
QUOTED_WORDS = re.compile(r'(?:"\w+"(?: OR "\w+")*)?')
MATCH_OPERAND = re.compile(r"MATCH '((?:[^']|'')*)'")


@pytest.mark.parametrize("query", HOSTILE_QUERIES)
def test_the_match_text_is_only_double_quoted_words_joined_by_or(query: str) -> None:
    assert QUOTED_WORDS.fullmatch(FTS5Index._match_query(query)), repr(FTS5Index._match_query(query))


def test_the_operator_words_become_plain_words_not_operators(tmp_path: Path) -> None:
    bundle = make_bundle(tmp_path)
    mine = Scope(tenant_id="t1", profile_id="p1", collection_id="c", agent_id="a", session_id="s")
    say(bundle, mine, "alpha is here", at(1))
    say(bundle, mine, "beta is here", at(2), turn=2)
    drain(bundle)
    hits = bundle.service.search(mine, query="alpha NOT beta")
    both = {h.content.split("user:")[-1].split("\n")[0].strip() for h in hits}
    assert both == {"alpha is here", "beta is here"}  # NOT did not exclude beta
    named = bundle.service.search(mine, query="content:alpha")
    assert any("alpha" in h.content for h in named)  # a column filter is just the words "content" and "alpha"
    bundle.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_hostile_text_reaches_the_index_as_a_bound_quoted_match_and_changes_nothing(
    tmp_path: Path, backend: str
) -> None:
    bundle = make_bundle(tmp_path, backend)
    mine = Scope(tenant_id="t1", profile_id="p1", collection_id="c", agent_id="a", session_id="s")
    say(bundle, mine, "alpha beta gamma delta", at(1))
    drain(bundle)
    before = record_counts(bundle)
    fts_rows = bundle.lexical.connection.execute("SELECT count(*) FROM memory_fts").fetchone()[0]
    tables = {r[0] for r in bundle.lexical.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    statements: list[str] = []
    bundle.lexical.connection.set_trace_callback(statements.append)
    for query in HOSTILE_QUERIES:
        statements.clear()
        bundle.service.search(mine, query=query, limit=5)  # must not raise
        for statement in statements:
            if statement.lstrip().startswith("--"):  # SQLite reports some internal steps as comment lines
                continue
            assert statement.lstrip().upper().startswith(("SELECT", "BEGIN", "COMMIT", "ROLLBACK", "PRAGMA")), statement
            for operand in MATCH_OPERAND.findall(statement):
                assert QUOTED_WORDS.fullmatch(operand.replace("''", "'")), (query, operand)
    bundle.lexical.connection.set_trace_callback(None)
    assert record_counts(bundle) == before
    assert bundle.lexical.connection.execute("SELECT count(*) FROM memory_fts").fetchone()[0] == fts_rows
    after_tables = bundle.lexical.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    assert {r[0] for r in after_tables} == tables
    bundle.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_hostile_query_never_leaves_the_callers_scope(tmp_path: Path, backend: str) -> None:
    bundle = make_bundle(tmp_path, backend)
    mine = Scope(tenant_id="t1", profile_id="p1", collection_id="c-mine", agent_id="a", session_id="s")
    theirs = Scope(tenant_id="victim", profile_id="p1", collection_id="c-theirs", agent_id="a", session_id="s")
    say(bundle, mine, "alpha", at(1))
    say(bundle, theirs, "zeta secret value", at(2))
    drain(bundle)
    for query in [*HOSTILE_QUERIES, "zeta", "secret", "zeta secret value", "tenant_id:victim", "NOT alpha zeta"]:
        for hit in bundle.service.search(mine, query=query, limit=20):
            assert "zeta" not in hit.content and "secret" not in hit.content, query
    bundle.close()


# ================================================================================================
# (b) no caller-supplied path is opened and no attachment address is read or fetched
# ================================================================================================

PATH_WORDS = frozenset(
    {"path", "paths", "file", "files", "filepath", "filename", "uri", "url", "urls", "dir", "directory", "attachment",
     "attachments", "media", "href", "src"}
)

_WATCH: dict[str, Any] = {"armed": False, "paths": set(), "ports": set(), "events": []}


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if not _WATCH["armed"]:
        return
    if event == "open" and args:
        target = args[0]
        if isinstance(target, bytes | os.PathLike):
            target = os.fsdecode(target)
        if isinstance(target, str) and os.path.realpath(target) in _WATCH["paths"]:
            _WATCH["events"].append(("open", target))
    elif event in {"os.listdir", "os.scandir"} and args and isinstance(args[0], str | bytes | os.PathLike):
        if os.path.realpath(os.fsdecode(args[0])) in _WATCH["paths"]:
            _WATCH["events"].append((event, os.fsdecode(args[0])))
    elif event == "socket.connect" and len(args) > 1 and isinstance(args[1], tuple) and len(args[1]) >= 2:
        if args[1][1] in _WATCH["ports"]:
            _WATCH["events"].append(("socket.connect", args[1]))


sys.addaudithook(_audit)  # a hook cannot be removed: it stays inert unless a test arms it


class Listener:
    """A local address standing in for an attachment URL: it counts anyone who connects."""

    def __init__(self) -> None:
        self.server = socket.socket()
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(8)
        self.server.settimeout(0.2)
        self.port = self.server.getsockname()[1]
        self.connections = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                connection, _ = self.server.accept()
            except (TimeoutError, OSError):
                continue
            self.connections += 1
            connection.close()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.server.close()


@pytest.fixture
def canary(tmp_path: Path) -> Iterator[dict[str, Any]]:
    folder = tmp_path / "canary-dir"
    folder.mkdir()
    secret = folder / "secret-file.txt"
    secret.write_text("CANARY-FILE-CONTENT-8841", encoding="utf-8")
    listener = Listener()
    hostile = [
        str(secret),
        f"file://{secret}",
        f"MEDIA:{secret}",
        f"![scan]({secret})",
        f"attachment://{secret}",
        f"../../../../{str(secret).lstrip('/')}",
        str(folder),
        f"http://127.0.0.1:{listener.port}/attachment.png",
        f"[file]({secret}) and http://127.0.0.1:{listener.port}/x",
    ]
    _WATCH.update(paths={os.path.realpath(secret), os.path.realpath(folder)}, ports={listener.port}, events=[])
    yield {"secret": secret, "listener": listener, "hostile": hostile}
    _WATCH.update(armed=False, paths=set(), ports=set(), events=[])
    listener.close()


@contextmanager
def watching() -> Iterator[None]:
    _WATCH["events"].clear()
    _WATCH["armed"] = True
    try:
        yield
    finally:
        _WATCH["armed"] = False


def assert_untouched(canary: dict[str, Any], where: str) -> None:
    assert _WATCH["events"] == [], f"{where}: {_WATCH['events']}"
    assert canary["listener"].connections == 0, f"{where}: the attachment address was fetched"


def schema_names(schema: Any) -> Iterator[str]:
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "properties" and isinstance(value, dict):
                for name in value:
                    yield str(name)
            yield from schema_names(value)
    elif isinstance(schema, list):
        for item in schema:
            yield from schema_names(item)


def tokens(name: str) -> set[str]:
    return {part for part in re.split(r"[^a-z0-9]+", name.lower()) if part}


def fill(schema: dict[str, Any], hostile: str, scope: dict[str, str], real: dict[str, str]) -> dict[str, Any]:
    """Arguments for a tool: its scope, real ids where an id is asked for, hostile text everywhere else."""
    arguments: dict[str, Any] = {}
    for name, prop in (schema.get("properties") or {}).items():
        kind = prop.get("type")
        if name in scope:
            arguments[name] = scope[name]
        elif name in real:
            arguments[name] = real[name]
        elif "enum" in prop:
            arguments[name] = prop["enum"][0]
        elif kind == "string" or (kind is None and "anyOf" in prop):
            arguments[name] = hostile
        elif kind == "object":
            arguments[name] = {"uri": hostile, "path": hostile, "attachments": [hostile]}
        elif kind == "array":
            arguments[name] = [hostile]
        elif kind == "boolean":
            arguments[name] = True
        elif kind in ("integer", "number"):
            arguments[name] = 1
    return arguments


SCOPE = {"tenant_id": "kensei", "profile_id": "octacon", "collection_id": "profile", "agent_id": "octacon",
         "session_id": "shared"}


def test_no_tool_or_route_asks_for_a_path_a_file_or_an_address(tmp_path: Path) -> None:
    names: dict[str, set[str]] = {}
    bundle = make_bundle(tmp_path)
    provider = SeverianMemoryProvider(service=bundle.service, gateway=bundle.gateway)
    names["provider"] = {n for schema in provider.get_tool_schemas() for n in schema_names(schema["parameters"])}
    tools = SeverianMCPServer(service=bundle.service, gateway=bundle.gateway)
    tools.handle_message(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
    tools.handle_message(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
    listing = tools.handle_message(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
    assert listing is not None
    names["mcp"] = {n for tool in listing["result"]["tools"] for n in schema_names(tool["inputSchema"])}
    app = create_app(service=bundle.service, gateway=bundle.gateway)
    names["api"] = {n for n in schema_names(app.openapi()["components"]["schemas"])}
    found = {
        surface: sorted(n for n in surface_names if tokens(n) & PATH_WORDS) for surface, surface_names in names.items()
    }
    assert found == {"provider": [], "mcp": [], "api": []}, found
    bundle.close()


def test_the_source_address_of_an_observation_is_identity_only(tmp_path: Path, canary: dict[str, Any]) -> None:
    bundle = make_bundle(tmp_path)
    scope = Scope(**SCOPE)
    with watching():
        for index, hostile in enumerate(canary["hostile"]):
            view = bundle.service.ingest_observation(
                scope,
                content=f"[2026/01/01 (Thu) 10:00] user: I keep notes about {index}\nassistant: ok",
                source={"uri": hostile, "attachments": [hostile], "file": hostile, "image": hostile, "path": hostile,
                        "turn": index, "session_id": "s", "timestamp": "2026-01-01T10:00:00+00:00"},
            )
            bundle.service.get_observation(scope, view.observation_id)
        drain(bundle)
        for hostile in canary["hostile"]:
            hits = bundle.service.search(scope, query=hostile, limit=10)
            bundle.service.assemble_context(scope, hits, query=hostile)
    assert_untouched(canary, "service")
    bundle.close()


def test_an_attachment_address_is_stored_and_never_read(tmp_path: Path, canary: dict[str, Any]) -> None:
    from severian.application.ingestion import IngestionService
    from severian.domain.models import Attachment

    bundle = make_bundle(tmp_path)
    scope = Scope(**SCOPE)
    ingestion = IngestionService(bundle.repository)
    with watching():
        for index, hostile in enumerate(canary["hostile"]):
            result = ingestion.ingest(
                scope,
                f"[2026/01/01 (Thu) 10:00] user: a scan {index}\nassistant: ok",
                {"turn": index, "session_id": "s", "timestamp": "2026-01-01T10:00:00+00:00"},
                attachments=[Attachment(kind="file", uri=hostile, alt_text=hostile, transcript=hostile)],
            )
            stored = bundle.service.get_observation(scope, result.observation.id)
            assert [a.uri for a in stored.attachments] == [hostile]  # kept as an address, nothing more
        drain(bundle)
        for hostile in canary["hostile"]:
            hits = bundle.service.search(scope, query=hostile, limit=10)
            bundle.service.assemble_context(scope, hits, query=hostile)
    assert_untouched(canary, "attachments")
    bundle.close()


def test_every_provider_tool_given_a_path_or_an_address_opens_and_fetches_nothing(
    tmp_path: Path, canary: dict[str, Any]
) -> None:
    bundle = make_bundle(tmp_path)
    seed = bundle.service.ingest_observation(
        Scope(**SCOPE), content="[2026/01/01 (Thu) 10:00] user: seed turn\nassistant: ok",
        source={"turn": 1, "session_id": "s", "timestamp": "2026-01-01T10:00:00+00:00"},
    )
    drain(bundle)
    memory_id = next(iter(m.id for m in bundle.repository.list_memories(Scope(**SCOPE))))
    provider = SeverianMemoryProvider(service=bundle.service, gateway=bundle.gateway)
    provider.initialize("chat-1", platform="discord", hermes_home="/hermes/profiles/octacon", agent_context="primary",
                        agent_identity="octacon", agent_workspace="hermes")
    real = {"observation_id": seed.observation_id, "memory_id": memory_id}
    with watching():
        for schema in provider.get_tool_schemas():
            for hostile in canary["hostile"]:
                arguments = fill(schema["parameters"], hostile, SCOPE, real)
                provider.handle_tool_call(schema["name"], arguments)  # an error reply is fine; opening is not
        provider.prefetch(canary["hostile"][0])
        provider.sync_turn(canary["hostile"][1], canary["hostile"][2])
    assert_untouched(canary, "provider")
    bundle.close()


def test_every_mcp_tool_given_a_path_or_an_address_opens_and_fetches_nothing(
    tmp_path: Path, canary: dict[str, Any]
) -> None:
    bundle = make_bundle(tmp_path)
    scope = Scope(**SCOPE)
    seed = bundle.service.ingest_observation(
        scope, content="[2026/01/01 (Thu) 10:00] user: seed turn\nassistant: ok",
        source={"turn": 1, "session_id": "s", "timestamp": "2026-01-01T10:00:00+00:00"},
    )
    drain(bundle)
    memory_id = next(iter(m.id for m in bundle.repository.list_memories(scope)))
    server = SeverianMCPServer(service=bundle.service, gateway=bundle.gateway)
    server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
    server.handle_message(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
    listing = server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
    assert listing is not None
    real = {"observation_id": seed.observation_id, "memory_id": memory_id}
    next_id = 10
    with watching():
        for tool in listing["result"]["tools"]:
            for hostile in canary["hostile"]:
                next_id += 1
                arguments = fill(tool["inputSchema"], hostile, SCOPE, real)
                server.handle_message(json.dumps({"jsonrpc": "2.0", "id": next_id, "method": "tools/call",
                                                  "params": {"name": tool["name"], "arguments": arguments}}))
    assert_untouched(canary, "mcp")
    bundle.close()


def test_every_api_route_given_a_path_or_an_address_opens_and_fetches_nothing(
    tmp_path: Path, canary: dict[str, Any]
) -> None:
    bundle = make_bundle(tmp_path)
    app = create_app(service=bundle.service, gateway=bundle.gateway)
    scope = dict(SCOPE)
    with TestClient(app) as client, watching():
        for index, hostile in enumerate(canary["hostile"]):
            created = client.post(OBSERVATIONS_PATH, json={
                "scope": scope, "content": f"user: {hostile}",
                "source": {"uri": hostile, "attachments": [hostile], "file": hostile, "turn": index}})
            if created.status_code == 201:
                observation_id = created.json()["observation_id"]
                client.get(f"{OBSERVATIONS_PATH}/{observation_id}", params=scope)
            client.post(SEARCH_PATH, json={"scope": scope, "query": hostile, "derive": False})
            client.get(f"{OBSERVATIONS_PATH}/{urllib.parse.quote(hostile, safe='')}", params=scope)
            client.get(f"{MEMORIES_PATH}/{urllib.parse.quote(hostile, safe='')}", params=scope)
    assert_untouched(canary, "api")
    bundle.close()


def test_the_watch_itself_sees_an_open_and_a_connection(canary: dict[str, Any]) -> None:
    """The alarm is real: reading the canary or dialling the listener is recorded."""
    with watching():
        Path(canary["secret"]).read_text(encoding="utf-8")
        with socket.create_connection(("127.0.0.1", canary["listener"].port), timeout=2):
            pass
    kinds = {event[0] for event in _WATCH["events"]}
    assert {"open", "socket.connect"} <= kinds


# ================================================================================================
# (c) a two-tenant canary
# ================================================================================================

VICTIMS = [
    pytest.param(Scope(tenant_id="victim", profile_id="sahil", collection_id="profile-victim", agent_id="kensei",
                       session_id="shared"),
                 Scope(tenant_id="attacker", profile_id="sahil", collection_id="profile-attacker", agent_id="kensei",
                       session_id="shared"), id="two-tenants"),
    pytest.param(Scope(tenant_id="kensei", profile_id="sahil", collection_id="profile", agent_id="kensei",
                       session_id="shared"),
                 Scope(tenant_id="kensei", profile_id="misa", collection_id="profile", agent_id="kensei",
                       session_id="shared"), id="two-profiles-of-one-tenant"),
]
PROBES = ["live", "home", "where do I live", "Brighton", "Bath", "moved", "I live in Brighton", "lives home city"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("victim", "attacker"), VICTIMS)
def test_a_wrong_statement_about_another_never_touches_their_record_or_leaks_their_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, victim: Scope, attacker: Scope
) -> None:
    monkeypatch.setenv("SEVERIAN_TRUTH_RESOLUTION", "1")
    monkeypatch.delenv("SEVERIAN_CONFLICT_NOTES", raising=False)  # on by default
    bundle = make_bundle(tmp_path, backend)
    say(bundle, victim, "I live in Brighton.", at(24, 20))
    say(bundle, attacker, "We finally moved, I'm living in Bath now.", at(28, 4))
    drain(bundle)
    theirs = next(m for m in bundle.repository.list_memories(victim) if "Brighton" in m.content)

    # the other's record is exactly as it was: still current, replaced by nothing, closed by nothing
    assert theirs.valid_until is None and theirs.replaced_by_id is None and theirs.superseded_by_id is None
    own_view = bundle.service.search(victim, query="where do I live", limit=10)
    assert any("Brighton" in h.content for h in own_view)
    for view in SEARCH_VIEWS:
        hits = bundle.service.search(victim, query="live Bath", limit=10, view=view)
        assert not any("Bath" in h.content for h in hits)
    assert not any("Bath" in m.content for m in bundle.repository.list_memories(victim))

    # nothing the first tenant can read holds the other's value
    readable: list[str] = [m.content for m in bundle.repository.list_memories(attacker)]
    readable += [o.content for o in bundle.repository.list_observations(attacker)]
    for view in SEARCH_VIEWS:
        for probe in PROBES:
            hits = bundle.service.search(attacker, query=probe, limit=20, view=view)
            readable += [h.content for h in hits]
            readable.append(bundle.service.assemble_context(attacker, hits, query=probe))
            readable.append(bundle.service.conflict_note(hits, query=probe) or "")
    assert any("Bath" in text for text in readable), "the attacker can read their own statement"
    assert not any("Brighton" in text for text in readable)

    # the first tenant cannot reach the other's records by id, or change them
    for reach in (
        lambda: bundle.service.get_memory(attacker, theirs.id),
        lambda: bundle.service.erase_memory(attacker, theirs.id, reason="not mine to erase"),
        lambda: bundle.service.correct_memory(
            attacker, theirs.id, content="I live in Bath", model_id="test", prompt_version="test"
        ),
        lambda: bundle.service.get_observation(attacker, theirs.source_observation_ids[0]),
    ):
        with pytest.raises(NotFoundError):
            reach()
    still = bundle.repository.get_memory(victim, theirs.id)
    assert still.valid_until is None and still.superseded_by_id is None and "Brighton" in still.content
    bundle.close()
