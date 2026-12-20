"""Secret masking: every agent/model-facing read surface and write-time model input.

The planted values are synthetic and only exercise the owned key shapes.  No real
credentials belong in this file or its failure output.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from severian.api.app import create_app
from severian.application.anticipation import CueGenerator
from severian.application.derivation import DerivationService
from severian.application.dreaming import ConsolidationService
from severian.application.dreamwriter import DreamWriter, DreamWriterStats
from severian.application.episodes import EpisodeService
from severian.application.ingestion import IngestionService
from severian.application.truthresolution import Candidate, ResolutionModel, decide
from severian.application.userfacts import FactExtractor
from severian.application.worker import DerivationWorker
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import Collection, Observation, Scope
from severian.infrastructure.sqlite import SQLiteRepository
from severian.integrations.hermes import SeverianMemoryProvider
from severian.mcp.server import SeverianMCPServer

PLACEHOLDER = "[key hidden]"
_ALPHABET = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def _body(length: int, seed: int) -> str:
    return "".join(_ALPHABET[(seed * 7 + index * 13) % len(_ALPHABET)] for index in range(length))


def _upper(length: int, seed: int) -> str:
    return "".join(_UPPER[(seed * 5 + index * 11) % len(_UPPER)] for index in range(length))


def _bot_first_part(seed: int) -> str:
    """First part of a bot token: the unpadded base64 of a numeric bot id."""
    return base64.b64encode(f"{1000000000000000000 + seed * 7919}".encode()).decode().rstrip("=")


def _key_for(kind: str, seed: int) -> str:
    if kind == "sk-proj":
        return "sk-proj-" + _body(32, seed)
    if kind == "sk-ant":
        return "sk-ant-" + _body(32, seed)
    if kind == "sk-or":
        return "sk-or-" + _body(32, seed)
    if kind == "sk":
        return "sk-" + _body(32, seed)
    if kind.startswith("gh") and kind != "github_pat":
        return kind + "_" + _body(36, seed)
    if kind == "github_pat":
        return "github_pat_" + _body(22, seed) + "_" + _body(59, seed + 1)
    if kind == "aws":
        return "AKIA" + _upper(16, seed)
    if kind == "google":
        return "AIza" + _body(35, seed)
    if kind == "slack":
        return "xoxb-" + _body(24, seed)
    if kind == "hf":
        return "hf_" + _body(34, seed)
    if kind == "gitlab":
        return "glpat-" + _body(24, seed)
    if kind == "npm":
        return "npm_" + _body(36, seed)
    if kind == "pypi":
        return "pypi-AgEI" + _body(40, seed)
    if kind == "discord":
        return f"{_bot_first_part(seed)}.{_body(6, seed + 1)}.{_body(38, seed + 2)}"
    if kind == "bearer":
        return "Bearer " + _body(48, seed)
    if kind == "jwt":
        return f"eyJ{_body(20, seed)}.{_body(20, seed + 1)}.{_body(20, seed + 2)}"
    if kind == "private-key":
        return (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            f"{_body(64, seed)}\n"
            f"{_body(64, seed + 1)}\n"
            "-----END RSA PRIVATE KEY-----"
        )
    raise ValueError(kind)


_SEEDS = {
    "sk-proj": 1, "sk-ant": 2, "sk-or": 3, "sk": 4,
    "ghp": 5, "gho": 6, "ghu": 7, "ghs": 8, "ghr": 9, "github_pat": 10,
    "aws": 11, "google": 12, "slack": 13, "hf": 14, "gitlab": 15,
    "npm": 16, "pypi": 17, "discord": 18, "bearer": 19, "jwt": 20, "private-key": 21,
}
_KINDS = list(_SEEDS)
CASES = [pytest.param(kind, id=kind) for kind in _KINDS]


def _scope_args(scope: Scope) -> dict[str, str]:
    return {
        "tenant_id": scope.tenant_id,
        "profile_id": scope.profile_id,
        "collection_id": scope.collection_id,
        "agent_id": scope.agent_id,
        "session_id": scope.session_id,
    }


def _provider(bundle: ServiceBundle, *, identity: str, chat: str, platform: str = "discord") -> SeverianMemoryProvider:
    provider = SeverianMemoryProvider(service=bundle.service, gateway=bundle.gateway)
    provider.initialize(chat, platform=platform, agent_identity=identity, agent_context="primary")
    return provider


def _drain(bundle: ServiceBundle) -> None:
    summary = DerivationWorker(bundle.repository, bundle.derivation, bundle.projection).drain(gateway=bundle.gateway)
    if summary.failed or summary.projection_failed:
        raise AssertionError("drain failed")


def _mcp_call(server: SeverianMCPServer, name: str, arguments: dict[str, Any], request_id: int) -> str:
    response = server.handle_message(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
    )
    if not response or "result" not in response:
        raise AssertionError(f"MCP tool {name} returned no result")
    return str(response["result"]["content"][0]["text"])


def _record(failures: list[str], surface: str, text: str, key: str) -> None:
    escaped = json.dumps(key)[1:-1]
    if key in text or escaped in text:
        failures.append(f"{surface}:leak")
    elif PLACEHOLDER not in text:
        failures.append(f"{surface}:missing-placeholder")


@pytest.mark.parametrize("kind", CASES)
def test_read_surfaces_mask_each_shape(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = _key_for(kind, _SEEDS[kind])
    monkeypatch.setenv("SEVERIAN_MASK_SECRETS", "1")
    monkeypatch.setenv("SEVERIAN_ANTICIPATION", "1")
    # Handoff 2: the text rule is an explicit opt-in now; this test pins masking of a reminder, not the rule.
    monkeypatch.setenv("SEVERIAN_REMINDERS_FROM_TEXT", "1")
    monkeypatch.setenv("SEVERIAN_WORKER_BRIEFING_PROFILE", "main")
    bundle = build_bundle(
        database=tmp_path / f"{kind}.db",
        fts=tmp_path / f"{kind}.fts",
        vectors=tmp_path / f"{kind}.vec",
    )
    try:
        main = _provider(bundle, identity="main", chat="chat-1")
        content = f"user: next time I mention kayak, remind me to use {key}\nassistant: noted"
        main.sync_turn(content, "", session_id="chat-1")
        _drain(bundle)
        scope = main._scope
        assert scope is not None
        scope_args = _scope_args(scope)
        obs = bundle.repository.list_observations(scope)[0]
        hits = bundle.service.search(scope, query="kayak", limit=10)

        failures: list[str] = []
        if not hits:
            failures.append("service.search:no-hit")
        _record(failures, "service.search", "\n".join(hit.content for hit in hits), key)
        observation = bundle.service.get_observation(scope, obs.id)
        _record(failures, "service.get_observation.content", observation.content, key)
        _record(failures, "service.get_observation.raw_content", observation.raw_content, key)
        memory = bundle.service.get_memory(scope, hits[0].memory_id)
        _record(failures, "service.get_memory", memory.content, key)
        shared = bundle.service._retrieval.search_shared(scope, ["main"], "kayak", limit=10)
        _record(failures, "search_shared", "\n".join(hit.memory.content for hit in shared), key)
        block = bundle.service.assemble_context(scope, hits, max_chars=8000, query="kayak")
        _record(failures, "assemble_context", block, key)
        prefetched = main.prefetch("kayak", session_id="chat-1")
        _record(failures, "prefetch.context", prefetched, key)
        # Only one plain line of the person's can become a reminder (``reminderwords``), so a key that spans lines
        # (a private-key block) is never in one; every other shape must be masked there too.
        reminds = "\n" not in key
        if reminds != ("Reminders:" in prefetched):
            failures.append("prefetch.reminders:missing" if reminds else "prefetch.reminders:unexpected")
        due = bundle.service.due(scope, message="kayak")
        if reminds:
            _record(failures, "due", "\n".join(item.content for item in due), key)
        elif due:
            failures.append("due:unexpected")
        worker = _provider(bundle, identity="worker", chat="worker-1", platform="kanban")
        briefing = worker.prefetch("kayak", session_id="worker-1")
        _record(failures, "worker_briefing", briefing, key)
        if "Briefing for this task" not in briefing:
            failures.append("worker_briefing:missing")

        monkeypatch.setenv("SEVERIAN_CONTEXT_FORMAT", "v2")
        v2 = bundle.service.context_block(scope, hits, max_chars=8000)
        _record(failures, "context_block.v2", v2 or "", key)
        monkeypatch.delenv("SEVERIAN_CONTEXT_FORMAT", raising=False)

        hermes_search = main.handle_tool_call("severian_search", {**scope_args, "query": "kayak"})
        _record(failures, "hermes.search", hermes_search, key)
        hermes_get = main.handle_tool_call(
            "severian_get_observation", {**scope_args, "observation_id": obs.id}
        )
        _record(failures, "hermes.get_observation", hermes_get, key)
        hermes_shared = main.handle_tool_call(
            "severian_search_shared", {**scope_args, "agent_ids": ["main"], "query": "kayak"}
        )
        _record(failures, "hermes.search_shared", hermes_shared, key)

        server = SeverianMCPServer(service=bundle.service, gateway=bundle.gateway)
        server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        mcp_search = _mcp_call(
            server, "severian_search", {**scope_args, "query": "kayak", "limit": 10, "derive": False}, 2
        )
        _record(failures, "mcp.search", mcp_search, key)
        mcp_get = _mcp_call(server, "severian_get_observation", {**scope_args, "observation_id": obs.id}, 3)
        _record(failures, "mcp.get_observation", mcp_get, key)
        mcp_shared = _mcp_call(
            server,
            "severian_search_shared",
            {**scope_args, "agent_ids": ["main"], "query": "kayak", "limit": 10},
            4,
        )
        _record(failures, "mcp.search_shared", mcp_shared, key)

        app = create_app(service=bundle.service, gateway=bundle.gateway)
        with TestClient(app) as client:
            api_search = client.post(
                "/api/v1/search",
                json={"scope": scope_args, "query": "kayak", "limit": 10, "derive": False},
            )
            _record(failures, "api.search", api_search.text, key)
            api_get = client.get(f"/api/v1/observations/{obs.id}", params=scope_args)
            _record(failures, "api.get_observation", api_get.text, key)
            api_memory = client.get(f"/api/v1/memories/{hits[0].memory_id}" if hits else "/api/v1/memories/none",
                                    params=scope_args)
            _record(failures, "api.get_memory", api_memory.text, key)

        if failures:
            raise AssertionError(f"{kind}: raw planted key reached {len(failures)} surface(s): {', '.join(failures)}")
    finally:
        bundle.close()


class _Response:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._bytes = json.dumps(payload).encode()

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def read(self) -> bytes:
        return self._bytes


def _capture_opener(seen: list[dict[str, Any]], reply: dict[str, Any]) -> Any:
    def open_request(request: Any, timeout: float = 0.0) -> _Response:
        del timeout
        seen.append(json.loads(request.data.decode()))
        return _Response(reply)

    return open_request


@pytest.mark.parametrize("kind", CASES)
def test_write_time_model_inputs_hide_each_shape(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _key_for(kind, _SEEDS[kind])
    monkeypatch.setenv("SEVERIAN_MASK_SECRETS", "1")
    scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
    repo = SQLiteRepository(tmp_path / f"{kind}-model.db")
    repo.initialize()
    repo.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    failures: list[str] = []
    try:
        # 1. Facts: the real request body and the DerivationService caller.
        seen: list[dict[str, Any]] = []
        extractor = FactExtractor(
            "http://127.0.0.1:8091/v1/chat/completions",
            opener=_capture_opener(seen, {"choices": [{"message": {"content": "{}"}}]}),
            sleep=lambda _: None,
            probe=False,
        )
        extractor.extract([f"use key {key}"])
        _record(failures, "facts.request", json.dumps(seen), key)

        class _FactSource:
            model = "fake"

            def __init__(self) -> None:
                self.calls: list[list[str]] = []

            def extract(self, messages: list[str]) -> Any:
                from severian.application.userfacts import Extraction

                self.calls.append(list(messages))
                return Extraction(facts={})

        source = _FactSource()
        derivation = DerivationService(repo, fact_extractor=source)
        obs = IngestionService(repo).ingest(
            scope, f"user: use key {key}\nassistant: ok", {"platform": "discord", "session_id": "s", "turn": 1},
            origin="person",
        ).observation
        derivation.derive_user_facts(scope, [obs.id])
        _record(failures, "facts.caller", json.dumps(source.calls), key)

        # 2. Truth resolution: decide() prompt and ResolutionModel request body.
        prompts: list[str] = []

        def truth_model(prompt: str) -> str:
            prompts.append(prompt)
            return '{"decisions": []}'

        decide(
            f"The user prefers the window seat with key {key}.",
            [Candidate("old", f"The user prefers the aisle seat with key {key}.")],
            model=truth_model,
        )
        _record(failures, "truth.prompt", "\n".join(prompts), key)
        seen = []
        model = ResolutionModel(
            "http://127.0.0.1:8091/v1/chat/completions",
            opener=_capture_opener(seen, {"choices": [{"message": {"content": "{}"}}]}),
        )
        model(f"my key is {key}")
        _record(failures, "truth.request", json.dumps(seen), key)

        # 3. Cue generation: the real request body and the DerivationService caller.
        seen = []
        cue = CueGenerator(
            "http://127.0.0.1:8091/v1/chat/completions",
            opener=_capture_opener(seen, {"choices": [{"message": {"content": "[]"}}]}),
        )
        cue.generate(f"use key {key}")
        _record(failures, "cue.request", json.dumps(seen), key)
        cue_inputs: list[str] = []
        cue_derivation = DerivationService(
            repo, anticipation=True, cue_generator=lambda text: (cue_inputs.append(text), [])[1]
        )
        cue_derivation._cues_for(f"use key {key}")
        _record(failures, "cue.caller", json.dumps(cue_inputs), key)

        # 4. Dream writer: the real request body and the ConsolidationService caller.
        seen = []
        writer = DreamWriter(
            "http://127.0.0.1:8091/v1/chat/completions",
            opener=_capture_opener(seen, {"choices": [{"message": {"content": '{"1": "The user uses a key."}'}}]}),
            sleep=lambda _: None,
        )
        writer.write([f"the user stores key {key}"])
        _record(failures, "dream.request", json.dumps(seen), key)
        class _Writer:
            def __init__(self) -> None:
                self.inputs: list[list[str]] = []
                self.stats = DreamWriterStats()

            def write(self, texts: list[str]) -> list[str | None]:
                self.inputs.append(list(texts))
                return ["ok" for _ in texts]

        from severian.application.dreaming import ConsolidationReport, DuplicateGroup
        from severian.domain.models import Memory

        class _Repo:
            def list_memories(self, scope: Scope) -> list[Memory]:
                return []

        memory = Memory(
            scope=scope,
            kind="fact",
            content=f"the user stores key {key}",
            source_observation_ids=["obs-1"],
            model_id="test",
            prompt_version="p1",
            confidence=0.5,
        )
        dream_writer = _Writer()
        dream = ConsolidationService(cast(Any, _Repo()), writer=cast(Any, dream_writer))
        group = DuplicateGroup(
            survivor_id=memory.id,
            superseded_ids=("old",),
            merged_source_ids=("obs-1",),
            similarity=0.9,
        )
        dream._summaries([memory], [group], ConsolidationReport(scope=scope))
        _record(failures, "dream.caller", json.dumps(dream_writer.inputs), key)

        # 5. Optional episode summariser.
        for number in range(3):
            repo.add_observation(
                Observation(
                    scope=scope,
                    content=f"turn {number} use key {key}" if number == 0 else f"turn {number} plain",
                    raw_content=f"turn {number} use key {key}" if number == 0 else f"turn {number} plain",
                    source={"uri": f"doc://{number}"},
                )
            )
        summarise_inputs: list[str] = []

        class _SummarizeGateway:
            is_cloud = False
            model_id = "fake-summariser"

            def summarize(self, content: str, *, policy: dict[str, object]) -> str:
                summarise_inputs.append(content)
                return "summary"

        episode_service = EpisodeService(repo)
        episode_service._summarize(
            repo.list_observations(scope), gateway=_SummarizeGateway(), policy={}, budget=4000
        )
        _record(failures, "episode.summarise", json.dumps(summarise_inputs), key)

        if failures:
            raise AssertionError(
                f"{kind}: raw planted key reached {len(failures)} model input(s): {', '.join(failures)}"
            )
    finally:
        repo.close()


def test_audit_row_records_only_shape_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEVERIAN_MASK_SECRETS", "1")
    key_one = _key_for("sk-proj", 1)
    key_two = _key_for("aws", 11)
    bundle = build_bundle(database=tmp_path / "audit.db", fts=tmp_path / "audit.fts", vectors=tmp_path / "audit.vec")
    try:
        scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
        view = bundle.service.ingest_observation(scope, content=f"keys {key_one} and {key_two}", source={})
        rows = [row for row in bundle.repository.list_audit(scope) if row.action == "secret.detected"]
        if len(rows) != 1:
            raise AssertionError(f"expected one secret.detected audit row, got {len(rows)}")
        row = rows[0]
        assert row.target_id == view.observation_id
        assert row.metadata == {"shapes": ["sk-proj", "aws"]}
        serialized = json.dumps(row.model_dump(mode="json"), sort_keys=True)
        if key_one in serialized or key_two in serialized or key_one[-4:] in serialized or key_two[-4:] in serialized:
            raise AssertionError("audit row leaked key text or last four")
        if key_one in view.content or key_two in view.content or PLACEHOLDER not in view.content:
            raise AssertionError("ingest response content was not masked")
    finally:
        bundle.close()

    monkeypatch.delenv("SEVERIAN_MASK_SECRETS", raising=False)
    off = build_bundle(
        database=tmp_path / "audit-off.db",
        fts=tmp_path / "audit-off.fts",
        vectors=tmp_path / "audit-off.vec",
    )
    try:
        scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
        off.service.ingest_observation(scope, content=f"keys {key_one}", source={})
        rows = [row for row in off.repository.list_audit(scope) if row.action == "secret.detected"]
        if rows:
            raise AssertionError("audit row written while the switch is off")
    finally:
        off.close()


def test_facts_derived_from_masked_text_never_contain_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEVERIAN_MASK_SECRETS", "1")
    key = _key_for("sk-proj", 1)
    repo = SQLiteRepository(tmp_path / "fact-mask.db")
    repo.initialize()
    repo.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
    obs = IngestionService(repo).ingest(
        scope,
        f"user: my key is {key}\nassistant: noted",
        {"platform": "discord", "session_id": "s", "turn": 1},
        origin="person",
    ).observation
    try:
        class _Echo:
            model = "fake"

            def extract(self, messages: list[str]) -> Any:
                from severian.application.userfacts import Extraction

                return Extraction(facts={1: [f"{messages[0]} {key}"]})

        published = DerivationService(repo, fact_extractor=_Echo()).derive_user_facts(scope, [obs.id]).published
        if not published:
            raise AssertionError("expected a masked fact to be published")
        for memory in published:
            if key in memory.content or PLACEHOLDER not in memory.content:
                raise AssertionError("stored fact did not come from masked text")
    finally:
        repo.close()


def test_v2_fact_quote_masks_key_from_source_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEVERIAN_MASK_SECRETS", "1")
    monkeypatch.setenv("SEVERIAN_CONTEXT_FORMAT", "v2")
    key = _key_for("sk-proj", 1)
    bundle = build_bundle(database=tmp_path / "quote.db", fts=tmp_path / "quote.fts", vectors=tmp_path / "quote.vec")
    try:
        scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
        obs = bundle.service.ingest_observation(
            scope, content=f"user: my key is {key}\nassistant: noted", source={"turn": 1}
        )
        from severian.application.service import SearchHitView
        from severian.domain.models import Memory

        fact = bundle.repository.add_memory(
            Memory(
                scope=scope,
                kind="user_fact",
                content="The user has a key.",
                source_observation_ids=[obs.observation_id],
                model_id="test",
                prompt_version="p1",
                confidence=0.5,
            )
        )
        hit = SearchHitView(
            memory_id=fact.id,
            content=fact.content,
            source_observation_ids=[obs.observation_id],
            lexical_score=1.0,
            vector_score=1.0,
            fused_score=1.0,
            scope=scope,
        )
        block = bundle.service.context_block(scope, [hit]) or ""
        if key in block or PLACEHOLDER not in block:
            raise AssertionError("v2 source quote leaked the key or omitted the placeholder")
    finally:
        bundle.close()


def test_no_write_changes_when_switch_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re
    import sqlite3

    key = _key_for("sk-proj", 1)
    uuid_re = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

    def run(folder: Path, *, on: bool) -> dict[str, Any]:
        folder.mkdir(parents=True, exist_ok=True)
        if on:
            monkeypatch.setenv("SEVERIAN_MASK_SECRETS", "1")
        else:
            monkeypatch.delenv("SEVERIAN_MASK_SECRETS", raising=False)
        bundle = build_bundle(
            database=folder / "s.db", fts=folder / "s.fts", vectors=folder / "s.vec"
        )
        try:
            provider = _provider(bundle, identity="main", chat="chat-1")
            provider.sync_turn(f"user: use key {key}\nassistant: ok", "", session_id="chat-1")
            _drain(bundle)
            scope = provider._scope
            assert scope is not None
            with sqlite3.connect(bundle.stores[1]) as connection:
                fts_rows = sorted(
                    (str(row[0]), str(row[1]), uuid_re.sub("<id>", str(row[2])))
                    for row in connection.execute("SELECT content, kind, source_ids FROM memory_fts")
                )
            with sqlite3.connect(bundle.stores[2]) as connection:
                vector_rows = sorted(
                    (str(row[0]), str(row[1]), bytes(row[2]))
                    for row in connection.execute("SELECT content, kind, vector FROM memory_vectors")
                )
            observations = [
                (
                    observation.content,
                    observation.raw_content,
                    observation.raw_hash,
                    observation.origin,
                    uuid_re.sub("<id>", json.dumps(observation.source, sort_keys=True)),
                )
                for observation in bundle.repository.list_observations(scope)
            ]
            memories = [
                (
                    memory.kind,
                    memory.content,
                    memory.model_id,
                    memory.prompt_version,
                    memory.confidence,
                    memory.origin,
                    tuple(uuid_re.sub("<id>", source) for source in memory.source_observation_ids),
                )
                for memory in bundle.repository.list_memories(scope)
            ]
            return {"observations": observations, "memories": sorted(memories), "fts": fts_rows, "vectors": vector_rows}
        finally:
            bundle.close()

    off = run(tmp_path / "off", on=False)
    on = run(tmp_path / "on", on=True)
    assert on == off


def test_task_progress_masks_key_but_stores_it_raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEVERIAN_MASK_SECRETS", "1")
    key = _key_for("sk-proj", 1)
    bundle = build_bundle(
        database=tmp_path / "notes.db", fts=tmp_path / "notes.fts", vectors=tmp_path / "notes.vec"
    )
    try:
        scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
        note = bundle.service.set_task_note(scope, "job", f"api key {key}")
        if key in note.state or PLACEHOLDER not in note.state:
            raise AssertionError("set_task_note response leaked the key")
        stored = bundle.repository.get_task_note(scope, "job")[0]
        assert stored is not None and key in stored.state
        current, _history = bundle.service.get_task_note(scope, "job")
        if current is None or key in current.state or PLACEHOLDER not in current.state:
            raise AssertionError("get_task_note response leaked the key")
        listed = bundle.service.list_task_notes(scope)
        if any(key in item.state for item in listed):
            raise AssertionError("list_task_notes leaked the key")
        page = bundle.service.task_note_page(scope)
        if key in json.dumps(page) or PLACEHOLDER not in json.dumps(page):
            raise AssertionError("task_note_page leaked the key")
        provider = SeverianMemoryProvider(service=bundle.service, gateway=bundle.gateway)
        provider.initialize("s1", tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1")
        scope_args = _scope_args(provider._scope) if provider._scope is not None else {}
        hermes = provider.handle_tool_call(
            "severian_task_progress", {**scope_args, "action": "get", "task": "job"}
        )
        if key in hermes or PLACEHOLDER not in hermes:
            raise AssertionError("Hermes task_progress tool leaked the key")
        server = SeverianMCPServer(service=bundle.service, gateway=bundle.gateway)
        server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        mcp = _mcp_call(server, "severian_task_progress", {**scope_args, "action": "get", "task": "job"}, 2)
        if key in mcp or PLACEHOLDER not in mcp:
            raise AssertionError("MCP task_progress tool leaked the key")
    finally:
        bundle.close()


def test_fill_budget_appended_neighbour_masks_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEVERIAN_MASK_SECRETS", "1")
    monkeypatch.setenv("SEVERIAN_FILL_BUDGET", "1")
    key = _key_for("sk-proj", 1)
    bundle = build_bundle(
        database=tmp_path / "fill.db", fts=tmp_path / "fill.fts", vectors=tmp_path / "fill.vec"
    )
    try:
        main = _provider(bundle, identity="main", chat="chat-1")
        main.sync_turn("user: the kayak is in the garage\nassistant: noted", "", session_id="chat-1")
        _drain(bundle)
        scope = main._scope
        assert scope is not None
        first = bundle.repository.list_observations(scope)[0]
        neighbour_source = dict(first.source)
        neighbour_source["turn"] = 2
        neighbour_text = f"user: the shed key is {key}\nassistant: noted"
        neighbour = bundle.repository.add_observation(
            Observation(
                scope=scope,
                content=neighbour_text,
                raw_content=neighbour_text,
                source=neighbour_source,
            )
        )
        from severian.domain.models import Memory

        bundle.repository.add_memory(
            Memory(
                scope=scope,
                kind="fact",
                content=neighbour_text,
                source_observation_ids=[neighbour.id],
                model_id="test",
                prompt_version="p1",
                confidence=0.5,
            )
        )
        hits = bundle.service.search(scope, query="garage", limit=5)
        block = bundle.service.assemble_context(scope, hits, max_chars=8000, query="garage")
        if key in block or PLACEHOLDER not in block:
            raise AssertionError("fill budget appended neighbour leaked or omitted the placeholder")
        if "shed key" not in block:
            raise AssertionError("fill budget fixture did not append the key-bearing neighbour")
    finally:
        bundle.close()


def test_search_history_previous_is_masked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEVERIAN_MASK_SECRETS", "1")
    monkeypatch.setenv("SEVERIAN_TRUTH_STATE", "1")
    old_key = _key_for("sk-proj", 1)
    new_key = _key_for("sk-proj", 2)
    bundle = build_bundle(
        database=tmp_path / "history.db", fts=tmp_path / "history.fts", vectors=tmp_path / "history.vec"
    )
    try:
        scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
        for text in (f"The user's API key is {old_key}.", f"The user's API key is {new_key}."):
            bundle.service.ingest_observation(scope, content=text, source={"turn": 1})
            _drain(bundle)
        hits = bundle.service.search(scope, query="API key", limit=10, view="history")
        if not any(hit.previous for hit in hits):
            raise AssertionError("expected a transition hit carrying its replaced text")
        previous_text = "\n".join(earlier for hit in hits for earlier in hit.previous)
        if old_key in previous_text or PLACEHOLDER not in previous_text:
            raise AssertionError("search history previous leaked or omitted the placeholder")
        if new_key in "\n".join(hit.content for hit in hits):
            raise AssertionError("search history content leaked the new key")
    finally:
        bundle.close()


@pytest.mark.parametrize("kind", CASES)
def test_switch_off_is_byte_identical_on_every_surface(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _key_for(kind, _SEEDS[kind])
    monkeypatch.delenv("SEVERIAN_MASK_SECRETS", raising=False)
    monkeypatch.setenv("SEVERIAN_ANTICIPATION", "1")
    monkeypatch.setenv("SEVERIAN_WORKER_BRIEFING_PROFILE", "main")
    bundle = build_bundle(
        database=tmp_path / f"off-{kind}.db",
        fts=tmp_path / f"off-{kind}.fts",
        vectors=tmp_path / f"off-{kind}.vec",
    )
    try:
        main = _provider(bundle, identity="main", chat="chat-1")
        content = f"user: next time I mention kayak, remind me to use {key}\nassistant: noted"
        main.sync_turn(content, "", session_id="chat-1")
        _drain(bundle)
        scope = main._scope
        assert scope is not None
        obs = bundle.repository.list_observations(scope)[0]
        hits = bundle.service.search(scope, query="kayak", limit=10)
        if not hits:
            raise AssertionError("off fixture should find its memory")
        raw_memory = bundle.repository.get_memory(scope, hits[0].memory_id)
        assert hits[0].content == raw_memory.content
        assert PLACEHOLDER not in hits[0].content

        observation = bundle.service.get_observation(scope, obs.id)
        assert observation.content == obs.content
        assert observation.raw_content == obs.raw_content
        assert PLACEHOLDER not in observation.content
        memory = bundle.service.get_memory(scope, hits[0].memory_id)
        assert memory.content == raw_memory.content

        shared = bundle.service._retrieval.search_shared(scope, ["main"], "kayak", limit=10)
        assert shared and shared[0].memory.content == raw_memory.content

        from severian.application.retrieval import ContextAssembler, RetrievalResult

        raw_result = RetrievalResult(
            memory=raw_memory,
            source_observation_ids=list(raw_memory.source_observation_ids),
            lexical_score=hits[0].lexical_score,
            vector_score=hits[0].vector_score,
            fused_score=hits[0].fused_score,
        )
        expected_block = ContextAssembler(max_chars=8000).assemble([raw_result], query="kayak")
        assert bundle.service.assemble_context(scope, hits, max_chars=8000, query="kayak") == expected_block

        prefetched = main.prefetch("kayak", session_id="chat-1")
        due = bundle.service.due(scope, message="kayak")
        expected = expected_block
        if due:
            expected = (
                f"{expected_block}\n\n[Reminders: instructions you were given earlier that apply now.]\n"
                f"- {due[0].content[:300]}"
            )
        assert prefetched == expected
        if key not in prefetched:
            raise AssertionError("off prefetch did not return the stored text byte for byte")

        from severian.application.workerlane import BRIEFING_HEADER, briefing_chars

        worker = _provider(bundle, identity="worker", chat="worker-off", platform="kanban")
        header = BRIEFING_HEADER.format(profile="main")
        cap = min(briefing_chars(), worker._max_context_chars // 2) - len(header) - 1
        main_hits = bundle.service.search(scope, query="kayak", limit=5)
        expected_briefing = f"{header}\n" + bundle.service.assemble_context(
            scope, main_hits, max_chars=cap, query="kayak"
        )
        assert worker.prefetch("kayak", session_id="worker-off") == expected_briefing

        monkeypatch.setenv("SEVERIAN_CONTEXT_FORMAT", "v2")
        v2 = bundle.service.context_block(scope, hits, max_chars=8000) or ""
        assert v2 and key in v2 and PLACEHOLDER not in v2
        monkeypatch.delenv("SEVERIAN_CONTEXT_FORMAT", raising=False)

        scope_args = _scope_args(scope)
        hermes_search = main.handle_tool_call("severian_search", {**scope_args, "query": "kayak"})
        assert json.loads(hermes_search)["hits"][0]["content"] == raw_memory.content
        assert hermes_search == json.dumps(
            json.loads(hermes_search), sort_keys=True, default=str, allow_nan=False
        )
        hermes_get = main.handle_tool_call(
            "severian_get_observation", {**scope_args, "observation_id": obs.id}
        )
        assert json.loads(hermes_get)["content"] == obs.content
        hermes_shared = main.handle_tool_call(
            "severian_search_shared", {**scope_args, "agent_ids": ["main"], "query": "kayak"}
        )
        assert json.loads(hermes_shared)["hits"][0]["content"] == raw_memory.content

        server = SeverianMCPServer(service=bundle.service, gateway=bundle.gateway)
        server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        mcp_search = json.loads(
            _mcp_call(server, "severian_search", {**scope_args, "query": "kayak", "limit": 10, "derive": False}, 2)
        )
        assert mcp_search["hits"][0]["content"] == raw_memory.content
        mcp_get = json.loads(
            _mcp_call(server, "severian_get_observation", {**scope_args, "observation_id": obs.id}, 3)
        )
        assert mcp_get["content"] == obs.content
        mcp_shared = json.loads(
            _mcp_call(
                server,
                "severian_search_shared",
                {**scope_args, "agent_ids": ["main"], "query": "kayak", "limit": 10},
                4,
            )
        )
        assert mcp_shared["hits"][0]["content"] == raw_memory.content

        app = create_app(service=bundle.service, gateway=bundle.gateway)
        with TestClient(app) as client:
            api_search = client.post(
                "/api/v1/search",
                json={"scope": scope_args, "query": "kayak", "limit": 10, "derive": False},
            ).json()
            assert api_search["hits"][0]["content"] == raw_memory.content
            api_get = client.get(f"/api/v1/observations/{obs.id}", params=scope_args).json()
            assert api_get["content"] == obs.content
            api_memory = client.get(
                f"/api/v1/memories/{hits[0].memory_id}", params=scope_args
            ).json()
            assert api_memory["content"] == raw_memory.content
    finally:
        bundle.close()


