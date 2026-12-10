"""R-3: the fact pass can name an ordered list of endpoints (``SEVERIAN_FACTS_URLS``) and falls over between them.

What these tests hold the code to, with local stub servers only (never the live helper or a Spark machine):

1. ``SEVERIAN_FACTS_URL`` alone behaves exactly as before; the list is a separate, validated switch.
2. Each list entry carries its own model name, and an optional key file read at call time. The key is never logged,
   stored in a job's error, kept in a bad reply, or echoed in a reason, even when the server echoes it back.
3. A member that is down or busy is skipped at once (no pause, no second call); only the last member is retried.
   An unreadable reply is a model problem, not an availability one: it does not fall over.
4. All members down keeps today's behaviour (jobs wait, no attempt spent); one member serving completes the jobs,
   and each fact records the model that served it.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from severian.application.derivation import DerivationService
from severian.application.userfacts import (
    FACTS_JOB,
    Extraction,
    FactEndpoint,
    FactExtractor,
    FactExtractorChain,
    fact_extractor_from_env,
    parse_fact_endpoints,
)
from severian.application.worker import FACTS_MAX_ATTEMPTS, DerivationWorker
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import Job, Scope

PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")
SCOPE = Scope(tenant_id="kensei", profile_id="sahil", collection_id="profile", agent_id="kensei", session_id="shared")
LABEL = "[2023/05/20 (Sat) 10:00]"
KEY = "sk-test-0123456789-SECRET"


def reply(content: str) -> str:
    return json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})


ONE_FACT = reply('{"1": ["The user lives in York."]}')
NO_BACKEND = (503, '{"error": "no_backend"}')
BUSY = (409, '{"error": "request_in_progress"}')
RATE_LIMITED = (429, '{"error": "slow down"}')
JUNK = (200, reply("not json at all"))


def refused_url() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1/chat/completions"


class Stub:
    """An OpenAI-compatible server stand-in that records what it was sent."""

    def __init__(self) -> None:
        self.health: tuple[int, str] = (200, '{"status": "ok"}')
        self.chat: tuple[int, str] = (200, ONE_FACT)
        self.echo_auth = False  # put the Authorization header into error bodies, as a careless server might
        self.requests: list[dict[str, Any]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - http.server API
                return None

            def _answer(self, status: int, body: str) -> None:
                if stub.echo_auth and status >= 400:
                    body = json.dumps({"error": body, "received": self.headers.get("Authorization", "")})
                data = body.encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802 - http.server API
                stub.requests.append({"method": "GET", "path": self.path, "auth": self.headers.get("Authorization")})
                self._answer(*stub.health) if self.path == "/health" else self._answer(404, "{}")

            def do_POST(self) -> None:  # noqa: N802 - http.server API
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                stub.requests.append(
                    {"method": "POST", "path": self.path, "auth": self.headers.get("Authorization"),
                     "model": body.get("model")}
                )
                self._answer(*stub.chat)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1/chat/completions"

    def chats(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "POST"]

    def gets(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "GET"]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def first() -> Iterator[Stub]:
    stub = Stub()
    yield stub
    stub.close()


@pytest.fixture
def second() -> Iterator[Stub]:
    stub = Stub()
    yield stub
    stub.close()


class Pauses:
    """Records the pauses an extractor asks for, instead of sleeping."""

    def __init__(self) -> None:
        self.seconds: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def member(url: str, model: str, pauses: Callable[[float], None], **options: Any) -> FactExtractor:
    return FactExtractor(url, model=model, sleep=pauses, timeout=5, **options)


def chain(pauses: Callable[[float], None], *members: tuple[str, str]) -> FactExtractorChain:
    return FactExtractorChain([member(url, model, pauses) for url, model in members])


# -- 1. the setting ----------------------------------------------------------------------------


def urls_setting(*entries: dict[str, object]) -> str:
    return json.dumps(list(entries))


def test_parse_reads_url_model_and_an_optional_key_file() -> None:
    parsed = parse_fact_endpoints(
        urls_setting(
            {"url": "http://127.0.0.1:8091/v1/chat/completions", "model": "active:aux"},
            {"url": "https://spark.example/v1/chat/completions", "model": "glm-flash", "key_file": "/run/keys/spark"},
        )
    )
    assert parsed == [
        FactEndpoint("http://127.0.0.1:8091/v1/chat/completions", "active:aux", None),
        FactEndpoint("https://spark.example/v1/chat/completions", "glm-flash", "/run/keys/spark"),
    ]


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        '{"url": "http://x/v1/chat/completions", "model": "m"}',  # an object, not a list
        "[]",
        "[1]",
        '[{"model": "m"}]',
        '[{"url": "http://x/v1/chat/completions"}]',
        '[{"url": "http://x/v1/chat/completions", "model": ""}]',
        '[{"url": "ftp://x/y", "model": "m"}]',
        '[{"url": "http://x/v1/chat/completions", "model": "m", "api_key": "inline-secret"}]',
        '[{"url": "http://x/v1/chat/completions", "model": "m", "key_file": "relative/key"}]',
        json.dumps([{"url": "http://x/v1/chat/completions", "model": f"m{n}"} for n in range(9)]),
    ],
)
def test_parse_refuses_a_malformed_setting(raw: str) -> None:
    with pytest.raises(ValueError) as caught:
        parse_fact_endpoints(raw)
    assert "inline-secret" not in str(caught.value)  # a secret typed into the wrong field is never echoed back


def test_without_the_list_the_single_endpoint_is_built_exactly_as_before() -> None:
    env = {"SEVERIAN_FACTS_URL": "http://127.0.0.1:9/v1/chat/completions", "SEVERIAN_FACTS_MODEL": "solo"}
    built = fact_extractor_from_env(env)
    assert type(built) is FactExtractor
    same = FactExtractor.from_env(env)
    assert (built.url, built.model, built.timeout) == (same.url, same.model, same.timeout)
    assert built.thinking == same.thinking

def test_a_blank_list_is_the_same_as_none_and_says_nothing(caplog: pytest.LogCaptureFixture) -> None:
    env = {"SEVERIAN_FACTS_URL": "http://127.0.0.1:9/v1/chat/completions", "SEVERIAN_FACTS_MODEL": "solo"}
    with caplog.at_level(logging.WARNING):
        for blank in ("", "   ", "\n"):
            built = fact_extractor_from_env({**env, "SEVERIAN_FACTS_URLS": blank})
            assert type(built) is FactExtractor and built.url == env["SEVERIAN_FACTS_URL"]
    assert caplog.records == []


def test_the_list_builds_a_chain_with_shared_timeout_and_per_entry_models() -> None:
    env = {
        "SEVERIAN_FACTS_URLS": urls_setting(
            {"url": "http://127.0.0.1:1/v1/chat/completions", "model": "primary"},
            {"url": "http://127.0.0.1:2/v1/chat/completions", "model": "backup", "key_file": "/run/keys/b"},
        ),
        "SEVERIAN_FACTS_URL": "http://127.0.0.1:3/v1/chat/completions",  # ignored while the list is valid
        "SEVERIAN_FACTS_TIMEOUT": "17",
        "SEVERIAN_FACTS_THINKING": "off",
    }
    built = fact_extractor_from_env(env)
    assert isinstance(built, FactExtractorChain)
    assert [(m.url, m.model, m.key_file) for m in built.members] == [
        ("http://127.0.0.1:1/v1/chat/completions", "primary", None),
        ("http://127.0.0.1:2/v1/chat/completions", "backup", "/run/keys/b"),
    ]
    assert [m.timeout for m in built.members] == [17.0, 17.0]
    assert [m.thinking for m in built.members] == ["off", "off"]
    assert built.model == "primary"


def test_a_malformed_list_warns_and_the_single_endpoint_is_used(caplog: pytest.LogCaptureFixture) -> None:
    env = {"SEVERIAN_FACTS_URLS": '[{"url": "nope"}]', "SEVERIAN_FACTS_URL": "http://127.0.0.1:3/v1/chat/completions"}
    with caplog.at_level(logging.WARNING):
        built = fact_extractor_from_env(env)
    assert type(built) is FactExtractor and built.url == env["SEVERIAN_FACTS_URL"]
    assert "SEVERIAN_FACTS_URLS" in caplog.text


def test_only_the_last_member_retries_a_server_fault() -> None:
    built = fact_extractor_from_env(
        {
            "SEVERIAN_FACTS_URLS": urls_setting(
                *[{"url": f"http://127.0.0.1:{n}/v1/chat/completions", "model": f"m{n}"} for n in (1, 2, 3)]
            )
        }
    )
    assert isinstance(built, FactExtractorChain)
    assert [m.retry_transient for m in built.members] == [False, False, True]
    assert FactExtractor("http://127.0.0.1:1/v1/chat/completions").retry_transient is True  # a lone member: as today


# -- 2. the key --------------------------------------------------------------------------------


def key_file(tmp_path: Path, text: str = KEY) -> Path:
    path = tmp_path / "member.key"
    path.write_text(text + "\n", encoding="utf-8")
    return path


def test_a_key_file_is_sent_as_a_bearer_token_on_the_call_and_the_check(first: Stub, tmp_path: Path) -> None:
    extractor = FactExtractor(first.url, model="m", sleep=Pauses(), key_file=str(key_file(tmp_path)))
    assert extractor.probe().state == "up"
    assert extractor.extract(["I moved to York"]).facts == {1: ["The user lives in York."]}
    assert [r["auth"] for r in first.requests] == [f"Bearer {KEY}"] * 2


def test_without_a_key_file_no_authorization_header_is_sent(first: Stub) -> None:
    extractor = FactExtractor(first.url, model="m", sleep=Pauses())
    extractor.probe()
    extractor.extract(["I moved to York"])
    assert [r["auth"] for r in first.requests] == [None, None]


def test_the_key_file_is_read_at_each_call_so_a_rotated_key_is_picked_up(first: Stub, tmp_path: Path) -> None:
    path = key_file(tmp_path, "old-key-aaaaaaaa")
    extractor = FactExtractor(first.url, model="m", sleep=Pauses(), key_file=str(path))
    extractor.extract(["I moved to York"])
    path.write_text("new-key-bbbbbbbb\n", encoding="utf-8")
    extractor.extract(["I moved to York"])
    assert [r["auth"] for r in first.chats()] == ["Bearer old-key-aaaaaaaa", "Bearer new-key-bbbbbbbb"]


@pytest.mark.parametrize("content", [None, "", "   "])
def test_a_missing_or_empty_key_file_counts_as_the_server_being_away_and_sends_nothing(
    first: Stub, tmp_path: Path, content: str | None
) -> None:
    path = tmp_path / "absent.key"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    pauses = Pauses()
    extractor = FactExtractor(first.url, model="m", sleep=pauses, key_file=str(path))
    assert extractor.probe().state == "down"
    got = extractor.extract(["I moved to York"])
    assert got.retryable == frozenset({1}) and got.endpoint_down
    assert first.requests == []  # no request without a key
    assert "key" in got.failed[1].lower()


@pytest.mark.parametrize("status_body", [RATE_LIMITED, NO_BACKEND, (500, "boom"), (400, "bad request")])
def test_the_key_never_appears_in_a_reason_a_log_or_a_kept_reply_even_when_the_server_echoes_it(
    first: Stub, tmp_path: Path, caplog: pytest.LogCaptureFixture, status_body: tuple[int, str]
) -> None:
    first.echo_auth = True
    first.chat = status_body
    extractor = FactExtractor(first.url, model="m", sleep=Pauses(), key_file=str(key_file(tmp_path)))
    with caplog.at_level(logging.DEBUG):
        got = extractor.extract(["I moved to York"])
        first.health = status_body
        status = extractor.probe()
    assert got.failed, "the call was meant to fail"
    seen = json.dumps([got.failed, extractor.bad_replies, status.reason, caplog.text, repr(extractor), vars(extractor)],
                      default=str)
    assert KEY not in seen
    assert "[key]" in seen  # the server did echo something, and it was replaced


# -- 3. one member ---------------------------------------------------------------------------


def test_a_busy_reply_is_not_retried_when_retrying_is_off(first: Stub) -> None:
    first.chat = BUSY
    pauses = Pauses()
    got = member(first.url, "m", pauses, retry_transient=False).extract(["a"])
    assert len(first.chats()) == 1 and pauses.seconds == []
    assert got.retryable == frozenset({1}) and not got.endpoint_down


def test_a_busy_reply_is_still_retried_once_after_a_pause_by_default(first: Stub) -> None:
    first.chat = BUSY
    pauses = Pauses()
    member(first.url, "m", pauses).extract(["a"])
    assert len(first.chats()) == 2 and len(pauses.seconds) == 1


def test_turning_retrying_off_does_not_change_how_an_unreadable_reply_is_handled(first: Stub) -> None:
    first.chat = JUNK
    on, off = Pauses(), Pauses()
    kept = member(first.url, "m", on).extract(["a"])
    calls_default = len(first.chats())
    first.requests.clear()
    quiet = member(first.url, "m", off, retry_transient=False).extract(["a"])
    assert len(first.chats()) == calls_default and kept.failed.keys() == quiet.failed.keys()
    assert not quiet.retryable


# -- 4. the chain ----------------------------------------------------------------------------


def test_a_down_first_member_hands_the_batch_to_the_second_and_the_fact_names_its_model(second: Stub) -> None:
    pauses = Pauses()
    got = chain(pauses, (refused_url(), "primary"), (second.url, "backup")).extract(["I moved to York"])
    assert got.facts == {1: ["The user lives in York."]} and not got.failed and not got.endpoint_down
    assert got.models == {1: "backup"}
    assert [r["model"] for r in second.chats()] == ["backup"]  # each entry carries its own model name
    assert pauses.seconds == []  # the refused member was skipped at once


def test_a_busy_first_member_is_tried_once_without_a_pause_then_the_second_serves(first: Stub, second: Stub) -> None:
    first.chat = BUSY
    pauses = Pauses()
    got = chain(pauses, (first.url, "primary"), (second.url, "backup")).extract(["I moved to York"])
    assert len(first.chats()) == 1 and pauses.seconds == []
    assert got.models == {1: "backup"} and got.facts == {1: ["The user lives in York."]}


def test_a_serving_first_member_leaves_the_second_untouched(first: Stub, second: Stub) -> None:
    got = chain(Pauses(), (first.url, "primary"), (second.url, "backup")).extract(["I moved to York"])
    assert got.models == {1: "primary"} and second.requests == []


def test_an_unreadable_reply_does_not_fall_over_to_the_next_member(first: Stub, second: Stub) -> None:
    first.chat = JUNK
    got = chain(Pauses(), (first.url, "primary"), (second.url, "backup")).extract(["I moved to York"])
    assert got.failed and not got.retryable and not got.endpoint_down
    assert second.requests == []


def test_the_last_member_is_retried_once_after_a_pause_when_every_member_is_busy(first: Stub, second: Stub) -> None:
    first.chat = second.chat = BUSY
    pauses = Pauses()
    got = chain(pauses, (first.url, "primary"), (second.url, "backup")).extract(["a"])
    assert (len(first.chats()), len(second.chats()), len(pauses.seconds)) == (1, 2, 1)
    assert got.retryable == frozenset({1}) and not got.endpoint_down  # busy is not away: the old backoff applies
    assert "backup" in got.failed[1]


def test_every_member_away_is_an_outage_and_only_the_last_pauses(first: Stub, second: Stub) -> None:
    first.chat = second.chat = NO_BACKEND
    pauses = Pauses()
    got = chain(pauses, (first.url, "primary"), (second.url, "backup")).extract(["a"])
    assert got.retryable == frozenset({1}) and got.endpoint_down
    assert (len(first.chats()), len(second.chats()), len(pauses.seconds)) == (1, 2, 1)


def test_one_busy_member_among_away_ones_keeps_the_busy_backoff(first: Stub, second: Stub) -> None:
    first.chat, second.chat = NO_BACKEND, BUSY
    got = chain(Pauses(), (first.url, "primary"), (second.url, "backup")).extract(["a"])
    assert got.retryable == frozenset({1}) and not got.endpoint_down


class Scripted:
    """A member that answers from a script and records what it was given."""

    def __init__(self, model: str, *answers: Extraction) -> None:
        self.model = model
        self.answers = list(answers)
        self.given: list[list[str]] = []
        self.retry_transient = True

    def extract(self, messages: list[str]) -> Extraction:
        self.given.append(list(messages))
        return self.answers.pop(0)

    def probe(self) -> Any:
        raise AssertionError("not asked")


def test_only_the_messages_a_member_could_not_serve_go_to_the_next_and_come_back_renumbered() -> None:
    primary = Scripted(
        "primary",
        Extraction(
            facts={1: ["f1"], 3: ["f3"]},
            failed={2: "busy"},
            retryable=frozenset({2}),
        ),
    )
    backup = Scripted("backup", Extraction(facts={1: ["f2"]}))
    got = FactExtractorChain([primary, backup]).extract(["m1", "m2", "m3"])  # type: ignore[list-item]
    assert primary.given == [["m1", "m2", "m3"]] and backup.given == [["m2"]]
    assert got.facts == {1: ["f1"], 2: ["f2"], 3: ["f3"]} and got.failed == {} and got.retryable == frozenset()
    assert got.models == {1: "primary", 2: "backup", 3: "primary"}


def test_a_message_given_up_for_a_bad_reply_keeps_its_reason_while_a_busy_one_moves_on() -> None:
    primary = Scripted(
        "primary",
        Extraction(failed={1: "no JSON object", 2: "busy"}, retryable=frozenset({2})),
    )
    backup = Scripted("backup", Extraction(failed={1: "also busy"}, retryable=frozenset({1})))
    got = FactExtractorChain([primary, backup]).extract(["m1", "m2"])  # type: ignore[list-item]
    assert backup.given == [["m2"]]
    assert got.failed[1] == "no JSON object" and "also busy" in got.failed[2]
    assert got.retryable == frozenset({2})


def test_a_member_that_raises_gives_up_its_messages_and_the_chain_still_returns() -> None:
    class Broken:
        model = "broken"
        retry_transient = True

        def extract(self, messages: list[str]) -> Extraction:
            raise RuntimeError("boom")

    got = FactExtractorChain([Broken(), Broken()]).extract(["m1"])  # type: ignore[list-item]
    assert got.failed and "RuntimeError" in got.failed[1] and not got.retryable


def test_an_empty_batch_costs_nothing(first: Stub) -> None:
    assert chain(Pauses(), (first.url, "primary")).extract([]) == Extraction()
    assert first.requests == []


def test_a_chain_needs_at_least_one_member() -> None:
    with pytest.raises(ValueError):
        FactExtractorChain([])


# -- 5. the check before a pass ----------------------------------------------------------------


def test_the_check_is_up_when_any_member_is_up_and_never_calls_a_model(first: Stub, second: Stub) -> None:
    first.health = NO_BACKEND
    status = chain(Pauses(), (first.url, "primary"), (second.url, "backup")).probe()
    assert status.state == "up" and "primary" in status.reason and "backup" in status.reason
    assert first.chats() == [] and second.chats() == []


def test_the_check_is_down_only_when_every_member_is_down(first: Stub, second: Stub) -> None:
    first.health = second.health = NO_BACKEND
    assert chain(Pauses(), (first.url, "primary"), (second.url, "backup")).probe().state == "down"
    assert chain(Pauses(), (refused_url(), "primary"), (refused_url(), "backup")).probe().state == "down"


def test_the_check_cannot_tell_when_a_member_gives_no_answer_either_way(first: Stub) -> None:
    first.health = (404, "no")  # and the model-list route is a 404 too
    assert chain(Pauses(), (refused_url(), "primary"), (first.url, "backup")).probe().state == "unknown"


def test_the_check_can_be_switched_off_for_the_chain() -> None:
    built = FactExtractorChain([FactExtractor(refused_url(), probe=False), FactExtractor(refused_url(), probe=False)])
    assert built.probe().state == "unchecked"


def test_a_member_found_away_by_the_check_is_skipped_at_once_until_the_next_check(second: Stub) -> None:
    pauses = Pauses()
    built = chain(pauses, (refused_url(), "primary"), (second.url, "backup"))
    assert built.probe().state == "up"
    built.extract(["I moved to York"])
    assert built.members[0].calls == 0  # never called: the check had already said it was away
    assert built.member_states() == [("primary", "down"), ("backup", "up")]


def test_a_member_that_goes_away_mid_pass_is_skipped_for_the_rest_of_the_pass(first: Stub, second: Stub) -> None:
    first.chat = NO_BACKEND
    built = chain(Pauses(), (first.url, "primary"), (second.url, "backup"))
    built.extract(["I moved to York"])
    built.extract(["I moved to York"])
    assert len(first.chats()) == 1 and len(second.chats()) == 2
    first.chat = (200, ONE_FACT)
    built.probe()  # a new pass starts with a new check
    assert built.extract(["I moved to York"]).models == {1: "primary"}


def test_a_busy_member_is_tried_again_for_each_batch(first: Stub, second: Stub) -> None:
    first.chat = BUSY
    built = chain(Pauses(), (first.url, "primary"), (second.url, "backup"))
    built.extract(["I moved to York"])
    first.chat = (200, ONE_FACT)
    assert built.extract(["I moved to York"]).models == {1: "primary"}


def test_the_chain_reports_the_calls_its_members_made(first: Stub, second: Stub) -> None:
    first.chat = BUSY
    built = chain(Pauses(), (first.url, "primary"), (second.url, "backup"))
    built.extract(["I moved to York"])
    assert (built.calls, built.failures) == (2, 1)


# -- 6. the worker -----------------------------------------------------------------------------


def no_pause(_seconds: float) -> None:
    return None


def make_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, built: Any, *, backend: str = "sqlite"
) -> ServiceBundle:
    monkeypatch.setenv("SEVERIAN_USER_FACTS", "1")
    if backend == "postgresql":
        bundle = build_bundle(backend="postgresql", dsn=PG_DSN)
    else:
        tmp_path.mkdir(parents=True, exist_ok=True)
        bundle = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    bundle.derivation._fact_extractor = built
    return bundle


def say(bundle: ServiceBundle, *users: str, scope: Scope = SCOPE) -> None:
    for number, user in enumerate(users, 1):
        bundle.service.ingest_observation(
            scope,
            content=f"{LABEL} user: {user}\nassistant: ok",
            source={"session_id": "s1", "turn": number, "timestamp": "2023-05-20T10:00:00+00:00"},
        )


def worker(bundle: ServiceBundle) -> DerivationWorker:
    return DerivationWorker(bundle.repository, bundle.derivation, bundle.projection)


def drain(bundle: ServiceBundle) -> None:
    assert worker(bundle).drain(gateway=bundle.gateway).failed == 0


def fact_jobs(bundle: ServiceBundle) -> list[Job]:
    jobs = [*bundle.repository.list_jobs(status="pending", kind=FACTS_JOB)]
    for status in ("running", "done", "failed", "dead_letter"):
        jobs += bundle.repository.list_jobs(status=status, kind=FACTS_JOB)
    return jobs


def test_jobs_complete_when_the_first_endpoint_refuses_and_the_second_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: Stub
) -> None:
    built = chain(no_pause, (refused_url(), "primary"), (second.url, "backup"))
    bundle = make_bundle(tmp_path, monkeypatch, built)
    say(bundle, "I moved to York")
    drain(bundle)
    summary = worker(bundle).extract_facts()
    assert (summary.processed, summary.deferred, summary.failed, summary.endpoint) == (1, 0, 0, "up")
    assert [(job.status, job.attempts) for job in fact_jobs(bundle)] == [("done", 1)]
    [fact] = [m for m in bundle.repository.list_memories(SCOPE) if m.kind == "user_fact"]
    assert fact.model_id == "backup"  # the memory records the model that actually served it
    bundle.close()


def test_jobs_wait_with_attempts_unchanged_when_every_endpoint_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = chain(no_pause, (refused_url(), "primary"), (refused_url(), "backup"))
    bundle = make_bundle(tmp_path, monkeypatch, built)
    say(bundle, "I moved to York", "I adopted a dog named Max")
    drain(bundle)
    for _ in range(FACTS_MAX_ATTEMPTS + 3):  # far past the old budget: nothing may fail or dead-letter
        summary = worker(bundle).extract_facts()
        assert (summary.processed, summary.failed, summary.gave_up, summary.dead_lettered) == (0, 0, 0, 0)
        assert summary.deferred == 2 and summary.endpoint == "down"
    assert [(job.status, job.attempts, job.last_error) for job in fact_jobs(bundle)] == [("pending", 0, None)] * 2
    assert bundle.repository.list_dead_letter_jobs() == []
    bundle.close()


def test_an_outage_that_shows_only_in_the_chat_call_keeps_todays_mid_pass_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: Stub, second: Stub
) -> None:
    first.chat = second.chat = NO_BACKEND
    built = chain(no_pause, (first.url, "primary"), (second.url, "backup"))
    bundle = make_bundle(tmp_path, monkeypatch, built)
    for name in ("alice", "bob", "carol"):
        say(bundle, f"I am {name} and I moved to York", scope=SCOPE.model_copy(update={"profile_id": name}))
    drain(bundle)
    summary = worker(bundle).extract_facts(batch_size=2)
    assert summary.endpoint == "down" and summary.deferred == 3
    assert (summary.processed, summary.failed, summary.gave_up, summary.dead_lettered) == (0, 0, 0, 0)
    assert sorted((job.status, job.attempts) for job in fact_jobs(bundle)) == [
        ("pending", 0), ("pending", 0), ("pending", 1)
    ]
    assert (len(first.chats()), len(second.chats())) == (1, 2)  # the first user's call only; nobody else was sent
    bundle.close()


def test_a_busy_first_endpoint_does_not_cost_the_jobs_an_extra_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: Stub, second: Stub
) -> None:
    first.chat = BUSY
    built = chain(no_pause, (first.url, "primary"), (second.url, "backup"))
    bundle = make_bundle(tmp_path, monkeypatch, built)
    say(bundle, "I moved to York")
    drain(bundle)
    assert worker(bundle).extract_facts().processed == 1
    assert [(job.status, job.attempts) for job in fact_jobs(bundle)] == [("done", 1)]
    bundle.close()


def test_the_composition_root_builds_the_chain_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEVERIAN_USER_FACTS", "1")
    monkeypatch.setenv(
        "SEVERIAN_FACTS_URLS",
        urls_setting(
            {"url": "http://127.0.0.1:1/v1/chat/completions", "model": "primary"},
            {"url": "http://127.0.0.1:2/v1/chat/completions", "model": "backup"},
        ),
    )
    bundle = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    built = bundle.derivation.fact_extractor
    assert isinstance(built, FactExtractorChain) and [m.model for m in built.members] == ["primary", "backup"]
    bundle.close()


def test_the_composition_root_builds_the_single_extractor_when_only_the_old_setting_is_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEVERIAN_USER_FACTS", "1")
    monkeypatch.delenv("SEVERIAN_FACTS_URLS", raising=False)
    monkeypatch.setenv("SEVERIAN_FACTS_URL", "http://127.0.0.1:1/v1/chat/completions")
    bundle = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    assert type(bundle.derivation.fact_extractor) is FactExtractor
    bundle.close()


class _PerMessageModels:
    """An extractor whose result names a different model for the York message and none for the other one.

    It answers from each message's own words, so the order the messages arrive in does not matter.
    """

    model = "default-model"

    def extract(self, messages: list[str]) -> Extraction:
        facts: dict[int, list[str]] = {}
        models: dict[int, str] = {}
        for number, said in enumerate(messages, 1):
            if "York" in said:
                facts[number] = ["The user lives in York."]
                models[number] = "served-by-a"
            else:
                facts[number] = ["The user adopted a dog named Max."]  # names no model: the extractor's own applies
        return Extraction(facts=facts, models=models)


def test_each_fact_records_the_model_the_result_names_and_falls_back_to_the_extractors_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = make_bundle(tmp_path, monkeypatch, _PerMessageModels())
    say(bundle, "I moved to York", "I adopted a dog named Max")
    drain(bundle)
    observation_ids = [o.id for o in bundle.repository.list_observations(SCOPE)]
    assert isinstance(bundle.derivation, DerivationService)
    bundle.derivation.derive_user_facts(SCOPE, observation_ids)
    models = sorted(m.model_id for m in bundle.repository.list_memories(SCOPE) if m.kind == "user_fact")
    assert models == ["default-model", "served-by-a"]
    bundle.close()


@pytest.mark.skipif(not PG_DSN, reason="SEVERIAN_PG_DSN not set; skipping live PostgreSQL lane")
def test_postgresql_completes_the_jobs_through_the_second_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: Stub
) -> None:
    from severian.infrastructure.postgresql import PostgreSQLBackend

    os.environ.setdefault("SEVERIAN_PG_ALLOW_RESET", "1")
    reset = PostgreSQLBackend(dsn=PG_DSN)
    reset.reset(acknowledge=True)
    reset.close()
    built = chain(no_pause, (refused_url(), "primary"), (second.url, "backup"))
    bundle = make_bundle(tmp_path, monkeypatch, built, backend="postgresql")
    say(bundle, "I moved to York")
    drain(bundle)
    assert worker(bundle).extract_facts().processed == 1
    assert [(j.status, j.attempts) for j in fact_jobs(bundle)] == [("done", 1)]
    bundle.close()
