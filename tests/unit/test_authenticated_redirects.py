"""A call that carries an API key never follows a redirect (the 0.6.10 catalogue review).

The review: the fact extractor's health check and fact submission, and the truth-resolution model call, attach
``Authorization: Bearer <key>`` and opened the request with the default urllib opener, which follows a redirect and
forwards that header to wherever the server points. A misconfigured or hostile endpoint could therefore collect the key.

What these tests hold the code to. Every server here is a throwaway loopback fixture and every key is synthetic; nothing
touches a real endpoint, a real key, a user's facts or live data.

1. Behind every redirect status (301, 302, 303, 307, 308) and every kind of target (another port, another host name, a
   relative path, the same origin, a scheme-relative URL, an https page sending the caller down to http), the second
   server sees no request at all and the first sees no follow-up request.
2. Nothing is forwarded: no key, no payload. The refusal leaves no key in a reason, a kept reply, a log or an exception,
   even when the redirecting server echoes the header it received.
3. A direct answer behaves as before: success, an error status, an injected opener.
4. The three callers share one rule, and no other module sends an ``Authorization`` header through ``urlopen``.

The tests build each class exactly as the product does and inject nothing, so they exercise the default opener.
"""

from __future__ import annotations

import json
import logging
import shutil
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from severian.application.truthresolution import ResolutionModel
from severian.application.userfacts import FactExtractor

KEY = "synthetic-key-" + "a1b2c3d4e5f6a7b8"  # long enough to be redacted, and nothing real
REDIRECT_CODES = (301, 302, 303, 307, 308)
CHAT_PATH = "/v1/chat/completions"
ONE_FACT = json.dumps({"choices": [{"message": {"content": '{"1": ["The user lives in York."]}'}}]})
ONE_WORD = json.dumps({"choices": [{"message": {"content": '{"1": "replace"}'}}]})
PAUSES: Callable[[float], None] = lambda seconds: None  # noqa: E731 - a retry pause the tests do not sit through


@dataclass
class Seen:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes


@dataclass
class Origin:
    """A loopback server that records every request it receives and answers each with one canned response."""

    scheme: str = "http"
    status: int = 200
    body: str = "{}"
    location: str | None = None  # sent as ``Location`` when set
    echo_auth: bool = False  # answer with the Authorization header it received, to prove nothing echoes it back
    delay: float = 0.0  # seconds to wait before answering, to prove a caller's timeout is the one used
    seen: list[Seen] = field(default_factory=list)
    server: ThreadingHTTPServer | None = None

    @property
    def port(self) -> int:
        assert self.server is not None
        return int(self.server.server_address[1])

    @property
    def url(self) -> str:
        return f"{self.scheme}://127.0.0.1:{self.port}"

    def start(self, tls: tuple[Path, Path] | None = None) -> None:
        origin = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - the name http.server uses
                pass

            def _answer(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                origin.seen.append(
                    Seen(self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, body)
                )
                text = (self.headers.get("Authorization") or "") if origin.echo_auth else origin.body
                payload = text.encode()
                if origin.delay:
                    time.sleep(origin.delay)
                self.send_response(origin.status)
                if origin.location is not None:
                    self.send_header("Location", origin.location)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = _answer  # noqa: N815 - the names http.server dispatches on

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        if tls is not None:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(*tls)
            self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()  # a short poll, so stopping a server does not cost half a second each

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()

    def paths(self) -> list[str]:
        return [request.path for request in self.seen]


@pytest.fixture
def elsewhere() -> Iterator[Origin]:
    """The other origin: where a redirect would send the key. It answers well, so a leak would look like success."""
    origin = Origin(body=ONE_FACT)
    origin.start()
    yield origin
    origin.stop()


@pytest.fixture
def front() -> Iterator[Origin]:
    """The configured endpoint: it answers every request with a redirect, set per test."""
    origin = Origin(body="")
    origin.start()
    yield origin
    origin.stop()


def targets(front: Origin, elsewhere: Origin) -> dict[str, str]:
    return {
        "other-port": f"{elsewhere.url}/stolen",
        "other-host-name": f"http://localhost:{elsewhere.port}/stolen",
        "scheme-relative": f"//127.0.0.1:{elsewhere.port}/stolen",
        "relative": "/moved",
        "same-origin": f"{front.url}/moved",
    }


TARGET_NAMES = ["other-port", "other-host-name", "scheme-relative", "relative", "same-origin"]


def key_file(tmp_path: Path) -> str:
    path = tmp_path / "key"
    path.write_text(KEY + "\n", encoding="utf-8")
    return str(path)


def extractor(front: Origin, tmp_path: Path) -> FactExtractor:
    """Built as the product builds it: the default opener, a key file, no injected transport."""
    return FactExtractor(front.url + CHAT_PATH, model="m", sleep=PAUSES, key_file=key_file(tmp_path))


def attempt(call: Callable[[], Any]) -> BaseException | None:
    try:
        call()
    except Exception as error:  # the test reads what happened afterwards
        return error
    return None


# -- 1. the health check ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("target", TARGET_NAMES)
@pytest.mark.parametrize("code", REDIRECT_CODES)
def test_the_health_check_never_follows_a_redirect_with_its_key(
    front: Origin, elsewhere: Origin, tmp_path: Path, code: int, target: str
) -> None:
    front.status, front.location = code, targets(front, elsewhere)[target]
    status = extractor(front, tmp_path).probe()
    assert elsewhere.seen == [], "the key was sent to a second origin"
    assert front.paths() == ["/health", "/v1/models"], "a redirect was followed instead of refused"
    assert all(request.headers.get("authorization") == f"Bearer {KEY}" for request in front.seen), (
        "the key must still reach the endpoint it was configured for"
    )
    assert status.state != "up", "a redirect is not a ready server"
    assert KEY not in status.reason


# -- 2. the fact submission ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("target", TARGET_NAMES)
@pytest.mark.parametrize("code", REDIRECT_CODES)
def test_a_fact_submission_never_follows_a_redirect_with_its_key_or_its_payload(
    front: Origin, elsewhere: Origin, tmp_path: Path, caplog: pytest.LogCaptureFixture, code: int, target: str
) -> None:
    front.status, front.location = code, targets(front, elsewhere)[target]
    fact_extractor = extractor(front, tmp_path)
    with caplog.at_level(logging.DEBUG):
        got = fact_extractor.extract(["I live in York"])
    assert elsewhere.seen == [], "the key or the payload was sent to a second origin"
    assert set(front.paths()) == {CHAT_PATH}, "a redirect was followed instead of refused"
    assert all(request.method == "POST" and request.body for request in front.seen)
    assert all(request.headers.get("authorization") == f"Bearer {KEY}" for request in front.seen)
    assert got.failed and not got.facts, "the message must be given up on, not answered by the other origin"
    shown = json.dumps([got.failed, fact_extractor.bad_replies, caplog.text, repr(fact_extractor)], default=str)
    assert KEY not in shown


@pytest.mark.parametrize("code", REDIRECT_CODES)
def test_a_redirecting_server_that_echoes_the_key_leaves_it_out_of_every_reason_and_log(
    front: Origin, elsewhere: Origin, tmp_path: Path, caplog: pytest.LogCaptureFixture, code: int
) -> None:
    front.status, front.location, front.echo_auth = code, f"{elsewhere.url}/stolen", True
    fact_extractor = extractor(front, tmp_path)
    with caplog.at_level(logging.DEBUG):
        got = fact_extractor.extract(["I live in York"])
        status = fact_extractor.probe()
    assert elsewhere.seen == []
    shown = json.dumps([got.failed, fact_extractor.bad_replies, status.reason, caplog.text, vars(fact_extractor)],
                       default=str)
    assert KEY not in shown


# -- 3. the truth-resolution model --------------------------------------------------------------------------------


@pytest.mark.parametrize("target", TARGET_NAMES)
@pytest.mark.parametrize("code", REDIRECT_CODES)
def test_the_truth_model_never_follows_a_redirect_with_its_key_or_its_payload(
    front: Origin, elsewhere: Origin, code: int, target: str
) -> None:
    elsewhere.body = ONE_WORD
    front.status, front.location = code, targets(front, elsewhere)[target]
    model = ResolutionModel(front.url + CHAT_PATH, "m", timeout=5.0, api_key=KEY)
    error = attempt(lambda: model("does the new line replace the old one?"))
    assert elsewhere.seen == [], "the key or the payload was sent to a second origin"
    assert set(front.paths()) == {CHAT_PATH}, "a redirect was followed instead of refused"
    assert front.seen[0].headers.get("authorization") == f"Bearer {KEY}"
    assert isinstance(error, urllib.error.HTTPError) and error.code == code
    assert KEY not in f"{error} {error!r}"
    assert model.failures == 1


# -- 4. an https page that sends the caller down to http -----------------------------------------------------------


@pytest.fixture
def secure_front(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Origin]:
    """An https endpoint with a throwaway certificate, trusted for this test only through SSL_CERT_FILE."""
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("openssl is not installed, so no throwaway certificate can be made")
    cert, private = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [
            openssl, "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
            "-keyout", str(private), "-out", str(cert), "-days", "1", "-subj", "/CN=127.0.0.1",
            "-addext", "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    # ``urlopen`` caches one global opener, and an https handler fixes its certificate store when it is built: left
    # alone, whichever test ran first decides what every later test trusts. Clearing it makes the next use rebuild it.
    monkeypatch.setattr(urllib.request, "_opener", None)
    origin = Origin(scheme="https", body="")
    origin.start(tls=(cert, private))
    yield origin
    origin.stop()


def test_a_secure_endpoint_is_reachable_directly_so_the_downgrade_tests_mean_something(
    secure_front: Origin, tmp_path: Path
) -> None:
    secure_front.body = ONE_FACT
    got = FactExtractor(secure_front.url + CHAT_PATH, model="m", sleep=PAUSES, key_file=key_file(tmp_path)).extract(
        ["I live in York"]
    )
    assert got.facts == {1: ["The user lives in York."]}
    assert secure_front.seen and secure_front.seen[0].headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.parametrize("code", REDIRECT_CODES)
def test_a_downgrade_from_https_to_http_is_refused_on_every_path(
    secure_front: Origin, elsewhere: Origin, tmp_path: Path, code: int
) -> None:
    secure_front.status, secure_front.location = code, f"{elsewhere.url}/stolen"
    fact_extractor = FactExtractor(secure_front.url + CHAT_PATH, model="m", sleep=PAUSES, key_file=key_file(tmp_path))
    fact_extractor.probe()
    fact_extractor.extract(["I live in York"])
    model = ResolutionModel(secure_front.url + CHAT_PATH, "m", timeout=5.0, api_key=KEY)
    attempt(lambda: model("replace?"))
    assert elsewhere.seen == [], "the key left an https endpoint for a plain http one"
    assert secure_front.seen, "the secure endpoint was never reached, so nothing was proved"


# -- 5. a direct answer behaves as it did ------------------------------------------------------------------------


def test_a_direct_answer_is_used_and_the_key_reaches_the_configured_endpoint(front: Origin, tmp_path: Path) -> None:
    front.body = ONE_FACT
    got = extractor(front, tmp_path).extract(["I live in York"])
    assert got.facts == {1: ["The user lives in York."]} and not got.failed
    assert front.seen[-1].headers["authorization"] == f"Bearer {KEY}"
    assert extractor(front, tmp_path).probe().state == "up"


def test_a_direct_answer_reaches_the_truth_model(front: Origin) -> None:
    front.body = ONE_WORD
    model = ResolutionModel(front.url + CHAT_PATH, "m", timeout=5.0, api_key=KEY)
    assert model("replace?") == '{"1": "replace"}'
    assert front.seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert model.failures == 0


@pytest.mark.parametrize("status", [400, 401, 404, 429, 500, 503])
def test_a_direct_error_status_keeps_its_meaning(front: Origin, tmp_path: Path, status: int) -> None:
    """Only a redirect is refused: every other status reaches the caller's own error handling untouched."""
    front.status, front.body = status, "nope"
    got = extractor(front, tmp_path).extract(["I live in York"])
    assert got.failed and f"HTTP Error {status}" in got.failed[1]
    assert got.endpoint_down is (status == 503)
    model = ResolutionModel(front.url + CHAT_PATH, "m", timeout=5.0, api_key=KEY)
    error = attempt(lambda: model("replace?"))
    assert isinstance(error, urllib.error.HTTPError) and error.code == status


def test_without_a_key_a_redirect_is_still_refused(front: Origin, elsewhere: Origin) -> None:
    """An unauthenticated local endpoint gets the same rule: one policy is easier to state than two."""
    front.status, front.location = 302, f"{elsewhere.url}/elsewhere"
    got = FactExtractor(front.url + CHAT_PATH, model="m", sleep=PAUSES).extract(["I live in York"])
    assert elsewhere.seen == [] and got.failed


def test_an_injected_opener_is_still_the_one_that_is_called(tmp_path: Path) -> None:
    calls: list[str] = []

    def opener(request: Any, timeout: float | None = None) -> Any:
        calls.append(request.full_url)
        raise OSError("injected")

    FactExtractor("http://127.0.0.1:9" + CHAT_PATH, model="m", sleep=PAUSES, opener=opener).extract(["a"])
    model = ResolutionModel("http://127.0.0.1:9" + CHAT_PATH, api_key=KEY, opener=opener)
    assert attempt(lambda: model("replace?")) is not None
    assert calls and all(url.startswith("http://127.0.0.1:9") for url in calls)


# -- 6. the factories the product really uses ----------------------------------------------------------------------


@pytest.mark.parametrize("code", REDIRECT_CODES)
def test_the_endpoint_list_and_the_env_built_truth_model_refuse_redirects_too(
    front: Origin, elsewhere: Origin, tmp_path: Path, code: int
) -> None:
    """``SEVERIAN_FACTS_URLS`` members and ``ResolutionModel.from_env`` are built by the product, not by a test."""
    from severian.application.userfacts import fact_extractor_from_env

    front.status, front.location = code, f"{elsewhere.url}/stolen"
    members = [{"url": front.url + CHAT_PATH, "model": "m", "key_file": key_file(tmp_path)}]
    chain = fact_extractor_from_env({"SEVERIAN_FACTS_URLS": json.dumps(members), "SEVERIAN_FACTS_PROBE": "1"})
    chain.probe()
    chain.extract(["I live in York"])
    truth = ResolutionModel.from_env(
        {"SEVERIAN_TRUTH_RESOLUTION_URL": front.url + CHAT_PATH, "SEVERIAN_TRUTH_RESOLUTION_API_KEY": KEY}
    )
    assert truth is not None
    attempt(lambda: truth("replace?"))
    assert elsewhere.seen == [], "a model built from the environment sent its key to a second origin"
    assert front.seen and all(
        request.headers.get("authorization") == f"Bearer {KEY}" for request in front.seen
    ), "the key must still reach the endpoint it was configured for"


def test_a_member_that_redirects_fails_its_messages_and_the_list_does_not_move_on(
    front: Origin, elsewhere: Origin, tmp_path: Path
) -> None:
    """A refused redirect is a wrong address, not an outage: it does not heal, so it is not 'down' and not retried.

    This pins what the code does and what the README says, so a change to it is a decision and not an accident. The
    later member is never asked, and neither the key nor the payload goes anywhere but the endpoint it was set for.
    """
    from severian.application.userfacts import FactExtractorChain

    second = Origin(body=ONE_FACT)
    second.start()
    try:
        front.status, front.location = 302, f"{elsewhere.url}/stolen"
        chain = FactExtractorChain(
            [
                FactExtractor(front.url + CHAT_PATH, model="a", sleep=PAUSES, key_file=key_file(tmp_path)),
                FactExtractor(second.url + CHAT_PATH, model="b", sleep=PAUSES, key_file=key_file(tmp_path)),
            ]
        )
        got = chain.extract(["I live in York"])
        assert not got.facts and "redirect refused" in got.failed[1]
        assert not got.endpoint_down and not got.retryable
        assert second.seen == [] and elsewhere.seen == []
        assert KEY not in json.dumps(got.failed)
    finally:
        second.stop()


def test_the_sdk_client_does_not_follow_a_redirect_either(front: Origin, elsewhere: Origin) -> None:
    """The one other sender of a bearer key goes through httpx; its default is no redirects, pinned here."""
    from severian.sdk.client import _HTTPXTransport

    front.status, front.location = 302, f"{elsewhere.url}/stolen"
    transport = _HTTPXTransport(front.url, timeout=5.0)
    try:
        response = transport.request("GET", front.url + "/api/v1/x", headers={"Authorization": f"Bearer {KEY}"})
    finally:
        transport.close()
    assert response.status_code == 302
    assert elsewhere.seen == []


# -- 7. the shared opener -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("location", ["file:///etc/passwd", "ftp://127.0.0.1/x", "javascript:alert(1)", "http://[bad"])
@pytest.mark.parametrize("code", REDIRECT_CODES)
def test_a_refusal_never_reads_the_target_so_a_server_cannot_shape_the_error(
    front: Origin, code: int, location: str
) -> None:
    from severian.application.noredirect import REFUSED, open_without_redirects

    front.status, front.location = code, location
    request = urllib.request.Request(front.url + CHAT_PATH, headers={"Authorization": f"Bearer {KEY}"})
    error = attempt(lambda: open_without_redirects(request, timeout=5.0))
    assert isinstance(error, urllib.error.HTTPError) and error.code == code
    assert str(error) == f"HTTP Error {code}: {REFUSED}"
    assert location not in f"{error} {error!r} {error.url}"
    assert front.paths() == [CHAT_PATH]


def test_the_refusal_is_scoped_to_its_own_callers(front: Origin, elsewhere: Origin) -> None:
    """Nothing is installed process-wide: the standard ``urlopen`` still follows a redirect after the helper ran."""
    from severian.application.noredirect import open_without_redirects

    front.status, front.location = 302, f"{elsewhere.url}/landed"
    elsewhere.body = "landed"
    assert attempt(lambda: open_without_redirects(urllib.request.Request(front.url + "/a"), timeout=5.0)) is not None
    assert elsewhere.seen == []
    with urllib.request.urlopen(front.url + "/b", timeout=5.0) as response:  # noqa: S310 - a loopback fixture
        assert response.read() == b"landed"
    assert elsewhere.paths() == ["/landed"]


def test_a_plain_answer_comes_back_whole_through_the_shared_opener(front: Origin) -> None:
    from severian.application.noredirect import open_without_redirects

    front.body = '{"ok": true}'
    with open_without_redirects(urllib.request.Request(front.url + "/x"), timeout=5.0) as response:
        assert response.status == 200 and json.loads(response.read()) == {"ok": True}


def test_the_callers_timeout_is_the_one_the_shared_opener_uses(front: Origin) -> None:
    from severian.application.noredirect import open_without_redirects

    front.delay = 3.0
    started = time.monotonic()
    error = attempt(lambda: open_without_redirects(urllib.request.Request(front.url + "/slow"), timeout=0.2))
    assert error is not None, "the call waited for the slow answer instead of timing out"
    assert time.monotonic() - started < 2.0


# -- 8. no other module sends a key through the default opener -----------------------------------------------------


def test_no_module_sends_an_authorization_header_through_the_default_urlopen() -> None:
    """A tripwire for the next caller: a module that names ``Authorization`` must not also reach for ``urlopen``.

    It looks for the literal text ``urllib.request.urlopen``, so a module that does ``from urllib.request import
    urlopen`` would slip past it. That is a known limit, accepted so the check stays simple: it catches the pattern
    this code base uses, and the other tests above are what prove the three callers refuse.
    """
    source = Path(__file__).resolve().parents[2] / "src" / "severian"
    offenders = [
        str(path.relative_to(source))
        for path in sorted(source.rglob("*.py"))
        if "urllib.request.urlopen" in (text := path.read_text(encoding="utf-8")) and "Authorization" in text
    ]
    assert offenders == [], f"these modules send a key through the redirect-following opener: {offenders}"
