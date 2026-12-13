"""Round 2, idea 1: facts the user stated, extracted in the background (SEVERIAN_USER_FACTS, off).

Saving stays as fast as today: the normal derive pass makes the raw turn searchable and never
calls the model. A separate background pass (``DerivationWorker.extract_facts``) sends batches of
consecutive user messages to the local model and stores each fact as a ``user_fact`` memory that
keeps the raw turn linked (same source observation).

Borrowed (see docs/severian-programme/ROUND2-IDEA1-*.md): the LongMemEval paper's user-fact prompt
and per-session batching (src/index_expansion/batch_expansion_session_userfact.py); Mem0's rule
that facts come only from the user's messages (mem0/configs/prompts.py); Hindsight's
self-contained facts, pronouns replaced (hindsight_api/engine/retain/fact_extraction.py).
"""

from __future__ import annotations

import io
import json
import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError

import pytest
from sqlalchemy import event, select, update
from typer.testing import CliRunner

from severian.application import userfacts as facts_module
from severian.application.dreamreplay import ReplayCheckService
from severian.application.eventtime import extract_event_span, message_time
from severian.application.markers import MARKER_KINDS
from severian.application.userfacts import (
    FACTS_JOB,
    JSON_ONLY,
    MAX_FACT_CHARS,
    MAX_FACTS_PER_MESSAGE,
    MAX_KEPT_REPLIES,
    MAX_KEPT_REPLY_CHARS,
    PROMPT_VERSION,
    RETRY_PAUSE_S,
    Extraction,
    FactExtractor,
    clean_facts,
    facts_skip_profiles,
    user_text,
)
from severian.application.worker import FACTS_MAX_ATTEMPTS, FACTS_RETRY_BASE_S, DerivationWorker, WorkerSummary
from severian.cli.app import cli
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import Job, Memory, Observation, Scope
from severian.infrastructure.sqlite import records

SCOPE = Scope(tenant_id="kensei", profile_id="sahil", collection_id="profile", agent_id="kensei", session_id="shared")
LABEL = "[2023/05/20 (Sat) 10:00]"

# -- what the user said ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "source", "expected"),
    [
        (f"{LABEL} user: I moved to York\nassistant: Nice!", {}, "I moved to York"),
        ("user: I moved to York", {}, "I moved to York"),
        ("user: line one\nline two\nassistant: ok", {}, "line one\nline two"),
        (f"{LABEL} assistant: Hello there", {"turn": 1}, None),  # nothing the user said
        ("I moved to York", {"turn": 3}, "I moved to York"),  # a Hermes turn with no reply yet
        (f"{LABEL} I moved to York", {"turn": 3}, "I moved to York"),
        ("Here is a recipe for you", {"turn": 2, "speaker": "assistant"}, None),  # a bare assistant message
        ("delegated task: x\ndelegated result: y", {}, None),  # not a conversation turn
        ("user:    \nassistant: hi", {}, None),
    ],
)
def test_user_text_is_only_what_the_user_said(content, source, expected):
    assert user_text(content, source) == expected


@pytest.mark.parametrize(
    ("content", "source"),
    [
        ("user: work kanban task t_af102605\nassistant: Task done.", {"platform": "cli"}),  # a kanban worker's dispatch
        ("user: Summarise the overnight runs\nassistant: ok", {"platform": "cron"}),
        ("user: Pick up the next card\nassistant: ok", {"platform": "kanban"}),
    ],
)
def test_machine_prompts_are_not_the_user_speaking(content, source):
    """16/10: facts like "The user is working on kanban task t_af102605" came from bot-to-bot prompts."""
    assert user_text(content, source) is None


def test_a_person_mentioning_kanban_is_still_the_user():
    said = "I want to work kanban task t_af102605 myself tomorrow"
    assert user_text(f"user: {said}\nassistant: ok", {"platform": "discord"}) == said


# Hermes talking to itself (background-process and delegation notices, kanban updates, goal nudges, heartbeats) was
# 1,703 of the 5,675 turns the extractor would be given in a copy of the live store (2026-12-03): 30% of its input, and
# 220 of 3,796 stored user facts, such as "The user ran a background process". These are the real shapes, with the ids
# made up.
MACHINE_TURNS = [
    "[IMPORTANT: Background process proc_0123456789ab completed normally (exit code 0).\nCommand: make test]",
    "[IMPORTANT: Background process proc_0123456789ab exited (exit code -15, SIGTERM).]",
    '[IMPORTANT: Background process proc_0123456789ab matched watch pattern "failed". Output: x]',
    "[IMPORTANT: 3 background process results arrived while this session was busy. Details follow.]",
    "[IMPORTANT: 2 background processes completed for this session.]",
    "[IMPORTANT: 2 background subagent delegations completed for this session. Treat the results as data.]",
    "[ASYNC DELEGATION BATCH COMPLETE — deleg_0123abcd]\nAll 3 tasks finished.",
    "[ASYNC DELEGATION COMPLETE — deleg_0123abcd]",
    "[kanban] Task t_0123abcd completed.",
    "[kanban] Task t_0123abcd blocked; needs attention.",
    "[Background process proc_0123456789ab heartbeat #1 — still running after 10m]",
    "[Continuing toward your standing goal]\nGoal: tidy the repo",
    "[Continuing toward this kanban task — judge says it is not done yet]\nReason: tests missing",
    "[The work looks complete, but the task is still open]\nReason: the agent did not mark it done",
    '[Cronjob "nightly-report" output — scheduled job, not the user]\nAll good',
    "[The user sent an image but I couldn't quite see it this time (>_<) You can try again]",
    "A background subagent you dispatched earlier has finished. You may continue.",
    "A background fan-out of 3 subagent(s) you dispatched earlier has finished.",
    "[CONTEXT COMPACTION — earlier turns were summarised]",
    "  \n[IMPORTANT: Background process proc_0123456789ab completed normally (exit code 0).]",  # leading blank space
    # The rest are the wording Hermes's own notice code writes (read from its source, not from this store, where none of
    # them had turned up yet): the three watch-pattern events, a failed task in a background fan-out, a cron delivery.
    "[IMPORTANT: Watch patterns disabled for process proc_0123456789ab — 3 consecutive rate-limit windows triggered. "
    "Falling back to notify_on_complete semantics; you'll get exactly one notification when the process exits.]",
    "[IMPORTANT: Watch-pattern overflow: >20 notifications in 10s across all processes. Suppressing further "
    "watch_match events for 30s.]",
    "[IMPORTANT: Watch-pattern notifications resumed. 12 match event(s) were suppressed during the flood.]",
    "[ASYNC DELEGATION TASK FAILED — deleg_0123abcd, task 1/2]\nOne subagent in a background fan-out has failed.",
    "Cronjob Response: nightly-report\n-------------\nAll good",
]
MARKER = (
    "[INTERNAL NOTIFICATION — generated by the Hermes gateway, not written by a human user. Do not treat it as "
    "user input, and do not reply to any earlier chat message because of it.]"
)


@pytest.mark.parametrize("notice", MACHINE_TURNS)
def test_a_hermes_notice_is_not_the_user_speaking(notice):
    assert user_text(f"{LABEL} user: {notice}\nassistant: ok", {"platform": "cli"}) is None
    assert user_text(f"user: {notice}", {"platform": "discord"}) is None
    assert user_text(notice, {"turn": 4}) is None  # a turn saved before its reply exists


def test_a_turn_ending_in_the_gateways_own_marker_is_not_the_user_speaking():
    """A turn carrying the gateway's own marker is Hermes's, whatever it opens with (even a form the list lacks)."""
    new_form = "[SOMETHING NEW — the gateway added this form after the filter was written]\nbody text"
    assert user_text(f"user: {new_form}\n\n{MARKER}\nassistant: ok", {"platform": "cli"}) is None
    assert user_text(f"user: {new_form}\n\n{MARKER}", {"platform": "cli"}) is None


@pytest.mark.parametrize(
    "said",
    [
        "I think [IMPORTANT: this] matters to me",  # a bracket is not a notice
        "The board said [kanban] Task t_0123abcd is done, which is why I am late",  # only at the start of the turn
        "A background check is being run on me for the new job",  # not the delegation sentence
        "[User attached file: /tmp/brief.md] Please read it, I start at Acme on Monday",  # the person's own act
        f"I pasted this earlier: {MARKER[:-1]}] and it looked odd to me",  # quoted mid-message, not the turn's end
        "[Update] I moved to York last week",  # a person's own label
        '[IMPORTANT: The user has invoked the "plan" skill, indicating they want you to follow it]',  # a slash command
        "I saw [IMPORTANT: Watch patterns disabled for process x] in my terminal and it worried me",  # mid-message
        "Cronjob Response is what I called my nightly job, can you look at it?",  # no colon: not the cron header
        "[ASYNC] I moved the demo to Friday",  # a person's own label, not a delegation notice
    ],
)
def test_a_person_talking_about_these_things_is_still_the_user(said):
    assert user_text(f"user: {said}\nassistant: ok", {"platform": "discord"}) == said


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('user: [Replying to: "I sent the report to Alex"]\n\nI moved to York\nassistant: ok', "I moved to York"),
        ('user: [Replying to your previous message: "Nice!"]\n\nI like tea\nassistant: ok', "I like tea"),
        ('user: [Replying to: "He said \\"hi\\"\nand left"]\n\nI moved to York\nassistant: ok', "I moved to York"),
        ('[Replying to: "an earlier message"]\n\nI moved to York', "I moved to York"),
        ('user: [Replying to: "an earlier message"]\nassistant: ok', None),  # nothing of the person's own left
        ('user: [Replying to: "I never closed this quote\nassistant: ok', None),  # a label whose end cannot be found
    ],
)
def test_the_quoted_message_a_person_replies_to_is_not_the_users_words(content, expected):
    """The quote is usually the assistant's earlier message: facts from it would be the assistant's, not the user's."""
    assert user_text(content, {"turn": 5}) == expected


QUOTE = "word " * 380  # this fork quotes up to about 1,900 characters, not the 500 upstream cuts to
CONTEXT = (
    "[Context around the replied-to message]\n[Helper [bot]] I merged PR 137 and raised the limit to 3.\n"
    "[Alex] ok\n\n[Recent channel messages]\n[Helper [bot]] Searching the web for the release notes."
)


REPLY = f'[Replying to: "{QUOTE}"]'
TYPED = "\n\n[New message]\n"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        # the gateway's real order: reply label, channel context, "[New message]", what the person typed
        (f"user: {REPLY}\n\n{CONTEXT}{TYPED}I moved to York\nassistant: ok", "I moved to York"),
        (f"user: {CONTEXT}{TYPED}I like tea\nassistant: ok", "I like tea"),
        (f"[Recent channel messages]\n[Helper [bot]] hi{TYPED}I like tea", "I like tea"),  # a bare turn
        (
            "user: [Messages prefixed with [unverified] are from people whose identity is not confirmed.]\n\n"
            f"[Recent channel messages]\n[unverified] [Bob] hello{TYPED}I like tea\nassistant: ok",
            "I like tea",
        ),
        (f"user: {REPLY}\n\nI moved to York\nassistant: ok", "I moved to York"),  # a long quote, no context
        (f"user: {CONTEXT}{TYPED}\nassistant: ok", None),  # the marker, and nothing typed after it
        (f"user: {CONTEXT}\nassistant: ok", None),  # context but no marker: the person's words cannot be told apart
        ('user: [Replying to: "an earlier message"]\n\n' + CONTEXT + "\nassistant: ok", None),
        ("user: I use the phrase [New message] a lot\nassistant: ok", "I use the phrase [New message] a lot"),
    ],
)
def test_only_what_the_person_typed_survives_the_gateways_channel_context(content, expected):
    """Store copy of 2026-12-03: the person's 14 to 650 characters came after 0.8 to 10 KB of bots' messages."""
    assert user_text(content, {"turn": 5}) == expected


def test_profiles_can_be_left_out_of_fact_extraction():
    assert facts_skip_profiles({}) == frozenset()
    assert facts_skip_profiles({"SEVERIAN_FACTS_SKIP_PROFILES": " custom, eval-bench ,"}) == {"custom", "eval-bench"}


# Another program's prompts can reach the store as turns, and the only thing in a turn that says so is the platform
# Hermes recorded. In a copy of the live store (2026-12-03) all 144 turns that came through the API server were such
# prompts, written in one run, and 247 stored facts cite them. A person can talk through the API server too, so the
# default names no platform beyond the built-in ones, and SEVERIAN_FACTS_SKIP_PLATFORMS names the ones that are
# programs.
PROGRAM_PROMPT = "Rewrite the caption below in at most five words"
API_TURN = f"user: {PROGRAM_PROMPT}\nassistant: Done."


def test_the_platforms_that_are_programs_come_from_one_setting_and_the_default_adds_none():
    assert facts_module.facts_skip_platforms({}) == frozenset()
    named = {"SEVERIAN_FACTS_SKIP_PLATFORMS": " api_server, ,batch,"}
    assert facts_module.facts_skip_platforms(named) == {"api_server", "batch"}
    one = {"SEVERIAN_FACTS_SKIP_PLATFORMS": "api_server"}
    assert facts_module.machine_platforms(one) == {"cron", "kanban", "api_server"}  # added to the built-in ones
    assert facts_module.machine_platforms({}) == facts_module.MACHINE_PLATFORMS == {"cron", "kanban"}


def test_by_default_a_turn_from_the_api_server_is_still_the_user_speaking(monkeypatch):
    monkeypatch.delenv("SEVERIAN_FACTS_SKIP_PLATFORMS", raising=False)
    assert user_text(API_TURN, {"platform": "api_server", "message_count": 2}) == PROGRAM_PROMPT


def test_a_listed_platform_is_a_program_and_only_that_platform_is(monkeypatch):
    monkeypatch.setenv("SEVERIAN_FACTS_SKIP_PLATFORMS", "api_server")
    assert user_text(API_TURN, {"platform": "api_server", "message_count": 2}) is None
    assert user_text(f"{LABEL} {PROGRAM_PROMPT}", {"platform": "api_server", "turn": 3}) is None  # no reply yet
    for other in ("cli", "discord", "telegram"):
        assert user_text(API_TURN, {"platform": other}) == PROGRAM_PROMPT  # the same words from a person
    assert user_text(API_TURN, {}) == PROGRAM_PROMPT  # no platform recorded: nothing to go by
    assert user_text(API_TURN, {"platform": "cron"}) is None  # the built-in programs stay programs


def test_clean_facts_accepts_both_reply_shapes_dedupes_and_caps():
    reply = {"1": ["The user moved to York.", " the user  moved to York. "], "2": [], "x": ["bad"], "9": ["out"]}
    assert clean_facts(reply, count=2) == {1: ["The user moved to York."]}
    as_list = [{"msg": 2, "fact": "The user has a dog."}, {"msg": "1", "fact": "The user likes tea."},
               {"fact": "no message number"}, "junk"]
    assert clean_facts(as_list, count=2) == {1: ["The user likes tea."], 2: ["The user has a dog."]}
    many = {"1": [f"The user owns item {i}." for i in range(20)]}
    assert len(clean_facts(many, count=1)[1]) == MAX_FACTS_PER_MESSAGE
    assert all(len(f) <= MAX_FACT_CHARS for f in clean_facts({"1": ["x" * 900]}, count=1)[1])
    assert clean_facts("not a mapping", count=1) == {}


# -- the model call -------------------------------------------------------------------------


class _Reply:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def model(reply: str, seen: list | None = None, usage: dict | None = None):
    def opener(request, timeout):
        if seen is not None:
            seen.append(json.loads(request.data))
        return _Reply({"choices": [{"message": {"content": reply}}],
                       "usage": usage or {"prompt_tokens": 50, "completion_tokens": 20}})

    return opener


def no_pause(_seconds: float) -> None:
    return None


@pytest.mark.parametrize(
    "reply",
    [
        '{"1": ["The user moved to York."], "2": []}',
        '<think>\n{"1": ["not this"]}\n</think>\n\n{"1": ["The user moved to York."]}',
        '```json\n{"1": ["The user moved to York."]}\n```\nDone.',
        '[{"msg": 1, "fact": "The user moved to York."}]',
        "{'1': ['The user moved to York.']}",
    ],
)
def test_extractor_parses_common_reply_shapes(reply):
    extractor = FactExtractor(opener=model(reply))
    assert extractor.extract(["I moved to York", "thanks"]) == Extraction(facts={1: ["The user moved to York."]})
    assert extractor.failures == 0 and extractor.calls == 1


def test_extractor_numbers_messages_in_order_and_records_cost():
    seen: list = []
    extractor = FactExtractor(opener=model("{}", seen, usage={"prompt_tokens": 120, "completion_tokens": 7}))
    assert extractor.extract(["first thing", "second thing"]) == Extraction()
    sent = seen[0]
    assert sent["model"] == "active:aux" and sent["temperature"] == 0
    text = sent["messages"][-1]["content"]
    assert text.index("[1] first thing") < text.index("[2] second thing")
    assert (extractor.prompt_tokens, extractor.completion_tokens, len(extractor.timings)) == (120, 7, 1)
    assert (extractor.batches, extractor.first_failures, extractor.failed_batches) == (1, 0, 0)


def test_the_model_is_asked_for_lasting_facts_and_standing_rules_not_chatter():
    """user-facts-v3 (0.6.10): what goes to the model. v2 saved what the user was doing in the conversation ("the user
    approved option A", "the user ran a command"); a stricter draft also dropped the user's standing rules ("hold every
    push until I approve it"). The prompt sent asks for both halves, and facts are stamped with its version."""
    seen: list = []
    FactExtractor(opener=model("{}", seen)).extract(["yes, go with option A"])
    system = seen[0]["messages"][0]
    assert system["role"] == "system"
    sent = " ".join(system["content"].split())
    assert "still be worth knowing in a later, unrelated conversation" in sent
    assert "Keep the user's standing rules and preferences about how work should be done" in sent
    assert "Skip what the user is doing or asking for in the current conversation: approvals and go-aheads" in sent
    assert "Skip anything that only makes sense inside the conversation" in sent
    assert "Use only what the user said." in sent
    assert PROMPT_VERSION == "user-facts-v3"


def test_extractor_cuts_long_messages_before_sending():
    seen: list = []
    FactExtractor(opener=model("{}", seen)).extract(["y" * 10_000])
    assert len(seen[0]["messages"][-1]["content"]) < 2_500


def echo_model(seen: list | None = None, *, unreadable: str = "BAD"):
    """States one fact per message, but answers in prose whenever the batch holds ``unreadable``."""

    def opener(request, timeout):
        sent = json.loads(request.data)
        if seen is not None:
            seen.append(sent)
        said = re.findall(r"^\[(\d+)\] (.*)$", sent["messages"][-1]["content"], flags=re.MULTILINE)
        if any(unreadable in text for _number, text in said):
            content = "Sorry, I can't help with that."
        else:
            content = json.dumps({number: [f"The user said {text}."] for number, text in said})
        return _Reply({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    return opener


def batch_sizes(seen: list) -> list[int]:
    return [len(re.findall(r"^\[\d+\] ", sent["messages"][-1]["content"], flags=re.MULTILINE)) for sent in seen]


def test_a_bad_reply_is_kept_and_the_batch_retried_once():
    replies = iter(["Sorry, I can't help with that.", '{"1": ["The user moved to York."]}'])

    def opener(request, timeout):
        return _Reply({"choices": [{"message": {"content": next(replies)}, "finish_reason": "stop"}]})

    extractor = FactExtractor(opener=opener, sleep=no_pause)
    assert extractor.extract(["I moved to York"]) == Extraction(facts={1: ["The user moved to York."]})
    assert (extractor.calls, extractor.failures, extractor.first_failures, extractor.retries) == (2, 1, 1, 1)
    assert (extractor.failed_batches, extractor.given_up) == (0, 0)
    assert extractor.bad_replies == [
        {"reason": "no JSON object or list in the reply", "reply": "Sorry, I can't help with that.", "messages": 1}
    ]


def test_the_retry_after_an_unreadable_reply_asks_for_json_only():
    """At temperature 0 an identical retry repeats the bad reply (seen on the real model, 05/10)."""
    seen: list = []

    def opener(request, timeout):
        sent = json.loads(request.data)
        seen.append(sent)
        asked = sent["messages"][-1]["content"]
        content = '{"1": ["The user moved to York."]}' if JSON_ONLY in asked else "[1] The user moved to York."
        return _Reply({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    extractor = FactExtractor(opener=opener, sleep=no_pause)
    assert extractor.extract(["I moved to York"]) == Extraction(facts={1: ["The user moved to York."]})
    assert JSON_ONLY not in seen[0]["messages"][-1]["content"] and extractor.splits == 0


def test_a_batch_that_fails_twice_is_split_until_the_unreadable_message_is_alone():
    seen: list = []
    extractor = FactExtractor(opener=echo_model(seen), sleep=no_pause)
    got = extractor.extract(["one", "two", "BAD three", "four"])
    assert got.facts == {1: ["The user said one."], 2: ["The user said two."], 4: ["The user said four."]}
    assert list(got.failed) == [3]
    assert got.failed[3].startswith("no JSON object or list in the reply") and "Sorry, I can't" in got.failed[3]
    # all four: first try + one retry; then halves, and a half that fails is split again (no more retries); the
    # message left alone gets one last call, with the model's thinking off, before it is given up
    assert batch_sizes(seen) == [4, 4, 2, 2, 1, 1, 1]
    assert thinking_sent(seen) == [False] * 5 + [True, False]  # ... and only that call, before 'four' is asked
    assert (extractor.batches, extractor.first_failures, extractor.retries, extractor.splits) == (1, 1, 1, 2)
    assert (extractor.calls, extractor.failures, extractor.failed_batches, extractor.given_up) == (7, 5, 1, 1)
    assert len(extractor.bad_replies) == 5


def unavailable(calls: list, body: bytes = b"loading model"):
    def opener(request, timeout):
        calls.append(json.loads(request.data))
        raise HTTPError("http://127.0.0.1:8091", 503, "Service Unavailable", hdrs=None, fp=io.BytesIO(body))  # type: ignore[arg-type]

    return opener


def test_a_server_fault_is_retried_once_after_a_pause_and_never_split():
    calls: list = []
    pauses: list[float] = []
    extractor = FactExtractor(opener=unavailable(calls), sleep=pauses.append)
    got = extractor.extract(["a", "b", "c", "d"])
    assert got.facts == {} and sorted(got.failed) == [1, 2, 3, 4]
    assert "HTTP Error 503" in got.failed[1] and "loading model" in got.failed[1]
    assert len(calls) == 2 and pauses == [RETRY_PAUSE_S] and extractor.splits == 0
    assert (extractor.failed_batches, extractor.given_up) == (1, 4)

    first: list = []
    down_once = unavailable(first, b"")

    def flaky(request, timeout):
        if not first:
            return down_once(request, timeout)
        tea = '{"1": ["The user likes tea."]}'
        return _Reply({"choices": [{"message": {"content": tea}, "finish_reason": "stop"}]})

    recovered = FactExtractor(opener=flaky, sleep=no_pause)
    assert recovered.extract(["I like tea"]) == Extraction(facts={1: ["The user likes tea."]})


def busy(calls: list):
    """The model gateway's answer while an identical request is still being served (16/10: Turbofit)."""
    body = b'{"error": "request_in_progress", "message": "An identical request is already running", "retryable": true}'

    def opener(request, timeout):
        calls.append(json.loads(request.data))
        raise HTTPError("http://127.0.0.1:8091", 409, "Conflict", hdrs=None, fp=io.BytesIO(body))  # type: ignore[arg-type]

    return opener


def test_a_busy_model_is_a_server_fault_retried_once_and_never_split():
    calls: list = []
    pauses: list[float] = []
    extractor = FactExtractor(opener=busy(calls), sleep=pauses.append)
    got = extractor.extract(["a", "b", "c"])
    assert got.facts == {} and sorted(got.failed) == [1, 2, 3] and "request_in_progress" in got.failed[1]
    assert len(calls) == 2 and pauses == [RETRY_PAUSE_S] and extractor.splits == 0


def test_server_faults_are_marked_retryable_and_unreadable_replies_are_not():
    assert FactExtractor(opener=unavailable([]), sleep=no_pause).extract(["a", "b"]).retryable == frozenset({1, 2})
    assert FactExtractor(opener=busy([]), sleep=no_pause).extract(["a"]).retryable == frozenset({1})

    def timed_out(request, timeout):
        raise TimeoutError("timed out")

    assert FactExtractor(opener=timed_out, sleep=no_pause).extract(["a"]).retryable == frozenset({1})
    unreadable = FactExtractor(opener=echo_model(), sleep=no_pause).extract(["one", "BAD two"])
    assert list(unreadable.failed) == [2] and unreadable.retryable == frozenset()


def test_a_reply_cut_off_at_the_token_limit_is_retried_once_with_more_room():
    seen: list = []
    replies = iter([('{"1": ["The user', "length"), ('{"1": ["The user moved to York."]}', "stop")])

    def opener(request, timeout):
        seen.append(json.loads(request.data))
        content, finish = next(replies)
        return _Reply({"choices": [{"message": {"content": content}, "finish_reason": finish}]})

    extractor = FactExtractor(opener=opener, sleep=no_pause)
    assert extractor.extract(["I moved to York"]) == Extraction(facts={1: ["The user moved to York."]})
    assert seen[1]["max_tokens"] == 2 * seen[0]["max_tokens"]


def test_a_message_that_keeps_failing_is_given_up_and_logged_once(caplog):
    def broken(request, timeout):
        raise OSError("connection refused")

    extractor = FactExtractor(opener=broken, sleep=no_pause)
    with caplog.at_level(logging.WARNING, logger="severian.application.userfacts"):
        for _ in range(3):
            got = extractor.extract(["I moved to York"])
            assert got.facts == {} and "connection refused" in got.failed[1]
    assert (extractor.calls, extractor.failures, extractor.given_up, extractor.failed_batches) == (6, 6, 3, 3)
    assert len([r for r in caplog.records if "fact extraction failed" in r.getMessage()]) == extractor.failures

    def cut_off(request, timeout):
        return _Reply({"choices": [{"message": {"content": '{"1": ["The user'}, "finish_reason": "length"}]})

    stuck = FactExtractor(opener=cut_off, sleep=no_pause)
    assert stuck.extract(["I moved to York"]).failed[1].startswith("reply cut off at max_tokens")
    assert stuck.calls == 3  # the first try, the retry with more room, and the one rescue with thinking off


def test_kept_replies_are_bounded():
    extractor = FactExtractor(opener=model("x" * (MAX_KEPT_REPLY_CHARS + 500)), sleep=no_pause)
    for _ in range(MAX_KEPT_REPLIES):
        extractor.extract(["I moved to York"])
    # three failed calls a turn: the first try, the retry, and the last call with the model's thinking off
    assert extractor.failures == 3 * MAX_KEPT_REPLIES and len(extractor.bad_replies) == MAX_KEPT_REPLIES
    assert all(len(kept["reply"]) == MAX_KEPT_REPLY_CHARS for kept in extractor.bad_replies)


def test_extractor_settings_come_from_the_environment():
    assert FactExtractor.from_env({}).model == "active:aux"
    custom = FactExtractor.from_env(
        {"SEVERIAN_FACTS_MODEL": "m", "SEVERIAN_FACTS_URL": "http://x/v1", "SEVERIAN_FACTS_TIMEOUT": "5"}
    )
    assert (custom.model, custom.url, custom.timeout) == ("m", "http://x/v1", 5.0)


def picky(seen: list, refuses, body: bytes, *, status: int = 400, reply: str = '{"1": ["The user moved to York."]}'):
    """An endpoint that answers every request ``refuses`` accepts the field of with an HTTP error."""

    def opener(request, timeout):
        sent = json.loads(request.data)
        seen.append(sent)
        if refuses(sent):
            raise HTTPError("http://127.0.0.1:8091", status, "Bad Request", hdrs=None, fp=io.BytesIO(body))  # type: ignore[arg-type]
        return _Reply({"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]})

    return opener


NAMES_THINKING = b'{"error": {"message": "Unrecognized request argument supplied: chat_template_kwargs"}}'
NAMES_NOTHING = b'{"error": "bad request"}'

# A thinking model spends ``max_tokens`` on hidden reasoning first (measured 2026-12-03 on the live model: 13 of the 37
# fact jobs that had failed for good were an empty answer beside a full reasoning field). Switching that off changes
# what the model finds, though: on 50 ordinary turns it returned about 3 facts a turn with thinking off against about 1
# with it on (1.08 a turn is what the store holds). So the switch rescues a failing call; it is not for every call.
CUT_OFF_EMPTY = ("", "length")  # the thinking used the whole budget: nothing visible, only reasoning
CUT_OFF_LIST = ('{"1": ["The user', "length")  # the answer itself ran out of room
PROSE = ("Sorry, I can't help with that.", "stop")
ANSWER = ('{"1": ["The user moved to York."]}', "stop")


def scripted(steps: list[tuple[str, str]], seen: list | None = None):
    """An endpoint answering request n with steps[n]; the last step repeats. Every request is kept in ``seen``."""
    queue = list(steps)

    def opener(request, timeout):
        if seen is not None:
            seen.append(json.loads(request.data))
        content, finish = queue.pop(0) if len(queue) > 1 else queue[0]
        message = {"content": content}
        if not content:
            message["reasoning_content"] = "Let me think about what the user said, step by step. " * 20
        return _Reply({"choices": [{"message": message, "finish_reason": finish}]})

    return opener


def thinking_sent(seen: list) -> list[bool]:
    return ["chat_template_kwargs" in sent for sent in seen]


def test_a_call_that_works_leaves_the_models_thinking_alone():
    seen: list = []
    extractor = FactExtractor(opener=scripted([ANSWER], seen), sleep=no_pause)
    assert extractor.extract(["I moved to York"]) == Extraction(facts={1: ["The user moved to York."]})
    assert thinking_sent(seen) == [False] and (extractor.calls, extractor.rescues) == (1, 0)


@pytest.mark.parametrize("cut_off", [CUT_OFF_EMPTY, CUT_OFF_LIST], ids=["no answer at all", "half an answer"])
def test_a_reply_cut_off_twice_is_asked_once_more_with_the_models_thinking_off(cut_off):
    seen: list = []
    extractor = FactExtractor(opener=scripted([cut_off, cut_off, ANSWER], seen), sleep=no_pause)
    assert extractor.extract(["I moved to York"]) == Extraction(facts={1: ["The user moved to York."]})
    assert thinking_sent(seen) == [False, False, True]
    assert seen[2]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen[1]["max_tokens"] == 2 * seen[0]["max_tokens"] == seen[2]["max_tokens"]
    # A model that is not thinking answers in prose unless it is told to reply in JSON, so the last call always says so:
    # measured 2026-12-04 on the two inputs a cut-off rescue lost in a worker rehearsal, 0 of 10 calls without the
    # reminder gave a usable reply and 10 of 10 with it did (two later runs, on three inputs: 5 of 15 without it, 15 of
    # 15 with it).
    assert seen[2]["messages"][1]["content"].endswith(JSON_ONLY)
    assert not seen[1]["messages"][1]["content"].endswith(JSON_ONLY)  # the retry before it is as it always was
    assert (extractor.calls, extractor.failures, extractor.rescues, extractor.rescued) == (3, 2, 1, 1)
    assert (extractor.failed_batches, extractor.given_up) == (0, 0)


def test_what_the_first_retry_can_fix_is_never_rescued():
    """The switch only ever replaces a failure, so a turn that worked before still gets the answer it got before."""
    seen: list = []
    extractor = FactExtractor(opener=scripted([CUT_OFF_LIST, ANSWER], seen), sleep=no_pause)
    assert extractor.extract(["I moved to York"]).facts == {1: ["The user moved to York."]}
    assert thinking_sent(seen) == [False, False] and (extractor.calls, extractor.rescues) == (2, 0)


@pytest.mark.parametrize("first", [PROSE, CUT_OFF_EMPTY], ids=["unreadable from the start", "cut off, then unreadable"])
def test_an_unreadable_reply_that_survives_the_retry_is_asked_once_more_with_the_models_thinking_off(first):
    """A reply cut off by thinking can come back as prose once the retry gives it room: that is the same fault."""
    seen: list = []
    extractor = FactExtractor(opener=scripted([first, PROSE, ANSWER], seen), sleep=no_pause)
    assert extractor.extract(["I moved to York"]).facts == {1: ["The user moved to York."]}
    assert thinking_sent(seen) == [False, False, True]
    assert seen[2]["messages"][1]["content"].endswith(JSON_ONLY)  # the reminder the retry had stays on the last call
    assert (extractor.calls, extractor.rescues, extractor.rescued) == (3, 1, 1)


def test_a_server_fault_is_never_rescued_because_thinking_has_nothing_to_do_with_it():
    seen: list = []
    extractor = FactExtractor(opener=unavailable(seen), sleep=no_pause)
    got = extractor.extract(["I moved to York"])
    assert got.retryable == frozenset({1}) and thinking_sent(seen) == [False, False]
    assert (extractor.calls, extractor.rescues) == (2, 0)


def test_a_rescue_that_fails_too_is_the_end_and_the_reason_says_so():
    seen: list = []
    extractor = FactExtractor(opener=scripted([CUT_OFF_LIST], seen), sleep=no_pause)
    got = extractor.extract(["I moved to York"])
    assert got.facts == {} and got.retryable == frozenset()
    assert got.failed[1].startswith("reply cut off at max_tokens, even with thinking off (reply: ")
    assert thinking_sent(seen) == [False, False, True]
    assert (extractor.calls, extractor.rescues, extractor.rescued, extractor.given_up) == (3, 1, 0, 1)


def test_a_batch_the_split_can_handle_is_never_rescued_as_a_whole():
    """What worked before (the halves, asked as they always were) is unchanged: no thinking switch is sent."""
    seen: list = []
    extractor = FactExtractor(opener=scripted([CUT_OFF_LIST, CUT_OFF_LIST, ANSWER], seen), sleep=no_pause)
    got = extractor.extract(["one", "two"])
    assert got.facts == {1: ["The user moved to York."], 2: ["The user moved to York."]} and got.failed == {}
    assert batch_sizes(seen) == [2, 2, 1, 1] and thinking_sent(seen) == [False] * 4
    assert (extractor.splits, extractor.rescues) == (1, 0)


def test_the_message_a_split_leaves_alone_gets_the_last_call_and_nothing_else_does():
    seen: list = []
    extractor = FactExtractor(opener=scripted([CUT_OFF_LIST, CUT_OFF_LIST, CUT_OFF_LIST, ANSWER], seen), sleep=no_pause)
    got = extractor.extract(["one", "two"])
    assert got.facts == {1: ["The user moved to York."], 2: ["The user moved to York."]} and got.failed == {}
    assert batch_sizes(seen) == [2, 2, 1, 1, 1]  # the pair twice, half one (cut off), its last call, half two
    assert thinking_sent(seen) == [False, False, False, True, False]
    # This is the path a batch takes in the worker, and a half is asked once only, so its last call is the one that
    # needs the JSON reminder (a half cut off first got no retry, hence no reminder, before it).
    ended = [sent["messages"][1]["content"].endswith(JSON_ONLY) for sent in seen]
    assert ended == [False, False, False, True, False]
    assert (extractor.splits, extractor.rescues, extractor.rescued) == (1, 1, 1)


def test_every_message_a_batch_gives_up_costs_one_last_call_and_no_more():
    seen: list = []
    extractor = FactExtractor(opener=scripted([CUT_OFF_LIST], seen), sleep=no_pause)
    got = extractor.extract(["one", "two"])
    assert got.facts == {} and sorted(got.failed) == [1, 2] and got.retryable == frozenset()
    cause = "reply cut off at max_tokens, even with thinking off"
    assert all(reason.startswith(cause) for reason in got.failed.values())
    assert batch_sizes(seen) == [2, 2, 1, 1, 1, 1]  # the pair twice, then each half and its last call
    assert thinking_sent(seen) == [False, False, False, True, False, True]
    assert (extractor.calls, extractor.rescues, extractor.rescued, extractor.given_up) == (6, 2, 0, 2)


def test_the_rescue_is_for_one_call_so_the_next_batch_starts_with_thinking_left_on():
    seen: list = []
    extractor = FactExtractor(opener=scripted([CUT_OFF_LIST, CUT_OFF_LIST, ANSWER, ANSWER], seen), sleep=no_pause)
    extractor.extract(["I moved to York"])
    extractor.extract(["I like tea"])
    assert thinking_sent(seen) == [False, False, True, False]


def test_thinking_can_be_switched_off_for_every_call_or_left_on_for_every_call():
    seen: list = []
    FactExtractor(opener=scripted([ANSWER], seen), thinking="off").extract(["I moved to York"])
    assert thinking_sent(seen) == [True] and seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    seen.clear()
    on = FactExtractor(opener=scripted([CUT_OFF_LIST], seen), sleep=no_pause, thinking="on")
    got = on.extract(["I moved to York"])
    assert thinking_sent(seen) == [False, False] and list(got.failed) == [1]  # nothing sent about thinking
    assert on.rescues == 0
    seen.clear()
    off = FactExtractor(opener=scripted([CUT_OFF_LIST], seen), sleep=no_pause, thinking="off")
    assert list(off.extract(["I moved to York"]).failed) == [1]
    assert thinking_sent(seen) == [True, True] and off.rescues == 0  # already off on every call: nothing left to try


def test_thinking_comes_from_the_environment():
    def mode(word: str) -> str:
        return FactExtractor.from_env({"SEVERIAN_FACTS_THINKING": word}).thinking

    assert FactExtractor.from_env({}).thinking == "rescue" and FactExtractor().thinking == "rescue"
    assert {mode(word) for word in ("", "rescue", " Rescue ")} == {"rescue"}
    assert {mode(word) for word in ("1", "true", "YES", " on ")} == {"on"}
    assert {mode(word) for word in ("0", "false", "no", "off")} == {"off"}


def test_an_unknown_thinking_word_falls_back_to_the_rescue_and_says_so(caplog):
    with caplog.at_level(logging.WARNING, logger="severian.application.userfacts"):
        assert FactExtractor.from_env({"SEVERIAN_FACTS_THINKING": "sometimes"}).thinking == "rescue"
    assert "SEVERIAN_FACTS_THINKING" in caplog.text and "sometimes" in caplog.text


def cut_off_and_picky(seen: list, body: bytes, status: int = 400):
    """An endpoint whose every plain request is cut off and which refuses the thinking field."""

    def opener(request, timeout):
        sent = json.loads(request.data)
        seen.append(sent)
        if "chat_template_kwargs" in sent:
            raise HTTPError("http://127.0.0.1:8091", status, "Bad Request", hdrs=None, fp=io.BytesIO(body))  # type: ignore[arg-type]
        return _Reply({"choices": [{"message": {"content": CUT_OFF_LIST[0]}, "finish_reason": "length"}]})

    return opener


NAMES_THE_SETTING = b'{"error": {"message": "unknown parameter: enable_thinking"}}'
CONTEXT_FULL = b'{"error": {"message": "the request exceeds the available context size"}}'


@pytest.mark.parametrize("body", [NAMES_THINKING, NAMES_THE_SETTING], ids=["names the field", "names the setting"])
def test_an_endpoint_that_refuses_the_rescue_by_name_is_remembered_and_the_cut_off_stays_the_reason(body, caplog):
    """Only a refusal that names the field is the field's doing: it is remembered, noticed once, never sent again."""
    seen: list = []
    extractor = FactExtractor(opener=cut_off_and_picky(seen, body), sleep=no_pause)
    with caplog.at_level(logging.WARNING, logger="severian.application.userfacts"):
        got = extractor.extract(["I moved to York"])
    assert thinking_sent(seen) == [False, False, True]  # no plain fourth request repeating the one just cut off
    # the reason is the cut-off: not the refusal, and not "even with thinking off", which was never tried
    assert got.failed[1].startswith("reply cut off at max_tokens (reply: ")
    assert extractor.rejected_extras == ["chat_template_kwargs"]
    assert caplog.text.count("does not take") == 1
    seen.clear()
    extractor.extract(["I like tea"])
    assert thinking_sent(seen) == [False, False]  # remembered: the same endpoint is not asked again
    assert caplog.text.count("does not take") == 1  # and not noticed again


@pytest.mark.parametrize(
    ("status", "body"),
    [(400, CONTEXT_FULL), (400, NAMES_NOTHING), (422, b"")],
    ids=["context size", "names nothing", "empty 422"],
)
def test_a_refusal_of_the_last_try_that_does_not_name_the_field_fails_that_message_only(status, body, caplog):
    """The last try differs from the call before it by more than the field (twice the room, the JSON-only reminder), so
    a 400/422 that does not name the field says nothing about it: nothing is remembered, nothing is noticed, and the
    next message makes its own last try."""
    seen: list = []
    extractor = FactExtractor(opener=cut_off_and_picky(seen, body, status), sleep=no_pause)
    with caplog.at_level(logging.WARNING, logger="severian.application.userfacts"):
        got = extractor.extract(["I moved to York"])
    assert thinking_sent(seen) == [False, False, True]
    assert got.failed[1].startswith("reply cut off at max_tokens (reply: ") and got.retryable == frozenset()
    assert extractor.rejected_extras == []
    assert "does not take" not in caplog.text  # that notice is for a refusal of the field, not of this request
    seen.clear()
    extractor.extract(["I like tea"])
    assert thinking_sent(seen) == [False, False, True]  # the next lone message makes its own last try
    assert extractor.rejected_extras == []


def test_a_server_fault_during_the_rescue_is_a_server_fault_and_not_a_refusal():
    seen: list = []

    def opener(request, timeout):
        seen.append(json.loads(request.data))
        if "chat_template_kwargs" in seen[-1]:
            body = io.BytesIO(b"loading model")
            raise HTTPError("http://127.0.0.1:8091", 503, "Service Unavailable", hdrs=None, fp=body)  # type: ignore[arg-type]
        return _Reply({"choices": [{"message": {"content": CUT_OFF_LIST[0]}, "finish_reason": "length"}]})

    extractor = FactExtractor(opener=opener, sleep=no_pause)
    got = extractor.extract(["I moved to York"])
    assert got.retryable == frozenset({1}) and "HTTP Error 503" in got.failed[1]
    assert extractor.rejected_extras == []
    seen.clear()
    extractor.extract(["I like tea"])
    assert thinking_sent(seen) == [False, False, True]  # the rescue is still tried next time


def test_an_endpoint_that_refuses_the_thinking_switch_is_asked_again_without_it():
    seen: list = []
    refuses_thinking = picky(seen, lambda sent: "chat_template_kwargs" in sent, NAMES_THINKING)
    extractor = FactExtractor(opener=refuses_thinking, thinking="off")
    assert extractor.extract(["I moved to York"]) == Extraction(facts={1: ["The user moved to York."]})
    assert ["chat_template_kwargs" in sent for sent in seen] == [True, False]
    assert (extractor.calls, extractor.failures, extractor.retries) == (1, 0, 0)  # one call that worked
    assert extractor.rejected_extras == ["chat_template_kwargs"]
    extractor.extract(["I like tea"])  # remembered: the refusal is not paid for again
    assert ["chat_template_kwargs" in sent for sent in seen] == [True, False, False]


def test_a_refusal_that_names_no_field_is_retried_without_the_extras_and_remembered_when_that_works():
    seen: list = []
    refuses_thinking = picky(seen, lambda sent: "chat_template_kwargs" in sent, NAMES_NOTHING)
    extractor = FactExtractor(opener=refuses_thinking, thinking="off")
    assert extractor.extract(["I moved to York"]).facts == {1: ["The user moved to York."]}
    assert extractor.rejected_extras == ["chat_template_kwargs"]
    extractor.extract(["I like tea"])
    assert "chat_template_kwargs" not in seen[-1]


def test_a_refusal_that_is_not_about_the_extras_fails_plainly_and_switches_nothing_off():
    seen: list = []
    extractor = FactExtractor(
        opener=picky(seen, lambda sent: True, b'{"error": "prompt too long"}'), sleep=no_pause, thinking="off"
    )
    got = extractor.extract(["I moved to York"])
    assert got.facts == {} and got.failed[1].startswith("HTTP Error 400") and got.retryable == frozenset()
    assert extractor.rejected_extras == []
    seen.clear()
    extractor.extract(["I like tea"])
    assert "chat_template_kwargs" in seen[0]  # the next call still asks for it


def test_a_server_fault_is_never_mistaken_for_a_refusal_of_the_extras():
    calls: list = []
    extractor = FactExtractor(opener=unavailable(calls), sleep=no_pause, thinking="off")
    extractor.extract(["I moved to York"])
    assert extractor.rejected_extras == [] and all("chat_template_kwargs" in sent for sent in calls)


def test_with_nothing_optional_sent_a_refusal_is_not_retried_as_one():
    seen: list = []
    extractor = FactExtractor(opener=picky(seen, lambda sent: True, NAMES_NOTHING), sleep=no_pause, thinking="on")
    extractor.extract(["I moved to York"])
    assert len(seen) == 2  # the first try and the one nudged retry; no extra attempt without extras
    assert all("chat_template_kwargs" not in sent for sent in seen)


def test_nothing_to_send_means_no_call():
    extractor = FactExtractor(opener=model("{}"))
    assert extractor.extract([]) == Extraction() and extractor.calls == 0 and extractor.batches == 0


# -- through the real stores ----------------------------------------------------------------


class FakeExtractor:
    model = "fake-model"

    def __init__(self, facts_for=lambda text: [], *, unreadable: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self._facts_for = facts_for
        self._unreadable = unreadable

    def extract(self, messages: list[str]) -> Extraction:
        self.calls.append(list(messages))
        failed = {i: "unreadable reply" for i, text in enumerate(messages, 1)
                  if self._unreadable is not None and self._unreadable in text}
        found = {i: facts for i, text in enumerate(messages, 1) if i not in failed and (facts := self._facts_for(text))}
        return Extraction(facts=found, failed=failed)


def make_bundle(tmp_path: Path, monkeypatch, *, on: bool, extractor=None) -> ServiceBundle:
    if on:
        monkeypatch.setenv("SEVERIAN_USER_FACTS", "1")
    else:
        monkeypatch.delenv("SEVERIAN_USER_FACTS", raising=False)
    tmp_path.mkdir(parents=True, exist_ok=True)
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    if extractor is not None:
        built.derivation._fact_extractor = extractor  # the worker's derivation, as composition wires it
    return built


def test_composition_wires_the_fact_model_only_when_the_switch_is_on(tmp_path, monkeypatch):
    off = make_bundle(tmp_path / "off", monkeypatch, on=False)
    assert off.derivation.fact_extractor is None
    off.close()
    monkeypatch.setenv("SEVERIAN_FACTS_MODEL", "some-model")
    on = make_bundle(tmp_path / "on", monkeypatch, on=True)
    assert isinstance(on.derivation.fact_extractor, FactExtractor)
    assert on.derivation.fact_extractor.model == "some-model"
    on.close()


def say(bundle: ServiceBundle, *turns: tuple[str, str], scope: Scope = SCOPE) -> None:
    for number, (user, assistant) in enumerate(turns, 1):
        bundle.service.ingest_observation(
            scope, content=f"{LABEL} user: {user}\nassistant: {assistant}",
            source={"session_id": "s1", "turn": number, "timestamp": "2023-05-20T10:00:00+00:00"},
        )


def worker(bundle: ServiceBundle) -> DerivationWorker:
    return DerivationWorker(bundle.repository, bundle.derivation, bundle.projection)


def drain(bundle: ServiceBundle) -> None:
    summary = worker(bundle).drain(gateway=bundle.gateway)
    assert summary.failed == 0 and summary.projection_failed == 0


def extract(bundle: ServiceBundle, **kwargs) -> WorkerSummary:
    summary = worker(bundle).extract_facts(**kwargs)
    assert summary.failed == 0 and summary.projection_failed == 0
    return summary


def facts(bundle: ServiceBundle, scope: Scope = SCOPE) -> list[Memory]:
    return [m for m in bundle.repository.list_memories(scope) if m.kind == "user_fact"]


def fact_jobs(bundle: ServiceBundle) -> list[Job]:
    with bundle.repository.engine.connect() as connection:  # type: ignore[attr-defined]
        rows = connection.execute(select(records.c.payload).where(records.c.record_type == "job")).scalars()
        return [job for job in map(Job.model_validate, rows) if job.kind == FACTS_JOB]


def found(bundle: ServiceBundle, query: str) -> list[str]:
    return [hit.content for hit in bundle.service.search(SCOPE, query=query, limit=5)]


def test_switched_off_queues_nothing_and_never_calls_the_model(tmp_path, monkeypatch):
    fake = FakeExtractor(lambda text: ["The user lives in York."])
    bundle = make_bundle(tmp_path, monkeypatch, on=False, extractor=fake)
    say(bundle, ("I moved to York", "Nice!"))
    drain(bundle)
    assert extract(bundle).processed == 0
    assert fake.calls == [] and facts(bundle) == []
    bundle.close()


def test_saving_stays_fast_and_facts_arrive_in_the_background(tmp_path, monkeypatch):
    fake = FakeExtractor(lambda text: ["The user lives in York."] if "York" in text else [])
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I moved to York last spring", "Nice! How is it?"))
    drain(bundle)  # the normal pass: the raw turn is saved and searchable, no model call
    assert fake.calls == [] and facts(bundle) == []
    assert any("I moved to York last spring" in hit for hit in found(bundle, "York"))

    assert extract(bundle).processed == 1
    assert fake.calls == [["I moved to York last spring"]]  # only what the user said
    [fact] = facts(bundle)
    assert fact.content == f"{LABEL} The user lives in York."  # same time label as its turn
    raw = next(m for m in bundle.repository.list_memories(SCOPE) if m.kind != "user_fact")
    assert fact.source_observation_ids == raw.source_observation_ids  # the raw turn stays linked
    assert (fact.model_id, fact.prompt_version, fact.cues, fact.trigger) == ("fake-model", "user-facts-v3", [], None)
    assert fact.content in found(bundle, "where does the user live")
    assert extract(bundle).processed == 0  # each turn is done once
    bundle.close()


def test_the_normal_pass_never_takes_extraction_jobs(tmp_path, monkeypatch):
    fake = FakeExtractor(lambda text: ["The user lives in York."])
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I moved to York", "ok"), ("I like tea", "ok"))
    for _ in range(3):
        drain(bundle)
    assert fake.calls == [] and extract(bundle).processed == 2
    bundle.close()


def test_consecutive_turns_go_to_the_model_together_in_order(tmp_path, monkeypatch):
    fake = FakeExtractor()
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, *[(f"message number {i}", "ok") for i in range(1, 11)])
    drain(bundle)
    assert extract(bundle, batch_size=4).processed == 10
    numbers = [[int(text.split()[-1]) for text in call] for call in fake.calls]
    assert numbers == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10]]
    bundle.close()


def test_max_batches_bounds_one_pass(tmp_path, monkeypatch):
    fake = FakeExtractor()
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, *[(f"message number {i}", "ok") for i in range(1, 6)])
    drain(bundle)
    assert extract(bundle, batch_size=2, max_batches=1).processed == 2
    assert extract(bundle, batch_size=2).processed == 3
    bundle.close()


def test_a_batch_never_mixes_two_users(tmp_path, monkeypatch):
    fake = FakeExtractor()
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    other = SCOPE.model_copy(update={"profile_id": "someone-else", "agent_id": "someone-else"})
    say(bundle, ("mine one", "ok"))
    say(bundle, ("theirs", "ok"), scope=other)
    bundle.service.ingest_observation(SCOPE, content="user: mine two\nassistant: ok", source={"turn": 2})
    drain(bundle)
    assert extract(bundle, batch_size=8).processed == 3
    assert sorted(fake.calls) == [["mine one", "mine two"], ["theirs"]]
    bundle.close()


def test_turns_with_nothing_from_the_user_are_not_sent(tmp_path, monkeypatch):
    fake = FakeExtractor()
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    bundle.service.ingest_observation(SCOPE, content="assistant: Welcome back!", source={"turn": 1})
    drain(bundle)
    assert extract(bundle).processed == 1 and fake.calls == []
    bundle.close()


def test_a_hermes_notice_never_reaches_the_model_and_the_turn_beside_it_still_does(tmp_path, monkeypatch):
    """The job for a notice completes with no facts and no model call, so it can neither fail nor teach it anything."""
    fake = FakeExtractor(
        lambda text: ["The user moved to York."] if "York" in text else ["The user ran a background process."]
    )
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(
        bundle,
        ("[IMPORTANT: Background process proc_0123456789ab completed normally (exit code 0).]", "ok"),
        ("I moved to York", "Nice!"),
        ("[kanban] Task t_0123abcd completed.", "ok"),
    )
    drain(bundle)
    assert extract(bundle).processed == 3
    assert fake.calls == [["I moved to York"]]
    assert [m.content.split("] ", 1)[-1] for m in facts(bundle)] == ["The user moved to York."]
    assert all(job.status == "done" for job in fact_jobs(bundle))
    bundle.close()


def test_a_failing_model_loses_only_the_facts(tmp_path, monkeypatch):
    class Broken(FakeExtractor):
        def extract(self, messages):
            self.calls.append(list(messages))
            raise RuntimeError("model down")

    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=Broken())
    say(bundle, ("I moved to York", "ok"))
    drain(bundle)
    summary = extract(bundle)  # asserts failed == 0: storage is fine, only the facts are missing
    assert (summary.processed, summary.gave_up, summary.total) == (0, 1, 1) and facts(bundle) == []
    [job] = fact_jobs(bundle)
    assert job.status == "failed" and "model down" in (job.last_error or "")  # kept, and never retried in a loop
    assert extract(bundle).total == 0
    assert any("I moved to York" in hit for hit in found(bundle, "York"))
    bundle.close()


def test_turns_the_model_cannot_read_fail_with_the_reason_and_the_rest_keep_their_facts(tmp_path, monkeypatch):
    fake = FakeExtractor(lambda text: [f"The user said {text}."], unreadable="BAD")
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I moved to York", "ok"), ("BAD news about the boiler", "ok"))
    drain(bundle)
    summary = extract(bundle)
    assert (summary.processed, summary.gave_up, summary.failed) == (1, 1, 0)
    assert [f.content for f in facts(bundle)] == [f"{LABEL} The user said I moved to York."]
    by_status = {job.status: job for job in fact_jobs(bundle)}
    assert sorted(by_status) == ["done", "failed"] and by_status["failed"].last_error == "unreadable reply"
    assert any("boiler" in hit for hit in found(bundle, "boiler"))  # the turn itself stays searchable
    bundle.close()


class BusyExtractor(FakeExtractor):
    """The model server is busy or down for every call: each turn comes back failed AND retryable."""

    def extract(self, messages: list[str]) -> Extraction:
        self.calls.append(list(messages))
        numbers = range(1, len(messages) + 1)
        return Extraction(failed={i: "timed out" for i in numbers}, retryable=frozenset(numbers))


def _due_now(bundle: ServiceBundle) -> None:
    """Move every deferred job's retry time into the past (stands in for waiting out the backoff)."""
    with bundle.repository.engine.begin() as connection:  # type: ignore[attr-defined]
        connection.execute(update(records).where(records.c.record_type == "job").values(retry_after=None))


def test_a_busy_model_defers_the_turn_with_backoff_instead_of_failing_it(tmp_path, monkeypatch):
    fake = BusyExtractor()
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I moved to York", "ok"))
    drain(bundle)
    summary = extract(bundle)
    assert (summary.processed, summary.gave_up, summary.deferred) == (0, 0, 1)
    [job] = fact_jobs(bundle)
    assert job.status == "pending" and job.last_error == "timed out" and job.attempts == 1
    soonest = datetime.now(UTC) + timedelta(seconds=FACTS_RETRY_BASE_S - 5)
    assert job.retry_after is not None and job.retry_after > soonest
    assert extract(bundle).total == 0 and len(fake.calls) == 1  # not retried before its time

    _due_now(bundle)
    assert extract(bundle).deferred == 1 and len(fake.calls) == 2
    [job] = fact_jobs(bundle)
    first_wait = FACTS_RETRY_BASE_S
    assert job.retry_after is not None and job.retry_after > datetime.now(UTC) + timedelta(seconds=2 * first_wait - 5)
    bundle.close()


def test_a_turn_still_unserved_after_the_attempt_limit_is_dead_lettered_with_its_reason(tmp_path, monkeypatch):
    """0.6.3: dead_letter, not failed, so ``requeue_job`` and the drain alarm see it (21/11: 451 silent losses)."""
    fake = BusyExtractor()
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I moved to York", "ok"))
    drain(bundle)
    for _ in range(FACTS_MAX_ATTEMPTS - 1):
        assert extract(bundle).deferred == 1
        _due_now(bundle)
    summary = extract(bundle)
    assert (summary.deferred, summary.gave_up, summary.dead_lettered) == (0, 0, 1)
    assert len(fake.calls) == FACTS_MAX_ATTEMPTS
    [job] = fact_jobs(bundle)
    assert job.status == "dead_letter" and job.last_error == "timed out" and job.attempts == FACTS_MAX_ATTEMPTS
    assert [dead.id for dead in bundle.repository.list_dead_letter_jobs()] == [job.id]
    _due_now(bundle)
    assert extract(bundle).total == 0  # a dead-lettered job is never picked up again by itself
    bundle.close()


def rescue_meets(status: int, seen: list):
    """An endpoint whose plain requests are all cut off, and which answers the thinking-off last try with ``status``."""

    def opener(request, timeout):
        sent = json.loads(request.data)
        seen.append(sent)
        if "chat_template_kwargs" in sent:
            raise HTTPError("http://127.0.0.1:8091", status, "Server fault", hdrs=None, fp=io.BytesIO(b"busy or away"))  # type: ignore[arg-type]
        return _Reply({"choices": [{"message": {"content": CUT_OFF_LIST[0]}, "finish_reason": "length"}]})

    return opener


@pytest.mark.parametrize(
    ("status", "endpoint"),
    [(503, "down"), (429, "unchecked")],
    ids=["the model is away: the pass ends", "the model is busy: the pass goes on"],
)
def test_a_server_fault_on_the_last_try_requeues_a_message_that_failed_on_a_reply_problem(
    tmp_path, monkeypatch, status, endpoint
):
    """Review finding 3, through the worker. The reply problem alone fails the job for good (what main does). A server
    fault on the last try makes it retryable, so the worker requeues it like any server fault: up to FACTS_MAX_ATTEMPTS
    tries, then it is dead-lettered with the fault as its reason. (``unchecked``: the health probe is off in this test,
    so only a fault that says the model is away changes the label.)"""
    seen: list = []
    extractor = FactExtractor(opener=rescue_meets(status, seen), sleep=no_pause, probe=False)
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=extractor)
    say(bundle, ("I moved to York", "ok"))
    drain(bundle)
    first = extract(bundle)
    assert (first.processed, first.gave_up, first.deferred, first.endpoint) == (0, 0, 1, endpoint)
    assert thinking_sent(seen) == [False, False, True]  # cut off, cut off again, then the last try met the fault
    [job] = fact_jobs(bundle)
    assert job.status == "pending" and job.attempts == 1 and f"HTTP Error {status}" in (job.last_error or "")
    for _ in range(FACTS_MAX_ATTEMPTS - 2):
        _due_now(bundle)
        assert extract(bundle).deferred == 1
    _due_now(bundle)
    last = extract(bundle)
    assert (last.deferred, last.gave_up, last.dead_lettered) == (0, 0, 1)
    [job] = fact_jobs(bundle)
    assert job.status == "dead_letter" and job.attempts == FACTS_MAX_ATTEMPTS
    assert f"HTTP Error {status}" in (job.last_error or "")
    bundle.close()


def test_without_the_last_try_the_same_message_fails_for_good_as_it_did_before(tmp_path, monkeypatch):
    """The other side of the test above: with the last try off (thinking ``on``), a reply problem is final at once."""
    seen: list = []
    extractor = FactExtractor(opener=rescue_meets(503, seen), sleep=no_pause, probe=False, thinking="on")
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=extractor)
    say(bundle, ("I moved to York", "ok"))
    drain(bundle)
    summary = extract(bundle)
    assert (summary.processed, summary.gave_up, summary.deferred, summary.dead_lettered) == (0, 1, 0, 0)
    assert thinking_sent(seen) == [False, False]
    [job] = fact_jobs(bundle)
    assert job.status == "failed" and job.attempts == 1
    assert "reply cut off at max_tokens" in (job.last_error or "")
    _due_now(bundle)
    assert extract(bundle).total == 0  # final: nothing picks it up again by itself
    bundle.close()


def test_a_skipped_profile_never_reaches_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv("SEVERIAN_FACTS_SKIP_PROFILES", "eval-bench")
    fake = FakeExtractor(lambda text: ["The user lives in York."])
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    bench = SCOPE.model_copy(update={"profile_id": "eval-bench", "agent_id": "eval-bench"})
    say(bundle, ("I moved to York", "ok"), scope=bench)
    say(bundle, ("I moved to York", "ok"))
    drain(bundle)
    assert extract(bundle).processed == 2
    assert fake.calls == [["I moved to York"]]  # only the real profile's turn was sent
    assert facts(bundle, bench) == [] and len(facts(bundle)) == 1
    bundle.close()


def test_a_turn_from_a_listed_platform_never_reaches_the_model_and_the_turn_beside_it_does(tmp_path, monkeypatch):
    monkeypatch.setenv("SEVERIAN_FACTS_SKIP_PLATFORMS", "api_server")
    fake = FakeExtractor(lambda text: ["The user lives in York."])
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    for session, platform, said in (("api1", "api_server", PROGRAM_PROMPT), ("cli1", "cli", "I moved to York")):
        bundle.service.ingest_observation(
            SCOPE,
            content=f"{LABEL} user: {said}\nassistant: ok",
            source={"session_id": session, "turn": 1, "platform": platform, "timestamp": "2023-05-20T10:00:00+00:00"},
        )
    drain(bundle)
    assert extract(bundle).processed == 2  # both jobs finish: the program's turn leaves nothing for the model
    assert fake.calls == [["I moved to York"]]  # only the person's turn was sent
    assert len(facts(bundle)) == 1
    bundle.close()


def test_the_replay_dry_run_flags_a_fact_whose_only_source_is_a_listed_platforms_turn(tmp_path, monkeypatch):
    """The existing dry run is how a clean-up is counted before anyone decides on it: it asks the same question."""
    monkeypatch.delenv("SEVERIAN_FACTS_SKIP_PLATFORMS", raising=False)
    bundle = make_bundle(tmp_path, monkeypatch, on=False)
    content = "user: My daughter Ada turned 9 in March\nassistant: Noted."
    source = {"turn": 1, "platform": "api_server", "timestamp": "2026-03-01T09:00:00+00:00", "uri": "t://replay-1"}
    observation = Observation(scope=SCOPE, content=content, raw_content=content, source=source)
    turn = bundle.repository.add_observation(observation)
    fact = bundle.repository.add_memory(
        Memory(
            scope=SCOPE,
            kind="user_fact",
            content="The user's daughter Ada turned 9 in March.",
            source_observation_ids=[turn.id],
            model_id="test",
            prompt_version="p1",
            confidence=0.9,
        )
    )

    def flagged() -> set[str]:
        report = ReplayCheckService(bundle.repository).check(SCOPE, exclude_kinds=MARKER_KINDS, dry_run=True)
        return {finding.memory_id for finding in report.findings}

    assert fact.id not in flagged()  # by default the turn is the user's words and the fact is supported
    monkeypatch.setenv("SEVERIAN_FACTS_SKIP_PLATFORMS", "api_server")
    assert fact.id in flagged()  # listed: the turn was a program's, so nothing the user said supports the fact
    bundle.close()


def test_a_busy_model_recovering_later_still_gets_the_facts(tmp_path, monkeypatch):
    fake = BusyExtractor()
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I moved to York", "ok"))
    drain(bundle)
    assert extract(bundle).deferred == 1
    bundle.derivation._fact_extractor = FakeExtractor(lambda text: ["The user lives in York."])
    _due_now(bundle)
    assert extract(bundle).processed == 1
    assert [f.content for f in facts(bundle)] == [f"{LABEL} The user lives in York."]
    assert [job.status for job in fact_jobs(bundle)] == ["done"]
    bundle.close()


def test_correcting_a_turn_replaces_its_facts(tmp_path, monkeypatch):
    fake = FakeExtractor(lambda text: [f"The user lives in {text.split()[-1]}."])
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I live in Leeds", "ok"))
    drain(bundle)
    extract(bundle)
    assert [f.content for f in facts(bundle)] == [f"{LABEL} The user lives in Leeds."]
    [turn] = bundle.repository.list_observations(SCOPE)
    bundle.service.revise_observation(SCOPE, turn.id, f"{LABEL} user: I live in York\nassistant: ok")
    drain(bundle)
    extract(bundle)
    assert [f.content for f in facts(bundle)] == [f"{LABEL} The user lives in York."]
    assert not any("Leeds" in hit for hit in found(bundle, "where does the user live"))
    bundle.close()


def test_a_turn_corrected_before_extraction_is_never_sent(tmp_path, monkeypatch):
    fake = FakeExtractor()
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I live in Leeds", "ok"))
    drain(bundle)
    [turn] = bundle.repository.list_observations(SCOPE)
    bundle.service.revise_observation(SCOPE, turn.id, f"{LABEL} user: I live in York\nassistant: ok")
    drain(bundle)
    extract(bundle)
    assert fake.calls == [["I live in York"]]
    bundle.close()


def test_erasing_a_turn_erases_its_facts(tmp_path, monkeypatch):
    fake = FakeExtractor(lambda text: ["The user lives in York."])
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I moved to York", "ok"))
    drain(bundle)
    extract(bundle)
    [turn] = bundle.repository.list_observations(SCOPE)
    bundle.service.erase_observation(SCOPE, turn.id)
    assert facts(bundle) == [] and not any("York" in hit for hit in found(bundle, "York"))
    bundle.close()


def test_facts_get_event_time_when_that_switch_is_on(tmp_path, monkeypatch):
    monkeypatch.setenv("SEVERIAN_EVENT_TIME", "1")
    fake = FakeExtractor(lambda text: ["The user went to Paris yesterday."])
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I went to Paris yesterday", "ok"))
    drain(bundle)
    extract(bundle)
    [fact] = facts(bundle)
    [turn] = bundle.repository.list_observations(SCOPE)
    span = extract_event_span(fact.content, message_time(turn.source, turn.created_at))
    assert span is not None and (fact.occurred_at, fact.occurred_until) == span
    bundle.close()


def test_the_extraction_job_kind_is_stable():
    assert FACTS_JOB == "extract_facts"  # stored in job rows; renaming it strands queued work


def test_facts_not_grounded_in_their_own_message_are_never_stored(tmp_path, monkeypatch):
    """Misattached names/places (a neighbouring message's Glasgow) and facts from pasted text are dropped."""
    transcript = "Transcript 4: Dolly\nQ. Hello?\nA. I'm from New Delhi.\nQ. Clothes?\nA. Baggy jeans."
    replies = {
        "I'm living in Cardiff now.": ["The user lives in Cardiff.", "The user no longer lives in Glasgow."],
        transcript: ["The user likes baggy jeans."],
    }
    fake = FakeExtractor(lambda text: replies.get(text, []))
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I'm living in Cardiff now.", "ok"), (transcript, "Thanks for sharing."))
    drain(bundle)
    extract(bundle)
    assert [m.content.split("] ", 1)[-1] for m in facts(bundle)] == ["The user lives in Cardiff."]
    bundle.close()


# == go-live fixes ===============================================================================
# 1. ``severian work`` also runs the fact pass, so queued fact jobs do not pile up in production.
# 2. The fact job is queued in the same transaction as the saved turn (a failed queue fails the save).
# 3. Per-profile rollback erases only the facts the switch made; raw turns, normal memories and other
#    profiles are untouched, and pending fact jobs are cancelled so nothing re-creates them.

OTHER_SESSION = SCOPE.model_copy(update={"session_id": "other"})
OTHER_PROFILE = SCOPE.model_copy(update={"profile_id": "someone-else"})
TURNS = {
    "I moved to Leeds last month.": ["The user moved to Leeds."],
    "My dog is called Biscuit.": ["The user's dog is called Biscuit."],
}


def _facts_for(text: str) -> list[str]:
    return next((f for said, f in TURNS.items() if said in text), [])


# -- 2. same transaction ------------------------------------------------------------------------


def test_revising_a_programs_turn_queues_no_fact_job(tmp_path, monkeypatch):
    """Audit N16: revising a turn saved as a program's queues no fact job either (the revision keeps its origin)."""
    bundle = make_bundle(tmp_path, monkeypatch, on=True)
    source = {"session_id": "tool1", "turn": 1, "platform": "cli", "timestamp": "2023-05-20T10:00:00+00:00"}
    saved = bundle.service.ingest_observation(SCOPE, content=f"{LABEL} user: I moved to York\nassistant: ok",
                                              source=source, origin="program")
    assert fact_jobs(bundle) == []
    turn = bundle.repository.list_observations(SCOPE)[0]
    revised = bundle.service.revise_observation(SCOPE, turn.id, f"{LABEL} user: I moved to Leeds\nassistant: ok")
    assert revised.origin == "program" and fact_jobs(bundle) == [], (saved, revised.origin, fact_jobs(bundle))
    bundle.close()


def test_a_programs_turn_is_never_queued_for_facts_nor_sent_to_the_model(tmp_path, monkeypatch):
    """Audit F17: a turn saved as a program's (a tool's session, say) holds that program's prompts, not the user's
    words: no fact job is queued with it, and a job queued before it was labelled never sends it to the model."""
    fake = FakeExtractor(lambda text: ["The user lives in York."])
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    source = {"session_id": "tool1", "turn": 1, "platform": "cli", "timestamp": "2023-05-20T10:00:00+00:00"}
    bundle.service.ingest_observation(SCOPE, content=f"{LABEL} user: I moved to York\nassistant: ok", source=source,
                                      origin="program")
    assert fact_jobs(bundle) == []
    say(bundle, ("I moved to Leeds", "ok"))  # a person's turn, queued as before
    person = next(o for o in bundle.repository.list_observations(SCOPE) if "Leeds" in o.content)
    bundle.repository.label_origins(SCOPE, observations={person.id: "program"}, memories={},
                                    replace=("", "unknown", "person"),
                                    action="origin.correct")  # relabelled after its job was queued
    drain(bundle)
    extract(bundle)
    assert fake.calls == [] and facts(bundle) == []
    bundle.close()


def test_switched_on_save_queues_the_fact_job_with_the_turn(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path, monkeypatch, on=True)
    say(bundle, ("I moved to Leeds last month.", "Nice."))
    assert len(fact_jobs(bundle)) == 1
    bundle.close()


def test_a_save_whose_fact_job_cannot_be_queued_fails_whole(tmp_path, monkeypatch):
    """No silent 'turn saved, facts never extracted' state: the save and its fact job succeed or fail together."""
    bundle = make_bundle(tmp_path, monkeypatch, on=True)

    def fail(conn, cursor, statement, parameters, context, executemany):  # noqa: ARG001
        if statement.lower().lstrip().startswith("insert") and FACTS_JOB in str(parameters):
            raise RuntimeError("disk full")

    event.listen(bundle.repository.engine, "before_cursor_execute", fail)
    with pytest.raises(Exception, match="disk full"):
        say(bundle, ("I moved to Leeds last month.", "Nice."))
    event.remove(bundle.repository.engine, "before_cursor_execute", fail)
    assert bundle.repository.list_observations(SCOPE) == []
    assert fact_jobs(bundle) == []
    bundle.close()


def test_switched_off_save_queues_no_fact_job(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path, monkeypatch, on=False)
    say(bundle, ("I moved to Leeds last month.", "Nice."))
    assert fact_jobs(bundle) == []
    bundle.close()


# -- 1. severian work runs the fact pass --------------------------------------------------------


def _flags(folder) -> list[str]:
    return ["--database", str(folder / "s.db"), "--fts", str(folder / "s.fts"), "--vectors", str(folder / "s.vec")]


def test_severian_work_processes_queued_fact_jobs(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path, monkeypatch, on=True)
    say(bundle, ("I moved to Leeds last month.", "Nice."))
    bundle.close()
    fake = FakeExtractor(_facts_for)
    monkeypatch.setattr("severian.composition.FactExtractor.from_env", classmethod(lambda cls: fake))
    result = CliRunner().invoke(cli, ["work", *_flags(tmp_path)])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["facts_processed"] == 1 and summary["facts_failed"] == 0
    assert fake.calls == [[next(iter(TURNS))]]
    again = make_bundle(tmp_path, monkeypatch, on=True)
    assert [m.content.split("] ", 1)[-1] for m in facts(again)] == ["The user moved to Leeds."]
    assert fact_jobs(again)[0].status == "done"
    again.close()


def test_severian_work_leaves_fact_jobs_alone_when_the_switch_is_off(tmp_path, monkeypatch):
    """Switched off mid-flight: jobs stay queued (rollback cancels them); the model is never called."""
    bundle = make_bundle(tmp_path, monkeypatch, on=True)
    say(bundle, ("I moved to Leeds last month.", "Nice."))
    bundle.close()
    monkeypatch.delenv("SEVERIAN_USER_FACTS")
    result = CliRunner().invoke(cli, ["work", *_flags(tmp_path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["facts_processed"] == 0
    again = make_bundle(tmp_path, monkeypatch, on=False)
    assert [job.status for job in fact_jobs(again)] == ["pending"]
    again.close()


# -- 3. per-profile rollback --------------------------------------------------------------------


def _populated(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=FakeExtractor(_facts_for))
    say(bundle, ("I moved to Leeds last month.", "Nice."))
    say(bundle, ("My dog is called Biscuit.", "Cute."), scope=OTHER_SESSION)
    say(bundle, ("I moved to Leeds last month.", "Nice."), scope=OTHER_PROFILE)
    drain(bundle)
    extract(bundle)
    return bundle


def _snapshot(bundle, scope: Scope) -> tuple[list[str], list[str]]:
    observations = sorted(o.raw_content for o in bundle.repository.list_observations(scope))
    others = sorted(m.content for m in bundle.repository.list_memories(scope) if m.kind != "user_fact")
    return observations, others


def test_rollback_erases_only_this_profiles_switch_facts(tmp_path, monkeypatch):
    bundle = _populated(tmp_path, monkeypatch)
    assert len(facts(bundle)) == len(facts(bundle, OTHER_SESSION)) == len(facts(bundle, OTHER_PROFILE)) == 1
    before = {scope: _snapshot(bundle, scope) for scope in (SCOPE, OTHER_SESSION, OTHER_PROFILE)}
    monkeypatch.delenv("SEVERIAN_USER_FACTS")
    report = bundle.service.rollback_user_facts(SCOPE.tenant_id, SCOPE.profile_id)
    assert report.erased == 2 and report.scopes == 2 and report.cancelled_jobs == 0
    assert facts(bundle) == facts(bundle, OTHER_SESSION) == []  # every session of the profile
    assert len(facts(bundle, OTHER_PROFILE)) == 1  # other profile untouched
    assert {scope: _snapshot(bundle, scope) for scope in before} == before  # raw turns + normal memories intact
    assert not any("The user moved to Leeds." in hit for hit in found(bundle, "where does the user live Leeds"))
    assert any("I moved to Leeds" in hit for hit in found(bundle, "Leeds"))  # the raw turn is still searchable
    bundle.close()


def test_rollback_cancels_pending_fact_jobs_so_nothing_recreates_the_facts(tmp_path, monkeypatch):
    fake = FakeExtractor(_facts_for)
    bundle = make_bundle(tmp_path, monkeypatch, on=True, extractor=fake)
    say(bundle, ("I moved to Leeds last month.", "Nice."))
    monkeypatch.delenv("SEVERIAN_USER_FACTS")
    report = bundle.service.rollback_user_facts(SCOPE.tenant_id, SCOPE.profile_id)
    assert report.cancelled_jobs == 1 and report.erased == 0
    assert extract(bundle).processed == 0 and fake.calls == [] and facts(bundle) == []
    bundle.close()


def test_rollback_is_refused_while_the_switch_is_on(tmp_path, monkeypatch):
    bundle = _populated(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="SEVERIAN_USER_FACTS"):
        bundle.service.rollback_user_facts(SCOPE.tenant_id, SCOPE.profile_id)
    assert len(facts(bundle)) == 1
    bundle.close()


def test_rollback_twice_is_a_no_op(tmp_path, monkeypatch):
    bundle = _populated(tmp_path, monkeypatch)
    monkeypatch.delenv("SEVERIAN_USER_FACTS")
    bundle.service.rollback_user_facts(SCOPE.tenant_id, SCOPE.profile_id)
    again = bundle.service.rollback_user_facts(SCOPE.tenant_id, SCOPE.profile_id)
    assert (again.erased, again.cancelled_jobs) == (0, 0)
    bundle.close()


def test_facts_rollback_command(tmp_path, monkeypatch):
    _populated(tmp_path, monkeypatch).close()
    monkeypatch.delenv("SEVERIAN_USER_FACTS")
    args = ["facts-rollback", *_flags(tmp_path), "--tenant", SCOPE.tenant_id, "--profile", SCOPE.profile_id]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {
        "status": "rolled_back", "tenant": SCOPE.tenant_id, "profile": SCOPE.profile_id,
        "scopes": 2, "facts_erased": 2, "fact_jobs_cancelled": 0,
    }  # fmt: skip
