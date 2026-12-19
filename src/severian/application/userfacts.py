"""Round 2, idea 1: facts the user stated, extracted by the local model in the background.

Switch: ``SEVERIAN_USER_FACTS`` (off by default). When on, every saved turn also queues an
``extract_facts`` job. The normal derive pass never takes those jobs, so saving and the raw turn's
searchability are unchanged; ``DerivationWorker.extract_facts`` sends batches of consecutive user
messages to the local model and stores each fact as a ``user_fact`` memory linked to its turn.

Borrowed:
- LongMemEval (Wu et al. 2024), src/index_expansion/batch_expansion_session_userfact.py: the
  user-fact prompt (personal information, life events, experiences, preferences; one simple
  standalone sentence each; pronouns replaced) and sending a session's user messages together.
- Mem0, mem0/configs/prompts.py: facts come solely from the user's messages, never the assistant's.
- Hindsight, hindsight_api/engine/retain/fact_extraction.py: self-contained facts that keep the time
  of the message they came from (here: the turn's leading time label, and Step 3 event time when
  that switch is on). Relative dates are kept as said; resolving them is a separate idea (5).
Own addition (v2): every fact in a message, and a change stated as the new situation in its own fact.
On one dev conversation plus a LongMemEval sample, v1 dropped the new state ("no longer pescatarian;
gone keto" -> only "no longer pescatarian") and most facts inside long LongMemEval requests.
"""

from __future__ import annotations

import ast
import http.client
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from severian.application.noredirect import open_without_redirects
from severian.application.secretmask import mask_secrets
from severian.domain.models import ASSISTANT, PERSON, PROGRAM, UNKNOWN_ORIGIN

_log = logging.getLogger(__name__)

FACTS_JOB = "extract_facts"  # stored in job rows: renaming it strands queued work
BACKGROUND_JOB_KINDS = (FACTS_JOB,)  # never taken by the normal derive pass
FACT_KIND = "user_fact"
PROMPT_VERSION = "user-facts-v3"
DEFAULT_FACTS_MODEL = "active:aux"  # a Turbofit alias, like the cue model
DEFAULT_FACTS_URL = "http://127.0.0.1:8091/v1/chat/completions"
MAX_FACTS_PER_MESSAGE = 8
MAX_FACT_CHARS = 300
MAX_MESSAGE_CHARS = 2000  # long pastes rarely hold personal facts; cap the prompt
RETRY_PAUSE_S = 5.0  # a server or network fault gets this long before the one retry
# Added to the retry after an unreadable reply: at temperature 0 an identical request repeats the
# same bad reply (real model, 05/10), so the retry must differ to be worth its call.
JSON_ONLY = "Reply with only the JSON object described above: no list, no other text."
MAX_KEPT_REPLIES = 50  # bad replies kept per extractor, so failures can be read later
MAX_KEPT_REPLY_CHARS = 4000
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
# Thinking (SEVERIAN_FACTS_THINKING). The facts model reasons before it answers, and that reasoning counts against
# ``max_tokens``: on the live model 13 of the 37 fact jobs that had failed for good by 2026-12-03 were an empty answer
# beside a full reasoning field. Switching it off cures that but also changes what the model finds: on 50 ordinary
# turns (2026-12-04, two runs) it returned 3.4 and 3.2 facts a turn with thinking off and 0.9 and 1.4 with it on, and
# the store holds 1.08 for the same turns. So by default ("rescue") calls are made as they always were, and thinking
# is switched off for one call only: the last one, for a message that is about to be given up. "off" switches it off
# for every call; "on" never does.
THINKING_MODES = ("rescue", "on", "off")
THINKING_OFF: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
_THINKING_FIELD = "chat_template_kwargs"
# Optional request fields (today only that one): an endpoint that refuses a field is not sent it again, so a server
# that does not know the field still works. What a refusal may call each field: the field itself, or the setting in it.
_REFUSAL_NAMES = {_THINKING_FIELD: (_THINKING_FIELD, "enable_thinking")}
# The operator's switch that stops sending each one, quoted in the notice when an endpoint refuses it.
_STOP_SWITCH = {_THINKING_FIELD: "SEVERIAN_FACTS_THINKING=on"}
# A server that answers 400/422 is saying this request's shape is wrong: not busy, not away, so no pause helps.
REFUSED_STATUSES = frozenset({400, 422})
# 0.6.3: the server is away, not busy. A gateway with no model behind it (503 no_backend), a model still
# loading (503 Loading model) and a broken proxy (502/504) say so with these; 409/429/500 stay "busy".
DOWN_STATUSES = frozenset({502, 503, 504})
PROBE_TIMEOUT_S = 3.0  # the endpoint check before a facts pass: a cheap GET, never a model call
# R-3: SEVERIAN_FACTS_URLS names an ordered list of endpoints (a JSON list of {url, model[, key_file]}); the pass
# falls over from one to the next. SEVERIAN_FACTS_URL alone is unchanged.
FACTS_URLS_ENV = "SEVERIAN_FACTS_URLS"
MAX_FACT_ENDPOINTS = 8
KEY_PLACEHOLDER = "[key]"  # what an echoed API key is replaced with in a reason, a log or a kept reply
_MIN_REDACTED_KEY_CHARS = 8  # a shorter value is not a key worth hiding, and replacing it would mangle text


def user_facts_enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get("SEVERIAN_USER_FACTS", "").strip().lower() in _TRUE


def thinking_mode(word: str) -> str:
    """What ``SEVERIAN_FACTS_THINKING`` says: ``rescue`` (unset), ``on``/``1``/``true`` or ``off``/``0``/``false``.

    A word that is none of those is a typo, not a decision: the default applies and the log says so.
    """
    word = word.strip().lower()
    if word in ("", "rescue"):
        return "rescue"
    if word in _TRUE:
        return "on"
    if word in _FALSE:
        return "off"
    _log.warning("SEVERIAN_FACTS_THINKING=%r is not rescue, on or off; using rescue", word)
    return "rescue"


def facts_skip_profiles(env: Mapping[str, str] | None = None) -> frozenset[str]:
    """Profiles whose turns are never sent for facts (SEVERIAN_FACTS_SKIP_PROFILES, comma-separated).

    For evaluation and test harnesses that write to a live store (16/10: profile ``custom``): their scripted
    "user" lines are not a person, and every batch costs a call on the shared local model.
    """
    values = os.environ if env is None else env
    return frozenset(p.strip() for p in values.get("SEVERIAN_FACTS_SKIP_PROFILES", "").split(",") if p.strip())


# -- what the user said ---------------------------------------------------------------------

_LABEL = re.compile(r"^\[[^\]\n]{1,80}\][ \t]*")
# Turns where the "user" is another program, not a person (16/10: facts such as "The user is working on kanban
# task t_af102605"): sessions started by the scheduler or the kanban board, and the board's dispatch line.
MACHINE_PLATFORMS = frozenset({"cron", "kanban"})
_DISPATCH = re.compile(r"work kanban task t_[0-9a-f]+")


def facts_skip_platforms(env: Mapping[str, str] | None = None) -> frozenset[str]:
    """Platforms whose turns are another program's prompts (SEVERIAN_FACTS_SKIP_PLATFORMS, comma-separated).

    Added to ``MACHINE_PLATFORMS`` by ``machine_platforms``. The default adds none, so nobody's turns are left out until
    the operator says so: a person can talk through any platform. A program that sends its own prompts through a gateway
    leaves nothing in the turn to tell it from a person except the platform Hermes recorded (a copy of the live store,
    2026-12-03: every one of the 144 turns that came through the API server was such a prompt, all written in one
    run, and 247 stored facts cite them). Names are matched exactly, as Hermes writes them.
    """
    values = os.environ if env is None else env
    return frozenset(p.strip() for p in values.get("SEVERIAN_FACTS_SKIP_PLATFORMS", "").split(",") if p.strip())


def machine_platforms(env: Mapping[str, str] | None = None) -> frozenset[str]:
    """The platforms whose turns are programs: ``MACHINE_PLATFORMS`` and what ``SEVERIAN_FACTS_SKIP_PLATFORMS`` adds."""
    extra = facts_skip_platforms(env)
    return MACHINE_PLATFORMS | extra if extra else MACHINE_PLATFORMS

# Hermes also writes to itself in the user's seat. In a copy of the live store (2026-12-03) that was 1,703 of the 5,675
# turns the extractor would be given (30% of its input) and 220 of the 3,796 stored user facts, such as "The user ran a
# background process": background-process and delegation notices, kanban board updates, goal and judge nudges, scheduler
# output, the gateway's "could not see the image" line, and compaction notes. The openers are the wording Hermes
# itself writes, taken from a census of that store and from Hermes's notice code (which also writes watch-pattern
# events, a failed task in a background fan-out and cron deliveries; none of those had turned up in the store).
# Anchored at the start, as upstream's own memory-provider filter is: a person talking about one of these mid-message
# is still the user.
_MACHINE_TURN = re.compile(
    r"\s*(?:"
    r"\[IMPORTANT: (?:Background process |\d+ background (?:process(?:es| results)|subagent delegations?) "
    r"|Watch[ -]pattern)"
    r"|\[ASYNC (?:DELEGATION\b|(?:BATCH )?COMPLETE)"
    r"|\[kanban\] Task "
    r"|\[Background process "
    r"|\[Continuing toward (?:your standing goal|this kanban task)"
    r"|\[The work looks complete, but the task is still open\]"
    r'|\[Cronjob "'
    r"|Cronjob Response: "
    r"|\[The user sent an image but I couldn't quite see it"
    r"|\[CONTEXT (?:COMPACTION|SUMMARY)"
    r"|\[PRIOR CONTEXT"
    r"|\[INTERNAL NOTIFICATION"
    r"|A background (?:fan-out of \d+ subagent\(s\)|subagent) you dispatched earlier has finished\."
    r")",
    re.IGNORECASE,
)
# The gateway ends the messages it injects with this line, so a kind of notice the list above does not know is still
# skipped. (In the 2026-12-03 store copy the list already caught all 1,492 turns that end in it: this is a guard.)
_NOTIFICATION_END = re.compile(r"\[INTERNAL NOTIFICATION\s*[—–-]\s*generated by the Hermes gateway[^\]\n]*\]\s*\Z")
# The gateway puts other people's words in front of a person's own: the message replied to, channel history, then
# "[New message]" and what the person typed. (2026-12-03 store copy: 13 turns held 0.8 to 10 KB of other people's and
# bots' messages ahead of the 14 to 650 characters the person typed. The extractor keeps a turn's first 2,000
# characters, so for the 9 Discord replies, all longer than that, it never saw the person's words and stored the
# bots' as the user's.) Source: Hermes's gateway/run.py and its Discord adapter's channel context.
_CONTEXT_OPEN = re.compile(
    r"\s*\[(?:Replying to|Messages prefixed with \[unverified\]|Context around the replied-to message\]"
    r"|Recent channel messages\])"
)
_NEW_MESSAGE = re.compile(r"\n\n\[New message\]\n")
# A reply with no channel context is just the label and a blank line (the quote is cut by the gateway, more than 500
# characters in this fork's turns).
_REPLY_LABEL = re.compile(r'\A\[Replying to(?: your previous message)?: ".{0,2500}?"\](?=\s*(?:\n|\Z))\s*', re.DOTALL)


def time_label(content: str) -> str:
    """The leading ``[...]`` label of a saved turn (e.g. its date), or ``""``."""
    match = _LABEL.match(content)
    return match.group(0).strip() if match else ""


def _persons_words(said: str) -> str | None:
    """``said`` with Hermes's own wrapping taken off; ``None`` when none of it was the person's."""
    if _MACHINE_TURN.match(said) or _NOTIFICATION_END.search(said):
        return None
    if _CONTEXT_OPEN.match(said):  # other people's words come first: keep only what the person typed
        marker = _NEW_MESSAGE.search(said)
        said = said[marker.end() :] if marker else _REPLY_LABEL.sub("", said, count=1)
        if _CONTEXT_OPEN.match(said):  # context and no marker: the person's words cannot be told apart
            return None
    return said.strip() or None


def user_text(content: str, source: Mapping[str, Any]) -> str | None:
    """What the user said in a saved turn; ``None`` when it holds nothing from the user.

    Turns are saved the way Hermes ``sync_turn`` writes them: ``user: X\\nassistant: Y``, or just
    ``X`` when there is no reply yet (``source`` then carries the turn number). A caller that saves
    a bare assistant message marks it with ``source["speaker"] = "assistant"``. Anything else
    (delegated tasks, notes) is not a conversation turn and is skipped, and so is a turn whose
    "user" is a program (``machine_platforms``: ``MACHINE_PLATFORMS`` and any platform the operator named in
    ``SEVERIAN_FACTS_SKIP_PLATFORMS``, the kanban board's dispatch line, or one of Hermes's own notices:
    ``_MACHINE_TURN``, ``_NOTIFICATION_END``). The message a person replied to is not theirs either.
    """
    if source.get("platform") in machine_platforms():
        return None
    body = _LABEL.sub("", content, count=1).strip()
    if body.startswith("user:"):
        said = body[len("user:") :]
        cut = said.find("\nassistant:")
        said = (said if cut < 0 else said[:cut]).strip()
        return None if not said or _DISPATCH.fullmatch(said) else _persons_words(said)
    if body.startswith("assistant:") or source.get("turn") is None or source.get("speaker") == "assistant":
        return None
    if _MACHINE_TURN.match(content):  # a notice with no date label: its own "[kanban] " would pass for one below
        return None
    return _persons_words(content if _CONTEXT_OPEN.match(content) else body)  # (same for a context block)


def turn_origin(content: str, source: Mapping[str, Any], *, conversation: bool = False) -> str:
    """Who wrote a saved turn (M-1), by the rules ``user_text`` uses to leave programs' turns out of fact extraction.

    ``program``: a machine platform (``machine_platforms``), the kanban board's dispatch line, one of Hermes's own
    notices at the start of the user's seat, or the gateway's notification ending. ``assistant``: a bare assistant
    message. ``person``: any other conversation turn, including one whose words are other people's (the gateway's
    channel context): a person's channel is not a program. ``unknown``: not a conversation turn at all (no turn number
    and no ``user:``), which these rules cannot judge, unless the caller knows it is one (``conversation``: Hermes saves
    a message with no reply yet as bare text and no turn number).
    """
    if source.get("platform") in machine_platforms():
        return PROGRAM
    body = _LABEL.sub("", content, count=1).strip()
    if body.startswith("user:"):
        said = body[len("user:") :]
        cut = said.find("\nassistant:")
        said = (said if cut < 0 else said[:cut]).strip()
        if not said:
            return ASSISTANT
        if _DISPATCH.fullmatch(said) or _MACHINE_TURN.match(said) or _NOTIFICATION_END.search(said):
            return PROGRAM
        return PERSON
    if body.startswith("assistant:") or source.get("speaker") == "assistant":
        return ASSISTANT
    if source.get("turn") is None and not conversation:
        return UNKNOWN_ORIGIN
    if _MACHINE_TURN.match(content) or _MACHINE_TURN.match(body) or _NOTIFICATION_END.search(body):
        return PROGRAM
    return PERSON


# -- the model call -------------------------------------------------------------------------

# user-facts-v3 (0.6.10): lasting facts and the user's standing rules only. v2 also saved what the user was doing in
# the conversation ("the user approved option A", "the user ran a command"): on 150 of the owner's own messages it
# saved 193 facts where v3 saves 125, keeping standing rules ("no technical debt", "hold every push until I approve
# it") that a stricter draft dropped. LongMemEval screen: 23 -> 22 of 57 answers kept in facts; the one lost was a
# detail of a pasted paper that v2 wrongly saved as the user's own work (the saved turn still holds it).
_PROMPT = (
    "You will be given numbered messages that a user sent to an AI assistant. Extract the facts about the user "
    "that will still be worth knowing in a later, unrelated conversation: personal information, life events, "
    "experiences, lasting plans and decisions, preferences, possessions, relationships, routines, the projects "
    "and tools they own or use, and anything they ask to be remembered or reminded about. Keep the user's "
    "standing rules and preferences about how work should be done, which hold beyond this request (for example "
    '"no technical debt", "push back on claims that are not backed by a source", "hold every push until I '
    'approve it", "send fix lists to me directly"): write each one as a fact. Use only what the user said. Skip '
    'what the user is doing or asking for in the current conversation: approvals and go-aheads ("yes", '
    '"proceed", "push it"), picking one of the options offered, asking for an update, a summary, a simpler '
    "explanation or more detail, saying they pasted, checked, ran or are reviewing something, and questions. "
    'Skip anything that only makes sense inside the conversation ("option 1", "item 2", "the second one") '
    "unless the message says what it is. Write each fact as one short standalone sentence, calling the user "
    '"the user": replace pronouns and vague references with what they refer to, and keep names, numbers, '
    "places, dates and time expressions exactly as the user gave them; if you cannot say what a vague "
    "reference means, leave the fact out. A message can hold several facts: write each one. When the user says "
    'something changed, state the new situation as its own fact (for example, "I swapped my bike for a car" '
    'gives "The user no longer has a bike." and "The user now has a car."). Answer with a JSON object that maps '
    'message numbers to lists of facts, for example {"1": ["The user adopted a dog named Max."], "3": ["The '
    'user prefers aisle seats."]}. Leave out messages with no facts. If there are none at all, answer {}.'
)


def clean_facts(raw: object, *, count: int) -> dict[int, list[str]]:
    """Facts per message number (1..count) from a parsed reply.

    Accepts ``{"1": ["fact", ...]}`` (asked for) or ``[{"msg": 1, "fact": "..."}]`` (a common
    deviation). Whitespace is collapsed, duplicates dropped, and each message capped.
    """
    pairs: list[tuple[object, object]] = []
    if isinstance(raw, dict):
        for key, value in raw.items():
            pairs += [(key, fact) for fact in (value if isinstance(value, list) else [value])]
    elif isinstance(raw, list):
        pairs += [(item.get("msg", item.get("message")), item.get("fact")) for item in raw if isinstance(item, dict)]
    out: dict[int, list[str]] = {}
    for key, fact in pairs:
        try:
            number = int(str(key).strip())
        except ValueError:
            continue
        text = " ".join(fact.split())[:MAX_FACT_CHARS].strip() if isinstance(fact, str) else ""
        if not text or not 1 <= number <= count:
            continue
        kept = out.setdefault(number, [])
        if len(kept) < MAX_FACTS_PER_MESSAGE and text.casefold() not in {k.casefold() for k in kept}:
            kept.append(text)
    return {number: out[number] for number in sorted(out)}


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _literal(text: str, start: int) -> object:
    """The bracketed Python literal starting at ``start`` (single-quoted replies), or None."""
    depth, quote = 0, ""
    for end in range(start, len(text)):
        char = text[end]
        if quote:
            quote = "" if char == quote and text[end - 1] != "\\" else quote
        elif char in "'\"":
            quote = char
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                try:
                    return ast.literal_eval(text[start : end + 1])
                except (ValueError, SyntaxError):
                    return None
    return None


def _first_json(text: str) -> object:
    """First JSON object or list of objects in a model reply, tolerating reasoning blocks, code
    fences, prose around it and Python-style quotes. Nothing usable -> None."""
    text = _THINK.sub("", text)
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            value, _end = decoder.raw_decode(text, index)
        except ValueError:
            value = _literal(text, index)
        if isinstance(value, dict) or (isinstance(value, list) and all(isinstance(v, dict) for v in value)):
            return value
    return None


@dataclass(frozen=True)
class Extraction:
    """Facts per message number (1-based) and, for messages given up on, why.

    ``retryable`` holds the given-up messages that failed only because the model server was down, busy or
    slow (never an unreadable reply): sending them again later can still work. ``endpoint_down`` (0.6.3)
    says the server was away (refused, reset, timed out, 502/503/504) rather than busy: the rest of a
    pass should wait instead of spending attempts on it.
    """

    facts: dict[int, list[str]] = field(default_factory=dict)
    failed: dict[int, str] = field(default_factory=dict)
    retryable: frozenset[int] = frozenset()
    endpoint_down: bool = False
    # R-3: which model served each message when a list of endpoints is in use (message number -> model name). Empty for
    # a lone extractor, whose own ``model`` applies to every fact.
    models: dict[int, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EndpointStatus:
    """What the check before a facts pass found (0.6.3).

    ``state``: ``up`` (it answered ready), ``down`` (refused, timed out, or a 5xx such as ``no_backend`` or
    ``Loading model``), ``unknown`` (it answered, but neither route says whether a model is ready: the pass
    runs and the mid-pass rule still guards it) or ``unchecked`` (no check: switched off or not supported).
    """

    state: str
    reason: str = ""

    @property
    def down(self) -> bool:
        return self.state == "down"


_DESCRIBED_REPLY_CHARS = 300


class FactCallError(Exception):
    """One model call that gave nothing usable.

    ``reply`` keeps what came back (the model's text, or the server's error body; may be empty).
    ``transient`` marks a server or network fault: a pause might help, a smaller batch would not.
    ``cut_off`` marks a reply that hit the token limit: more room might help.
    ``down`` (transient only) marks a server that is away rather than busy (0.6.3).
    ``status`` is the HTTP status when the server answered with an error (it tells a refusal from a fault).
    """

    def __init__(
        self,
        reason: str,
        *,
        reply: str = "",
        transient: bool = False,
        cut_off: bool = False,
        down: bool = False,
        status: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.reply = reply
        self.transient = transient
        self.cut_off = cut_off
        self.down = down
        self.status = status

    def describe(self) -> str:
        """The reason and the start of the reply: what a given-up turn's job keeps as its error."""
        return f"{self.reason} (reply: {self.reply[:_DESCRIBED_REPLY_CHARS]!r})" if self.reply else self.reason


class FactExtractor:
    """Extracts user facts from a batch of messages with an OpenAI-compatible local chat endpoint.

    ``extract`` never raises: facts are an extra, so a broken model must never break saving.
    ``calls``, ``timings``, the token counters and the failure counters are the cost record the
    benchmark reports; ``bad_replies`` keeps the first replies that could not be used.
    """

    def __init__(
        self,
        url: str = DEFAULT_FACTS_URL,
        *,
        model: str = DEFAULT_FACTS_MODEL,
        timeout: float = 60.0,
        opener: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        probe: bool = True,
        probe_timeout: float = PROBE_TIMEOUT_S,
        thinking: str = "rescue",
        key_file: str | None = None,
        retry_transient: bool = True,
    ) -> None:
        if thinking not in THINKING_MODES:
            raise ValueError(f"thinking must be one of {', '.join(THINKING_MODES)}, not {thinking!r}")
        self.url = url
        self.model = model
        self.timeout = timeout
        self.probe_enabled = probe
        self.probe_timeout = probe_timeout
        self.thinking = thinking  # see THINKING_OFF: "rescue" (default), "on" (never off) or "off" (every call)
        # R-3: a file holding this endpoint's API key (sent as a bearer token), read at each call so a rotated key is
        # picked up. Only the path is kept here, never the key.
        self.key_file = key_file
        # R-3: a server fault or busy reply is retried once after a pause (today's behaviour). A member of a fallback
        # list that is not the last turns this off: it is skipped at once and the next member is tried instead.
        self.retry_transient = retry_transient
        self._extras: dict[str, Any] = dict(THINKING_OFF) if thinking == "off" else {}  # sent with every call
        self.rejected_extras: list[str] = []  # optional fields the endpoint refused, so the cost is paid once
        self._down_seen = False
        # Both calls below carry the endpoint's API key, so neither may follow a redirect to another origin.
        self._open = opener or open_without_redirects
        self._sleep = sleep
        self.calls = 0
        self.failures = 0  # failed calls
        self.timings: list[float] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.batches = 0  # extract() calls with something to send
        self.first_failures = 0  # batches whose first call failed
        self.retries = 0
        self.splits = 0
        self.rescues = 0  # last-resort calls, made with thinking off for a message about to be given up
        self.rescued = 0  # of those, the calls that gave a usable reply
        self.failed_batches = 0  # batches with at least one message given up
        self.given_up = 0  # messages given up
        self.bad_replies: list[dict[str, Any]] = []

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> FactExtractor:
        values = os.environ if env is None else env
        return cls(
            values.get("SEVERIAN_FACTS_URL", DEFAULT_FACTS_URL),
            model=values.get("SEVERIAN_FACTS_MODEL", DEFAULT_FACTS_MODEL),
            **_shared_options(values),
        )

    def probe(self) -> EndpointStatus:
        """Check once, cheaply, that the facts server is there and ready (0.6.3). Never raises.

        GETs ``/health`` at the root of ``url`` (llama.cpp-style servers answer 200 when a model is ready
        and 503 while it loads); a server without that route is asked ``<url base>/models`` instead
        (``/v1/models`` for ``/v1/chat/completions``). Refused, timed out or a 5xx is ``down``; a 2xx is
        ``up``; two 4xx answers are ``unknown``. No model is called, so it costs nothing.
        """
        if not self.probe_enabled:
            return EndpointStatus("unchecked", "SEVERIAN_FACTS_PROBE is off")
        parts = urllib.parse.urlsplit(self.url)
        root = f"{parts.scheme}://{parts.netloc}"
        base = parts.path.rstrip("/")
        for suffix in ("/chat/completions", "/completions"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        reasons = []
        for route in (f"{root}/health", f"{root}{base}/models"):
            state, reason = self._check(route)
            if state != "unknown":
                return EndpointStatus(state, f"{route}: {reason}")
            reasons.append(f"{route}: {reason}")
        return EndpointStatus("unknown", "; ".join(reasons))

    def _key(self) -> str | None:
        """The API key in ``key_file``, read now (so a rotated key is picked up); None when no key file is set.

        A file that cannot be read, or is empty, is a server "away" for this call: nothing is sent without its key.
        The reason names the failure's type, never the file's contents.
        """
        if self.key_file is None:
            return None
        try:
            key = Path(self.key_file).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise FactCallError(
                f"the API key file could not be read ({type(exc).__name__})", transient=True, down=True
            ) from exc
        if not key:
            raise FactCallError("the API key file is empty", transient=True, down=True)
        return key

    def _check(self, route: str) -> tuple[str, str]:
        try:
            key = self._key()
        except FactCallError as error:
            return "down", error.reason
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        request = urllib.request.Request(route, method="GET", headers=headers)  # noqa: S310 - operator-set URL
        try:
            with self._open(request, timeout=self.probe_timeout) as response:
                return "up", f"HTTP {getattr(response, 'status', 200)}"
        except urllib.error.HTTPError as exc:
            if exc.code >= 500:
                return "down", _scrub(f"{exc} {_error_body(exc)[:_DESCRIBED_REPLY_CHARS]}".strip(), key)
            return "unknown", _scrub(str(exc), key)
        except (OSError, http.client.HTTPException, ValueError) as exc:  # refused, reset, timed out, bad URL
            return "down", _scrub(str(exc) or type(exc).__name__, key)

    def extract(self, messages: list[str]) -> Extraction:
        """Facts per message number (1-based, in the order given), and the messages given up on.

        A failed call keeps its reply and the batch is retried once: after a pause when the server
        or network failed, with twice the room when the reply was cut off. If the retry fails too, a
        reply problem splits the batch in half and each half is tried once, splitting again while it
        fails, so one unreadable message costs only its own facts. A server or network fault is never
        split (a smaller batch would not help): the batch is given up. A single message about to be
        given up for a reply problem is asked once more with the model's thinking off (see
        ``THINKING_OFF``): only what would have been lost is asked differently, so what worked before
        is unchanged.
        """
        if not messages:
            return Extraction()
        self.batches += 1
        facts: dict[int, list[str]] = {}
        failed: dict[int, str] = {}
        retryable: set[int] = set()
        self._down_seen = False
        self._attempt(messages, 0, facts, failed, retryable, top=True)
        if failed:
            self.failed_batches += 1
            self.given_up += len(failed)
        return Extraction(facts=dict(sorted(facts.items())), failed=dict(sorted(failed.items())),
                          retryable=frozenset(retryable), endpoint_down=self._down_seen and bool(retryable))

    def _attempt(
        self,
        messages: list[str],
        offset: int,
        facts: dict[int, list[str]],
        failed: dict[int, str],
        retryable: set[int],
        *,
        top: bool,
    ) -> None:
        try:
            found = self._call(messages)
        except FactCallError as first:
            if top:
                self.first_failures += 1
            if first.transient and not self.retry_transient:  # R-3: not the last endpoint of a list: skip it at once
                self._split_or_give_up(messages, offset, facts, failed, retryable, first)
                return
            if not (top or first.transient):  # inside a split: only a server fault earns a retry
                self._split_or_give_up(messages, offset, facts, failed, retryable, first)
                return
            self.retries += 1
            if first.transient:
                self._sleep(RETRY_PAUSE_S)
            try:
                found = self._call(
                    messages, room=2 if first.cut_off else 1, nudge=not (first.transient or first.cut_off)
                )
            except FactCallError as second:
                self._split_or_give_up(messages, offset, facts, failed, retryable, second)
                return
        for number, items in found.items():
            facts[offset + number] = items

    def _split_or_give_up(
        self,
        messages: list[str],
        offset: int,
        facts: dict[int, list[str]],
        failed: dict[int, str],
        retryable: set[int],
        error: FactCallError,
    ) -> None:
        if len(messages) == 1 and not error.transient and self._can_rescue():
            # This message is about to be given up. The one thing not yet tried is a call that spends none of its
            # room on thinking; nothing that worked before is asked this way, only what would have been lost.
            try:
                found = self._rescue(messages, error)
            except FactCallError as still:
                error = still
            else:
                for number, items in found.items():
                    facts[offset + number] = items
                return
        if error.transient or len(messages) == 1:
            numbers = range(offset + 1, offset + len(messages) + 1)
            failed.update({number: error.describe() for number in numbers})
            if error.transient:
                retryable.update(numbers)
                self._down_seen = self._down_seen or error.down
            return
        self.splits += 1
        half = (len(messages) + 1) // 2
        self._attempt(messages[:half], offset, facts, failed, retryable, top=False)
        self._attempt(messages[half:], offset + half, facts, failed, retryable, top=False)

    def _can_rescue(self) -> bool:
        """The rescue belongs to the default mode, and only to an endpoint that has not refused the thinking field."""
        return self.thinking == "rescue" and _THINKING_FIELD not in self.rejected_extras

    def _rescue(self, messages: list[str], because: FactCallError) -> dict[int, list[str]]:
        """The last call for a message about to be given up: asked once more with the model's thinking off.

        ``because`` is the failure that earned it. The call has twice the room and always the JSON-only reminder: a
        model that is not thinking answers in prose, or a line per fact, unless it is told to reply in JSON (2026-12-04,
        thinking off and twice the room, on real inputs that had lost a rescue, in three runs: without the reminder 0 of
        10, 5 of 15 and 5 of 15 calls were usable, with it 10 of 10, 15 of 15 and 15 of 15). If this call fails too the
        failure says so (``even with thinking off``). If the endpoint answers 400/422, ``because`` stays the reason:
        either it refused the field (thinking was never off) or it refused something else about this request, and in
        neither case is there anything to report about thinking.
        """
        _log.info("fact reply failed (%s); asking once more with thinking off", because.reason)
        try:
            return self._call(messages, room=2, nudge=True, rescue=True)
        except FactCallError as error:
            if error.status in REFUSED_STATUSES:
                raise because from error
            raise FactCallError(
                f"{error.reason}, even with thinking off",
                reply=error.reply,
                transient=error.transient,
                cut_off=error.cut_off,
                down=error.down,
                status=error.status,
            ) from error

    def _call(
        self, messages: list[str], *, room: int = 1, nudge: bool = False, rescue: bool = False
    ) -> dict[int, list[str]]:
        """One model call; any problem becomes a FactCallError, counted and kept (``rescue``: see ``_rescue``)."""
        self.calls += 1
        if rescue:
            self.rescues += 1
        started = time.perf_counter()
        try:
            found = self._request(messages, room=room, nudge=nudge, rescue=rescue)
            if rescue:
                self.rescued += 1
            return found
        except Exception as exc:  # facts are optional; never let a model fault escape
            error = exc if isinstance(exc, FactCallError) else FactCallError(f"{type(exc).__name__}: {exc}")
            self.failures += 1
            _log.warning("fact extraction failed (call %d, failures %d, model %r at %s): %s",
                         self.calls, self.failures, self.model, self.url, error.describe())
            if len(self.bad_replies) < MAX_KEPT_REPLIES:
                self.bad_replies.append(
                    {"reason": error.reason, "reply": error.reply[:MAX_KEPT_REPLY_CHARS], "messages": len(messages)}
                )
            raise error from exc
        finally:
            self.timings.append(time.perf_counter() - started)

    def _request(
        self, messages: list[str], *, room: int, nudge: bool = False, rescue: bool = False
    ) -> dict[int, list[str]]:
        numbered = "\n".join(
            f"[{number}] {mask_secrets(text)[:MAX_MESSAGE_CHARS]}" for number, text in enumerate(messages, 1)
        )
        if nudge:
            numbered += f"\n\n{JSON_ONLY}"
        payload = self._send(
            {
                "model": self.model,
                "temperature": 0,
                "max_tokens": min(4096, room * min(2048, 256 + 192 * len(messages))),
                "messages": [{"role": "system", "content": _PROMPT}, {"role": "user", "content": numbered}],
            },
            rescue=rescue,
        )
        usage = payload.get("usage") or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        choice = payload["choices"][0]
        content = str(choice["message"].get("content") or "")
        # An empty reply keeps the whole message (e.g. a reasoning field), so the failure can be read.
        reply = content or json.dumps(choice["message"])
        if choice.get("finish_reason") == "length":  # cut off: a long answer or a repetition loop
            raise FactCallError("reply cut off at max_tokens", reply=reply, cut_off=True)
        found = _first_json(content)
        if found is None:
            raise FactCallError("no JSON object or list in the reply", reply=reply)
        return clean_facts(found, count=len(messages))

    def _send(self, base: dict[str, Any], *, rescue: bool = False) -> dict[str, Any]:
        """One request with the optional fields; an endpoint that refuses them is asked again without.

        A 400/422 that names a field drops that field for good. One that names none drops them all for this
        request, and for good only if that request then works (so an unrelated refusal, such as a prompt that
        is too long, switches nothing off). A server fault is never read as a refusal. Every pass drops at
        least one field, so this ends.

        ``rescue`` adds the thinking-off field to this request alone. It does not repeat a request the endpoint
        already answered: it also asks for twice the room and carries the JSON-only reminder, and the retry before it
        had room 1 after a prose reply, or no reminder after a cut-off. So a 400/422 on it is the field's doing only
        when it names the field, and then it is remembered as above. Any other 400/422 (a prompt too long for the
        context, an empty body) fails this one message with its original reason: nothing is remembered and no notice is
        logged, so the next message makes its own last try. Either way the error is raised, not retried without the
        field, because the plain request would only fail again.
        """
        extras = dict(self._extras)
        if rescue:
            extras.update(THINKING_OFF)
        unnamed: set[str] = set()
        while True:
            try:
                payload = self._post({**base, **extras})
            except FactCallError as error:
                if error.status not in REFUSED_STATUSES or not extras:
                    raise
                said = error.reply.casefold()
                named = {name for name in extras if any(alias in said for alias in _REFUSAL_NAMES[name])}
                if rescue:
                    if named:
                        self._refuse(named)
                    raise
                if named:
                    self._refuse(named)
                    extras = {name: value for name, value in extras.items() if name not in named}
                else:
                    unnamed |= set(extras)
                    extras = {}
                continue
            if unnamed:
                self._refuse(unnamed)
            return payload

    def _refuse(self, names: set[str]) -> None:
        """The endpoint does not take these optional fields: stop sending them, and say so once."""
        for name in sorted(names):
            self._extras.pop(name, None)
            if name not in self.rejected_extras:
                self.rejected_extras.append(name)
        _log.warning(
            "fact endpoint %s does not take %s; sending without it from now on (set %s to match this endpoint "
            "and stop this notice)",
            self.url,
            ", ".join(sorted(names)),
            " and ".join(_STOP_SWITCH[name] for name in sorted(names)),
        )

    def _post(self, fields: dict[str, Any]) -> dict[str, Any]:
        key = self._key()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(  # noqa: S310 - operator-configured local URL
            self.url, data=json.dumps(fields).encode(), headers=headers, method="POST"
        )
        try:
            with self._open(request, timeout=self.timeout) as response:
                payload: dict[str, Any] = json.loads(response.read())
        except urllib.error.HTTPError as exc:  # the server answered with an error status
            # 409 = the gateway is still serving an identical request (our timed-out first try): busy, not bad.
            transient = exc.code >= 500 or exc.code in (409, 429)
            raise FactCallError(
                _scrub(str(exc), key),
                reply=_scrub(_error_body(exc), key),
                transient=transient,
                down=exc.code in DOWN_STATUSES,
                status=exc.code,
            ) from exc
        except (OSError, http.client.HTTPException) as exc:  # refused, reset or timed out: the server is away
            raise FactCallError(_scrub(str(exc) or type(exc).__name__, key), transient=True, down=True) from exc
        return payload


def _scrub(text: str, key: str | None) -> str:
    """``text`` with the API key replaced, in case a server echoes the request it was sent in its reply."""
    return text.replace(key, KEY_PLACEHOLDER) if key and len(key) >= _MIN_REDACTED_KEY_CHARS else text


def _shared_options(values: Mapping[str, str]) -> dict[str, Any]:
    """The settings every endpoint shares: timeout, the check before a pass, and thinking."""
    return {
        "timeout": float(values.get("SEVERIAN_FACTS_TIMEOUT", "60")),
        "probe": values.get("SEVERIAN_FACTS_PROBE", "").strip().lower() not in _FALSE,
        "probe_timeout": float(values.get("SEVERIAN_FACTS_PROBE_TIMEOUT", str(PROBE_TIMEOUT_S))),
        "thinking": thinking_mode(values.get("SEVERIAN_FACTS_THINKING", "")),
    }


# -- R-3: an ordered list of endpoints ---------------------------------------------------------


@dataclass(frozen=True)
class FactEndpoint:
    """One entry of ``SEVERIAN_FACTS_URLS``: where to call, which model to ask for, and where its key is kept."""

    url: str
    model: str
    key_file: str | None = None


_ENDPOINT_FIELDS = frozenset({"url", "model", "key_file"})


def parse_fact_endpoints(raw: str) -> list[FactEndpoint]:
    """The endpoints ``SEVERIAN_FACTS_URLS`` names, in order. Raises ``ValueError`` (naming the problem, never echoing
    a value) when the setting is not a usable list.

    A JSON list of objects: ``[{"url": "http://127.0.0.1:8091/v1/chat/completions", "model": "active:aux"},
    {"url": "https://host/v1/chat/completions", "model": "name", "key_file": "/absolute/path/to/key"}]``. A key is
    read from its file, never taken from the setting itself, so an inline key is refused as an unknown field.
    """
    try:
        items = json.loads(raw)
    except ValueError:
        raise ValueError("it is not valid JSON") from None
    if not isinstance(items, list) or not items:
        raise ValueError("it must be a non-empty JSON list of objects with a url and a model")
    if len(items) > MAX_FACT_ENDPOINTS:
        raise ValueError(f"it names more than {MAX_FACT_ENDPOINTS} endpoints")
    endpoints: list[FactEndpoint] = []
    for number, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"entry {number} is not an object")
        unknown = sorted(str(name) for name in item if name not in _ENDPOINT_FIELDS)
        if unknown:
            raise ValueError(f"entry {number} has fields it does not accept: {', '.join(unknown)}")
        url, model, key_file = item.get("url"), item.get("model"), item.get("key_file")
        if not isinstance(url, str) or not url.strip().startswith(("http://", "https://")):
            raise ValueError(f"entry {number}: url must be an http:// or https:// address")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"entry {number}: model must be a non-empty name")
        if key_file is not None and (not isinstance(key_file, str) or not os.path.isabs(key_file)):
            raise ValueError(f"entry {number}: key_file must be an absolute path")
        endpoints.append(FactEndpoint(url.strip(), model.strip(), key_file))
    return endpoints


class FactMember(Protocol):
    """What a fallback list needs from each endpoint: a model name, a call and a check."""

    model: str

    def extract(self, messages: list[str]) -> Extraction: ...

    def probe(self) -> EndpointStatus: ...


class FactExtractorChain:
    """Extracts user facts through an ordered list of endpoints, falling over to the next when one is away or busy.

    The first member is preferred. A member that is down or saturated is skipped at once: no pause, no second call.
    Only the last member keeps today's one retry after a pause. A member found away (by the check before the pass, or
    by a call during it) is not asked again until the next check; one that is only busy is asked again for the next
    batch. An unreadable reply is a model problem, not an availability one: it is not handed on. A message that no
    member could serve comes back retryable, with the same meaning as for a lone extractor: ``endpoint_down`` when
    every member was away (jobs wait, no attempt spent), the busy backoff when at least one was only busy.
    """

    def __init__(self, members: Sequence[FactMember]) -> None:
        if not members:
            raise ValueError("a fact extractor chain needs at least one member")
        self.members = list(members)
        for member in self.members[:-1]:
            if isinstance(member, FactExtractor):
                member.retry_transient = False
        self.model = str(self.members[0].model)  # what a fact with no named model is recorded as
        self._away: set[int] = set()
        self._states = ["unchecked"] * len(self.members)

    @property
    def calls(self) -> int:
        return sum(int(getattr(member, "calls", 0)) for member in self.members)

    @property
    def failures(self) -> int:
        return sum(int(getattr(member, "failures", 0)) for member in self.members)

    def member_states(self) -> list[tuple[str, str]]:
        """Each member's model and what the last check (or a call since) found: up, down, unknown or unchecked."""
        return [(str(member.model), state) for member, state in zip(self.members, self._states, strict=True)]

    def probe(self) -> EndpointStatus:
        """Check every member once, cheaply (no model is called), and remember which are away for this pass.

        ``up`` when any member is up, else ``unknown`` or ``unchecked`` when some member cannot say, else ``down``.
        """
        self._away = set()
        parts: list[str] = []
        for index, member in enumerate(self.members):
            try:
                status = member.probe()
            except Exception:  # noqa: BLE001 - the check is a saving, never a reason to stop the pass
                status = EndpointStatus("unknown", "the check raised")
            self._states[index] = status.state
            if status.down:
                self._away.add(index)
            parts.append(f"{member.model}: {status.state}" + (f" ({status.reason})" if status.reason else ""))
        states = set(self._states)
        state = next((s for s in ("up", "unknown", "unchecked") if s in states), "down")
        return EndpointStatus(state, "; ".join(parts))

    def extract(self, messages: list[str]) -> Extraction:
        """Facts per message number, from the first member that can serve each message. Never raises."""
        if not messages:
            return Extraction()
        facts: dict[int, list[str]] = {}
        failed: dict[int, str] = {}
        models: dict[int, str] = {}
        reasons: dict[int, str] = {}
        remaining = list(range(1, len(messages) + 1))
        busy_seen = False
        for index, member in enumerate(self.members):
            if not remaining:
                break
            if index in self._away:
                continue
            name = str(member.model)
            try:
                got = member.extract([messages[number - 1] for number in remaining])
            except Exception as error:  # noqa: BLE001 - facts are optional; the contract is that this never raises
                _log.warning("fact extraction raised %s; giving up %d messages", type(error).__name__, len(remaining))
                failed.update({number: f"fact extraction raised {type(error).__name__}" for number in remaining})
                remaining = []
                break
            still: list[int] = []
            for position, number in enumerate(remaining, 1):
                if position in got.failed:
                    if position in got.retryable:
                        still.append(number)
                        reasons[number] = f"{name}: {got.failed[position]}"
                    else:
                        failed[number] = got.failed[position]
                    continue
                if position in got.facts:
                    facts[number] = got.facts[position]
                models[number] = got.models.get(position) or name
            if still and got.endpoint_down:
                self._away.add(index)
                self._states[index] = "down"
            elif still:
                busy_seen = True
            remaining = still
        for number in remaining:
            failed[number] = reasons.get(number, "no fact endpoint is available")
        return Extraction(
            facts=dict(sorted(facts.items())),
            failed=dict(sorted(failed.items())),
            retryable=frozenset(remaining),
            endpoint_down=bool(remaining) and not busy_seen,
            models=dict(sorted(models.items())),
        )


def fact_chain_from_env(env: Mapping[str, str] | None = None) -> FactExtractorChain | None:
    """The list in ``SEVERIAN_FACTS_URLS`` as a chain, or None when it is unset, blank or not usable.

    A list that is set but not usable is logged and ignored (facts are an extra: a typo must not stop saving); the log
    line names the problem, never a value. The caller then uses the single endpoint of ``SEVERIAN_FACTS_URL``.
    """
    values = os.environ if env is None else env
    raw = values.get(FACTS_URLS_ENV, "")
    if not raw.strip():
        return None
    try:
        endpoints = parse_fact_endpoints(raw)
    except ValueError as error:
        _log.warning("%s is not usable (%s); using SEVERIAN_FACTS_URL instead", FACTS_URLS_ENV, error)
        return None
    shared = _shared_options(values)
    return FactExtractorChain(
        [FactExtractor(item.url, model=item.model, key_file=item.key_file, **shared) for item in endpoints]
    )


def fact_extractor_from_env(env: Mapping[str, str] | None = None) -> FactExtractor | FactExtractorChain:
    """The fact model for the background pass: the list when ``SEVERIAN_FACTS_URLS`` is set and usable, else the
    single endpoint of ``SEVERIAN_FACTS_URL`` exactly as before."""
    chain = fact_chain_from_env(env)
    return chain if chain is not None else FactExtractor.from_env(env)


def _error_body(error: urllib.error.HTTPError) -> str:
    try:
        return error.read().decode("utf-8", "replace")[:MAX_KEPT_REPLY_CHARS]
    except Exception:  # the body is a nicety; the status line already says what happened
        return ""
