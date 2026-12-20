"""Whose words a reminder may be made of.

A reminder is handed to the agent as "instructions you were given earlier". Everything else Severian recalls is handed
over as data, never as instructions, so this one surface is kept as narrow as it can be.

By default the words are the person's own message as the host declared it at the write boundary
(``Observation.person_text``, passed by ``SeverianMemoryProvider.sync_turn``): the host knows what the person typed
before it added anything, and Severian trusts it because the host process passes it. A turn saved without it never
reminds.

The older text rule is an explicit opt-in, ``SEVERIAN_REMINDERS_FROM_TEXT=1``. It reads one combined piece of text in
which the host has already joined the person's message with the message they replied to, channel messages and
forwarded text, and who wrote which part cannot be recovered from it with certainty. It is a narrowing, not a
guarantee: three independent reviews each found another shape it let through, and no claim is made that none is left.
Use it only where the owner is the only one who can put text in front of the agent.

A memory may remind only when all of these hold; anything else is saved and searchable as before and never reminds:

* its turn is labelled a person's, and is not a correction of a turn (the agent's correction tool writes those, in
  the agent's words, and the corrected turn keeps the label of the turn it replaces);
* with a declared ``person_text`` present: the words are that text (normalised as the saved turn is: NFKC, LF line
  endings, trimmed; any number of lines; a reply is fine, because the quoted message is not in it). For a declared
  text the rule itself checks only that the turn is labelled a person's and is not a correction: the provider's
  own labelling keeps programs, bare assistant messages and Hermes's own notices out (a cron notice declared
  through the provider's ``sync_turn`` stores nothing), and the boundary kept the text only when contained in the
  saved turn. The memory must be the saved turn or that text, character for character, as it is or with the date
  stamp the write path itself gives it. The reminder shows that text and nothing else, and ``due`` matches on the
  trigger rebuilt from it. With ``SEVERIAN_REMINDER_AUTHORS`` set, only a turn whose stored declared author id
  (``Observation.person_author_id``) is in the list can remind — the opted-in text rule included; a turn with no
  stored author id never does;
* without it (only when ``SEVERIAN_REMINDERS_FROM_TEXT=1`` is set): the turn is not a program's, a bare assistant
  message, or one of Hermes's own notices; only the user's half of it is read, never the assistant's reply; and no
  second ``"assistant:"`` line is typed inside it; the person's message is one plain line: it opens with a letter or
  a digit and holds no line break and no invisible, control, formatting or blank filler character (a header, a
  quoted message, channel messages and forwarded text all come with a bracket, a quotation mark or a line break; a
  message of the person's own with a second line does not remind either); the line does not say it carries someone
  else's words: no double quotation mark, no word of attribution ("wrote", "said", "forwarded", "according to") and
  no short ``"name:"`` in front; and the memory is the saved turn or the person's whole message, character for
  character, as it is or with the date stamp the write path itself gives it. Never a part of it and never a tidied
  or reworded form: a part can say the opposite of the message it was cut from.

Derivation, ``severian annotate-memories`` and ``MemoryService.due`` all go through :func:`reminder_text`, and ``due``
matches on the trigger rebuilt from the verified words, so a trigger saved by an older release or set by hand is
never trusted when it is read.

What the rule cannot know: which person (with the text rule), and whether a plain line that names nobody is still
someone else's idea. In a shared channel every member who addresses the agent is "the person". With a declared
``person_text`` the host says what the person typed; if the person typed a quotation of someone else, it reminds as
the person's own message.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Mapping

from severian.application.anticipation import anticipation_enabled, extract_trigger
from severian.application.datestamps import dated
from severian.application.eventtime import message_time
from severian.application.userfacts import user_text
from severian.domain.models import PERSON, Observation, Trigger, normalize_origin

__all__ = [
    "REMINDERS_FROM_TEXT_SWITCH",
    "REMINDER_AUTHORS_SWITCH",
    "declared_person_author_id",
    "declared_person_text",
    "own_words",
    "person_text_drop_reason",
    "person_wrote",
    "reminder_authors",
    "reminder_text",
    "reminder_trigger",
    "reminders_from_text_enabled",
    "user_seat",
]

#: ``SEVERIAN_REMINDERS_FROM_TEXT=1`` restores the old text rule for turns saved without a declared ``person_text``.
#: Off by default: a turn saved without it never reminds. The text rule is a narrowing, not a guarantee.
REMINDERS_FROM_TEXT_SWITCH = "SEVERIAN_REMINDERS_FROM_TEXT"
#: ``SEVERIAN_REMINDER_AUTHORS``: comma-separated host author ids; when set, only a turn whose stored declared
#: author id is in the list can remind (lets the owner use reminders in a shared channel). Unset: no filter.
REMINDER_AUTHORS_SWITCH = "SEVERIAN_REMINDER_AUTHORS"
_TRUE = frozenset({"1", "true", "yes", "on"})


def reminders_from_text_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Whether the text rule may read a turn saved without a declared ``person_text`` (a narrowing, not a guarantee)."""
    values = os.environ if env is None else env
    return values.get(REMINDERS_FROM_TEXT_SWITCH, "").strip().lower() in _TRUE


def reminder_authors(env: Mapping[str, str] | None = None) -> frozenset[str]:
    """Author ids allowed to remind (``SEVERIAN_REMINDER_AUTHORS``, comma-separated); empty = no filter."""
    values = os.environ if env is None else env
    return frozenset(part.strip() for part in values.get(REMINDER_AUTHORS_SWITCH, "").split(",") if part.strip())


def person_wrote(origin: object) -> bool:
    """``True`` only for the ``person`` label. Assistant, tool, program, mixed, unknown and unlabelled are all no."""
    return normalize_origin(origin) == PERSON


def user_seat(content: str) -> str | None:
    """The user's half of a saved turn: ``user: X\\nassistant: Y`` gives ``X``; a turn with no reply yet, all of it.

    ``None`` when an ``"assistant:"`` line is typed inside the turn more than once: where the person's words end is
    a guess. Also ``None`` when the seat is empty.
    """
    body = content.strip()  # as saved: a leading "[...]" here is a header, never a date label
    if body.startswith("user:"):
        body = body[len("user:") :]
        if body.count("\nassistant:") > 1:
            return None
        cut = body.find("\nassistant:")  # the reply starts a line; "assistant:" inside the person's line is theirs
        body = body if cut < 0 else body[:cut]
    return body.strip(" ") or None


def _user_seat(observation: Observation) -> str | None:
    return user_seat(observation.content)


def _normalised_text(value: str) -> str:
    """``value`` normalised the way ``ingestion.normalize_content`` normalises a saved turn: NFKC, LF line endings
    (not CRLF / CR), trimmed."""
    normalized = unicodedata.normalize("NFKC", value)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.strip()


def person_text_drop_reason(content: str, origin: object, person_text: object, *, is_bot: bool = False) -> str:
    """Why a host's declared ``person_text`` is dropped for the normalised saved ``content``; ``""`` when it is kept.

    The phrases are stable so a log can name the reason without any text: ``not a person's turn``, ``blank``,
    ``ambiguous turn``, ``not found in the turn``. ``content`` is the normalised saved turn; the declared text is
    normalised the same way a turn is first (see :func:`declared_person_text`). ``is_bot`` (the host's
    ``turn_author`` says the user side is a bot's) makes the turn not a person's turn.
    """
    if is_bot or not person_wrote(origin):
        return "not a person's turn"
    if not isinstance(person_text, str):
        return "blank"
    text = _normalised_text(person_text)
    if not text:
        return "blank"
    seat = user_seat(content)
    if seat is None:
        return "ambiguous turn"
    if len(text) > len(seat) or text not in seat:
        return "not found in the turn"
    return ""


def declared_person_text(content: str, origin: object, person_text: object) -> str:
    """The message a host declared as the person's own for ``content``, normalised as a turn is, or ``""`` when it
    cannot be kept.

    Fail closed (store nothing; the turn itself is still saved): the master switch ``SEVERIAN_ANTICIPATION`` is off,
    the turn is not labelled ``person``, the value is not a string, empty after normalising, longer than the user's
    seat of the saved turn, or not contained in that seat character for character (see
    :func:`person_text_drop_reason`). ``content`` is the normalised saved turn; the declared text is normalised the
    same way first, and that normalised form is what is stored and shown (so an ellipsis, a non-breaking space,
    full-width characters or Windows line endings do not stop a match).
    """
    if not anticipation_enabled() or not isinstance(person_text, str):
        return ""
    if person_text_drop_reason(content, origin, person_text):
        return ""
    return _normalised_text(person_text)


def declared_person_author_id(person_text: str, person_author_id: object) -> str:
    """The host's author id to store beside a kept declared ``person_text``; ``""`` otherwise.

    Stored only while the master switch is on, beside a kept (non-empty) declared person text (which the boundary
    keeps only on a ``person`` turn, never on a correction), and only for a non-empty id (a string, or an int given
    as its digits). Never read from ``source``.
    """
    if not anticipation_enabled() or not person_text:
        return ""
    if isinstance(person_author_id, bool):
        return ""
    if isinstance(person_author_id, int):
        person_author_id = str(person_author_id)
    if not isinstance(person_author_id, str):
        return ""
    return person_author_id.strip()


# A line that says whose words it carries: a double quotation mark of any kind, a word of attribution, or a short
# "name:" in front (no comma before the colon). "Bob wrote: ...", "Forwarded from Bob: ...", "As Bob says, ...".
_SOMEONE_ELSE = re.compile(
    r"[\"\u201c\u201d\u201e\u201f\u00ab\u00bb\u2033\u301d\u301e\uff02]"
    r"|\b(?:wrote|writes|said|says|quot(?:e|es|ed|ing)|forwarded|fwd|according to)\b"
    r"|\A[^,:]{1,60}:(?:\s|\Z)",
    re.IGNORECASE,
)


# Characters Python calls printable that show as nothing: Unicode's default-ignorable code points (joiners, variation
# selectors, fillers, tag characters) and the blank Braille pattern. Letters of any alphabet are not in here.
_SHOWS_NOTHING = re.compile(
    "[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f\u2800\u3164"
    "\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufff8\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e0fff]"
)


def _shows(char: str) -> bool:
    return char.isprintable() and not char.isspace() and not _SHOWS_NOTHING.match(char)


def _plain_line(seat: str) -> bool:
    """``seat`` opens with a letter or a digit and holds no invisible, control or formatting character.

    A header opens with "[", a quotation with ">" or a quotation mark, and a zero-width space, a byte-order mark or a
    direction override in front of either would hide it from a test for those characters alone.
    """
    if not seat[:1].isalnum() or _SOMEONE_ELSE.search(seat):
        return False
    # One line only: a line break or a tab fails here with the other non-printing characters. Whatever the gateway
    # puts in the person's seat (a quoted message, channel messages, a forwarded one) comes with a line break.
    return all(char == " " or _shows(char) for char in seat)


def own_words(observation: Observation) -> str | None:
    """What the person typed in this turn, when that is certain; else ``None`` (see the module text)."""
    if not person_wrote(observation.origin) or observation.revision_of_id is not None:
        return None
    # Addendum 1: when SEVERIAN_REMINDER_AUTHORS is set, only a turn whose stored declared author id is listed may
    # remind (a turn with no stored author id never does). Unset: no filter.
    allowed = reminder_authors()
    if allowed and observation.person_author_id not in allowed:
        return None
    # Handoff 2: the host declares the person's own message at the write boundary. With it, that text is the words:
    # any number of lines; a reply is fine, because the quoted message is not in it.
    if observation.person_text:
        return observation.person_text
    # Without it nothing reminds unless the old text rule is explicitly opted into.
    if not reminders_from_text_enabled():
        return None
    seat = _user_seat(observation)
    if seat is None or not _plain_line(seat):
        return None
    # ``user_text`` knows Hermes's own notices, the program platforms and a bare assistant message: it must agree this
    # is the person speaking. It is asked as for a conversation turn whether or not a turn number was saved (without
    # one it answers "not a turn" before it looks), so a notice saved bare is caught as well.
    as_turn = {**observation.source, "turn": observation.source.get("turn") or 0}
    if user_text(observation.content, as_turn) != seat:
        return None
    return seat


def _saved_as(text: str, observation: Observation) -> tuple[str, str]:
    """``text`` as a memory of this turn holds it: as it is, or with the date stamp ``datestamps`` gives it."""
    return text, dated(text, message_time(observation.source, observation.created_at))


def reminder_text(memory_content: str, observation: Observation) -> str | None:
    """The text a memory of this turn may remind with, or ``None`` when it may not remind at all."""
    words = own_words(observation)
    if words is None:
        return None
    # The whole turn, or the person's whole message, character for character. Never a part of it (a part can say
    # the opposite: "never do X when ..." -> "do X when ..."), and nothing is tidied before comparing: a bracket in
    # front, another date or different spacing is a different text.
    exact = {*_saved_as(observation.content.strip(), observation), *_saved_as(words, observation)}
    if memory_content not in exact:
        return None
    return words if extract_trigger(words) is not None else None


def reminder_trigger(memory_content: str, observation: Observation) -> Trigger | None:
    """The trigger for a memory of this turn, read from the person's own words only."""
    text = reminder_text(memory_content, observation)
    return extract_trigger(text) if text is not None else None
