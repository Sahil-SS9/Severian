"""Whose words a reminder may be made of.

A reminder is handed to the agent as "instructions you were given earlier". Everything else Severian recalls is handed
over as data, never as instructions, so this one surface holds only what a person typed themselves, and only where
that can be told with certainty. Authorship cannot be rebuilt from one combined message, so the rule is an allow-list.
A memory may remind only when all of these hold; anything else is saved and searchable as before and never reminds:

* its turn is labelled a person's, and is not a correction of a turn (the agent's correction tool writes those, in
  the agent's words, and the corrected turn keeps the label of the turn it replaces);
* the turn is not a program's, a bare assistant message, or one of Hermes's own notices, and only the user's half of
  it is read, never the assistant's reply;
* the person's message is one plain line: it opens with a letter or a digit and holds no line break and no invisible,
  control or formatting character. The gateway puts the message replied to, recent channel messages and forwarded
  text in front of what the person typed, inserted as written: a quoted message can close its own quote, a channel
  member can type the "[New message]" line, and a zero-width space can hide a header. All of that comes with a header,
  a quotation mark or a line break, so none of it is one plain line. A message of the person's own with a second line
  does not remind either. Until the gateway passes the person's own message separately, that is the price;
* the memory is the whole turn or the person's whole message, word for word. Never a part of it: a part can say the
  opposite of the message it was cut from, and where a sentence ends cannot be told with certainty.

Derivation, ``severian annotate-memories`` and ``MemoryService.due`` all go through :func:`reminder_text`, and ``due``
matches on the trigger rebuilt from the verified words, so a trigger saved by an older release or set by hand is
never trusted when it is read.

What the rule cannot know: which person. In a shared channel every member who addresses the agent is "the person".
"""

from __future__ import annotations

import re

from severian.application.anticipation import extract_trigger
from severian.application.datestamps import dated
from severian.application.eventtime import message_time
from severian.application.userfacts import user_text
from severian.domain.models import PERSON, Observation, Trigger, normalize_origin

__all__ = ["own_words", "person_wrote", "reminder_text", "reminder_trigger"]



def person_wrote(origin: object) -> bool:
    """``True`` only for the ``person`` label. Assistant, tool, program, mixed, unknown and unlabelled are all no."""
    return normalize_origin(origin) == PERSON


def _user_seat(observation: Observation) -> tuple[str | None, bool]:
    """The user's half of a saved turn, and whether it was saved as a conversation turn.

    ``user: X\\nassistant: Y`` gives ``X``; a turn with no reply yet gives all of it.
    """
    body = observation.content.strip()  # as saved: a leading "[...]" here is a header, never a date label
    if body.startswith("assistant:") or observation.source.get("speaker") == "assistant":
        return None, True
    is_turn = observation.source.get("turn") is not None
    if body.startswith("user:"):
        is_turn = True
        body = body[len("user:") :]
        if body.count("\nassistant:") > 1 or "\nuser:" in body:
            return None, True  # a role line typed inside the message: where the person's words end is a guess
        cut = body.find("\nassistant:")  # the reply starts a line; "assistant:" inside the person's line is theirs
        body = body if cut < 0 else body[:cut]
    return body.strip(" ") or None, is_turn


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
    seat, is_turn = _user_seat(observation)
    if seat is None or not _plain_line(seat):
        return None
    # ``user_text`` knows Hermes's own notices and the program platforms: it must agree this is the person speaking.
    # (A saved note with no turn number is not a conversation turn to it, so there the seat itself is the test.)
    if is_turn and user_text(observation.content, observation.source) != seat:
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
