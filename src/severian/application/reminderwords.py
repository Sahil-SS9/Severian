"""Whose words a reminder may be made of.

A reminder is handed to the agent as "instructions you were given earlier". Everything else Severian recalls is handed
over as data, never as instructions, so this one surface holds only what a person typed themselves, and only where
that can be told with certainty. Anything else gets no reminder (fail closed):

* a turn nobody labelled as a person's;
* a correction of a turn: the agent's correction tool writes those, in the agent's words, and the corrected turn
  keeps the label of the turn it replaces;
* a program's turn, a bare assistant message, the assistant's reply inside a person's turn;
* a user seat that opens with a bracketed header. The gateway puts the message replied to and recent channel messages
  in front of what the person typed, each under such a header, and their text is inserted as it was written: a quoted
  message can close its own quote, and a channel member can type the "[New message]" line. Until the gateway passes
  the person's own message separately, a reply or a message with channel context does not remind;
* a memory a model wrote in its own words, or took from the reply: only the whole turn, or a memory that is one or
  more whole sentences of what the person typed, word for word, can carry a trigger. A fragment of a sentence does
  not count: it can say the opposite of the sentence it was cut from.

Derivation, ``severian annotate-memories`` and ``MemoryService.due`` all go through :func:`reminder_text`, so a
trigger saved by an older release or set by hand is checked again when it is read.
"""

from __future__ import annotations

import re

from severian.application.anticipation import extract_trigger
from severian.application.userfacts import user_text
from severian.domain.models import PERSON, Observation, Trigger, normalize_origin

__all__ = ["own_words", "person_wrote", "reminder_text", "reminder_trigger"]

_LABEL = re.compile(r"^\[[^\]\n]{1,80}\][ \t]*")  # a saved turn's own date label
_SPACE = re.compile(r"\s+")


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
        cut = body.find("\nassistant:")  # the reply starts a line; "assistant:" inside the person's line is theirs
        body = body if cut < 0 else body[:cut]
    return body.strip() or None, is_turn


def _plain_line(seat: str) -> bool:
    """``seat`` opens with a letter or a digit and holds no invisible, control or formatting character.

    A header opens with "[", a quotation with ">" or a quotation mark, and a zero-width space, a byte-order mark or a
    direction override in front of either would hide it from a test for those characters alone.
    """
    if not seat[:1].isalnum():
        return False
    # One line only: a line break or a tab fails here with the other non-printing characters. Whatever the gateway
    # puts in the person's seat (a quoted message, channel messages, a forwarded one) comes with a line break.
    return all(char == " " or (char.isprintable() and not char.isspace()) for char in seat)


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


def _plain(text: str) -> str:
    return _SPACE.sub(" ", _LABEL.sub("", text, count=1)).strip()


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\s*\n+\s*")


def _sentences(text: str) -> list[str]:
    parts = (_SPACE.sub(" ", part).strip().rstrip(".!?") for part in _SENTENCE_END.split(text))
    return [part for part in parts if part]


def _whole_sentences(text: str, words: str) -> bool:
    """``text`` is one or more whole, consecutive sentences (or lines) of ``words``, not a fragment of one.

    A fragment can say the opposite of the sentence it was cut from ("never do X when ..." -> "do X when ...").
    """
    wanted, said = _sentences(text), _sentences(words)
    width = len(wanted)
    return bool(wanted) and any(said[start : start + width] == wanted for start in range(len(said) - width + 1))


def reminder_text(memory_content: str, observation: Observation) -> str | None:
    """The text a memory of this turn may remind with, or ``None`` when it may not remind at all."""
    words = own_words(observation)
    if words is None:
        return None
    text = _plain(memory_content)
    if text == _plain(observation.content):  # the memory is the whole turn: remind with the person's half of it
        candidate = words
    elif text and _whole_sentences(text, words):  # the person's own sentence(s), word for word
        candidate = text
    else:  # a model's wording, a fragment, or something lifted from the reply: not what the person typed
        return None
    return candidate if extract_trigger(candidate) is not None else None


def reminder_trigger(memory_content: str, observation: Observation) -> Trigger | None:
    """The trigger for a memory of this turn, read from the person's own words only."""
    text = reminder_text(memory_content, observation)
    return extract_trigger(text) if text is not None else None
