"""M-5: what each recall handed over, and whether the reply used it (measurement only).

``SEVERIAN_RECALL_LEDGER=1`` (off by default; it adds one small write per recall). The Hermes provider records, for
each block it hands over, the cited ids in the order shown (``recall.delivered``), and after the turn, which of those
items the reply cited by id or reused a distinctive run of words from (``recall.used``). Ids, counts and a hash of the
question only: no memory text and no question text is stored. Nothing ranks on it; ``severian recall-ledger`` reads
it back as weekly totals.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping, Sequence

__all__ = ["RECALL_LEDGER", "REUSE_WORDS", "delivered_items", "query_hash", "recall_ledger_enabled", "used_items"]

RECALL_LEDGER = "SEVERIAN_RECALL_LEDGER"
#: A reply reuses an item when it repeats this many consecutive words of it (case and punctuation ignored).
REUSE_WORDS = 6
_TRUE = frozenset({"1", "true", "yes", "on"})
_FRAME = re.compile(r"^\[((?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})(?:,[0-9a-f-]{36})*)\] ")
_TAG = re.compile(r"^\[from [a-z]+\] ")
_SOURCE_LINE = re.compile(r"\nsource: [^\n]*\Z")
_WORD = re.compile(r"[a-z0-9]+")


def recall_ledger_enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(RECALL_LEDGER, "").strip().lower() in _TRUE


def query_hash(query: str) -> str:
    return hashlib.sha256(query.encode()).hexdigest()[:16]


def delivered_items(block: str) -> list[tuple[str, str]]:
    """(the ids an item cites, its text) for each item of a context block, in the order shown.

    An item is a paragraph that opens with Severian's citation frame (memory ids, or the source turns' ids under
    compact cites). The statement line, the bootstrap header and trailing notes are not items. The origin label and a
    trailing ``source:`` line are not part of the text.
    """
    items: list[tuple[str, str]] = []
    for paragraph in block.split("\n\n"):
        match = _FRAME.match(paragraph)
        if match is None:
            continue
        text = _TAG.sub("", paragraph[match.end() :], count=1)
        items.append((match.group(1), _SOURCE_LINE.sub("", text)))
    return items


def _runs(text: str, size: int) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def used_items(reply: str, items: Sequence[tuple[str, str]]) -> list[str]:
    """The cited ids of the items ``reply`` used: it names one of the item's ids, or repeats ``REUSE_WORDS``
    consecutive words of its text. A few shared words are not reuse."""
    said = _runs(reply, REUSE_WORDS)
    used: list[str] = []
    for cited, text in items:
        if any(identifier in reply for identifier in cited.split(",")) or said & _runs(text, REUSE_WORDS):
            used.append(cited)
    return used
