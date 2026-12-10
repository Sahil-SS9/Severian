"""R-21b: each query word sent once, behind ``SEVERIAN_FTS_DISTINCT_TERMS`` (off by default).

A long message repeats words: the 7,823-character turn in the sample has 1,084 tokens but 232
distinct words, and the product sends every token as its own OR term. Sending each word once makes
the ranking pass cheaper, but it changes ranking (a repeated word currently weights the term by
repetition), so it is a switch, off by default, and byte-identical when off.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from severian.domain.models import Memory, Scope
from severian.infrastructure.fts import FTS5Index

SCOPE = Scope(
    tenant_id="t1",
    profile_id="p1",
    collection_id="c1",
    agent_id="a1",
    session_id="s1",
)


def memory(content: str, *, observation: str) -> Memory:
    return Memory(
        scope=SCOPE,
        kind="fact",
        content=content,
        source_observation_ids=[observation],
        model_id="local/test-model",
        prompt_version="prompt-v1",
        confidence=0.9,
    )


def test_switch_off_sends_every_word(monkeypatch: pytest.MonkeyPatch) -> None:
    """Off (the default): a repeated word stays a repeated term — today's behaviour exactly."""
    monkeypatch.delenv("SEVERIAN_FTS_DISTINCT_TERMS", raising=False)
    assert FTS5Index._match_query("alpha alpha beta") == '"alpha" OR "alpha" OR "beta"'
    assert FTS5Index._match_query("alpha beta") == '"alpha" OR "beta"'


def test_switch_on_sends_each_word_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """On: one term per distinct word, the first occurrence kept."""
    monkeypatch.setenv("SEVERIAN_FTS_DISTINCT_TERMS", "1")
    assert FTS5Index._match_query("alpha alpha beta") == '"alpha" OR "beta"'
    assert FTS5Index._match_query("alpha beta alpha beta alpha") == '"alpha" OR "beta"'


def test_the_switch_is_case_insensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same word in different case is one word (FTS5 terms are case-insensitive anyway)."""
    monkeypatch.setenv("SEVERIAN_FTS_DISTINCT_TERMS", "1")
    assert FTS5Index._match_query("Alpha alpha ALPHA beta") == '"Alpha" OR "beta"'


def test_the_switch_keeps_the_operator_and_stopword_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Operators and stopwords are still dropped; one occurrence only."""
    monkeypatch.setenv("SEVERIAN_FTS_DISTINCT_TERMS", "1")
    assert FTS5Index._match_query("the alpha AND the alpha OR beta") == '"alpha" OR "beta"'


def test_off_by_default_and_only_an_affirmative_turns_it_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blank, 0 and nonsense leave the switch off; 1, true, on and yes turn it on."""
    for value in ("", "0", "no", "false"):
        monkeypatch.setenv("SEVERIAN_FTS_DISTINCT_TERMS", value)
        assert FTS5Index._match_query("alpha alpha") == '"alpha" OR "alpha"', value
    for value in ("1", "true", "on", "yes"):
        monkeypatch.setenv("SEVERIAN_FTS_DISTINCT_TERMS", value)
        assert FTS5Index._match_query("alpha alpha") == '"alpha"', value


def test_the_switch_changes_nothing_when_no_word_repeats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A query with no repeated word is untouched: same ids, same order, same scores, same excerpts."""
    index = FTS5Index(tmp_path / "fts.db")
    index.upsert(memory("alpha beta gamma", observation="obs-1"))
    index.upsert(memory("alpha delta", observation="obs-2"))
    index.upsert(memory("beta gamma epsilon", observation="obs-3"))
    monkeypatch.delenv("SEVERIAN_FTS_DISTINCT_TERMS", raising=False)
    off = index.search(SCOPE, "alpha beta", limit=3)
    monkeypatch.setenv("SEVERIAN_FTS_DISTINCT_TERMS", "1")
    on = index.search(SCOPE, "alpha beta", limit=3)
    assert [(hit.memory_id, hit.score, hit.snippet) for hit in off] == [
        (hit.memory_id, hit.score, hit.snippet) for hit in on
    ]
    index.close()


def test_switch_on_keeps_a_single_repeated_word_searchable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On: a message that is one word repeated still searches, and finds what one word finds."""
    index = FTS5Index(tmp_path / "fts.db")
    index.upsert(memory("alpha beta gamma", observation="obs-1"))
    index.upsert(memory("delta epsilon", observation="obs-2"))
    monkeypatch.setenv("SEVERIAN_FTS_DISTINCT_TERMS", "1")
    assert FTS5Index.is_searchable("alpha alpha alpha")
    repeated = index.search(SCOPE, "alpha alpha alpha", limit=5)
    monkeypatch.delenv("SEVERIAN_FTS_DISTINCT_TERMS", raising=False)
    single = index.search(SCOPE, "alpha", limit=5)
    assert [hit.memory_id for hit in repeated] == [hit.memory_id for hit in single]
    index.close()
