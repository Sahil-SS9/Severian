"""0.6.10 (plan T-1 step 3): the nightly pass prunes candidate pairs that cannot reach the similarity it acts on.

A pair's Jaccard can never exceed min(|A|, |B|) / max(|A|, |B|). Triage discards every pair under the contradiction
threshold and duplicate grouping acts only on pairs at the duplicate threshold, so pruning by that bound must change
nothing: the same candidate pairs (minus the impossible ones) in the same order, the same verdicts, the same groups.
On a copy of the live store the unpruned pass built 52 million candidate pairs to keep a few hundred thousand.
"""

from __future__ import annotations

import hashlib
import math
import random
from datetime import UTC, datetime, timedelta

import pytest

from severian.application import dreaming
from severian.application.dreaming import _lsh_candidates, _minhash_signature, _tokens, triage
from severian.domain.models import Memory, Scope

SCOPE = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
BASE = datetime(2026, 1, 1, tzinfo=UTC)
VOCAB = [f"w{i}" for i in range(60)] + ["user", "office", "address", "is", "the", "downing", "street", "2", "3"]


def _corpus(seed: int, n: int = 400) -> list[Memory]:
    """Varied lengths, a shared vocabulary (so bands collide), near-copies, exact copies and value edits."""
    rng = random.Random(seed)
    texts: list[str] = []
    for _ in range(n):
        roll = rng.random()
        if texts and roll < 0.15:
            texts.append(rng.choice(texts))  # exact copy
        elif texts and roll < 0.40:
            words = rng.choice(texts).split()
            words[rng.randrange(len(words))] = rng.choice(VOCAB)  # one word changed
            if rng.random() < 0.5:
                words.append(rng.choice(VOCAB))
            texts.append(" ".join(words))
        else:
            texts.append(" ".join(rng.choice(VOCAB) for _ in range(rng.randint(2, 30))))
    return [
        Memory(id=f"m{i:04d}", scope=SCOPE, kind="fact", content=text, source_observation_ids=[f"o{i}"],
               model_id="m", prompt_version="v", confidence=0.5, created_at=BASE + timedelta(minutes=i))
        for i, text in enumerate(texts)
    ]


def _bound(memories: list[Memory], pair: tuple[int, int]) -> float:
    a, b = (len(_tokens(memories[i].content)) for i in pair)
    return min(a, b) / max(a, b) if max(a, b) else 0.0


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("floor", [0.6, 0.8])
def test_pruned_candidates_are_the_unpruned_ones_that_can_reach_the_floor(seed: int, floor: float) -> None:
    memories = _corpus(seed)
    full = _lsh_candidates(memories)
    assert len(full) > 1000  # the corpus really collides
    assert _lsh_candidates(memories, min_jaccard=floor) == [p for p in full if _bound(memories, p) >= floor]


def _reference_signature(tokens: set[str]) -> list[int]:
    """The pre-0.6.10 signature, verbatim: the cached one must give the same buckets the live store had."""
    signature: list[int] = []
    for band in range(dreaming._MINHASH_BANDS):
        salt = f"{dreaming._MINHASH_SEED}:{band}"
        packed = 0
        for row in range(dreaming._MINHASH_ROWS):
            minimum: int | None = None
            for token in tokens:
                digest = hashlib.sha256((salt + f":{row}" + token).encode("utf-8")).digest()
                value = int.from_bytes(digest[:4], "big")
                if minimum is None or value < minimum:
                    minimum = value
            packed = (packed << 32) | (minimum if minimum is not None else 0)
        signature.append(packed)
    return signature


def test_jaccard_without_the_union_set_is_the_same_float() -> None:
    memories = _corpus(7, n=150)
    token_sets = [_tokens(m.content) for m in memories] + [set()]
    for ta in token_sets[:60]:
        for tb in token_sets:
            reference = len(ta & tb) / len(ta | tb) if ta and tb else 0.0
            assert dreaming._jaccard_tokens(ta, tb) == reference


def test_signatures_with_a_shared_hash_cache_match_the_original_algorithm() -> None:
    cache: dict[str, tuple[int, ...]] = {}
    for memory in _corpus(4, n=120):
        tokens = _tokens(memory.content)
        assert _minhash_signature(tokens, cache) == _reference_signature(tokens)
    assert _minhash_signature(set()) == _reference_signature(set())


@pytest.mark.parametrize("seed", [5, 6])
def test_triage_and_duplicate_groups_are_unchanged_by_pruning(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    memories = _corpus(seed)
    pruned_verdicts = triage(memories).verdicts
    pruned_groups = dreaming.ConsolidationService._find_duplicate_groups(_service(), memories)

    original = dreaming._lsh_candidates
    monkeypatch.setattr(dreaming, "_lsh_candidates", lambda ms, min_jaccard=0.0: original(ms, min_jaccard=0.0))
    monkeypatch.setattr(dreaming, "_streamed_candidates", lambda ms, min_jaccard=0.0: original(ms, min_jaccard=0.0))
    assert triage(memories).verdicts == pruned_verdicts
    assert dreaming.ConsolidationService._find_duplicate_groups(_service(), memories) == pruned_groups
    assert any(v.kind == "duplicate" for v in pruned_verdicts) and pruned_groups


def _service() -> dreaming.ConsolidationService:
    service = dreaming.ConsolidationService.__new__(dreaming.ConsolidationService)
    service._duplicate_jaccard = dreaming._DUPLICATE_JACCARD
    service._contradiction_jaccard = dreaming._CONTRADICTION_JACCARD
    return service


# -- audit F14/F15: the bound at the threshold, for any threshold ----------------------------------------------------


def test_a_size_ratio_exactly_on_the_floor_is_always_reachable() -> None:
    """Audit F14: the bound is compared with the same division the final score uses, so a pair whose size ratio is
    exactly the threshold (29/35, say, where 29/35 * 35 is 29.000000000000004) is never pruned, for every threshold a
    caller may set; anything above the ratio is."""
    for large in range(1, 201):
        for small in range(0, large + 1):
            ratio = small / large
            assert dreaming._can_reach(small, large, ratio), (small, large)
            assert dreaming._can_reach(large, small, ratio), (small, large)  # either order
            assert not dreaming._can_reach(small, large, math.nextafter(ratio, 2.0)), (small, large)
    assert not dreaming._can_reach(0, 0, 0.6)  # an empty memory reaches nothing


def _nested(sizes: tuple[int, int]) -> list[Memory]:
    """Two memories whose token sets are nested: Jaccard = small / large exactly, the bound's own value."""
    words = (
        "amber basil cedar dune ember fjord grove heath inlet juniper kelp lagoon meadow nectar orchard pebble quartz "
        "ridge sorrel thicket umber valley willow yarrow zephyr acorn bramble clover delta fennel garnet hollow ivy "
        "jasper kestrel lichen marsh"
    ).split()[: max(sizes)]
    assert len(words) == max(sizes)
    return [Memory(id=f"n{k}", scope=SCOPE, kind="fact", content=" ".join(words[:size]),
                   source_observation_ids=[f"o{k}"], model_id="m", prompt_version="v", confidence=0.5,
                   created_at=BASE + timedelta(minutes=k))
            for k, size in enumerate(sizes)]


@pytest.mark.parametrize(("sizes", "threshold"), [((4, 5), 0.8), ((8, 10), 0.8), ((29, 35), 29 / 35)])
def test_a_duplicate_exactly_on_the_threshold_is_grouped_as_without_pruning(
    sizes: tuple[int, int], threshold: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit F15: a duplicate at exactly the duplicate threshold (the default 0.8, and a custom one) is grouped, the
    same group the unpruned pass finds. Pruning duplicate candidates even 1e-7 above the threshold loses it."""
    memories = _nested(sizes)
    service = _service()
    service._duplicate_jaccard = threshold
    pruned = dreaming.ConsolidationService._find_duplicate_groups(service, memories)
    original = dreaming._lsh_candidates
    monkeypatch.setattr(dreaming, "_lsh_candidates", lambda ms, min_jaccard=0.0: original(ms, min_jaccard=0.0))
    assert dreaming.ConsolidationService._find_duplicate_groups(service, memories) == pruned
    assert [g.superseded_ids for g in pruned] == [("n0",)], pruned
    raised = lambda ms, min_jaccard=0.0: original(ms, min_jaccard=min_jaccard + 1e-7)  # noqa: E731
    monkeypatch.setattr(dreaming, "_lsh_candidates", raised)
    assert dreaming.ConsolidationService._find_duplicate_groups(service, memories) == []  # the test bites


def test_exact_copies_are_paired_without_building_every_pair_first() -> None:
    """Audit F16: a group of identical memories yields its pairs batch by batch; the first batch arrives without the
    n*(n-1)/2 pairs being built (800 copies: 319,600 pairs, ~20 MB, before this)."""
    import tracemalloc

    copies = [Memory(id=f"c{i:04d}", scope=SCOPE, kind="fact", content="the same words every time",
                     source_observation_ids=[f"o{i}"], model_id="m", prompt_version="v", confidence=0.5,
                     created_at=BASE + timedelta(minutes=i)) for i in range(800)]
    tracemalloc.start()
    stream = dreaming._candidate_batches(copies, batch_size=1)
    first = next(stream)
    _size, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert first == [(0, 1)]
    assert peak < 2_000_000, peak
    assert sum(len(batch) for batch in stream) + 1 == 800 * 799 // 2
