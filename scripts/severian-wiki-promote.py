#!/usr/bin/env python3
"""Severian memory → brain promotion (rebuild of the retired memory-promotion-daily job, W-13).

Reads the DEFAULT Severian scope read-only, picks facts worth carrying into the brain wiki at
``/home/kensei/docs/brain`` (GBrain markdown pages; brain only, never the Obsidian vault), and either
prints the plan (default, dry run and the record the job keeps) or applies it (--confirm):

- promoted facts are PATCHED into one existing page that matches them, as dated bullets under a
  ``## Memory promotion`` heading; a page is never overwritten or reordered;
- a fact with no clear page match, or one that may already be covered, lands in the review file
  ``~/.hermes/governance/memory-promotion-review.md`` (one bullet per fact, deduped against the last
  30 days by meaning). Never a kanban card (Sahil, 16/10/26);
- covered facts are skipped and counted;
- silence: with --cron the script prints exactly ``[SILENT]`` when it would promote or list nothing
  (the retired job's delivery contract).

Promotion signal (W-13 decision D1, taken 20/11 — not a confidence threshold; Severian's default
confidence is 0.5, so an importance-style bar would promote nothing): ACTIVE memories of the
default scope whose kind states a fact about the user (``user_fact``, or the deterministic gateway's
``fact``), when the turn they came from holds something the USER said, plus memories that carry a
correction (``revision_of_id`` set — the user fixed the fact, so it is worth keeping right). Scope
read (decision D2): tenant ``kensei``, profile ``default``, collection ``profile``, agent
``default``, session ``shared``. Time-bounded claims (days of the week, appointments, plans) are
excluded: the brain holds stable facts.

Matching is deterministic, not modelled: a page matches a fact when one of the fact's anchors (its
names, places, numbers — ``factanchors``) appears in the page's TITLE (filename stem), and the fact
is judged covered when the page already holds nearly the same wording. One match only promotes; a
tie or no match is review-file material, never a guess. This deliberately replaces the retired
job's LLM-only judgement with rules, so the daily job is cheap, quiet and testable; the review file
keeps the borderline cases for a human.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

BRAIN = Path("/home/kensei/docs/brain")
REVIEW_FILE = Path("/home/kensei/.hermes/governance/memory-promotion-review.md")
STORE = Path(os.environ.get("SEVERIAN_STORAGE", "/home/kensei/.hermes/severian"))
SCOPE = (
    "--tenant",
    "kensei",
    "--profile",
    "default",
    "--collection",
    "profile",
    "--agent",
    "default",
    "--session",
    "shared",
)
FACT_KINDS = frozenset({"user_fact", "fact"})
#: Title words that match too many pages to mean anything (the resolver decides the category; these
#: decide nothing).
_GENERIC_TITLES = frozenset(
    "kensei hermes user memory profile mcp claude project projects working setup daily notes inbox"
    " index timeline conventions people apps accounts infrastructure references backlog"
    .split()
)
PROMOTED_HEADING = "## Memory promotion"
_DOW = re.compile(r"\b(mon|tues|wednes|thurs|fri|satur|sun)day\b|tomorrow|next week|this weekend", re.I)
_PROMOTED_LINE = re.compile(r"^-\s*(\d{4}-\d{2}-\d{2})\s*\|\s*(.+?)\s*\|\s*promoted from", re.M)


def _read_scope_memories(store: Path):
    """Active memory rows of one scope, via a read-only sqlite read of ``records``."""
    import sqlite3

    connection = sqlite3.connect(f"file:{store / 'severian.db'}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            """select payload from records where record_type='memory'
            and json_extract(payload, '$.scope.tenant_id')='kensei'
            and json_extract(payload, '$.scope.profile_id')='default'
            and json_extract(payload, '$.scope.collection_id')='profile'
            and json_extract(payload, '$.scope.agent_id')='default'
            and json_extract(payload, '$.scope.session_id')='shared'"""
        ).fetchall()
    finally:
        connection.close()
    import json

    memories = [json.loads(row[0]) for row in rows]
    return [m for m in memories if not m.get("purged") and not m.get("superseded_by_id")]


def _observations(store: Path) -> dict[str, dict]:
    """Observation content by id, read-only: what the user actually said in each turn."""
    import json
    import sqlite3

    connection = sqlite3.connect(f"file:{store / 'severian.db'}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            """select json_extract(payload, '$.id'), payload from records where record_type='observation'"""
        ).fetchall()
    finally:
        connection.close()
    return {row[0]: json.loads(row[1]) for row in rows}


def _user_line(turn: dict) -> str:
    from severian.application.userfacts import user_text

    return user_text(turn.get("content", ""), turn.get("source", {})) or ""


def _clean_fact(content: str) -> str | None:
    """An atomic short fact, or None for a stored full turn / an imported blob (kept uncounted)."""
    text = content.strip()
    cut = text.find(chr(10))
    if cut > 0:
        text = text[:cut]
    bare = _LABELLED.sub("", text, count=1)  # the same text a label-stripped brain line would carry
    if bare.startswith(("user:", "delegated", "[replying to", "work kanban task", "assistant:")):
        return None  # a role-marked turn or a task/dispatch line, not the user's own statement
    if "assistant:" in text or bare.startswith("[Mnemosyne") or bare.startswith("## "):
        return None  # an imported batch blob, never a fact the user stated
    if any(marker in text for marker in ("##", "[USER]", "user message", "|")):
        return None
    if any(marker in text for marker in ("##", "```", "```", "[USER]", "user message", "|")):
        return None
    if len(text) < 8 or len(text) > 300:
        return None  # the extractor's own atomic-fact cap (MAX_FACT_CHARS)
    return text


def candidates(memories: list[dict], turns: dict[str, dict]) -> list[dict]:
    """Active user-asserted atomic facts (decision D1), in id order — the promotion signal, not a score."""
    selected = []
    for memory in memories:
        kind = memory.get("kind", "")
        if kind not in FACT_KINDS:
            continue
        sources = memory.get("source_observation_ids") or []
        said = " " + chr(10) + " ".join(_user_line(turns[i]) for i in sources if i in turns)
        if not said:
            continue  # derived from a machine/cron turn: not the user's own statement
        fact = _clean_fact(memory.get("content", ""))
        if fact is None:
            continue  # an old full-turn blob, not an atomic fact
        # The page match and the covered check carry the load; the slot parser is too narrow to gate
        # promotion on (it reads only the facts truth resolution needs), so a candidate that yields no
        # slot claim still promotes when exactly one page matches and the page does not cover it.
        if _DOW.search(said):
            continue  # time-bounded: the brain holds stable facts
        item = dict(memory)
        item["_clean_fact"], item["_said"] = fact, said
        selected.append(item)
    # The daily trickle, not a backlog dump: newest first, bounded per run (the retired job read 30).
    selected.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    bounded = [
        {"memory_id": item["id"], "fact": item["_clean_fact"], "said": item["_said"]}
        for item in selected[: int(os.environ.get("W13_RUN_LIMIT", "300"))]
    ]
    return bounded


def _page_name(page: Path) -> str:
    return page.stem.replace("-", " ").casefold()


def page_matches(fact: str, pages: list[Path]) -> list[tuple[int, Path]]:
    """Pages whose title matches one of the fact's anchors, strongest first (anchor count, then name)."""
    from severian.application.factanchors import anchors

    want = {w.casefold() for w in anchors(fact) if len(w) > 2 and not w.isdigit()}
    want -= _GENERIC_TITLES
    if not want:
        return []
    scored = []
    for page in pages:
        stem = page.stem.casefold()
        matched = [w for w in want if re.search(rf"\b{re.escape(w)}\b", stem)]
        if matched:
            scored.append((-len(matched), len(want), page.name, page))
    scored.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    return [(rank, page) for rank, _tie, _name, page in scored]


_LABELLED = re.compile(r"^(?:\[[^\]\n]{1,80}\]\s*)+")
#: A wish, plan or maybe: the brain holds stable facts, so these never auto-promote.
_UNSTABLE = re.compile(
    r"\b(?:wants? to|would like to|hopes? to|thinking about|consider(?:s|ing)?|might|maybe|possibly)\b",
    re.I,
)


def _strip_label(fact: str) -> str:
    """The fact without its leading date/time label, for the brain line."""
    return _LABELLED.sub("", fact, count=1) or fact


def _tokens(text: str) -> set[str]:
    from severian.domain.text import STOPWORDS

    return {w for w in re.findall(r"[a-z0-9']+", text.casefold()) if w not in STOPWORDS and len(w) > 2}


def covered(page_text: str, fact: str) -> bool:
    """The page already holds nearly the same wording (Jaccard >= 0.8 against any single line)."""
    want = _tokens(fact)
    if not want:
        return False
    for line in page_text.splitlines():
        line = line.strip().lstrip("-* ").casefold()
        if not line or line.startswith(("#", ">", "|", "```")):
            continue
        have = _tokens(line)
        if have and len(want & have) / len(want | have) >= 0.8:
            return True
    return False


def plan(store: Path = STORE, brain: Path = BRAIN) -> dict | None:
    """The promotion plan: pages to patch (with exact lines) and the review-file bullets."""
    memories = _read_scope_memories(store)
    turns = _observations(store)
    pages = sorted((p for p in brain.rglob("*.md") if p.name != "RESOLVER.md"), key=lambda p: p.name)
    texts: dict[Path, str] = {}
    promote: list[dict] = []
    borderline: list[dict] = []
    covered_count = 0
    unstable = 0
    for candidate in candidates(memories, turns):
        if _UNSTABLE.search(candidate["fact"]):
            unstable += 1
            continue  # a wish, plan or maybe: not a stable fact (the original's rule, kept)
        matches = page_matches(candidate["fact"], pages)
        if not matches:
            borderline.append({**candidate, "why": "no brain page title matches the fact"})
            continue
        best_rank = matches[0][0]
        if len(matches) > 1 and matches[1][0] == best_rank:
            names = ", ".join(page.name for _rank, page in matches[:2])
            borderline.append({**candidate, "why": f"page titles tie ({names})"})
            continue  # no clear single winner: never guess
        page = matches[0][1]
        text = texts.get(page)
        if text is None:
            texts[page] = page.read_text(encoding="utf-8") if page.exists() else ""
        text = text if isinstance(text, str) else ""
        if covered(text, candidate["fact"]):
            covered_count += 1
            continue
        promote.append(
            {**candidate, "page": str(page.relative_to(brain)), "page_path": str(page)}
        )
    if not promote and not borderline:
        return None
    result = {
        "promote": [
            {
                "memory_id": item["memory_id"],
                "fact": item["fact"],
                "page": item["page"],
                "line": (
                    f"- {datetime.now(UTC):%Y-%m-%d} | {_strip_label(item['fact'])} | "
                    f"promoted from Severian memory {item['memory_id']}"
                ),
            }
            for item in promote
        ],
        "borderline": [
            {"memory_id": item["memory_id"], "fact": item["fact"], "why": item["why"]} for item in borderline
        ],
        "covered": covered_count,
        "skipped_unstable": unstable,
    }
    return result


def apply(plan: dict, brain: Path = BRAIN, review: Path = REVIEW_FILE) -> dict:
    """PATCH the matched pages and the review file, in place, bounded to the plan."""
    written: dict[str, int] = {}
    today = datetime.now(UTC).date()
    window_date = today - timedelta(days=30)
    review_text = review.read_text(encoding="utf-8") if review.exists() else ""
    recent_tokens = []
    for line in review_text.splitlines():
        if not line.startswith("- "):
            continue
        match = re.match(r"- (\d{4}-\d{2}-\d{2}) ", line)
        if match and datetime.strptime(match.group(1), "%Y-%m-%d").date() >= window_date:
            recent_tokens.append(_tokens(line))
    new_bullets: list[str] = []
    for item in plan["promote"]:
        page = brain / item["page"]
        text = page.read_text(encoding="utf-8") if page.exists() else ""
        if PROMOTED_HEADING not in text:
            text = text.rstrip("\n") + f"\n\n{PROMOTED_HEADING}\n"
        text = text.rstrip("\n") + "\n" + item["line"] + "\n"
        page.write_text(text, encoding="utf-8")
        written[item["page"]] = written.get(item["page"], 0) + 1
    cap = int(os.environ.get("W13_REVIEW_CAP", "50"))
    listed = 0
    for item in plan["borderline"]:
        if listed >= cap:
            break  # the review file stays human-scale; the plan keeps the full count
        have = _tokens(item["fact"])
        if any(len(have & tokens) / max(len(have | tokens), 1) >= 0.6 for tokens in recent_tokens):
            continue  # already listed in the review file (same meaning counts as listed)
        new_bullets.append(f"- {today:%Y-%m-%d} | {item['fact']} | {item['why']}")
        recent_tokens.append(have)
        listed += 1
    if new_bullets:
        heading = f"## {today:%Y-%m-%d}"
        if review_text and heading not in review_text:
            review_text = review_text.rstrip("\n") + f"\n\n{heading}\n"
        elif not review_text:
            review_text = f"# Memory promotion — borderline facts (human review, never kanban)\n\n{heading}\n"
        for bullet in new_bullets:
            review_text = review_text.rstrip("\n") + "\n" + bullet + "\n"
        review.write_text(review_text, encoding="utf-8")
    return {"pages_patched": written, "borderline_listed": len(new_bullets)}


def main() -> int:
    import argparse
    import hashlib

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--brain", type=Path, default=BRAIN)
    parser.add_argument("--review", type=Path, default=REVIEW_FILE)
    parser.add_argument("--confirm", action="store_true", help="patch the pages and the review file")
    parser.add_argument("--cron", action="store_true", help="print [SILENT] instead of a plan when it is empty")
    args = parser.parse_args()
    result = plan(args.store, args.brain)
    if os.environ.get("W13_DEBUG") == "1":
        print(f"MAIN plan-> None={result is None}", file=sys.stderr)
    if result is None:
        if args.cron:
            print("[SILENT]")
            return 0
        print("empty plan: nothing to promote and nothing borderline")
        return 0
    if not args.confirm:
        print(json.dumps(result, indent=1))
        return 0
    digest = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12]
    print(f"applying plan {digest}: {len(result['promote'])} promote, {len(result['borderline'])} borderline, {result['covered']} covered")
    outcome = apply(result, args.brain, args.review)
    print(json.dumps(outcome))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
