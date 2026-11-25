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
    " index timeline conventions people apps accounts infrastructure references backlog".split()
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


#: Folders whose pages are about one named thing (a project, an account, a design concept). Facts
#: are only ever written to these; conventions, references, audits and timelines are curated by hand.
ENTITY_FOLDERS = frozenset({"projects", "accounts", "concepts", "apps"})

#: A lasting statement about the user or a named thing: owns/uses/runs/lives/works/prefers, or
#: "X is/uses/runs Y". Anything else (requests, questions, moods, what the user is doing right now)
#: is session chatter and never leaves the memory store.
_LASTING = re.compile(
    r"\b(?:owns?|has (?:a|an|\d+|two|three)|uses|runs|lives|works (?:at|for|as)|is (?:a|an) "
    r"|prefers|built|maintains|is built (?:on|with)|is based|is hosted|depends on|is written in"
    r"|is licensed|was released|was published|is published|integrates with)\b",
    re.I,
)
_CHATTY = re.compile(
    r"\b(?:wants?|asks?|asking|is (?:happy|aware|tracking|working|involved|referencing|looking|trying"
    r"|considering|planning|going|interested|curious|unsure|confused|asking)|agrees?|thinks?|feels?"
    r"|may|might|could|should|would|will|plans?|intends?|doesn'?t|did not|didn'?t|understand"
    r"|mentioned|said|request|approved?|today|tonight|tomorrow|yesterday|soon|currently|right now)\b",
    re.I,
)


def lasting(fact: str) -> bool:
    """A stable, reusable statement — not a request, a question, a mood or a progress note."""
    text = _strip_label(fact).strip()
    if text.endswith("?") or _UNSTABLE.search(text) or _CHATTY.search(text):
        return False
    if _FIRST_PERSON.search(text):
        return False  # an assistant reply stored as a memory ("Done.", "I've read…", "you")
    if _ACTION_LOG.search(text) or _PATHLIKE.search(text):
        return False  # what the assistant did, or a file path/ID: a work log, not knowledge
    return bool(_LASTING.search(text))


_FIRST_PERSON = re.compile(
    r"^(?:done|good|ok|okay|great|yes|no|sure|right)\b|\b(?:i|i'?ve|i'?ll|i'?m|we|you|your|let'?s)\b", re.I
)
#: Assistant/agent action logs and request notes — the bulk of old imported memories.
_ACTION_LOG = re.compile(
    r"^(?:the )?(?:assistant|agent|ai|kensei|bot)\b|\b(?:requests?|requested|noted|updated|created"
    r"|listed|added|fixed|confirmed|reported|suggested|recommended|proposed|was not built|phase \d+"
    r"|thought|does not know|has a task|already|has (?:a|an) (?:desktop|folder|file|path|device|system)"
    r"|environment variable|low confidence)\b"
    r"|\b(?:api key|token|password|secret)\b",
    re.I,
)
_PATHLIKE = re.compile(r"(?:^|\s)(?:/[\w.-]+){2,}|[A-Z]:\\|\b[0-9a-f]{10,}\b|`|\S@\S")
#: Names too common to be worth a wiki entry on their own.
_COMMON_NAMES = frozenset(
    "github discord onedrive windows linux google gmail claude chatgpt openai python hermes kensei"
    " youtube twitter x linkedin wsl ubuntu docker telegram slack catalog seagate".split()
)


def _entity_names(page: Path, text: str) -> set[str]:
    """The names a fact must spell out IN FULL to land on this page (file name and short title)."""
    names = {page.stem.replace("-", " ").casefold()}
    match = re.search(r"^title:\s*(.+)$", text, re.M)
    if match:
        title = re.sub(r"\(.*?\)|[`'\"]", "", match.group(1)).strip().casefold()
        title = re.sub(r"\s+(?:design direction|—.*|-.*)$", "", title).strip()
        if 0 < len(title.split()) <= 4:
            names.add(title)
    return {n for n in names if len(n) >= 5 and n.split()[0] not in _GENERIC_TITLES or len(n.split()) > 1}


def entity_pages(brain: Path) -> dict[Path, tuple[set[str], str]]:
    pages = {}
    for page in sorted(brain.rglob("*.md"), key=lambda p: str(p)):
        rel = page.relative_to(brain)
        if rel.parts[0] not in ENTITY_FOLDERS or ".bak" in page.name:
            continue
        text = page.read_text(encoding="utf-8")
        pages[page] = (_entity_names(page, text), text)
    return pages


def entity_match(fact: str, pages: dict[Path, tuple[set[str], str]]) -> list[Path]:
    """Pages whose WHOLE name appears in the fact as a phrase (strong matches)."""
    text = " " + re.sub(r"[^a-z0-9]+", " ", _strip_label(fact).casefold()) + " "
    hits = []
    for page, (names, _text) in pages.items():
        for name in names:
            phrase = re.sub(r"[^a-z0-9]+", " ", name).strip()
            if phrase and f" {phrase} " in text:
                hits.append(page)
                break
    return hits


def partial_match(fact: str, pages: dict[Path, tuple[set[str], str]]) -> list[Path]:
    """Pages sharing at least one distinctive name word with the fact (weak matches, e.g. "Nous")."""
    # Only words the fact itself writes as a NAME (capitalised, not a common platform) count, so
    # "content" or "pipeline" in passing never pulls a fact towards the Content Pipeline page.
    words = {w.casefold() for w in _PROPER.findall(_strip_label(fact))} - _COMMON_NAMES - _FILLER
    hits = []
    for page, (names, _text) in pages.items():
        name_words = set().union(*(_tokens(n) for n in names)) - _GENERIC_TITLES - _FILLER
        if words & name_words:
            hits.append(page)
    return hits


def conflict_pass(
    fact: str, options: list[Path], pages: dict[Path, tuple[set[str], str]], *, weak: bool = False
) -> tuple[Path | None, str]:
    """Second pass for a contested or weak placement: score each option page by how much of the
    fact's rarer vocabulary its BODY already uses (idf-weighted overlap across all entity pages).
    A page wins only with a real score that clearly beats the runner-up; otherwise nobody wins and
    the fact goes to the review list with the options named. Deterministic, no model."""
    import math

    bodies = {page: _tokens(text) for page, (_names, text) in pages.items()}
    total = len(bodies)
    words = _tokens(_strip_label(fact)) - _FILLER

    def idf(word: str) -> float:
        df = sum(1 for body in bodies.values() if word in body)
        return math.log((total + 1) / (df + 1)) + 1.0

    scored = sorted(
        ((sum(idf(w) for w in words & bodies[page]), page) for page in options),
        key=lambda pair: (-pair[0], str(pair[1])),
    )
    best_score, best = scored[0]
    runner = scored[1][0] if len(scored) > 1 else 0.0
    detail = ", ".join(f"{page.stem}={score:.1f}" for score, page in scored[:3])
    floor = CONFLICT_MIN_SCORE_WEAK if weak else CONFLICT_MIN_SCORE
    if best_score >= floor and best_score >= CONFLICT_MARGIN * max(runner, 0.01):
        return best, detail
    return None, detail


#: The second pass needs this much shared rare vocabulary, and this lead over the runner-up.
CONFLICT_MIN_SCORE = 8.0
#: A partial-name (weak) placement must prove itself harder against the page's content.
CONFLICT_MIN_SCORE_WEAK = 14.0
CONFLICT_MARGIN = 1.5


_FILLER = frozenset("user users repository repo project named called includes has have".split())
_PROPER = re.compile(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-zA-Z0-9]{2,}")


def plan(store: Path = STORE, brain: Path = BRAIN) -> dict | None:
    """The promotion plan: pages to patch (with exact lines) and the review-file bullets.

    Option 1 bar (Sahil, 25/11/26): only lasting statements; only onto a page whose whole name the
    fact spells out; one page or none (a tie is never guessed); the review list carries only lasting
    statements that name something (a proper noun) but have no page yet.
    """
    memories = _read_scope_memories(store)
    turns = _observations(store)
    pages = entity_pages(brain)
    promote: list[dict] = []
    borderline: list[dict] = []
    counts = {"covered": 0, "not_lasting": 0, "no_named_thing": 0, "tie": 0, "conflict_resolved": 0}
    seen: list[set[str]] = []
    for candidate in candidates(memories, turns):
        fact = candidate["fact"]
        if not lasting(fact):
            counts["not_lasting"] += 1
            continue
        tokens = _tokens(fact)
        if any(len(tokens & other) / max(len(tokens | other), 1) >= 0.6 for other in seen):
            counts["covered"] += 1
            continue  # the same statement twice in one run
        seen.append(tokens)
        strong = entity_match(fact, pages)
        if len(strong) == 1:
            matches = strong
        else:
            # Conflict step: several pages claim the fact, or only a partial name matched (the
            # "Nous" case). Re-score the options against each page's content before placing.
            options = strong or partial_match(fact, pages)
            if not options:
                names = {m.casefold() for m in _PROPER.findall(_strip_label(fact))}
                if names - _COMMON_NAMES:
                    borderline.append({**candidate, "why": "names something with no wiki page yet"})
                else:
                    counts["no_named_thing"] += 1
                continue
            winner, detail = conflict_pass(fact, options, pages, weak=not strong)
            if winner is None:
                counts["tie"] += 1
                borderline.append({**candidate, "why": f"second pass found no clear page ({detail})"})
                continue
            counts["conflict_resolved"] += 1
            matches = [winner]
        page = matches[0]
        names_of_page = set().union(*(_tokens(n) for n in pages[page][0]))
        extra = _tokens(_strip_label(fact)) - names_of_page - _FILLER
        if len(extra) < 3:
            counts["no_named_thing"] += 1
            continue  # says nothing beyond the page's own name ("has a project named X")
        if covered(pages[page][1], fact):
            counts["covered"] += 1
            continue
        promote.append({**candidate, "page": str(page.relative_to(brain)), "page_path": str(page)})
    if not promote and not borderline:
        return None
    return {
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
        "covered": counts["covered"],
        "skipped": counts,
    }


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
    cap = int(os.environ.get("W13_REVIEW_CAP", "20"))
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
    print(
        f"applying plan {digest}: {len(result['promote'])} promote, "
        f"{len(result['borderline'])} borderline, {result['covered']} covered"
    )
    outcome = apply(result, args.brain, args.review)
    print(json.dumps(outcome))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
