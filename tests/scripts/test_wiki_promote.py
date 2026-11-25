"""W-13 promotion job: the option-1 quality bar and the conflict (second-pass) step.

The script lives outside the package (scripts/), so it is loaded by path. Each test builds a tiny
brain of entity pages in a temp dir; nothing touches the real wiki.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "severian-wiki-promote.py"


@pytest.fixture(scope="module")
def wp():
    spec = importlib.util.spec_from_file_location("severian_wiki_promote", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _page(brain: Path, rel: str, title: str, body: str) -> None:
    path = brain / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\ntitle: {title}\n---\n# {title}\n\n{body}\n", encoding="utf-8")


@pytest.fixture
def brain(tmp_path: Path) -> Path:
    root = tmp_path / "brain"
    _page(
        root,
        "concepts/nous-cli-pet.md",
        "Nous CLI Pet design direction",
        "Codec-inspired portrait panel, microdotted texture, tactical comms feel, premium sci-fi mood.",
    )
    _page(root, "projects/hermaguard.md", "HermaGuard", "Adversarial bug-hunting code review skill.")
    _page(root, "projects/toolaria.md", "Toolaria", "Tool discovery engine for agents.")
    _page(
        root,
        "projects/hermes-walkie-talkie.md",
        "Hermes Walkie Talkie",
        "Push-to-talk voice relay between handsets over the gateway, with opus audio frames.",
    )
    _page(root, "conventions/infrastructure.md", "Infrastructure", "Never a promotion target.")
    return root


# -- the lasting-fact bar ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fact",
    [
        "The user has PRs that have been approved by Nous.",  # approval/progress note
        "The user is asking if the fix/ branches are for upstream PRs?",  # a question
        "The user wants simplified output.",  # a request
        "Done. The cron prompt now has a hard output contract.",  # an assistant reply
        "Assistant built a tracker helper script.",  # an action log
        "The user has a folder at /home/kensei/demos/x/y.",  # a path
        "The user might move Toolaria to Rust.",  # a maybe
        "The user is happy that Toolaria uses SQLite.",  # a mood wrapped round a lasting verb
    ],
)
def test_session_chatter_never_counts_as_a_lasting_fact(wp, fact: str) -> None:
    assert wp.lasting(fact) is False


@pytest.mark.parametrize(
    "fact",
    [
        "HermaGuard uses deterministic adversarial passes with seeded reviewers.",
        "The user owns a Seagate 6TB external drive.",
        "Toolaria is built on a SQLite catalogue of agent tools.",
    ],
)
def test_stable_statements_count(wp, fact: str) -> None:
    assert wp.lasting(fact) is True


# -- placement ------------------------------------------------------------------------------------


def test_one_shared_word_is_never_a_placement_the_nous_case(wp, brain: Path) -> None:
    pages = wp.entity_pages(brain)
    fact = "The release team at Nous uses weekly release trains for the agent."
    assert wp.entity_match(fact, pages) == []  # the page's whole name is not in the fact
    options = wp.partial_match(fact, pages)
    assert [p.stem for p in options] == ["nous-cli-pet"]
    winner, _detail = wp.conflict_pass(fact, options, pages, weak=True)
    assert winner is None  # the second pass reads the page and refuses: nothing in common


def test_the_full_name_places_the_fact_on_its_page(wp, brain: Path) -> None:
    pages = wp.entity_pages(brain)
    fact = "HermaGuard uses deterministic adversarial passes with seeded reviewers."
    assert [p.stem for p in wp.entity_match(fact, pages)] == ["hermaguard"]


def test_curated_folders_are_never_targets(wp, brain: Path) -> None:
    assert all(p.parent.name != "conventions" for p in wp.entity_pages(brain))


def test_a_contested_fact_goes_to_the_page_whose_content_it_matches(wp, brain: Path) -> None:
    pages = wp.entity_pages(brain)
    fact = "Hermes Walkie Talkie uses opus audio frames for the push-to-talk voice relay; Toolaria is unrelated."
    options = wp.entity_match(fact, pages)
    assert {p.stem for p in options} == {"hermes-walkie-talkie", "toolaria"}  # two pages claim it
    winner, detail = wp.conflict_pass(fact, options, pages)
    assert winner is not None and winner.stem == "hermes-walkie-talkie", detail


def test_a_contest_without_a_clear_winner_is_never_guessed(wp, brain: Path) -> None:
    pages = wp.entity_pages(brain)
    fact = "HermaGuard and Toolaria both use the same release script."
    options = wp.entity_match(fact, pages)
    assert len(options) == 2
    winner, _detail = wp.conflict_pass(fact, options, pages)
    assert winner is None


# -- applying ------------------------------------------------------------------------------------


def test_apply_appends_under_its_heading_and_caps_the_review_list(
    wp, brain: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    review = tmp_path / "review.md"
    page = brain / "projects" / "hermaguard.md"
    before = page.read_text(encoding="utf-8")
    monkeypatch.setenv("W13_REVIEW_CAP", "2")
    plan = {
        "promote": [
            {
                "memory_id": "m1",
                "fact": "x",
                "page": "projects/hermaguard.md",
                "line": "- 2026-11-25 | HermaGuard uses seeded reviewers. | promoted from Severian memory m1",
            }
        ],
        "borderline": [
            {"memory_id": f"b{i}", "fact": f"Repo number {i} is called Alpha{i} Beta{i} Gamma{i}.", "why": "w"}
            for i in range(5)
        ],
    }
    outcome = wp.apply(plan, brain, review)
    after = page.read_text(encoding="utf-8")
    assert after.startswith(before.rstrip("\n"))  # nothing above is rewritten
    assert "## Memory promotion" in after and "seeded reviewers" in after
    assert outcome["borderline_listed"] == 2  # the cap holds
