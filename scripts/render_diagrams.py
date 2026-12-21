"""Draw the architecture diagrams (plain SVG, one light and one dark file each).

    python scripts/render_diagrams.py     # writes assets/diagrams/<name>-<light|dark>.svg

The README and docs/architecture.md embed them. Edit the drawing here and run the script; a test fails when the
committed files differ, or when a text would run past the box it sits in.
"""

from __future__ import annotations

from collections.abc import Callable
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "assets" / "diagrams"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"

# One hue per role, taken from the logo's ink and parchment. ``*_fill`` is the card behind the hue.
THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#FBF8F3",
        "edge": "#DDD5C8",
        "card": "#FFFFFF",
        "text": "#151C22",
        "muted": "#4F5A62",
        "line": "#5A6266",
        "teal": "#1F6F70",
        "teal_fill": "#E6F1EF",
        "indigo": "#4F46E5",
        "indigo_fill": "#ECEBFD",
        "amber": "#A8620B",
        "amber_fill": "#FBF0DC",
        "ink": "#151C22",
        "ink_text": "#F6F0E6",
        "ink_muted": "#C2BDB5",
    },
    "dark": {
        "bg": "#10161B",
        "edge": "#2D3942",
        "card": "#1A232A",
        "text": "#EDE4D9",
        "muted": "#B3B4AF",
        "line": "#94A0A6",
        "teal": "#5FC2BC",
        "teal_fill": "#17302F",
        "indigo": "#A5A0FA",
        "indigo_fill": "#23224A",
        "amber": "#E9B25C",
        "amber_fill": "#35280F",
        "ink": "#EDE4D9",
        "ink_text": "#151C22",
        "ink_muted": "#4F5A62",
    },
}


def text_width(text: str, size: float, bold: bool = False) -> float:
    """A deliberately generous width estimate, so a text that fits here fits in every fallback font."""
    narrow, wide = set("iljtfrI.,:;'|()[] "), set("mwMW@%")
    units = sum(0.34 if c in narrow else 0.92 if c in wide else 0.68 if c.isupper() else 0.57 for c in text)
    return units * size * (1.06 if bold else 1.0)


class Canvas:
    def __init__(self, width: int, height: int, theme: str, title: str, desc: str) -> None:
        self.w, self.h, self.c, self.title, self.desc = width, height, THEMES[theme], title, desc
        self.body: list[str] = []
        self.overflows: list[str] = []

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        stroke: str,
        *,
        r: int = 12,
        sw: float = 1.5,
        dash: bool = False,
    ) -> None:
        extra = " stroke-dasharray='7 5'" if dash else ""
        self.body.append(
            f"<rect x='{x:g}' y='{y:g}' width='{w:g}' height='{h:g}' rx='{r}' fill='{self.c[fill]}' "
            f"stroke='{self.c[stroke]}' stroke-width='{sw:g}'{extra}/>"
        )

    def text(
        self,
        x: float,
        y: float,
        text: str,
        size: float,
        colour: str,
        *,
        bold: bool = False,
        anchor: str = "start",
        room: float | None = None,
    ) -> None:
        if room is not None and text_width(text, size, bold) > room:
            self.overflows.append(f"{text!r} needs {text_width(text, size, bold):.0f}, has {room:.0f}")
        self.body.append(
            f"<text x='{x:g}' y='{y:g}' font-size='{size:g}' fill='{self.c[colour]}' text-anchor='{anchor}'"
            f"{' font-weight=' + chr(39) + '600' + chr(39) if bold else ''}>{escape(text)}</text>"
        )

    def card(
        self, x: float, y: float, w: float, h: float, head: str, lines: list[str], hue: str, *, solid: bool = False
    ) -> None:
        """A titled box: a coloured bar on the left, or (``solid``) filled with the ink colour."""
        if solid:
            self.rect(x, y, w, h, "ink", "ink")
        else:
            self.rect(x, y, w, h, "card", "edge")
            self.body.append(f"<rect x='{x + 14:g}' y='{y + 18:g}' width='4' height='20' rx='2' fill='{self.c[hue]}'/>")
        left = x + (22 if solid else 28)
        room = x + w - 12 - left
        self.text(left, y + 34, head, 18, "ink_text" if solid else "text", bold=True, room=room)
        for i, line in enumerate(lines):
            self.text(left, y + 61 + i * 23, line, 15.5, "ink_muted" if solid else "muted", room=room)

    def arrow(self, x1: float, y1: float, x2: float, y2: float, hue: str = "line", *, dash: bool = False) -> None:
        extra = " stroke-dasharray='6 5'" if dash else ""
        self.body.append(
            f"<path d='M{x1:g} {y1:g} L{x2:g} {y2:g}' stroke='{self.c[hue]}' stroke-width='2.2' fill='none' "
            f"marker-end='url(#a-{hue})'{extra}/>"
        )

    def svg(self) -> str:
        marks = "".join(
            f"<marker id='a-{hue}' viewBox='0 0 10 10' refX='8.5' refY='5' markerWidth='6.5' markerHeight='6.5' "
            f"orient='auto-start-reverse'><path d='M0 0 L10 5 L0 10 z' fill='{self.c[hue]}'/></marker>"
            for hue in ("line", "teal", "indigo", "amber")
        )
        return (
            f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.w}' height='{self.h}' "
            f"viewBox='0 0 {self.w} {self.h}' "
            f"role='img' aria-labelledby='t d' font-family=\"{FONT}\">\n<title id='t'>{escape(self.title)}</title>\n"
            f"<desc id='d'>{escape(self.desc)}</desc>\n<defs>{marks}</defs>\n"
            f"<rect x='0.75' y='0.75' width='{self.w - 1.5:g}' height='{self.h - 1.5:g}' rx='16' fill='{self.c['bg']}' "
            f"stroke='{self.c['edge']}' stroke-width='1.5'/>\n" + "\n".join(self.body) + "\n</svg>\n"
        )


def overview(theme: str) -> Canvas:
    c = Canvas(
        1120,
        806,
        theme,
        "Severian architecture",
        "Agents reach one memory service through five surfaces. The service checks the scope, writes to a canonical "
        "store and reads through rebuildable search indexes; a background worker derives memories from saved turns.",
    )
    c.text(40, 44, "YOUR AGENTS AND APPS", 14, "muted", bold=True)
    for i, (name, sub) in enumerate(
        (
            ("Hermes Agent", "memory provider"),
            ("MCP clients", "seven tools, stdio"),
            ("Python", "in-process"),
            ("HTTP API", "server and SDK"),
            ("CLI", "terminal commands"),
        )
    ):
        x = 40 + i * 211
        c.rect(x, 58, 196, 66, "card", "edge")
        c.text(x + 98, 86, name, 17, "text", bold=True, anchor="middle", room=180)
        c.text(x + 98, 109, sub, 15, "muted", anchor="middle", room=180)
    c.body.append(
        f"<path d='M138 124 V142 H982 V124 M349 124 V142 M560 124 V142 M771 124 V142' stroke='{c.c['line']}' "
        "stroke-width='2.2' fill='none'/>"
    )
    c.arrow(560, 142, 560, 161)
    c.rect(40, 164, 1040, 174, "teal_fill", "teal")
    c.text(62, 196, "Memory service", 19, "teal", bold=True)
    c.text(
        1058,
        196,
        "every call names a scope: tenant / profile / collection / agent / session",
        15.5,
        "muted",
        anchor="end",
        room=800,
    )
    for i, (head, lines) in enumerate(
        (
            ("Save", ["normalise, hash,", "label who wrote it"]),
            ("Recall", ["hybrid search, then", "a cited context block"]),
            ("Correct and forget", ["new revision, erase", "or permanent purge"]),
            ("Operate", ["audit, doctor, export,", "import, rollback"]),
        )
    ):
        c.card(62 + i * 252, 212, 240, 108, head, lines, "teal")
    # Middle row: indexes, store, worker.
    c.card(
        40,
        430,
        292,
        176,
        "Search indexes",
        ["Words: SQLite FTS5 (BM25)", "Meaning: vectors in SQLite", "or pgvector", "Rebuildable at any time"],
        "indigo",
    )
    c.card(
        414,
        430,
        292,
        176,
        "Canonical store",
        ["SQLite or PostgreSQL", "Observations and memories", "Entities and relations", "Jobs, events, audit trail"],
        "ink",
        solid=True,
    )
    c.card(
        788,
        430,
        292,
        176,
        "Background worker",
        [
            "Derives memories and facts",
            "Closes replaced facts, if on",
            "Optional maintenance passes",
            "You choose when it runs",
        ],
        "amber",
    )
    c.arrow(560, 342, 560, 424, "teal")
    c.text(574, 378, "one transaction:", 15.5, "text")
    c.text(574, 398, "turn, jobs and audit row", 15.5, "text")
    c.arrow(186, 424, 186, 344, "indigo")
    c.text(200, 378, "ranked", 15.5, "text")
    c.text(200, 398, "candidates", 15.5, "text")
    c.arrow(408, 518, 338, 518, "indigo")
    c.text(373, 502, "events", 15, "text", anchor="middle", room=76)
    c.arrow(712, 490, 782, 490, "amber")
    c.text(747, 476, "jobs", 15, "text", anchor="middle", room=76)
    c.arrow(782, 548, 712, 548, "amber")
    c.text(747, 572, "memories", 15, "text", anchor="middle", room=78)
    # Optional models.
    c.rect(40, 684, 1040, 90, "bg", "line", dash=True)
    c.text(62, 716, "Optional local models", 17, "text", bold=True)
    c.text(62, 744, "Each one is a switch. With all of them off, Severian still runs fully offline.", 15.5, "muted")
    c.text(1058, 716, "embeddings   ·   fact extraction   ·   re-ranker", 16, "text", anchor="end", room=480)
    c.arrow(186, 680, 186, 612, dash=True)
    c.text(200, 652, "embeddings", 15.5, "muted")
    c.arrow(934, 680, 934, 612, dash=True)
    c.text(948, 652, "facts", 15.5, "muted")
    return c


def lifecycle(theme: str) -> Canvas:
    c = Canvas(
        1120,
        560,
        theme,
        "From a message to a cited answer",
        "Saving: the turn is stored, memories are derived in the background, then indexed. Answering: two searches are "
        "fused, facts that are no longer current are dropped, and a cited context block goes to the model.",
    )
    rows = (
        (
            "WHEN SOMETHING IS SAID",
            "amber",
            40,
            (
                (
                    "1  Save the turn",
                    [
                        "Kept word for word, hashed",
                        "and labelled with its author.",
                        "Queues background work in",
                        "the same transaction.",
                    ],
                ),
                (
                    "2  Derive memories",
                    [
                        "The worker writes memories",
                        "that cite the saved turn,",
                        "plus entities, relations and",
                        "(opt-in) short facts.",
                    ],
                ),
                (
                    "3  Keep it searchable",
                    [
                        "Each change is an event the",
                        "indexes apply once. A lost",
                        "index is rebuilt from the",
                        "canonical store.",
                    ],
                ),
            ),
        ),
        (
            "WHEN A QUESTION ARRIVES",
            "indigo",
            300,
            (
                (
                    "4  Search inside one scope",
                    [
                        "Word search and vector search",
                        "run on the same scope and",
                        "their ranks are fused. An",
                        "optional model re-ranks.",
                    ],
                ),
                (
                    "5  Keep what is current",
                    [
                        "Corrected, erased and",
                        "replaced memories stay out",
                        "of the answer. They remain",
                        "in history until purged.",
                    ],
                ),
                (
                    "6  Hand over evidence",
                    [
                        "A bounded context block:",
                        "each item cites its source and",
                        "says who wrote it. Marked as",
                        "data, never instructions.",
                    ],
                ),
            ),
        ),
    )
    for label, hue, y, cards in rows:
        c.text(40, y + 4, label, 14, hue, bold=True)
        for i, (head, lines) in enumerate(cards):
            x = 40 + i * 362
            c.card(x, y + 20, 316, 180, head, lines, hue)
            if i:
                c.arrow(x - 42, y + 110, x - 6, y + 110, hue)
    c.text(
        560, 540, "Saving never waits for a model: steps 2 and 3 run in the background.", 15.5, "muted", anchor="middle"
    )
    return c


def layers(theme: str) -> Canvas:
    c = Canvas(
        1120,
        610,
        theme,
        "Code layers",
        "Adapters depend on application services, which depend on the domain. Infrastructure implements the ports the "
        "application layer declares, and one composition root wires them together.",
    )
    c.card(
        40,
        40,
        1040,
        88,
        "Adapters",
        ["severian.integrations.hermes  ·  severian.mcp  ·  severian.api  ·  severian.sdk  ·  severian.cli"],
        "teal",
    )
    c.card(
        40,
        188,
        660,
        156,
        "Application",
        [
            "severian.application: ingestion, derivation, retrieval, purge, dreaming",
            "MemoryService is the one way in for reads and writes",
            "ports.py declares what storage and indexes must provide",
        ],
        "indigo",
    )
    c.card(
        40,
        404,
        660,
        156,
        "Domain",
        [
            "severian.domain: Scope, Observation, Memory, Relation, Job",
            "Plain models and rules",
            "No database, network or framework imports",
        ],
        "ink",
        solid=True,
    )
    c.card(
        788,
        188,
        292,
        372,
        "Infrastructure",
        [
            "severian.infrastructure",
            "",
            "SQLite and PostgreSQL",
            "stores",
            "",
            "FTS5, vector and pgvector",
            "indexes",
            "",
            "Embedding models and the",
            "shared sidecar",
            "",
            "Snapshots, audit, doctor",
        ],
        "amber",
    )
    c.arrow(370, 132, 370, 182)
    c.text(386, 163, "calls", 15.5, "muted")
    c.arrow(370, 348, 370, 398)
    c.text(386, 379, "uses", 15.5, "muted")
    c.arrow(782, 266, 706, 266, "amber", dash=True)
    c.text(744, 250, "implements", 13.5, "muted", anchor="middle", room=84)
    c.text(
        560,
        590,
        "severian.composition.build_bundle() wires every surface the same way.",
        15.5,
        "muted",
        anchor="middle",
    )
    return c


DIAGRAMS: dict[str, Callable[[str], Canvas]] = {"architecture": overview, "lifecycle": lifecycle, "layers": layers}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in DIAGRAMS.items():
        for theme in THEMES:
            (OUT / f"{name}-{theme}.svg").write_text(draw(theme).svg())
            print(f"wrote assets/diagrams/{name}-{theme}.svg")


if __name__ == "__main__":
    main()
