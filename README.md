<div align="center">

<img src="assets/severian-hero.png" alt="Severian" width="260">

# Severian

**Long-term memory for AI agents. It runs on your own machine, cites the source of everything it recalls,<br>and never lets one user's memories reach another.**

[![PyPI](https://img.shields.io/pypi/v/severian.svg)](https://pypi.org/project/severian/)
[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![CI](https://github.com/Sahil-SS9/Severian/actions/workflows/ci.yml/badge.svg)](https://github.com/Sahil-SS9/Severian/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Connect your agent](#connect-your-agent) · [Documentation](docs/README.md)

</div>

Severian keeps what was said word for word, turns it into short searchable memories in the background, and answers each
question with a compact block of evidence your model can cite. It works offline on SQLite, scales to PostgreSQL, and
plugs into Hermes Agent, any MCP client, Python, HTTP or the command line.

## At a glance

| What you get | How Severian does it |
|---|---|
| **Every memory has a source** | Saved turns are never edited. Each memory and each search result points back to the turn it came from, and shows who wrote it. |
| **Memories stay apart** | Every call names a tenant, profile, collection, agent and session. There is no default, and nothing outside that scope is returned. |
| **The current answer wins** | Corrected and replaced facts leave the answer and stay in history. Ask for `history`, `changes`, or how things stood on a date. |
| **Search that finds it** | Word search and vector search are fused, with an optional local re-ranker and time-aware recall. |
| **Local first** | No network calls from the engine. Embedding, fact and re-ranking models are optional and can all run on your machine. |
| **Built to be operated** | Crash-safe background jobs, integrity audit, health check, export and import, index rebuilds, erase and permanent purge. |

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/architecture-dark.svg">
  <img src="assets/diagrams/architecture-light.svg" alt="Severian architecture: five surfaces call one memory service, which writes to a canonical store and reads through rebuildable search indexes, while a background worker derives memories." width="100%">
</picture>

**One source of truth.** The canonical store holds everything. The search indexes are copies that can be deleted and
rebuilt from it at any time, and the background worker never rewrites what was said.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/lifecycle-dark.svg">
  <img src="assets/diagrams/lifecycle-light.svg" alt="The life of a memory: save the turn, derive memories, keep it searchable; then search inside one scope, keep what is current, and hand over cited evidence." width="100%">
</picture>

Go deeper: [architecture](docs/architecture.md) · [memory engine](docs/memory-engine.md) · [threat model](docs/threat-model.md)

## Quick start

```bash
pip install severian        # or: uv add severian
```

Save something, then ask about it. The small `sev` helper only saves retyping where the store is and whose memory it is:

```bash
mkdir -p data
sev() { cmd=$1; shift; severian "$cmd" "$@" \
  --database data/severian.db --fts data/fts.db --vectors data/vectors.db \
  --tenant acme --profile alice --collection main --agent cli --session s1; }

sev ingest --content "Alice signed the Acme contract on Friday" --source '{"uri": "note://contract-1"}'
sev search --query "contract" --derive
```

`--derive` processes new turns on the spot, which is handy for a first try. In production, `severian work` does it in
the background.

From Python, [examples/quickstart.py](examples/quickstart.py) saves memories for two users, searches one of them and
prints the cited context block:

```bash
git clone https://github.com/Sahil-SS9/Severian.git && cd Severian
uv sync && uv run python examples/quickstart.py
```

## Connect your agent

| Surface | How |
|---|---|
| **Hermes Agent** | `hermes plugins install severian`, then set `memory.provider: severian`. Adds recall on every turn plus tools to search, save, correct, forget, share and keep task notes. |
| **MCP** (Claude Code, Codex, OpenCode, Claude Desktop) | `python -m severian.mcp`: seven tools over stdio, pinned to one tenant and profile at launch. [Recipes](docs/integrations.md) |
| **Python** | `severian.composition.build_bundle(...)` gives you the same service every other surface uses. |
| **HTTP** | `severian serve`, with API keys for anything beyond loopback. Client in `severian.sdk.client`. |
| **Command line** | `severian --help`: save, search, work, audit, doctor, export, import, purge and more. |

## Results

Severian on the [OmniMemEval](https://github.com/MemTensor/OmniMemEval/blob/main/docs/user_memory/results.md) long-term
memory benchmark, October 2026: **1st on LongMemEval (90.60), 2nd on LoCoMo (87.34) and 2nd on BEAM 100K (71.62)**.

![OmniMemEval standings](docs/benchmarks/img/board.svg)

<details>
<summary><b>Full table: 16 systems, six benchmarks</b></summary>

Every other row is OmniMemEval's own published record, copied verbatim. Severian's row (†) is our run through the same
public harness, answer model, judge, prompts and metrics; it is not an official board entry. 🥇 marks the best score in
each column and `-` means there is no score.

<!-- board:summary -->
| Backend | LoCoMo | LongMemEval | BEAM 100K | BEAM 10M | PersonaMem v2 | HaluMem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mem0 | 77.68 | 56.00 | 70.41 | 43.33 | 36.76 | 73.64 |
| Zep / Graphiti | 63.83 | 79.80 | 68.70 | 56.11 | 32.34 | 81.71 |
| Supermemory | 73.53 | 66.07 | 65.98 | 52.49 | 39.64 | 52.61 |
| Viking | 69.33 | 61.07 | 70.76 | 58.14 | 30.80 | 77.39 |
| Cognee | 83.48 | 51.80 | 59.30 | 56.02 | 26.46 | 72.60 |
| Letta | 77.12 | 77.67 | 69.22 | 52.30 | 35.12 | 85.43 |
| Hindsight | 81.99 | 72.20 | 70.22 | **🥇 59.75** | 37.98 | 83.99 |
| Memori | 41.34 | 20.80 | - | - | 33.16 | 49.38 |
| EverOS | 82.75 | 80.40 | 58.64 | 47.73 | 35.94 | **🥇 88.66** |
| MemMachine | 73.90 | 63.60 | 64.80 | 51.90 | 34.14 | 47.02 |
| mem9 | 73.64 | 78.00 | 65.75 | 57.30 | 30.76 | 72.80 |
| MemoryLake | 72.49 | - | - | - | - | - |
| Backboard.io | 22.40 | - | - | - | - | - |
| MemOS | **🥇 88.83** | 89.20 | 66.87 | 56.75 | **🥇 40.58** | 80.91 |
| LCM-X | 78.83 | 87.00 | **🥇 71.84** | - | 33.96 | 81.68 |
| **Severian 0.3.11** † | 87.34 | **🥇 90.60** | 71.62 | - | - | - |
<!-- /board:summary -->

</details>

- **Measured on** Severian 0.3.11 at commit `4467853`, top-20 results with no character cap, answers by `gpt-4.1-mini`,
  marked by `gpt-4o-mini-2024-07-18`.
- **Checked before we relied on it.** Re-running LCM-X through the same pipeline reproduced its published scores within
  0.65 points. Question by question, Severian is ahead of it on LoCoMo (+7.9) and LongMemEval (+4.0) and level on BEAM,
  and a stricter second marker agrees.
- **Tune it to your budget.** The Hermes plugin hands over 10 results in 8,000 characters by default, a smaller prompt
  that scores about 8 points lower on BEAM and LongMemEval. `SEVERIAN_CONTEXT_CHARS` raises the limit.
- **No leaks, no stale facts.** On Severian's own adversarial gate, no query returned another scope's memory and no
  corrected fact came back.

Read the [full report](docs/benchmarks/omnimemeval-2026-10.md) for every table, the validation run, confidence ranges and
a marking flaw we found in BEAM, or [how to reproduce it](docs/benchmarks/METHODOLOGY.md).

## Configure it

Everything is an environment variable, and new behaviour ships switched off. A good starting point:

```bash
SEVERIAN_EMBEDDING=qwen                                  # semantic search with a small local model
SEVERIAN_RERANK=cross-encoder/ms-marco-MiniLM-L6-v2      # re-rank the best candidates
SEVERIAN_USER_FACTS=1                                    # short facts, written by a local model
SEVERIAN_DATE_STAMPS=1                                   # real dates beside "last Tuesday"
SEVERIAN_TRUTH_RESOLUTION=1                              # a newer fact closes the one it replaces
SEVERIAN_EVENT_TIME=1                                    # "in August" favours memories from August
```

[All settings](docs/configuration.md), including secret masking, reminders, maintenance passes and the GPU sidecar.

## Documentation

| I want to | Read |
|---|---|
| Understand the design | [Architecture](docs/architecture.md) · [Memory engine](docs/memory-engine.md) |
| Connect a client | [Integrations](docs/integrations.md) |
| Run it day to day | [Operator runbook](docs/operator-runbook.md) · [Configuration](docs/configuration.md) · [PostgreSQL](docs/postgresql-backend.md) |
| Check its security | [Threat model](docs/threat-model.md) · [Report a vulnerability](SECURITY.md) |
| See the evidence | [Benchmarks](docs/benchmarks/README.md) |
| Contribute | [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) |

## Repository layout

```text
src/severian/      the package: domain, application, infrastructure and the surfaces on top
plugins/hermes/    the Hermes Agent plugin
native/            optional Rust acceleration for vector scoring
web/               admin interface
migrations/        PostgreSQL schema migrations
tests/             the test suite, grouped by layer
scripts/           build and development helpers; scripts/benchmarks/ holds the benchmark runners
docs/              guides, benchmarks and design history
```

## License

MIT. See [LICENSE](LICENSE).
