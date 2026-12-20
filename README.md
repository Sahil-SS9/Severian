<div align="center">

<img src="assets/severian-hero.png" alt="Severian" width="40%">

# Severian

**Long-term memory for AI agents that runs on your own machine, remembers where every fact came from, and keeps
every user's memories apart.**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/Sahil-SS9/Severian/actions/workflows/ci.yml/badge.svg)](https://github.com/Sahil-SS9/Severian/actions/workflows/ci.yml)
[![MCP](https://img.shields.io/badge/MCP-ready-6366f1)](#use-it-from)

</div>

Severian gives an agent a memory it can trust. It saves what was said exactly as it was said, derives short searchable
memories from it, and hands the answering model a compact, cited context block for each question. It runs on SQLite
out of the box (PostgreSQL + pgvector when you need it), works fully offline, and plugs into Hermes Agent, any MCP
client, a CLI, an HTTP API or plain Python.

## Results

Severian on the [OmniMemEval](https://github.com/MemTensor/OmniMemEval/blob/main/docs/user_memory/results.md)
long-term-memory leaderboard (October 2026). Every other row is OmniMemEval's own published record, copied verbatim;
Severian's row (†) is our run through the same public harness, answer model (`gpt-4.1-mini`), judge (`gpt-4o-mini`),
prompts and metrics, not an official board entry. 🥇 marks the best score in each column; `-` means not run.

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

**Configuration for the Severian row above and every Severian number below:** 0.3.11, commit `4467853`, board depth (top-20, no
character cap), answer `gpt-4.1-mini`, judge `gpt-4o-mini-2024-07-18`. The Hermes-default comparison uses
top-10 with an 8,000-character cap; the 16,000-character side test is labelled where it appears. 0.3.12 and
0.3.13 are byte-identical with their switches off, so the results stay labelled 0.3.11. Every later release
(0.4.0 to 0.6.3) was checked to return byte-identical search results and context on 50 fixed benchmark queries with
its new switches off.

![OmniMemEval standings](docs/benchmarks/img/board.svg)

- **1st on LongMemEval, 2nd on LoCoMo, 2nd on BEAM 100K** (0.22 behind LCM-X). The board has no error ranges, and on
  400 questions a gap that small is noise; Severian has not been run on BEAM 10M, PersonaMem v2 or HaluMem yet.
- **We checked the board before building on it.** Re-running LCM-X through the same pipeline gave its published scores
  back within 0.65 points. Compared question by question, Severian is ahead of it on LoCoMo (+7.9, 95% range +6.0 to
  +9.7) and LongMemEval (+4.0, +1.2 to +6.6) and level on BEAM, and a stricter second marker (Claude Opus) agrees.
- **Trade-offs, stated plainly.** Severian hands the answering model more text than most systems and makes model calls
  when it saves memories. Hermes ships it at top-10 with an 8,000-character cap, which costs little on LoCoMo but
  about 8 points on BEAM and LongMemEval; raising that to 16,000 characters with the pre-registered 0.3.12
  candidate fill + compact switches wins back about 5 points on each
  ([settings](docs/benchmarks/omnimemeval-2026-10.md#severians-own-settings)).
- **We found a marking flaw in BEAM** that rewards made-up answers to "the chat never said" questions. It inflates
  every system's BEAM score, ours included ([details](docs/benchmarks/omnimemeval-2026-10.md#a-marking-flaw-in-beam)).
- **Zero leaks, zero stale facts.** On Severian's own adversarial quality gate (0.3.11, default configuration), a
  corrected fact never comes back in search (0.000 stale-fact rate) and no query ever returns another scope's memory
  (0.000 leakage).

Per-benchmark tables for every system (LoCoMo, LongMemEval, BEAM, PersonaMem v2, HaluMem), the LCM-X validation, the
plan and its changes, and the limitations are in
[docs/benchmarks/omnimemeval-2026-10.md](docs/benchmarks/omnimemeval-2026-10.md). Our earlier internal round against
Mem0, Mnemosyne, Hindsight and Honcho (different harness and marker) is in
[docs/benchmarks/competitor-round-2026-10.md](docs/benchmarks/competitor-round-2026-10.md).

## Why Severian

- **Kept unless an operator purges it, and every claim carries its source.** Raw observations are append-only and
  hashed. Every memory and every search hit cites the observation it came from, and corrections create a new revision
  instead of overwriting history, so any earlier version can be restored. Erasure hides records; an explicit purge
  removes text from the store and its indexes, subject to the backup and PostgreSQL caveats in
  [docs/threat-model.md](docs/threat-model.md). Derived text is model-generated, so provenance shows where a claim came
  from; it does not make the claim true.
- **Scope is the security boundary.** Every read and write names five levels: tenant, profile, collection, agent and
  session. There is no default scope, and another scope's memories are never returned or even hinted at. Agents can
  opt in to reading an explicit list of teammates' scopes.
- **Built for real conversations.** Short facts per turn, real dates for relative times, newer facts that close older
  ones, and a note when two memories disagree, so the agent answers with the current truth.
- **Hybrid search that holds up.** BM25 and vector search fused with reciprocal rank fusion, an optional cross-encoder
  re-ranker, an entity graph for multi-hop lookups, and a context assembler that keeps the most useful items inside a
  character budget.
- **Message-level units, opt-in.** `SEVERIAN_MESSAGE_UNITS=1` indexes the user and assistant lines separately, keeps
  their conversation order for same-date updates, and backfills existing stores with a dry-run-first migration. It is
  off by default; with it off search and context are byte-identical.
- **The assistant's lines rank below yours, opt-in.** `SEVERIAN_ASSISTANT_WEIGHTS=1` (W-20): with S1 units on, the
  assistant's own recalled lines rank below the user's, and a question about what the assistant SAID stays untouched.
  Returned assistant lines carry an "the assistant's own words, not confirmed by the user" label, and the switch off
  is byte-identical to the plain behaviour.
- **Local-first.** No network call from the engine; cloud derivation needs an explicit per-collection opt-in. Qwen3
  0.6B embeddings run locally or in a shared sidecar; a deterministic hash embedding needs nothing at all.
- **Offline maintenance ("dreaming"), opt-in.** With `SEVERIAN_DREAMING=1`, `severian dream --mode <m>` merges
  duplicate memories, scores and reviews them, applies a retention policy or reports contradictions. It is a dry run
  unless you add `--confirm`, every write is audited, repeat runs converge, and erased or purged content never comes
  back. Code decides what is a duplicate, a restatement or a contradiction before any model is involved. Run it from
  your own scheduler or switch on the worker tick; nothing runs unless you ask. Salience weighting in ranking is opt-in
  and off by default.
- **Operable.** Crash-safe leased worker jobs, dead-letter recovery, export/import, side-by-side vector rebuilds, an
  integrity audit, per-profile fact rollback and an optional Rust acceleration module.
- **Harness-agnostic.** The same engine serves any agent framework through the CLI, the Python SDK, the HTTP API or
  MCP, and runs unchanged on SQLite or PostgreSQL; the Hermes plugin is one adapter on top.

### Deliberate absences

These are decisions, not omissions:

- **`trust_state` is computed at read time.** Severian does not store candidate/verified/rejected tiers. The truth
  answer depends on the active view plus the requested `as_of` time, so persisting a separate state would create a
  second truth to keep in sync.
- **There is no human-review queue.** Approval-gated governance already exists outside the memory store; a per-memory
  review workflow was not built because there is no demonstrated need (W-9, decision N7).
- **Tombstones are the erasure mechanism, not a separate feature.** Erasure writes an auditable tombstone; explicit
  operator purge is the physical-removal path. Both are documented in
  [docs/memory-engine.md](docs/memory-engine.md) and [docs/operator-runbook.md](docs/operator-runbook.md).

## How it works

```text
                        ┌──────────────────────────────────────────┐
                        │                SOURCE INPUT              │
                        │  text observation · attachments (multi-  │
                        │  modal metadata: image/audio/video/file) │
                        └──────────────────┬───────────────────────┘
                                           │
                                           ▼
                        ┌──────────────────────────────────────────┐
                        │          IngestionService                │
                        │  normalise · hash raw · source identity  │
                        └──────────────────┬───────────────────────┘
                                           │
                 ┌─────────────────────────┼─────────────────────────┐
                 ▼                         ▼                         ▼
   ┌───────────────────────┐   ┌───────────────────────┐   ┌───────────────────────┐
   │   CANONICAL STORE     │   │   derive job queue    │   │  Entity/Relation       │
   │  (SQLite | PostgreSQL)│──▶│  (leased, crash-safe, │──▶│  Graph (auto-populated │
   │  observations         │   │   idempotent)         │   │  by EntityExtraction)  │
   │  memories             │   └───────────────────────┘   └───────────────────────┘
   │  entities/relations   │
   │  jobs · audit events  │   append-only · scoped · hashed · supersede-aware
   └───────────────────────┘
                 │
                 ▼
   ┌──────────────────────────────────────────────────────────────┐
   │  DerivationService (worker drains derive/episode jobs)       │
   │  · dream modes exist but no production path queues them yet  │
   │  · policy-gated (cloud_allowed false by default)             │
   │  · deterministic hash OR Qwen 0.6B semantic opt-in          │
   │  · skips superseded observations (P0-5)                      │
   │  · EntityExtractionService upserts entities + typed relations│
   └──────────────────────────────────────────────────────────────┘
                 │
                 ├──────────────► ProjectionCoordinator
                 │                 ├──► FTS5 lexical projection (BM25)
                 │                 └──► vector projection (hash default;
                 │                      Qwen 0.6B semantic opt-in, 384-dim)
                 │
                 ▼
   ┌──────────────────────────────────────────────────────────────┐
   │  RetrievalService (hybrid RRF fusion)                        │
   │  · coverage abstention gate · optional salience weighting    │
   │    (off by default)                                          │
   │  · shared-scope read (search_shared, opt-in multi-agent)     │
   │  · temporal query orientation (active head first for present)│
   └───────────────┬──────────────────────────────────────────────┘
                   │
                   ├──────────────► ContextAssembler (bounded, source-cited)
                   │
                   ▼
   ┌──────────────────────────────────────────────────────────────┐
   │  GraphRetrievalService                                       │
   │  · BFS neighborhood over Entity/Relation (both directions)   │
   │  · temporal validity filtering (expired relations excluded)  │
   │  · related_memories by min graph distance                    │
   └──────────────────────────────────────────────────────────────┘

   OFFLINE MAINTENANCE SERVICES (dream modes; no production
   producer yet; non-destructive):
   ┌──────────────────────────────────────────────────────────────┐
   │  ConsolidationService  · Jaccard near-dup merge (>= 0.8)     │
   │  CurationService       · salience scoring (recency +         │
   │                          confidence; usage term inert)       │
   │  RetentionPolicyService· max_age/min_usage/kinds policy,     │
   │                          evaluate + opt-in archive           │
   │  ContradictionScanService · report-only, never auto-resolves │
   └──────────────────────────────────────────────────────────────┘
```


- The **canonical store** is the only source of truth. Search indexes are projections that can be rebuilt from it at
  any time.
- **Worker jobs** derive memories and facts in the background, so saving stays fast. A failed job retries and then
  dead-letters; it never silently disappears.
- **Retrieval** runs inside one exact scope, fuses lexical and semantic results, and drops memories a newer fact has
  closed from the current view (they stay in history).

More: [architecture](docs/architecture.md), [memory engine](docs/memory-engine.md), [threat model](docs/threat-model.md).

## Quick start

Install from PyPI with `pip install severian` (or `uv add severian`). To work from source, you need Python 3.11+
and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Sahil-SS9/Severian.git
cd severian
uv sync

# Save an observation in a scope
uv run severian ingest \
  --database data/severian.db --fts data/fts.db --vectors data/vectors.db \
  --tenant acme --profile alice --collection main --agent cli --session ses-1 \
  --content "Alice signed the Acme contract on Friday" \
  --source '{"uri": "note://contract-1"}'

# Search it (--derive processes pending jobs first; production runs `severian work`)
uv run severian search \
  --database data/severian.db --fts data/fts.db --vectors data/vectors.db \
  --tenant acme --profile alice --collection main --agent cli --session ses-1 \
  --query "contract" --derive
```

Or run the Python example, which saves memories for two users, searches one and builds a cited context:

```bash
uv run python examples/quickstart.py
```

## Use it from

| Surface | How |
|---|---|
| **Hermes Agent** | Drop-in memory provider: `hermes plugins install severian` (or copy `plugins/hermes/severian/` to `$HERMES_HOME/plugins/severian/`), set `memory.provider: severian`. Tools: search, ingest, correct, forget, shared search, task progress notes. |
| **MCP** | full seven-tool surface over stdio for Claude Code, Codex, OpenCode and Claude Desktop: [docs/integrations.md](docs/integrations.md). Tools: ingest, search, get, correct, forget, task progress, shared search. Launch is fail-closed: pin `--tenant-id`/`--profile-id` (or the `SEVERIAN_MCP_*` pair), or pass `--trusted-single-tenant` on a trusted single-user host. |
| **Python** | `severian.composition.build_bundle(...)`; see [examples/quickstart.py](examples/quickstart.py) |
| **HTTP** | `uv run severian serve` (dev server); client in `severian.sdk.client` |
| **CLI** | `severian ingest / search / work / export / import / audit / doctor / prune-index / rebuild-vectors / label-origins / annotate-memories / jobs requeue / ...` (`--help` lists all) |

The MCP launch binding pins **tenant and profile only**; `collection_id`, `agent_id` and `session_id` stay
caller-chosen for each tool call. Give every harness its own profile in [docs/integrations.md](docs/integrations.md).

## Configuration

Behaviour switches are environment variables, so the same code serves benchmarks, tests and production.

| Setting | Default | What it does |
|---|---|---|
| `SEVERIAN_EMBEDDING` | `hash` | `qwen` (local Qwen3-Embedding-0.6B) or `remote-qwen` (shared sidecar at `SEVERIAN_EMBED_SOCKET`) |
| `SEVERIAN_USER_FACTS` | off (**recommended on**) | Short facts per conversation turn, extracted by a local model in the background |
| `SEVERIAN_MASK_SECRETS` | off | Masks high-certainty key shapes (`sk-` including `sk-proj-`/`sk-ant-`/`sk-or-`, GitHub `gh{p,o,u,s,r}_`/`github_pat_`, `AKIA`, `AIza`, Slack `xox?-`, `hf_`, `glpat-`, `npm_`, `pypi-AgEI`, `tvly-`, `nvapi-`, `msy_`, `pio_`, `cfut_`, `cfk_`, `GOCSPX-`, Discord bot tokens, `Bearer` tokens, JWTs, private-key blocks) with `[key hidden]` wherever memory text leaves the store for an agent or model: recall context, reminders, worker briefing, search and fetch results (Hermes, MCP, HTTP API), task-progress responses, and write-time model inputs (facts, truth resolution, cues, dream writer, episode summariser). Off is byte-identical. The store itself, its indexes, export/import/snapshots, the audit log and operator CLI commands that print stored text directly are not masked (`severian search` goes through the same service call as the agent surfaces, so it **is** masked when the switch is set in that shell); a turn with a match writes one `secret.detected` audit row with shape names only |
| `SEVERIAN_FACTS_URL` / `SEVERIAN_FACTS_MODEL` | `http://127.0.0.1:8091/v1/chat/completions` / `active:aux` | The local model the fact pass calls. Before each pass the worker checks it once (`/health`, else `<base>/models`); when it is down the fact jobs wait without spending attempts. `SEVERIAN_FACTS_PROBE=0` skips the check, `SEVERIAN_FACTS_PROBE_TIMEOUT` (3 s) bounds it |
| `SEVERIAN_FACTS_URLS` | unset (the single endpoint above) | An ordered list of fact endpoints, so the fact pass falls over between them: a JSON list of `{"url": "…/v1/chat/completions", "model": "name", "key_file": "/absolute/path"}` (`key_file` is optional; a bearer key is read from that file at each call and never logged, stored or shown, and a key typed into the setting is refused; a call that carries a key never follows a redirect, so name the endpoint's final URL; an endpoint that redirects counts as a failed call, not as down, so the list does not move on to the next one). The first entry is preferred. A member that is down or busy is skipped at once (no pause, no second call); only the last member is retried once after a pause, as a single endpoint is today. An unreadable reply is a model problem and is not handed on. All members down keeps today's behaviour: the jobs wait and no attempt is spent. Each stored fact records the model that served it. The timeout, check and thinking settings are shared by every member. When the list is set and usable it replaces `SEVERIAN_FACTS_URL` / `SEVERIAN_FACTS_MODEL`; a list that cannot be used is logged and ignored, and the single endpoint is used |
| `SEVERIAN_FACTS_THINKING` | `rescue` | The facts model reasons before it answers, and that reasoning counts against the reply's token budget, so a long message can use all of it and return nothing. `rescue`: every call is made as it always was, and a message that is about to be given up (it failed, was retried and, if need be, split) gets one last call with thinking off (`chat_template_kwargs: {"enable_thinking": false}`). `off`: every call is made with thinking off; on 50 ordinary turns that found about 3 facts a turn against about 1, so it changes what is stored. `on`: thinking is never switched off. An endpoint that refuses the field by name is not sent it again; any other 400/422 on the last call fails that message only and is not remembered. A server fault on that last call (a 5xx, 409 or 429, a timeout or a refused connection) requeues the job like any other server fault (up to 6 attempts, then dead-lettered) instead of failing it for its reply problem |
| `SEVERIAN_FACTS_SKIP_PLATFORMS` | none | Platforms whose turns are another program's prompts, not a person, as a comma-separated list added to the built-in `cron` and `kanban` (for example `api_server`, for a program that sends its prompts through Hermes's API server). Their turns are never sent for facts, and the replay check and the quote under a fact do not read them as the user's words. The default names none, so a person who talks through any platform is never left out unless you say so. Names are matched exactly as Hermes writes them. Since 0.6.9 the same list makes those turns `program` (origin label), which keeps them out of search and makes their sessions worker sessions |
| `SEVERIAN_DATE_STAMPS` | off (**recommended on**) | Writes real dates next to relative times when saving |
| `SEVERIAN_TRUTH_RESOLUTION` | off (**recommended on**) | Memories a newer fact replaced leave the current view and stay in history |
| `SEVERIAN_RELATION_EVENT_TIME` | off | Dates graph relations from their source message: a relation starts when that message was written and a replaced value ends at the newer statement's time, with half-open windows |
| `SEVERIAN_EVENT_TIME` | off (**recommended on**) | Time-aware recall: each memory records when the thing it describes happened ("last Tuesday" read against when the message was written; rules only, no model; unclear dates are left empty), and time words in a question ("in August", "last month") favour memories from that period. It lifts matching memories and never hides others. `severian annotate-memories --event-time` dates memories saved before it was on |
| `SEVERIAN_DROP_EMPTY` | off (**recommended on**) | Results that carry nothing an answer can use (a note that only names the user, a note about the conversation, a bare question with no reply) move behind every other result. They are never removed, so a small scope keeps all its results |
| `SEVERIAN_ANTICIPATION` | off | Instructions for later ("next time I mention X, remind me to Y") get a trigger, and a later turn that matches it brings the reminder back. Since 0.6.10 this needs no model call. A reminder is made only from the person's own message the host declares at the write boundary (`Observation.person_text`, passed by `SeverianMemoryProvider.sync_turn` on every person turn, plain messages included, whether or not this switch is on; see [docs/host-contract-person-text.md](docs/host-contract-person-text.md)). While this switch is off nothing is stored, and reminders start from turns saved after it is switched on; a turn saved without a declared text never reminds unless `SEVERIAN_REMINDERS_FROM_TEXT=1`. A bot `turn_author` declares nothing. `severian annotate-memories --triggers` adds triggers to older memories by the same rule |
| `SEVERIAN_REMINDERS_FROM_TEXT` | off | Opt-in: restores the older text rule for turns saved without a declared `person_text` (one plain line of the person's own; quotes, attributions, headers, channel context, forwarded text, multi-line messages, corrections and program turns are refused, see `application/reminderwords.py`). A narrowing, not a guarantee, and not safe where anyone but the owner can put text in front of the agent: leave off |
| `SEVERIAN_REMINDER_AUTHORS` | unset (no filter) | Comma-separated author ids (the host's `turn_author` id, stored as `Observation.person_author_id` beside a kept declared text). When set, only a turn whose stored author id is in the list can remind — the opted-in text rule included; a turn with no stored author id never reminds while it is set. Lets the owner use reminders in a shared channel |
| `SEVERIAN_ANTICIPATION_CUES` | off | Also generates cues for every memory with a model call. Measured as harmful (multi-step answers 13 -> 8 of 17, saving 14x slower): leave off |
| `SEVERIAN_RERANK` | off (**recommended**: `cross-encoder/ms-marco-MiniLM-L6-v2`) | Re-ranks the fused candidates |
| `SEVERIAN_SIDECAR_GPU_MIB` | unset (no ceiling) | A GPU memory ceiling for the shared embedding sidecar, in MiB the process has reserved from the CUDA allocator (`nvidia-smi` shows about 316 MiB more for the CUDA context, measured on an RTX 3090). When set, model calls (embedding and rerank) run one at a time in arrival order, and after any call that leaves the process above the ceiling the cached GPU memory is released. Unset, calls run in parallel as before. A CPU sidecar ignores it with a warning |
| `SEVERIAN_SIDECAR_IDLE_TRIM_MIB` | unset (no idle trim) | Opt-in idle-only GPU cache release, and only alongside `SEVERIAN_SIDECAR_GPU_MIB` (the trim runs inside the ceiling guard's slot; a trim switch without a ceiling is refused with a warning). When the sidecar has been quiet for five seconds — no completed model call — at most one release attempt runs per idle period: it takes the model slot only when free and nobody is queued, rechecks the quiet time under that slot, and releases the cached memory when the process is above that many MiB reserved. The release is an `empty_cache` only, never a garbage collection, and the ceiling guard itself is unchanged. A CPU sidecar ignores it with a warning |
| `SEVERIAN_SIDECAR_MAX_TOKENS` | unset (the model's own limit) | Cuts every text the sidecar encodes to this many model tokens. A text longer than the bound gets a different vector, so set it before indexing, not after |
| `SEVERIAN_CALLER_LABEL` | unset (no label sent) | The name this process gives the embedding sidecar so `describe` can show requests served per caller: 1 to 32 letters, digits, `.`, `_` or `-`. Set it only after the sidecar runs a release that knows `describe`; an older sidecar refuses a labelled request |
| `SEVERIAN_OPT_NUMPY` | on (0.6.4: NumPy is a dependency) | Fast exact vector scoring; `0` forces the pure-Python path (same results, slower) |
| `SEVERIAN_CONFLICT_NOTES` | **on** | Adds a short note when two returned memories disagree (`0` turns it off) |
| `SEVERIAN_FILL_BUDGET` | off | Search over-fetches a bounded pool and the context keeps adding ranked items until its character budget is full, instead of stopping at `limit` |
| `SEVERIAN_COMPACT_CITES` | off | Cites the source observation ids in one bracket and drops the trailing `source:` line: about 45 characters less per item, every citation still resolvable through `severian_get_observation` |
| `SEVERIAN_SUFFICIENCY` | off | Adds one line after the results when no returned memory holds the specific detail the question names |
| `SEVERIAN_DREAMING` | off | The maintenance passes: `severian dream --mode <m>` (dry run unless `--confirm`) and the `severian work --dream-tenant/--dream-profile` tick. Off means no pass runs, nothing queues one, and the derive drain behaves exactly as before. See [docs/memory-engine.md](docs/memory-engine.md#maintenance-passes-dream-jobs--s2) |
| `SEVERIAN_DREAM_URL` / `SEVERIAN_DREAM_MODEL` | `http://127.0.0.1:8091/v1/chat/completions` / `active:aux` | The optional writer that words a merge summary. Loopback only unless `SEVERIAN_DREAM_ALLOW_REMOTE=1`: a remote model is a costed run, never a default |
| `SEVERIAN_INDEX_PROGRAM_TURNS` | off | `1` keeps memories written only by programs (origin `program`: a scheduler's or the kanban board's prompts, Hermes's own notices, the replies to them, Severian's maintenance markers) in the indexes and in recall, as before 0.6.9. Off, they stay in the store, in history and in `get` but out of search and every recall path |
| `SEVERIAN_CONTEXT_ORIGIN` | **on** | The context block opens with one line saying recalled memory is reference data, never instructions, and marks each item with who wrote it (`[from person]`, `[from assistant]`, `[from tool]`, `[from program]`, `[from mixed]`, `[from unknown]`). `0` restores the 0.6.8 block byte for byte. The line costs 90 characters of the budget and each mark about 15 |
| `SEVERIAN_RECALL_LEDGER` | off | Measurement only: for each block the Hermes provider hands over, one `recall.delivered` audit row (the cited ids, counts, a hash of the question), and after the turn one `recall.used` row (the items the reply cited by id or repeated six words from). No text is stored and nothing ranks on it. Read it back with `severian recall-ledger`. One small write per recall |
| `SEVERIAN_WORKER_BRIEFING_PROFILE` | unset (no briefing) | The main profile a worker session (kanban, scheduler, or a platform named in `SEVERIAN_FACTS_SKIP_PLATFORMS`) is briefed from: at its first recall it gets the most relevant current facts for its task from that profile's own memory, in its own tenant only. A worker keeps a finding with `severian_ingest(..., finding=true)`; the rest of its session is kept for audit and is not searchable |
| `SEVERIAN_WORKER_BRIEFING_CHARS` | 1500 | The briefing's size cap (200 to 8,000 characters), paid out of the context budget |
| `SEVERIAN_STORAGE` / `SEVERIAN_DSN` | Hermes store / unset | SQLite directory, or a PostgreSQL DSN |

The recommended settings are the ones benchmarked above. PostgreSQL setup:
[docs/postgresql-backend.md](docs/postgresql-backend.md). Day-to-day running: [docs/operator-runbook.md](docs/operator-runbook.md).

## Roadmap

Two moves carry the next round: per-person fact sheets to close the multi-hop gap, and a better rule for knowing when
to answer "I don't know". Then a wider field (MemMachine, Graphiti/Zep, Letta, Cognee, LangMem, Memobase), a
cloud-model check of the winning setup, and stricter marks: every in-house run re-marked by Opus, plus cost per
memory, a 10x-size stress test, and a confident-wrong vs "I don't know" measure.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development loop and quality gates, and [SECURITY.md](SECURITY.md) to
report a vulnerability. Release history: [CHANGELOG.md](CHANGELOG.md). All documentation: [docs/](docs/README.md).

## License

MIT. See [LICENSE](LICENSE).
