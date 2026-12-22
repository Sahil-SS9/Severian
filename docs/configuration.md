# Configuration

Severian is configured with environment variables, so the same code serves tests, benchmarks and production. New
behaviour ships off by default, and with a switch off the output is unchanged.

**A good starting point** for a machine that can run a small local model. The first five are the switches used in the
[published benchmark](benchmarks/omnimemeval-2026-10.md); the last two were added after it and are recommended on:

```bash
SEVERIAN_EMBEDDING=qwen                                  # or remote-qwen with a shared sidecar
SEVERIAN_RERANK=cross-encoder/ms-marco-MiniLM-L6-v2
SEVERIAN_USER_FACTS=1
SEVERIAN_DATE_STAMPS=1
SEVERIAN_TRUTH_RESOLUTION=1
SEVERIAN_EVENT_TIME=1
SEVERIAN_DROP_EMPTY=1
```

On this page: [Storage and scope](#storage-and-scope) · [Embeddings and the shared sidecar](#embeddings-and-the-shared-sidecar) · [What gets saved](#what-gets-saved) · [Search and ranking](#search-and-ranking) · [The context block](#the-context-block) · [Privacy](#privacy) · [Reminders](#reminders) · [Workers, tasks and maintenance](#workers-tasks-and-maintenance)

## Storage and scope

Where memories live and which scope a surface uses.

| Setting | Default | What it does |
|---|---|---|
| `SEVERIAN_STORAGE` / `SEVERIAN_DSN` | Hermes store / unset | SQLite directory, or a PostgreSQL DSN |
| `SEVERIAN_TENANT` | built-in name | The tenant the Hermes provider stores under. Set your own when several installations share one database |
| `SEVERIAN_MCP_TENANT_ID` / `SEVERIAN_MCP_PROFILE_ID` | unset | The scope an MCP server is pinned to at launch. See [integrations.md](integrations.md) |
| `SEVERIAN_AUTH_FILE` | unset | API-key store for the HTTP API. Required to serve on anything but loopback |
| `SEVERIAN_APPROVED_ROOTS` | unset | When set, CLI commands that read or write files refuse paths outside these folders |

## Embeddings and the shared sidecar

The vector half of search. Changing the embedding model means rebuilding the vector index (`severian rebuild-vectors`).

| Setting | Default | What it does |
|---|---|---|
| `SEVERIAN_EMBEDDING` | `hash` | `qwen` (local Qwen3-Embedding-0.6B) or `remote-qwen` (shared sidecar at `SEVERIAN_EMBED_SOCKET`) |
| `SEVERIAN_EMBED_SOCKET` | unset | Unix socket of the shared embedding sidecar used by `remote-qwen` |
| `SEVERIAN_EMBED_TIMEOUT` / `SEVERIAN_EMBED_ATTEMPTS` | 5 s / 3 | How long one sidecar call may take and how often it is tried. Raise the timeout for background workers, not for chat |
| `SEVERIAN_CALLER_LABEL` | unset (no label sent) | The name this process gives the embedding sidecar so `describe` can show requests served per caller: 1 to 32 letters, digits, `.`, `_` or `-`. Set it only after the sidecar runs a release that knows `describe`; an older sidecar refuses a labelled request |
| `SEVERIAN_SIDECAR_DEVICE` | `cpu` | Where the embedding sidecar runs its models, for example `cuda:0` |
| `SEVERIAN_SIDECAR_GPU_MIB` | unset (no ceiling) | A GPU memory ceiling for the shared embedding sidecar, in MiB the process has reserved from the CUDA allocator (`nvidia-smi` shows about 316 MiB more for the CUDA context, measured on an RTX 3090). When set, model calls (embedding and rerank) run one at a time in arrival order, and after any call that leaves the process above the ceiling the cached GPU memory is released. Unset, calls run in parallel as before. A CPU sidecar ignores it with a warning |
| `SEVERIAN_SIDECAR_IDLE_TRIM_MIB` | unset (no idle trim) | Opt-in idle-only GPU cache release, and only alongside `SEVERIAN_SIDECAR_GPU_MIB` (the trim runs inside the ceiling guard's slot; a trim switch without a ceiling is refused with a warning). When the sidecar has been quiet for five seconds — no completed model call — at most one release attempt runs per idle period: it takes the model slot only when free and nobody is queued, rechecks the quiet time under that slot, and releases the cached memory when the process is above that many MiB reserved. The release is an `empty_cache` only, never a garbage collection, and the ceiling guard itself is unchanged. A CPU sidecar ignores it with a warning |
| `SEVERIAN_SIDECAR_MAX_TOKENS` | unset (the model's own limit) | Cuts every text the sidecar encodes to this many model tokens. A text longer than the bound gets a different vector, so set it before indexing, not after |
| `SEVERIAN_OPT_NUMPY` | on (0.6.4: NumPy is a dependency) | Fast exact vector scoring; `0` forces the pure-Python path (same results, slower) |

## What gets saved

Applied when a turn is stored or by the background worker.

| Setting | Default | What it does |
|---|---|---|
| `SEVERIAN_USER_FACTS` | off (**recommended on**) | Short facts per conversation turn, extracted by a local model in the background |
| `SEVERIAN_FACTS_URL` / `SEVERIAN_FACTS_MODEL` | `http://127.0.0.1:8091/v1/chat/completions` / `active:aux` | The local model the fact pass calls. Before each pass the worker checks it once (`/health`, else `<base>/models`); when it is down the fact jobs wait without spending attempts. `SEVERIAN_FACTS_PROBE=0` skips the check, `SEVERIAN_FACTS_PROBE_TIMEOUT` (3 s) bounds it |
| `SEVERIAN_FACTS_URLS` | unset (the single endpoint above) | An ordered list of fact endpoints, so the fact pass falls over between them: a JSON list of `{"url": "…/v1/chat/completions", "model": "name", "key_file": "/absolute/path"}` (`key_file` is optional; a bearer key is read from that file at each call and never logged, stored or shown, and a key typed into the setting is refused; a call that carries a key never follows a redirect, so name the endpoint's final URL; an endpoint that redirects counts as a failed call, not as down, so the list does not move on to the next one). The first entry is preferred. A member that is down or busy is skipped at once (no pause, no second call); only the last member is retried once after a pause, as a single endpoint is today. An unreadable reply is a model problem and is not handed on. All members down keeps today's behaviour: the jobs wait and no attempt is spent. Each stored fact records the model that served it. The timeout, check and thinking settings are shared by every member. When the list is set and usable it replaces `SEVERIAN_FACTS_URL` / `SEVERIAN_FACTS_MODEL`; a list that cannot be used is logged and ignored, and the single endpoint is used |
| `SEVERIAN_FACTS_THINKING` | `rescue` | The facts model reasons before it answers, and that reasoning counts against the reply's token budget, so a long message can use all of it and return nothing. `rescue`: every call is made as it always was, and a message that is about to be given up (it failed, was retried and, if need be, split) gets one last call with thinking off (`chat_template_kwargs: {"enable_thinking": false}`). `off`: every call is made with thinking off; on 50 ordinary turns that found about 3 facts a turn against about 1, so it changes what is stored. `on`: thinking is never switched off. An endpoint that refuses the field by name is not sent it again; any other 400/422 on the last call fails that message only and is not remembered. A server fault on that last call (a 5xx, 409 or 429, a timeout or a refused connection) requeues the job like any other server fault (up to 6 attempts, then dead-lettered) instead of failing it for its reply problem |
| `SEVERIAN_FACTS_TIMEOUT` | 60 s | Time limit for one fact-model call |
| `SEVERIAN_FACTS_SKIP_PLATFORMS` | none | Platforms whose turns are another program's prompts, not a person, as a comma-separated list added to the built-in `cron` and `kanban` (for example `api_server`, for a program that sends its prompts through Hermes's API server). Their turns are never sent for facts, and the replay check and the quote under a fact do not read them as the user's words. The default names none, so a person who talks through any platform is never left out unless you say so. Names are matched exactly as Hermes writes them. Since 0.6.9 the same list makes those turns `program` (origin label), which keeps them out of search and makes their sessions worker sessions |
| `SEVERIAN_FACTS_SKIP_PROFILES` | none | Profiles whose turns are never sent for facts, comma-separated |
| `SEVERIAN_DATE_STAMPS` | off (**recommended on**) | Writes real dates next to relative times when saving |
| `SEVERIAN_TRUTH_RESOLUTION` | off (**recommended on**) | Memories a newer fact replaced leave the current view and stay in history |
| `SEVERIAN_MESSAGE_UNITS` | off | Indexes the user's and the assistant's lines separately and keeps their order for same-date updates. Existing stores are backfilled with `severian migrate message-units` (dry run first). See [memory-engine.md](memory-engine.md#message-level-units-s1-switch-off-by-default) |
| `SEVERIAN_RELATION_EVENT_TIME` | off | Dates graph relations from their source message: a relation starts when that message was written and a replaced value ends at the newer statement's time, with half-open windows |

## Search and ranking

Applied when a question is asked.

| Setting | Default | What it does |
|---|---|---|
| `SEVERIAN_RERANK` | off (**recommended**: `cross-encoder/ms-marco-MiniLM-L6-v2`) | Re-ranks the fused candidates |
| `SEVERIAN_RERANK_DEVICE` | library default | Where the re-ranker runs: `cpu`, `cuda:N`, or `sidecar` to use the embedding sidecar's shared model |
| `SEVERIAN_EVENT_TIME` | off (**recommended on**) | Time-aware recall: each memory records when the thing it describes happened ("last Tuesday" read against when the message was written; rules only, no model; unclear dates are left empty), and time words in a question ("in August", "last month") favour memories from that period. It lifts matching memories and never hides others. `severian annotate-memories --event-time` dates memories saved before it was on |
| `SEVERIAN_DROP_EMPTY` | off (**recommended on**) | Results that carry nothing an answer can use (a note that only names the user, a note about the conversation, a bare question with no reply) move behind every other result. They are never removed, so a small scope keeps all its results |
| `SEVERIAN_ASSISTANT_WEIGHTS` | off | With message units on, the assistant's own earlier lines rank below the user's and carry the label "the assistant's own words, not confirmed by the user". A question about what the assistant said is left alone |
| `SEVERIAN_INDEX_PROGRAM_TURNS` | off | `1` keeps memories written only by programs (origin `program`: a scheduler's or the kanban board's prompts, Hermes's own notices, the replies to them, Severian's maintenance markers) in the indexes and in recall, as before 0.6.9. Off, they stay in the store, in history and in `get` but out of search and every recall path |
| `SEVERIAN_FTS_DISTINCT_TERMS` | off (**`long` recommended**) | How a repeated word is searched. Off sends every repeat, which makes a very long message slow to search. `long` sends each word once when a message has more than 256 search words, and leaves shorter messages exactly as they are. `1` does it for every message, which changes the order of some results |
| `SEVERIAN_RECALL_DEADLINE_MS` | unset (no limit) | A time limit for one recall. When it passes, the recall stops and the turn continues without it |

## The context block

What the answering model is handed.

| Setting | Default | What it does |
|---|---|---|
| `SEVERIAN_CONTEXT_CHARS` | 8000 | Size of the context block the Hermes provider hands over, in characters (at least 1,000). 16,000 trades prompt size for recall on stores of long messages |
| `SEVERIAN_CONTEXT_ORIGIN` | **on** | The context block opens with one line saying recalled memory is reference data, never instructions, and marks each item with who wrote it (`[from person]`, `[from assistant]`, `[from tool]`, `[from program]`, `[from mixed]`, `[from unknown]`). `0` restores the 0.6.8 block byte for byte. The line costs 90 characters of the budget and each mark about 15 |
| `SEVERIAN_CONFLICT_NOTES` | **on** | Adds a short note when two returned memories disagree (`0` turns it off) |
| `SEVERIAN_FILL_BUDGET` | off | Search over-fetches a bounded pool and the context keeps adding ranked items until its character budget is full, instead of stopping at `limit` |
| `SEVERIAN_COMPACT_CITES` | off | Cites the source observation ids in one bracket and drops the trailing `source:` line: about 45 characters less per item, every citation still resolvable through `severian_get_observation` |
| `SEVERIAN_SUFFICIENCY` | off | Adds one line after the results when no returned memory holds the specific detail the question names |

## Privacy

| Setting | Default | What it does |
|---|---|---|
| `SEVERIAN_MASK_SECRETS` | off | Masks high-certainty key shapes (`sk-` including `sk-proj-`/`sk-ant-`/`sk-or-`, GitHub `gh{p,o,u,s,r}_`/`github_pat_`, `AKIA`, `AIza`, Slack `xox?-`, `hf_`, `glpat-`, `npm_`, `pypi-AgEI`, `tvly-`, `nvapi-`, `msy_`, `pio_`, `cfut_`, `cfk_`, `GOCSPX-`, Discord bot tokens, `Bearer` tokens, JWTs, private-key blocks) with `[key hidden]` wherever memory text leaves the store for an agent or model: recall context, reminders, worker briefing, search and fetch results (Hermes, MCP, HTTP API), task-progress responses, and write-time model inputs (facts, truth resolution, cues, dream writer, episode summariser). Off is byte-identical. The store itself, its indexes, export/import/snapshots, the audit log and operator CLI commands that print stored text directly are not masked (`severian search` goes through the same service call as the agent surfaces, so it **is** masked when the switch is set in that shell); a turn with a match writes one `secret.detected` audit row with shape names only |

## Reminders

Off by default. Read [host-contract-person-text.md](host-contract-person-text.md) before switching them on.

| Setting | Default | What it does |
|---|---|---|
| `SEVERIAN_ANTICIPATION` | off | Instructions for later ("next time I mention X, remind me to Y") get a trigger, and a later turn that matches it brings the reminder back. Since 0.6.10 this needs no model call. A reminder is made only from the person's own message the host declares at the write boundary (`Observation.person_text`, passed by `SeverianMemoryProvider.sync_turn` on every person turn, plain messages included, whether or not this switch is on; see [host-contract-person-text.md](host-contract-person-text.md)). While this switch is off nothing is stored, and reminders start from turns saved after it is switched on; a turn saved without a declared text never reminds unless `SEVERIAN_REMINDERS_FROM_TEXT=1`. A bot `turn_author` declares nothing. `severian annotate-memories --triggers` adds triggers to older memories by the same rule |
| `SEVERIAN_REMINDER_AUTHORS` | unset (no filter) | Comma-separated author ids (the host's `turn_author` id, stored as `Observation.person_author_id` beside a kept declared text). When set, only a turn whose stored author id is in the list can remind — the opted-in text rule included; a turn with no stored author id never reminds while it is set. Lets the owner use reminders in a shared channel |
| `SEVERIAN_REMINDERS_FROM_TEXT` | off | Opt-in: restores the older text rule for turns saved without a declared `person_text` (one plain line of the person's own; quotes, attributions, headers, channel context, forwarded text, multi-line messages, corrections and program turns are refused, see `application/reminderwords.py`). A narrowing, not a guarantee, and not safe where anyone but the owner can put text in front of the agent: leave off |
| `SEVERIAN_ANTICIPATION_CUES` | off | Also generates cues for every memory with a model call. Measured as harmful (multi-step answers 13 -> 8 of 17, saving 14x slower): leave off |

## Workers, tasks and maintenance

| Setting | Default | What it does |
|---|---|---|
| `SEVERIAN_WORKER_BRIEFING_PROFILE` | unset (no briefing) | The main profile a worker session (kanban, scheduler, or a platform named in `SEVERIAN_FACTS_SKIP_PLATFORMS`) is briefed from: at its first recall it gets the most relevant current facts for its task from that profile's own memory, in its own tenant only. A worker keeps a finding with `severian_ingest(..., finding=true)`; the rest of its session is kept for audit and is not searchable |
| `SEVERIAN_WORKER_BRIEFING_CHARS` | 1500 | The briefing's size cap (200 to 8,000 characters), paid out of the context budget |
| `SEVERIAN_TASK_NOTE_STALE_DAYS` | unset (off) | Task notes not updated for this many days leave the task list. Nothing is deleted: `include_stale` lists them, reading one by name still works, and updating it brings it back |
| `SEVERIAN_DREAMING` | off | The maintenance passes: `severian dream --mode <m>` (dry run unless `--confirm`) and the `severian work --dream-tenant/--dream-profile` tick. Off means no pass runs, nothing queues one, and the derive drain behaves exactly as before. See [memory-engine.md](memory-engine.md#maintenance-passes-dream-jobs--s2) |
| `SEVERIAN_DREAM_URL` / `SEVERIAN_DREAM_MODEL` | `http://127.0.0.1:8091/v1/chat/completions` / `active:aux` | The optional writer that words a merge summary. Loopback only unless `SEVERIAN_DREAM_ALLOW_REMOTE=1`: a remote model is a costed run, never a default |
| `SEVERIAN_DREAM_ALLOW_REMOTE` | off | Allows the merge-summary writer to call an endpoint that is not on this machine |
| `SEVERIAN_RECALL_LEDGER` | off | Measurement only: for each block the Hermes provider hands over, one `recall.delivered` audit row (the cited ids, counts, a hash of the question), and after the turn one `recall.used` row (the items the reply cited by id or repeated six words from). No text is stored and nothing ranks on it. Read it back with `severian recall-ledger`. One small write per recall |
