# Severian operator runbook — v0.1.0

Severian is a standalone, proprietary, local-first memory platform. It
stores observations canonically, derives memories, and serves scoped
lexical + vector retrieval. This runbook covers installation, operation,
backup/restore, the PostgreSQL/pgvector backend, and the security
posture for operators.

---

## 1. Installation

### 1.1 From the repository (development / self-host)

```bash
git clone <your-severian-remote> /srv/severian
cd /srv/severian
uv sync                       # installs deps into .venv
uv run severian --help        # verify the console script
```

Requires Python >= 3.11 and `uv` (or `pip install .` after
`pip install -e .`).

### 1.2 Installed binary

The package exposes a console script:

```bash
uv tool install /srv/severian   # or: pipx install /srv/severian
severian --help
```

Commands: `ingest`, `search`, `work`, `export`, `import`.

### 1.3 Layout

The SQLite deployment uses three files (canonical store, FTS index,
vector index). The Postgres deployment uses one database for the
canonical store + one table for vectors (see section 4).

---

## 2. Day-to-day operation

### 2.1 Start the API server

```bash
cd /srv/severian
uv run python scripts/serve_dev.py \
  --host 127.0.0.1 --port 8000 \
  --storage /srv/severian/data/severian.db
```

The dev launcher also starts a derivation worker thread that drains
pending derive jobs every 0.2s, so observations automatically promote
to memories and become searchable.

To expose on a network interface (non-loopback), you MUST provide an
auth file with API keys:

```bash
uv run python scripts/serve_dev.py \
  --host 0.0.0.0 --port 8000 \
  --storage /srv/severian/data/severian.db \
  --auth-file /srv/severian/data/auth.db
```

The launcher refuses to start on a non-loopback host without
`--auth-file` (SEC-01 non-loopback guard).

Health checks:

```bash
curl http://127.0.0.1:8000/healthz   # liveness
curl http://127.0.0.1:8000/readyz     # readiness (repository + projections)
```

### 2.2 Ingest an observation

```bash
severian ingest \
  --database data/severian.db --fts data/fts.db --vectors data/vectors.db \
  --tenant acme --profile alice --collection main \
  --agent cli --session ses-1 \
  --content "Alice signed the Acme contract" \
  --source '{"uri": "note://contract-1"}'
```

The five scope dimensions (`tenant`, `profile`, `collection`, `agent`,
`session`) are **mandatory** on every command and request. There is no
implicit scope.

### 2.3 Promote / drain derivation jobs

```bash
severian work --database data/severian.db --fts data/fts.db --vectors data/vectors.db
```

Processes all pending derive jobs and rebuilds projections for touched
scopes. In production run this as a loop (the API dev launcher does this
automatically; a systemd unit example is in section 6).

### 2.4 Search

```bash
severian search \
  --database data/severian.db --fts data/fts.db --vectors data/vectors.db \
  --tenant acme --profile alice --collection main --agent cli --session ses-1 \
  --query "contract"
```

Emit JSON hits with lexical/vector/fused scores and scope.

### 2.5 Maintenance passes (dream jobs) — `SEVERIAN_DREAMING`

Off by default. Two entry points, both refused while the switch is off (the message names it).

**One pass over one scope, dry run first:**

```bash
export SEVERIAN_DREAMING=1
severian dream \
  --database data/severian.db --fts data/fts.db --vectors data/vectors.db \
  --tenant acme --profile alice --collection main --agent cli --session ses-1 \
  --mode consolidate          # prints the plan, writes nothing, calls no model
severian dream ... --mode consolidate --confirm    # carries it out
```

Modes: `consolidate` (supersede older duplicate heads, one merge summary per group),
`curate` (score, propose, write the review marker and its report), `retention` (report candidates
for a policy), `retention-archive` (opt-in: archive them; the plan is written to audit first),
`contradictions` (report only), `replay` (report memories their source turns or later turns do not
back: `orphaned`, `unsupported`, `assistant_said`, `outdated`; changes nothing). `--policy '{"max_age_days": 365}'` applies to the retention modes.

**The worker tick** queues `consolidate`, `curate`, `contradictions` and `replay` for every active scope of
one profile and then runs them:

```bash
severian work --database data/severian.db --fts data/fts.db --vectors data/vectors.db \
  --dream-tenant acme --dream-profile alice
```

It cannot queue the same (scope, mode) twice, so running it on a timer is safe; it does not queue
retention. Nothing in this release creates or enables a cron entry — schedule the tick yourself if
you want one.

**Cost.** The pass is deterministic. The only model call is the optional writer that words a merge
summary (`SEVERIAN_DREAM_URL`, loopback by default; a non-loopback URL needs
`SEVERIAN_DREAM_ALLOW_REMOTE=1`). It batches eight groups per call, retries once, falls back to the
deterministic text, and stops calling the model once about 10% of its batches have failed.

**What a pass will never do:** delete anything, resolve a contradiction (it reports), archive
without the plan row that precedes it, or bring back erased/purged/corrected content. Its own
markers (`retention_archive`, `curation_review`, `consolidated`) are never searchable.

---

### 2.5 Backfill message units (S1, opt-in)

`SEVERIAN_MESSAGE_UNITS=1` makes new turns searchable as separate user and
assistant units. Existing stores need a one-time additive backfill:

```bash
severian migrate message-units \
  --database "$SEVERIAN_DB" --fts "$SEVERIAN_FTS" --vectors "$SEVERIAN_VEC" \
  --tenant t --profile p --collection c --agent a --session s
```

It is a dry run by default and prints planned/present units and drift. Add
`--confirm` to take a SQLite backup through the backup API, run
`PRAGMA integrity_check`, rehearse on a copy, apply, and rebuild the scope's
projection. Running it twice is safe; the second apply writes zero units. Old
stores continue to read unchanged until this command is run. It does not run
on PostgreSQL; use the SQLite store's migration path.

### 2.6 Search after migration

Search is unchanged with the switch off. With it on, search prefers the
message units for a turn over the turn's generic derived memory and keeps
`user_fact` memories; context renders same-date units in message order and
marks later occurrences. Unit creation is ordinary memory creation, so purge
and erase cover it.

## 3. Backup and restore

### 3.1 Portable snapshot (recommended for app-level backup)

```bash
severian export \
  --database data/severian.db --fts data/fts.db --vectors data/vectors.db \
  --output /backups/severian-$(date +%F).json
```

The snapshot is a checksummed `severian-v1` JSON document. It is
backend-portable: export from SQLite, import into PostgreSQL and vice
versa.

> **Integrity, not authenticity:** the snapshot checksum verifies that
> the file was not accidentally corrupted or tampered with after
> creation. It does NOT prove who created it or that it came from a
> trusted source. For trusted snapshots (authenticity + tamper-proofing)
> encrypt/MAC the file at rest and keep the key outside the snapshot.

Restore into a fresh store:

```bash
severian import \
  --database data/restored.db --fts data/restored-fts.db --vectors data/restored-vectors.db \
  --input /backups/severian-$(date +%F).json
```

Import validates format, schema version, record shape, checksum, and
scoped-identity conflicts before writing. By default it rebuilds
projections for imported scopes so the restored store is immediately
searchable. Pass `--no-rebuild` to restore canonical records only.

Tampered/corrupt snapshots are rejected (checksum mismatch aborts the
import).

### 3.2 Physical backup (SQLite)

Copy the database file while no writer is active (or use the SQLite
backup API / `sqlite3 .backup`):

```bash
sqlite3 data/severian.db ".backup /backups/severian.db.bak"
```

### 3.3 Physical backup (PostgreSQL)

Use `pg_dump` / WAL archiving at the server level. The app-level
`export` snapshot is the portable, checksum-verified backup; physical
backup covers the full server state.

---

## 4. PostgreSQL / pgvector backend

### 4.1 Run the server

```bash
docker run -d --name severian-pg \
  -e POSTGRES_USER=severian -e POSTGRES_PASSWORD=<redacted> \
  -e POSTGRES_DB=severian \
  -p 127.0.0.1:5432:5432 \
  pgvector/pgvector:pg16
```

### 4.2 DSN

```
SEVERIAN_PG_DSN=postgresql://severian:<redacted>@127.0.0.1:5432/severian
```

`postgresql://` is auto-normalised to `postgresql+psycopg://` (psycopg3).
The `PostgreSQLBackend` and `PGVectorIndex` both call `initialize()`
(`CREATE EXTENSION IF NOT EXISTS vector`, tables, indexes) — idempotent.

### 4.3 Same semantics as SQLite

The parametrized conformance suite (`tests/contract/test_backends_live.py`)
runs identical behaviour tests against both backends. Anything that
works on SQLite works on Postgres: scoped identity idempotency,
immutable observations + revision chains, durable jobs, outbox/audit,
checksummed export/import.

### 4.4 Run conformance (skips when DSN unset)

```bash
SEVERIAN_PG_DSN=postgresql://severian:<redacted>@127.0.0.1:5432/severian \
  uv run pytest tests/contract/ -q
```

---

## 5. Security posture (read before exposing)

Severian is designed **local-first**. The current posture:

- **Loopback binding only by default.** The API is served on 127.0.0.1
  by `serve_dev.py`. Binding to a non-loopback host requires
  `--auth-file`; the launcher refuses to start otherwise (SEC-01 guard).
- **API-key authentication (SEC-01, implemented).** When an auth file is
  configured, the HTTP API is fail-closed: every data endpoint requires a
  valid `Authorization: Bearer <key>` header. Keys are hashed at rest
  (SHA-256), scoped to a principal (tenant/profile), and revocable.
  Generate a key file with the auth store API or a small admin script.
  Without an auth file (loopback/dev mode), the API is open as before.
- **Shared-memory ACL policy (OPS-04).** The access-control boundary is
  the (tenant, profile) pair — the SECURITY-SENSITIVE dimensions. A
  principal's key binds tenant + profile; requests claiming a different
  tenant or profile are rejected 403. Within a tenant/profile,
  collection/agent/session dimensions are SHARED by design: agents and
  sessions of the same tenant/profile can read and write each other's
  memory (collaborative-scope model). There is no per-agent or
  per-session isolation between principals of the same tenant. Before
  public exposure, provision one tenant per untrusted party; do NOT put
  multiple untrusted parties in one tenant and rely on agent/session
  isolation — it does not exist.
- **MCP stdio binding (M3, fail closed).** `python -m severian.mcp` refuses
  to launch without a pinned tenant/profile from `--tenant-id`/`--profile-id`
  or `SEVERIAN_MCP_TENANT_ID`/`SEVERIAN_MCP_PROFILE_ID`, unless the operator
  explicitly passes `--trusted-single-tenant` for a trusted single-user host.
  The binding pins tenant/profile only; collection/agent/session remain chosen
  by the caller. Details and per-harness recipes:
  [integrations.md](integrations.md).
- **No rate limiting.** Acceptable for local-first; add before any
  network exposure.
- **No CORS middleware** (deliberate): browser clients must proxy
  through a server-side route (the dashboard does this).
- **Scope is the security boundary.** The five-dimensional scope is
  mandatory on every request; cross-scope reads return 404 / empty
  results and never leak existence. Blank scope dimensions are rejected
  at the schema and the storage layer.
- **Deletion semantics (OPS-02, implemented at the service layer; reversed for
  purge on owner direction 20/11/2026 — M1).** Observations and memories are
  immutable. Two deletion states exist, and they are different things:
  - **Erasure** (`erase_memory` / `erase_observation`) is tombstone-based: the
    service marks records superseded by a synthetic `[reason]` tombstone so they
    disappear from active reads and search, while history retains the record +
    tombstone for audit. This satisfies regulated "data stops being returned"
    deletion without compromising the immutable audit trail. **Erasure is not
    physical removal:** the text stays in the canonical row, in the export and in
    both histories. Erasing an observation is now ONE transaction (the tombstone,
    every derived memory's tombstone and the relation retractions), so a crash can
    never leave a derived memory active under an erased source, and the erasure
    releases the observation's dedupe identity so re-stating the same fact later
    is stored as new evidence instead of being silently swallowed.
  - **Purge** (`severian purge --observation <id>`) is the real removal, and it is
    an explicit operator action: dry run by default, `--confirm` to carry it out.
    It scrubs the observation's **whole revision chain** (root, corrections and the
    erasure tombstone), every memory derived from it (revisions and tombstones
    included), the relations that lose their last support, and the entity names
    nothing else supports. Every scrubbed text field becomes the fixed marker
    `[purged]`, `content_hash`/`raw_hash` are recomputed over that marker,
    `identity_key` is set to `NULL`, the payload metadata that could carry text is
    emptied (`source`, `attachments`, `cues`, `trigger`), and the record can never
    be an active head again. One append-only audit row per target id
    (`observation.purge`, `memory.purge`, `relation.purge`, `entity.purge`), with ids
    and counts and no content. Pending derivation for the chain is cancelled in the
    same transaction; a **running** derivation job for the chain refuses the purge
    (`ConflictError`) — stop the worker and retry. Task notes are **not** in the
    purge (they are working state, not canonical memory) and there is no flag for
    them.
  - **What a purge cannot do — say this to the user, do not round it up:**
    - copies outside the store are unreachable: `~/.hermes/backups/severian-*`,
      `~/backups/severian-*`, exported snapshot files, PostgreSQL base backups, or
      anything else copied elsewhere. `severian purge` never touches them;
    - on SQLite the CLI checkpoints and `VACUUM`s the canonical, FTS and vector files
      after the purge, which drops the freed pages from the files (their `-wal`/
      `-shm` sidecars are truncated with them);
    - on PostgreSQL the old row versions stay on disk as dead tuples until they are
      vacuumed. An ordinary `VACUUM` does not rewrite pages in place; only
      `VACUUM FULL` rewrites the heap, and WAL archives may still hold old images.
      The CLI **prints** the operator command and does **not** run it:
      `psql "$SEVERIAN_PG_DSN" -c 'VACUUM (FULL, ANALYZE) records;'`.
    - therefore: never claim "physically purged everywhere". The honest claim is
      "removed from this store and its index files".
  - Purging is service + CLI only. There is **no MCP tool** for it: exposing a
    destructive operation to model-chosen callers is a separate decision under the
    MCP-parity rules.

- **Dead-letter inspection/recovery (OPS-07, implemented).** Jobs that
  exhaust their retry budget are marked `dead_letter`. Inspect them with
  `severian dead-letter --database … --fts … --vectors …` (emits JSON
  list) and recover one with `severian dead-letter --requeue <job-id>`
  (resets to pending with a fresh attempt budget; the next `severian
  work` pass retries it). This is the only supported recovery path for
  exhausted jobs — do not edit the database directly.

- **User-fact jobs and the facts model (0.6.3).** With `SEVERIAN_USER_FACTS`
  on, `severian work` checks the facts endpoint (`SEVERIAN_FACTS_URL`, or every
  member of `SEVERIAN_FACTS_URLS` when that ordered list is set: the pass runs when any
  member is up and waits only when all are down) once
  before the fact pass: `GET /health`, else `GET <base>/models`, 3 s
  (`SEVERIAN_FACTS_PROBE_TIMEOUT`; `SEVERIAN_FACTS_PROBE=0` skips the check).
  If it is down the pass claims nothing and spends no attempt; the summary
  shows `"facts_endpoint": "down"` and `facts_deferred` = jobs waiting. Alarm
  on a `down` that lasts, not on one pass. A server that goes away mid-pass
  (refused, timed out, 502/503/504) ends the pass the same way. Turns still
  unserved by a busy or absent model after 6 tries (~2 h 15 m) are
  dead-lettered, so the dead-letter count rises; unreadable replies stay
  `failed`.

- **A fact call the model cannot answer gets one last try with thinking off (0.6.6).** A thinking model's
  reasoning counts against the reply's token budget, so a long message could spend all of it and return no facts: an
  empty answer beside a full `reasoning_content`, which the job recorded as `reply cut off at max_tokens` (13 of the 37
  fact jobs that had failed for good by 2026-12-03). A reply cut off by thinking can also come back as prose once the retry
  gives it room. Now a message that is about to be given up (after the retry, and after any split has left it alone)
  gets one more call with `chat_template_kwargs: {"enable_thinking": false}` and the JSON-only reminder (a model that
  is not thinking answers in prose unless told to reply in JSON); every other call is made as before, so
  nothing that worked changes. A job that fails even then records `... even with thinking off`: the model did not
  manage it that time either. It is a last try, not a guarantee (the model's answer to it can depend on what the server
  had cached from the call before), so the same job can pass on a later run: requeue it to try again.
  `SEVERIAN_FACTS_THINKING=off` turns thinking off for every call (about 3 facts a turn against about 1 on 50 ordinary
  turns, so it changes what is stored: an opt-in); `=on` never turns it off. An endpoint whose 400/422 names the
  field is not sent it again; the worker log says so once, naming the switch that stops the notice. Any other 400/422
  on the last try (a prompt too long for the model's context, an empty body) fails that message only and is not
  remembered, so the next message tries again. A server fault is never rescued: thinking has nothing to do with it.
  But if the last try itself meets a server fault (a 5xx, 409 or 429, a timeout or a refused connection), the job is
  requeued like any other server fault, up to 6 attempts and then dead-lettered with that fault as its reason, instead
  of failing for good on its reply problem; a fault that says the server is away (502, 503, 504, a refused connection
  or a timeout) also ends the pass. The tests that pin this are
  `test_a_server_fault_during_the_rescue_is_a_server_fault_and_not_a_refusal` and
  `test_a_server_fault_on_the_last_try_requeues_a_message_that_failed_on_a_reply_problem`.
  A message that is lost now logs three warnings instead of two (the last try is one more call), each quoting the
  start of the model's reply (up to 300 characters), so a log search or an alert that counts the fact-failure warnings
  per lost message will now see three.

- **Hermes's own messages are not the user's words (0.6.6).** `user_text` now returns `None` for background-process
  and delegation notices, kanban updates, goal and judge nudges, heartbeats, scheduler output and any turn ending in the
  gateway's "INTERNAL NOTIFICATION — generated by the Hermes gateway, not written by a human user" line, and returns only what follows `[New message]`
  when a Discord reply carries channel context. The fact job for such a turn completes with no facts and no model call.
  The match is anchored at the start of the turn: a person talking about a notice mid-message is still the user, but a
  message the person opens with a notice's exact wording (a pasted `Cronjob Response: ...`, or a hand-typed
  `[Replying to ...]` that is not the gateway's own quoted form) is skipped whole and saves no facts.
  Read-only check on a copy of the store (2026-12-03): 1,703 of 5,675 turns removed (30%), 13 trimmed, 0 notice-shaped
  turns left. Facts already stored from these turns are not changed. The replay check (`dream --mode replay`) now lists
  the ones that carry a checkable detail as `assistant_said` (134 in that copy, 0 before); it changes none of them and
  nothing alerts on it. Removing them is a separate, deliberate step.

- **A program's prompts can be left out of the facts (0.6.6).** `SEVERIAN_FACTS_SKIP_PLATFORMS` is a
  comma-separated list of platform names added to the built-in `cron` and `kanban`, for a program that sends its own
  prompts through Hermes (its API server, for example). It is unset by default, and unset nothing changes. A listed
  platform's turns are never sent for facts (the fact job completes with none and no model call), and the replay check
  and the quote under a fact read them the same way, so set it wherever both the worker and the dream pass get their
  environment. Read-only checks on copies of the store (2026-12-03, repeated on 2026-12-04 with the same counts): the
  144 turns that came through the API server were all such prompts, all written in one run on 2026-10-23, and 247
  stored facts cite them (on the second copy 161 still active, none also citing a person's turn). Facts already stored
  are not changed. To list the ones the replay check can see, run `severian dream --mode replay` with the setting in
  its environment: without `--confirm` it is a dry run that changes nothing. It only looks at active facts that carry
  a checkable detail (a name, place or number): on the second copy that was 83 of the 161 active ones, and the other 78
  and the 86 no longer active do not show up. Removing them is a separate, deliberate step. While the setting is on, a
  person's turns on a listed platform are left out too.

- **Bulk requeue (0.6.3).** `severian jobs requeue --database … --fts …
  --vectors … --kind extract_facts --transient` prints which `failed` jobs
  would go back (a dry run; nothing changes). Add `--confirm` to requeue
  them: pending, fresh attempt budget, one `job.requeue` audit row each (no
  content). `--status dead_letter` does the same for dead-lettered jobs of
  that kind. Back the store up first, and run it once the model is serving
  again. This replaces hand-written SQL resets.

- **One health report: `severian doctor`.** Read-only and one command:

  ```bash
  severian doctor --database … --fts … --vectors … [--socket /run/severian/embed.sock]
  ```

  It prints JSON: the versions of every part it can see; the embedding sidecar's own description of itself (model,
  device, GPU memory held, requests per caller) when a socket is given or `SEVERIAN_EMBED_SOCKET` is set; waiting
  jobs and the oldest one, dead letters and stuck leases; whether the keyword and vector indexes match the store; and
  the store's own consistency. Every check ends as `ok`, `warn`, `fault` or `not_run`. A check that could not run (no
  sidecar configured, a store file missing, an older sidecar that cannot describe itself) is `not_run` or a
  warning, never a fault. Exit code 1 only when a fault is found. A sidecar running with
  `SEVERIAN_SIDECAR_MAX_TOKENS` set is a `warn` that says an index and a query must agree on the bound: the
  store's fingerprint does not record it, so changing it needs a re-index decision. It changes nothing in the
  store. A store that nothing has open (no `-wal`/`-shm` files) is read through a private copy that is deleted
  before the command returns (each store check's `data.read` says which happened), so the read leaves the store's
  folder exactly as it was. Recall timings join this report when the recall-speed work merges.

- **Vector coverage: check it, and repair it safely (0.6.4).** Search uses words
  and vectors together; a memory with no vector is found by words only, and
  nothing errors. Check coverage with the read-only audit:

  ```bash
  severian audit --database … --fts … --vectors … | jq '.vector_coverage'
  ```

  `coverage` is the share of active memories that have a vector; any scope
  under 99% is listed in `low_scopes` and raises a `low_vector_coverage`
  finding. `severian work` also prints `outbox_failed`: index events that
  failed 5 passes in a row and are parked (never marked done). Any non-zero
  value is an alarm. See them with `severian outbox`, fix the cause (usually
  the embedding sidecar), then `severian outbox --requeue`.

  To repair, first count, then repair in place. The embedding must be named
  explicitly (`SEVERIAN_EMBEDDING`, plus `SEVERIAN_EMBED_SOCKET` for the
  sidecar):

  ```bash
  severian rebuild-vectors --database … --fts … --vectors … --all-scopes --dry-run
  severian rebuild-vectors --database … --fts … --vectors … --all-scopes
  ```

  The dry run opens the vector file read-only and prints `missing`, `stale`,
  `orphans`, `to_encode`, `to_encode_chars` and `long_texts`. The repair
  writes into the same file in chunks (`--chunk`, default 256), one
  transaction each. Bots and the drain can keep running and see the rows as
  they land. Progress lines go to stderr. If the run is interrupted (for
  example the sidecar restarts), the finished chunks stay; run the same
  command again to continue. The result shows `coverage_after` and `verified`.
  It exits 1 with status `partial` and lists the ids if the embedding refused
  a memory. On a GPU sidecar, plan about 15-20 minutes for ~31k memories. Run
  heavy embedding on a throwaway sidecar on a GPU that is not reserved.

  `--swap` (also chosen by itself when the index is in an old format or
  another embedding space) builds a new file and swaps it in. Processes that
  have the old file open keep writing to it, so stop or restart every store
  opener (gateways, drain, MCP) before a swap and start them after it.

- **Search-index rows left behind by a replaced memory: remove them (0.6.7).**
  Until 0.6.7 a nightly merge, a retention archive or an erase replaced a
  memory in the store without telling the search indexes, so the replaced copy
  kept turning up in search beside its survivor. From 0.6.7 the replacing write
  tells the indexes in the same transaction, and search skips any replaced
  memory whatever an index still holds, so nothing new is left behind and old
  leftovers stop showing at once. To remove the leftovers themselves:

  ```bash
  severian audit        --database … --fts … --vectors … | jq '.findings_by_kind'   # orphan_* kinds
  severian prune-index  --database … --fts … --vectors …                          # dry run: counts only
  severian prune-index  --database … --fts … --vectors … --apply
  ```

  The dry run reads the files read-only and changes not one byte. `--apply`
  deletes index rows only (never anything in the store), looks each memory up
  again first so a row whose memory is active again is kept, and exits 1 if any
  orphan row is left. Back the two index files up first (copy them while the
  bots are quiet). The deleted rows are derived data: `rebuild-vectors` or the
  worker recreates the row of any memory that is still active.

  Order of a rollout: move the worker and the nightly dream job to 0.6.7 first,
  then the bots. A worker still on an older version acknowledges the new
  `memory.superseded` event without acting on it.

- **Label who wrote existing rows, then clear their index rows (0.6.9).**
  From 0.6.9 every new observation and memory records who wrote it (`origin`),
  and memories written only by programs stay out of search. Rows saved before
  0.6.9 have no label and stay searchable until they are labelled. Upgrade
  everything that writes first (bots, worker, dream job), then, with a fresh
  backup of the store and both index files:

  ```bash
  severian label-origins --storage <folder> [--dsn …]              # dry run: what each row would get
  severian label-origins --storage <folder> --apply                # labels; never relabels; one audit row per scope
  severian audit        --database … --fts … --vectors …           # program memories' rows show as orphans
  severian prune-index  --database … --fts … --vectors … --apply   # removes them
  ```

  Only turns the Hermes provider wrote are judged; imported history stays
  `unknown` (0.6.10 judges it too: see below). To undo the hiding, set `SEVERIAN_INDEX_PROGRAM_TURNS=1` for every
  process that opens the store, restart them, and run `severian audit --repair`
  (it writes back the index rows the audit then reports missing); the labels
  stay as a record.

- **Correct a tool's sessions and date older memories (0.6.10).** A session
  Hermes runs for a tool (`hermes chat --source tool`) is saved as `program`
  from 0.6.10. Turns saved earlier were labelled `person`; correct them from
  evidence, with a fresh backup first:

  ```bash
  # tenant<TAB>profile<TAB>session id, one line per tool session (for Hermes: sessions with source "tool")
  severian label-origins --storage <folder> --program-sessions sessions.txt                               # dry run: counts
  severian label-origins --storage <folder> --program-sessions sessions.txt --apply --record run.ids      # corrects; names each step first
  severian audit        --database … --fts … --vectors …                                                   # then prune-index --apply, as above
  severian annotate-memories --storage <folder> --event-time [--triggers] [--apply]                       # fills empty dates only
  ```

  The same run also labels imported history that is still `unknown`. A `person`
  turn changes only when its session is listed for that exact tenant and profile,
  and a memory someone revised is never changed. Every change is recorded row by
  row. To undo: `severian label-origins --storage <folder> --revert-record run.ids
  --apply` puts back every correction the record names, even after an
  interrupted run; `--revert <audit id>` undoes one step. A row changed again
  since is left alone.

## 6. systemd unit example (API + worker)

```ini
# /etc/systemd/system/severian.service
[Unit]
Description=Severian memory platform
After=network.target

[Service]
WorkingDirectory=/srv/severian
ExecStart=/srv/severian/.venv/bin/python scripts/serve_dev.py --host 127.0.0.1 --port 8000 --storage /srv/severian/data/severian.db
Restart=on-failure
User=severian
# The dev launcher runs the derivation worker thread in-process.

[Install]
WantedBy=multi-user.target
```

## 7. Verification checklist

After a fresh install:

1. `severian --help` lists all five commands.
2. `python scripts/serve_dev.py ...` → `/healthz` and `/readyz` return
   `"ready": true`.
3. Ingest → `work` → search returns the observation as a hit.
4. `export` → `import` into a fresh store → search returns the same hit
   (restored store is searchable).
5. Tamper with a snapshot → `import` aborts with a checksum error.
6. With `SEVERIAN_PG_DSN` set: `pytest tests/contract/ -q` passes for
   both backends.
