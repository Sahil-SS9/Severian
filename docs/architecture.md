# Architecture

Severian is a standalone memory platform. It owns the records, the search indexes, retrieval, export, deletion and
recovery. Hermes, MCP, HTTP, the SDK and the CLI are surfaces on top of the same service.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/architecture-dark.svg">
  <img src="../assets/diagrams/architecture-light.svg" alt="Severian architecture: five surfaces, one memory service, a canonical store, rebuildable search indexes and a background worker." width="100%">
</picture>

## The life of a memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/lifecycle-dark.svg">
  <img src="../assets/diagrams/lifecycle-light.svg" alt="Save the turn, derive memories, keep it searchable; search inside one scope, keep what is current, hand over cited evidence." width="100%">
</picture>

**Saving**

1. `IngestionService` normalises the text, hashes the raw input and records who wrote it. The observation, its
   background jobs, a change event and an audit row are written in one transaction, so a turn is never half saved.
   Saving the same source twice changes nothing.
2. `DerivationWorker` (`severian work`) claims jobs under a lease and derives memories that cite the observation, plus
   entities and relations. A failed job is retried and then set aside for `severian jobs requeue`; it is never dropped.
   Short facts per turn are an opt-in second pass that calls a local model.
3. `ProjectionCoordinator` applies change events to the word index and the vector index. Only current memories are
   indexed, and `rebuild` recreates an index from the store.

**Answering**

4. `RetrievalService` runs word search (BM25) and vector search inside one exact scope and fuses their ranks
   (reciprocal rank fusion). Filters for kind and date apply before the result limit. An optional cross-encoder re-ranks
   the best candidates.
5. Superseded, erased and program-written memories are dropped, and facts a newer one closed leave the `now` view. The
   `history` and `changes` views and `as_of` bring them back.
6. `ContextAssembler` builds a block inside a character budget. Each item cites its source and says who wrote it, the
   block opens by stating that it is data and not instructions, and a note flags two memories that disagree.

## Code layers

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/layers-dark.svg">
  <img src="../assets/diagrams/layers-light.svg" alt="Adapters call the application layer, which uses the domain. Infrastructure implements the ports the application layer declares." width="100%">
</picture>

Dependencies point inward: the domain and application layers import no web framework, database driver or model SDK.
Every surface is wired by `severian.composition.build_bundle()`, so the CLI, MCP server, API and Hermes plugin behave the
same.

## What is stored

| Record | What it is |
|---|---|
| Collection | Policy and grouping inside a tenant and profile |
| Observation | The source text exactly as saved, with its hash, author label and metadata |
| Memory | Something derived from one or more observations: a fact, a message unit, a session summary |
| Entity, Relation | People, places and things, and how they connect, with optional validity dates |
| Task note | Where an agent left off on a task. Working state, never returned by search |
| Job | Background work, safe to repeat |
| Event | A change the indexes still have to apply |
| Audit event | Append-only record of what was changed, by which operation |

## Storage backends

SQLite is the default and needs no setup. PostgreSQL keeps the records in the server and the vectors in pgvector; word
search uses the same local FTS5 index on both. The two backends pass the same conformance suite. See
[postgresql-backend.md](postgresql-backend.md).

## Models are optional

The default embedding is a deterministic hash that needs no download, so everything works offline. Embeddings, fact
extraction, re-ranking and summary wording can each use a local model. A derivation gateway that would send text to a
cloud provider is refused unless the collection policy allows it.

## Design decisions

- **Truth is worked out when you ask.** The answer depends on the view and the date you ask for, so Severian does not
  store a separate trust label that could drift from it.
- **No review queue.** Contradictions are reported by `severian dream --mode contradictions` and noted in the context
  block; resolving them stays with `correct` and `forget`.
- **Erase and purge are different.** Erasing hides a record and leaves an auditable marker. Purging removes the text from
  the store and its indexes; backups and exports made earlier are yours to handle. See
  [memory-engine.md](memory-engine.md#erase-versus-purge-m1).
- **Maintenance runs when you say so.** `severian dream` merges duplicates, scores, applies retention and checks memories
  against their sources. It is off by default and is a dry run unless you add `--confirm`.

## Moving data

`severian export` writes a versioned, checksummed snapshot of the records, without the rebuildable indexes, and
`severian import` validates it before anything is activated. Snapshots move between SQLite and PostgreSQL.
