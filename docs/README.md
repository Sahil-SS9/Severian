# Documentation

**Guides**

| Document | What it covers |
|---|---|
| [architecture.md](architecture.md) | How the parts fit together, the life of a memory, and the design decisions |
| [memory-engine.md](memory-engine.md) | Derivation, message units, corrections, erase and purge, maintenance passes |
| [configuration.md](configuration.md) | Every setting, grouped by what it affects |
| [integrations.md](integrations.md) | MCP recipes for Claude Code, Codex, OpenCode and Claude Desktop |
| [operator-runbook.md](operator-runbook.md) | Installing, running, backing up and securing Severian |
| [postgresql-backend.md](postgresql-backend.md) | Running on PostgreSQL 16 with pgvector |

**Security and contracts**

| Document | What it covers |
|---|---|
| [threat-model.md](threat-model.md) | Security boundary, assumptions and mitigations |
| [host-contract-person-text.md](host-contract-person-text.md) | What a host passes as `person_text`, and what it must never include |

**Evidence and development**

| Document | What it covers |
|---|---|
| [benchmarks/](benchmarks/README.md) | Leaderboard results, method, data and evidence |
| [development/](development/) | The release quality gates and the working list of open items |
| [history/](history/) | Design plans and reviews from development, kept for the record |
