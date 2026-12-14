# MnemoCore v6.1 Stabilization — Review Findings (Spec)

**Date:** 2026-12-14
**Branch reviewed:** `hardening/security-quality-perf-audit`
**Method:** five parallel area reviews (storage, integrity/security, memory features, hybrid retrieval, MCP/API/CLI) plus a lead review; every finding below marked *verified* was re-checked against the code.

## Verdict

The core is sound. Scope isolation is enforced in SQL and backed by triggers, write paths are atomic, and the suite is large (1052 passing). The problem is that the published claims run ahead of the proven guarantees. Scaling under mixed read/write load is also weaker than the docs imply. Stabilization means making every security and integrity claim true, or narrowing it, before adding features.

## Already fixed (commit 567b2ed, with regression tests)

- **F0.1:** quadratic ReDoS in the snake_case regex (`graph_builder._SNAKE_CASE_RE`, `planner._TECH_IDENT_RE`). The hybrid query is now capped at `MAX_QUERY_LENGTH = 100_000` in `RetrievalRequest` and `plan_retrieval`.
- **F0.2:** the keyed audit chain broke after quarantine, restore and `remember_derived`, because `hmac_key` was not threaded through `provenance.py`.
- **F0.3:** FTS deletes did a full virtual-table scan. They now use a deterministic rowid via `agent_memory/fts_rows.py`, with a fallback for legacy rows.

## Phase 1 — make the integrity and security claims true (verified findings)

- **F1.1 — commitments are never verified.** *Done (c185239).* `verify_salted_commitment` has no caller.
  - Edits to `memories.content` or `memories.metadata_json` go undetected, including edits to `provenance.source_trust` and `attested`.
  - *Requirement:* recompute each row's commitment from its stored salt and compare. Bind the commitment to its minting journal entry, so a forged commitment row is caught by the (keyed) chain. Expose this through the store, the client and `mnemocore-v3 verify`.
- **F1.2 — `supersede` launders trust.** *Done (3abc69f).* The replacement inherits the source's `source_trust` and `attested` (`sqlite_writes._derive_supersede_provenance`), even though its content is new and caller-supplied.
  - *Requirement:* replacement trust must equal what a plain `remember` gets (`EXTERNAL_UNTRUSTED`), with `attested=False`.
  - `derived_from=(source.id,)` and the source caveats are still carried.
- **F1.3 — unsigned bundle import is too permissive.** *Done (9344363).*
  - (a) `memory_lifecycle.known_from` is taken from the bundle's `created_at`, so knowledge time can be backdated. *Requirement:* use the import time.
  - (b) An unsigned bundle can overwrite an existing non-read-only, un-owned block. That is persistent prompt injection, because blocks are rendered as trusted frames. *Requirement:* never overwrite an existing block from an unsigned bundle unless the caller passes `overwrite_blocks=True`. Report skipped blocks.
  - (c) A bundle record with 64 caveats overflows when `imported-untrusted` is appended, and raises `ValidationError` instead of `BundleError`. *Requirement:* raise `BundleError` with a clear message.
  - (d) `AgentMemory.import_bundle`'s SQLite fallback path calls `portable.import_bundle` without `journal_hmac_key`. *Requirement:* pass the store's key.
- **F1.4 — `erase()` ignores derived memories.** *Done (6346bf8).*
  - `erasure._component` follows only `supersedes` edges, so `remember_derived` summaries of erased content survive, and their `derived_from` relation rows are deleted.
  - *Requirement:* follow `derived_from` edges downstream (from source to derived, transitively). Without `cascade=True`, refuse to erase when derived dependents exist.
- **F1.5 — MCP `model_id` spoofing.** *Done (b874d74).*
  - `memory_record_outcome` accepts any caller `model_id` when the server is not pinned with `--model`.
  - *Requirement:* a supplied `model_id` must equal the session model (pinned, or `clientInfo.name` from `initialize`). Otherwise reject it.
- **F1.6 — the packer is not order-invariant as claimed.** *Withdrawn — false positive: the original last-item filter permanently drops redundant candidates, so it is equivalent to checking every selected item (verified in Task 6; regression tests added).*
  - ~~`context_packer.pack_context` checks redundancy only against the *last* selected item, and permanently drops candidates.~~ (withdrawn)
  - ~~*Requirement:* check redundancy against every selected item.~~ (not required: already equivalent)
- **F1.7 — the docs contradict the code.** *Done (326144a).*
  - `max_entity_df_ratio`: the docs say 0.15 and `min(500, …)`; the code uses 0.5 with no cap.
  - The runtime prefilter default is 1500, not 1000.
  - The RRF boost formula: the docs say `1/(k + rank/divisor)`; the code uses `divisor/(k + rank)`.
  - The FTS fallback is not "identical" to FTS5 (IDF, stopwords, diacritics).
  - SECURITY.md and FORGETTING.md must describe the commitment verification, the supersede trust rule, the unsigned-bundle rules and the derived cascade.

## Phase 2 — performance under mixed load (verified, separate plan)

- Every store operation, reads included, takes an `asyncio.Lock` plus a cross-process file lock. On POSIX the file lock has no timeout.
- `PRAGMA wal_checkpoint(TRUNCATE)` runs after every write.
- `HybridMemoryRuntime` re-infers associative edges on every filtered query and after every write.
- FTS rebuilds, HDV encoding and embedding all run on the event loop.
- `UtilityLedger` has N+1 queries on the hot path (`scores_for_scope`) and per-memory observation scans.
- `sleep.run_sleep_cycle`'s `add_one` probe is unbounded.
- `memory_stats` and `memory_compile_cache_context` in MCP are O(N) with no cap.

## Phase 3 — consolidation (separate plan)

- **One write path:** `_remember_many` duplicates `_remember_on_conn` and has drifted from it (no idempotency, no time fields).
- **MCP handler registry:** four hand-synced tool registries plus a ~400-line `if name ==` chain in `v3_stdio.py`.
- **Duplicated clients:** the sync/async client and runtime pairs are duplicated (`client.py`, `runtime.py`).
- **Repo hygiene:**
  - v2 leftovers in `scripts/` (Qdrant, Redis, RLM).
  - `docker-publish.yml` exists without a Dockerfile.
  - CI mypy runs with `--no-strict-optional`, even though strict already passes.
- **Lower-severity correctness items:**
  - Idempotency replay does not check that the payload matches.
  - "Today" and "this week" are computed in UTC.
  - Kind filtering starves the FTS arm.
  - FTS5 scores are non-monotonic.
  - The `review.next_batch` race.
  - `sleep` retires a memory globally when a single model is harmed.
  - Metadata floats above about 9e12 break export.
