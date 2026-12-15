# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [7.0.2] - 2026-12-15

### Fixed
- **Official MCP Registry compatibility**: Added PyPI ownership marker (`mcp-name: io.github.RobinALG87/mnemocore-mcp`) to `README.md`, matched exact GitHub namespace casing (`io.github.RobinALG87/mnemocore-mcp`), and shortened `server.json` description to <=100 characters.

## [7.0.1] - 2026-12-15

### Changed

- **PyPI classifier graduated to Production/Stable.** Updated `Development Status :: 4 - Beta` to `Development Status :: 5 - Production/Stable` in `pyproject.toml`.
- **Glama MCP registry badge.** Added the live Glama MCP Server score badge to the top badge row in `README.md`.

## [7.0.0] - 2026-12-15

Consolidation release. Three retrieval changes were admitted under the roadmap's measured-gap exception (see `docs/ROADMAP.md`); every retrieval number below is an offline retrieval-only replay, not QA accuracy.

### Upgrading from 6.2.0

- Quarantine and restore conflicts raise `MemoryConflictError` instead of `ValidationError`. Both derive from `AgentMemoryError`; catch that or `MemoryConflictError`.
- 17 experimental names moved from `mnemocore` to `mnemocore.experimental`. Importing them from `mnemocore` still works in 7.0 with a `DeprecationWarning`; `from mnemocore import *` no longer includes them.
- `mnemocore-v3 verify` and `manifest` require `--db`.
- Hybrid rankings below the top result change (calibrated BM25). The database schema is unchanged (version 3), so existing databases open as they are; a persistent FTS sidecar is upgraded in place on first open.

### Changed

- **BREAKING-ish: 17 experimental names leave the top-level `mnemocore.__all__` (134 -> 117).** Features that no shipped surface (CLI, stdio MCP server, REST app, `mnemocore.integrations`, `mnemocore.onboarding`) calls at runtime now live in the new `mnemocore.experimental` module (36 names) with an explicit no-semver stability contract. Removed from `__all__`: `ConformalCalibrationSample`, `ConformalThresholdResult`, `ContextualUtilityScore`, `ContradictionCandidate`, `ContradictionConfig`, `CounterfactualObservation`, `ReceiptError`, `RunResult`, `SleepReport`, `SleepTask`, `apply_conformal_gate`, `calibrate_conformal_threshold`, `detect_contradictions`, `find_contradictions`, `run_sleep_cycle`, `verdict_from_checks`, `verdict_from_tests`. **Deprecation shim:** importing any of them from `mnemocore` still works for one release and emits `DeprecationWarning("mnemocore.<name> is experimental; import it from mnemocore.experimental")`; `dir(mnemocore)` still equals `__all__`. Migration: `from mnemocore.experimental import run_sleep_cycle`. The implementations stay in `mnemocore.hybrid` and `mnemocore.agent_memory`, so imports from those modules are unchanged.
- **Tooling unified on ruff.** `ruff check` (rules `E4`, `E7`, `E9`, `F`, `I`) and `ruff format` at line length 88 replace black, isort and flake8. A one-time reformat was applied and `ruff format --check` is a hard CI gate. `mypy` is configured in `[tool.mypy]` and runs as plain `mypy`. Coverage moved from `.coveragerc` to `[tool.coverage.*]` in `pyproject.toml` (`fail_under = 80`). The `dev` extra now includes `mcp` and `tiktoken` (so `importorskip` tests run in CI) and pins ranges for `ruff`, `mypy` and `bandit`. Python 3.13 classifier added.
- **`SyncHybridMemoryRuntime` is a thin wrapper.** It now drives the async `HybridMemoryRuntime` on the private event loop of `SyncAgentMemory` instead of maintaining a near-duplicate implementation. Public methods and signatures are unchanged.
- **One transaction helper.** `agent_memory/tx.py` provides `write_tx(conn, name)` (`BEGIN IMMEDIATE` on an idle connection, a uniquely named `SAVEPOINT` when already in a transaction, rollback and re-raise on any failure including a failed commit) and replaces the duplicated writers in blocks, utility, sqlite_writes, provenance, sqlite_rebuild and schema.
- **Shared private modules.** `src/mnemocore/_surface.py` holds the one implementation of record, scope, history and block serialization, identifier validation, `list()` paging, stats collection and cache-stable context compilation used by the CLI, MCP server, REST API and runtime. `agent_memory/_util.py` collapses duplicated key coercion, microsecond timestamp formatting and surrogate checks. Provenance SQL operations moved to `agent_memory/sqlite_provenance.py` (`provenance.py` keeps the trust model and its public imports). Names previously importable from `mcp.v3_stdio` stay importable.
- **Hybrid ranking keeps BM25's signal (behavior change).** The FTS score of each match below the top is now `top_score * bm25 / bm25_top` instead of the saturating `bm25 / (bm25 + 1)`, so strong matches stay distinguishable after fusion. The top match keeps its calibrated score, so abstention thresholds are unaffected; rankings and the scores of lower matches change. Offline retrieval-only replay with `hybrid_fts5`, before -> after: LongMemEval-S (500 questions) answer-turn recall@5 73.4% -> 75.8%, @10 82.0% -> 83.2%, session recall@1 84.6% -> 88.6%, recall@5 97.0% -> 97.6%; with agent reformulations session recall@1 89.2% -> 90.4%, recall@5 99.2% -> 99.4%; LoCoMo (1,982 questions, session) recall@1 68.2% -> 67.2%, recall@5 89.5% -> 89.7%. An IDF-weighted lexical coverage was evaluated and rejected: it moved the abstention calibration and differed between the FTS5 and pure-Python backends.
- **Legacy store capability probing removed from `AgentMemory` and `MemorySession`.** `SQLiteMemoryStore` is the only `MemoryStore` implementation, so the client calls store methods directly.
- **REST memory payload** is produced by the shared serializer (additive fields, see Added).
- **`mnemocore-v3 compile-context`** now runs the same `compile_context` and `build_context_config` code as the MCP tool; defaults reproduce the previous CLI output.

### Added

- **Write-time recall keywords.** `memory_remember` (MCP) accepts optional `keywords`: up to 8 short words or phrases (letters, digits, spaces, hyphens, apostrophes; 40 characters each, 240 in total) that a future question may use but the text lacks, such as "food allergy" for "I'm allergic to shellfish". The library accepts the same list as `metadata["recall_keywords"]` on `remember`, `remember_many` and `supersede`. Keywords are validated and screened for secrets on every write path, whether or not admission filtering is on; they live in the record's metadata, so audit commitment, export and physical erasure cover them. The hybrid layer indexes them in a separate FTS column at half the weight of the content (a content match still ranks first) and never adds them to HDV vectors, the lexical score or returned content (they are returned in `metadata`). The abstention coverage check counts them, so a memory found through its keywords is not abstained on. `supersede` does not carry keywords over to the replacement. An existing persistent FTS sidecar is upgraded in place on open, in one transaction. Offline retrieval-only replay, 48 facts among 247 real conversation turns where question and fact share no content word, keywords written by an agent that never saw the questions: recall@5 0% -> 64.6% for plain search, and 64.6% -> 95.8% combined with multi-query.
- **Batch writes carry event time.** `MemoryWrite` accepts optional `observed_at`, `valid_from` and `valid_to` (timezone-aware ISO-8601, validated on construction like `remember()`), so `remember_many` can import historical conversations and note archives in one atomic batch. Existing positional calls are unchanged.
- **Agent-assisted multi-query search.** `memory_search` (MCP) accepts optional `queries`: up to 6 reformulations written by the calling agent (paraphrases, likely original wording, keywords). Each runs the normal planned hybrid pipeline in the same exact scope and the ranked lists are fused with reciprocal rank fusion (`mnemocore.hybrid.multi_query`, `HybridMemoryRuntime.recall_multi_query` and its sync facade). The library makes no LLM calls. Fused scores are normalized RRF values and responses carry `score_kind` and `query_count`; the fused response abstains only when every query abstains. Optional `max_chars` truncates returned contents. Calls without `queries` return the same results as before. Offline replay with cached, answer-blind reformulations: zero-overlap paraphrase recall@5 0% -> 64.6% (48 pairs among 247 real turns); LongMemEval-S (500 questions, turn granularity) with `hybrid_fts5`: session recall@5 97.0% -> 99.2%, recall@1 84.6% -> 89.2%, answer-turn recall@10 82.0% -> 85.6%. Retrieval-only replay, not QA accuracy.
- **`mnemocore.experimental`** with a documented stability contract, plus one-line "Experimental:" notes in the docstrings of the affected modules and symbols. Contract tests in `tests/agent_memory/test_top_level_exports.py` pin the stable top-level set (117) and assert that the experimental names warn.
- **`mnemocore-v3 compile-context` flags**: `--model`, `--max-pinned-bytes`, `--max-pinned-lines`, `--observation-token-budget`, `--tail-token-budget`.
- **REST memory payload fields** `trust` (`"untrusted-stored-content"`), `scope` (`tenant_id`, `user_id`, `agent_id`, `project_id`, `session_id`), `valid_from` and `valid_to` on every `/v3/memories` response. Existing keys are unchanged.
- **`scripts/docs/gen_reference.py`** (stdlib only): generates the MCP tool table, CLI command table (including the options `mnemocore-v3 mcp` forwards), user-visible constants, decay half-lives and the SQLite schema (main database and hybrid sidecar) inside Markdown from code. `--check` exits 1 with a diff when a block is stale, rejects malformed markers, flags hard-coded HDV widths that contradict `BinaryHDV.bits`, and requires every MCP tool to be documented in `docs/API.md`. Covered by `tests/deployment/test_docs_generated.py`.
- **LongMemEval and LoCoMo evaluation harnesses** (`benchmarks/longmemeval_eval.py`, `benchmarks/locomo_eval.py`, shared `benchmarks/_public_eval.py` and a stdlib OpenAI-compatible client in `benchmarks/_llm_eval.py`) with an offline `--dry-run` and a deterministic mock LLM, retry, usage capture, a `--max-usd` and `--max-calls` budget guard and a response cache. Verified offline only (`benchmarks/test_public_eval_harness.py`, 38 tests). No real run exists, so no numbers are published, and the judge and answer prompts must be checked against the official repositories first.
- **New tests**: `tests/agent_memory/test_tx.py`, `test_util.py`, `test_top_level_exports.py`, `tests/integrations/test_surface_helpers.py`, and extended CLI and API tests. The CI selection is 1,462 tests (including the 4 Hypothesis property tests), up from 1,260.
- **`docs/FEATURES.md`** (stable vs experimental feature inventory).

### Removed

- black, isort and flake8 (dev extra, pre-commit, CI).
- `.coveragerc`, `.dockerignore`, `.github/workflows/docker-publish.yml` (there was no Dockerfile, so the workflow always skipped) and `.github/workflows/packaging-smoke.yml` (folded into `ci.yml`).
- Dead code: `_get_scope_block_owners`, `_detect_secret`, `_extract_trust_label`, `_scrub_hybrid_sidecar`, the `connect_fn` test seam, `chunks()` and `_validate_url` in the hybrid dream code, the unused `embedder` parameter of the private `sqlite_recall._recall` (`SQLiteMemoryStore.recall` still rejects a non-`None` embedder with `ValidationError`), the duplicated `_is_positive_int` and `_write_tx`, v2-era redis and qdrant plumbing and unused markers in `tests/conftest.py`, and tests that fabricated legacy stores for the removed fallbacks.
- The 17 names above from the top-level `__all__` (still importable with a warning for one release).

### Fixed (full-system review)

- **`hybrid.graph_builder.extract_entities` was quadratic in leading stopwords.** Trimming a greedy title-case span used `list.pop(0)` in a loop, so one crafted 100 KB memory body ("The " repeated) cost ~2.3 s of CPU in every graph sync (reachable from record content and from `RetrievalRequest.query`). It is an index scan now (linear, ~0.27 s for the same input) and the ReDoS regression test guards the case with budgets that survive a coverage trace.
- **"Latest revision per ID" is now order-independent.** `hybrid.retrieval`, `graph_builder`, `sleep`, `planner`, `fts_index` and `dream` each deduplicated duplicate snapshots of one memory by "last iterated wins", so a newer QUARANTINED/FORGOTTEN revision only suppressed an older ACTIVE copy when the caller happened to iterate it last. All sites, plus `hybrid.projections` and `hybrid.associative.bitemporal_ppr` (which deduplicated *after* its activity filter), use one shared rule (`hybrid.eligibility.dedupe_latest_revisions`: newest `updated_at`, then fail-closed status severity, then a total key over content, kind, confidence and metadata) and are tested in both input orders.
- **Pinned memory blocks are inside the audit contract.** `upsert_block`/`append_block`/`replace_block`/`delete_block` appended no journal entry, so a rewritten block body passed `verify_chain()` and `verify_commitments()`. Each mutation, and each block written by `import_bundle()`, now appends a content-free `block_written`/`block_deleted` journal entry on the store's keyed or unkeyed chain. The entry holds salted commitments of the value and description; the per-block salt lives in the optional `memory_block_salts` table (no schema version change), so `erase_blocks=True` destroys it and the append-only journal can no longer confirm a guessed block text after erasure. `verify_commitments()` verifies `memory_blocks` (value, description and `read_only`) against it and reports `block_checked_count` / `block_mismatched_labels` / `block_unanchored_labels`, which `mnemocore-v3 verify` prints.
- **Untrusted stored text can no longer open or close an HTML comment.** The prompt frame is built from HTML comments (`<!-- description: ... -->`, cache-breakpoint and truncation markers), and a stored value containing a bare `<!--` swallowed the host's authentic closing marker and the following trusted framing. `sanitize_block_text` and `escape_untrusted_line` escape `<!--`, `-->` and `--!>` now, and a regression test asserts exactly one opener/closer per compiled prompt.
- **`rebuild()` no longer destroys relations it cannot replay.** It deleted every `memory_relations` row in the scope but only replays `supersedes`/`derived_from`, so edges stored by `import_bundle()` (e.g. `related_to`) were lost on every repair. Replayable rows are rebuilt; the rest are captured and restored.
- **REST request validation answered 500 instead of 422.** The handler was registered for pydantic's `ValidationError`, while request parsing raises `RequestValidationError`, so FastAPI's stock handler echoed the raw `input` through `json.dumps` and raised on `NaN`/`Infinity` (also mirroring body fragments back to the caller). Both exceptions now produce `{loc, msg, type}` only. `status.HTTP_413_CONTENT_TOO_LARGE` (added in starlette 0.47, while the `server` extra allows much older releases) is resolved through a compatibility constant.
- **`parse_approved_ids(None)` returned an explicit empty allowlist**, so `--memory-review assisted` without approved ids silently approved nothing forever. `None` now means "no allowlist".
- **`write_tx` fails closed when a nested block swallows SQLite's own transaction abort** (e.g. `INSERT OR ROLLBACK`). It used to surface as a confusing `no such savepoint`; it now raises `OperationalError` naming the lost transaction instead of returning normally, because the enclosing transaction's earlier writes are gone and later statements would autocommit outside it.
- **`hybrid.runtime` plan lineage** used a raw `BEGIN IMMEDIATE`/`commit` on a possibly reused store connection; it uses `write_tx` now.
- **Graph sync missed changes that do not bump `updated_at`**: the `content_sha256` comparison was unreachable behind an early `continue`, and `session_id` was not compared at all. The session comparison uses the same extraction as the stored node (scope or `metadata["session_id"]`), so unchanged imported records are not re-extracted on every sync.
- **`admission._has_high_entropy_token`** excluded context words by object identity (`w is not raw_word`), so earlier occurrences of an interned token were dropped from the hex/secret context windows.
- **Quarantine/restore state conflicts** raised `ValidationError` (HTTP 422) while `forget` raised `MemoryConflictError` (409); all three are conflicts now.
- **`ScopedGraphIndex.sync_records()` read its `records` argument twice** after the revision fix, so a generator (the signature accepts any `Iterable`) produced an empty graph; it is materialized once.
- **`last 0 days` / `0 days ago`** were not recognised, so the phrase leaked into the lexical query; both now mean the reference day.
- **`metadata_validation`** used a bare `assert` (removed under `python -O`); it raises `ValueError` instead.
- **`mnemocore-v3 verify`/`manifest` now require an existing file**: on a mistyped or moved `--db` they created an empty database and reported `Chain valid=True entries=0` with exit 0.
- **`mnemocore-v3 onboard --answers -`** counted characters read from text mode (CRLF translated to LF), so the documented 256 KiB byte cap could be exceeded roughly twofold; it reads bytes.
- **stdio MCP framing** accepted non-RFC `Content-Length` values (`1_0`, `+5`, `5.0`) and silently let the last duplicate header win; it requires `1*DIGIT` and rejects conflicting duplicates. A missing, invalid or ambiguous length is fatal for the connection, because the unread body would otherwise be parsed as the next frame.
- **`python -m mnemocore.cli.v3_cli` / `mnemocore.mcp.v3_stdio`** printed a `RuntimeWarning` on every run because each package `__init__` imported the module eagerly; both package exports are lazy now.
- **`erase_blocks=True` is reachable from every surface.** It was documented in `SECURITY.md` and the erasure docstring but only available to direct `physically_erase()` callers; it is plumbed through `SQLiteMemoryStore`, `AgentMemory`, `SyncAgentMemory`, `MemorySession` and `SyncMemorySession`, and covered by a test that scans the raw file bytes.
- **`scripts/ops/check_links.py`** skipped any link target containing whitespace and reported `%20` targets as broken; it matches `(...)`, strips an optional title and percent-decodes the target.
- The review itself is recorded in [docs/reviews/2026-12-15-full-system-review.md](docs/reviews/2026-12-15-full-system-review.md): scope, method, every finding with evidence and severity, the six claims it rejected, the residual risks and the open questions.
- A harder second pass over the *fixed* state found twenty more issues, ten of them introduced or half-finished by the first pass; all twenty are fixed and pinned by tests. Recorded as §13 of the same review document. The High ones: `append_block`/`replace_block`/`delete_block` appended **unsigned** journal entries on a keyed store (permanent `entry_hash mismatch`, `manifest()` attesting `journal_valid=false`), and `import_bundle()` wrote blocks with **no** journal anchor, so a rewritten imported prompt block passed `verify` with exit 0 while a legitimate signed overwrite raised a false tamper alarm. Also fixed: a graph dirty-check regression that disabled the incremental fast path for metadata-only session ids (301x extra entity extraction), the last `latest`-revision sites in `ScopedGraphIndex.sync_records()` and `hybrid/projections.py`, embedding-cache keys derived from `id(embedder)` (one model's vectors served to another), a sdist that shipped a test suite it could not run, a Hugging Face demo tab that always raised, raw terminal escape sequences in `recall`/`remember`/`blocks list` output, `MemoryBlock` leaking `UnicodeEncodeError` instead of `ValidationError`, the remaining 422-vs-409 conflict classes, quadratic `plan_dream()` with a new `max_comparisons` ceiling, a dream budget a single over-long provider response could breach, fusion weights whose sum overflowed to `+inf`, a dead `if True:` block, MCP `memory_get` rejecting the documented `include_quarantined`, the unreachable `parse_approved_ids(None)` branch, stale `docs/TEST_LANES.md` counts, a tautological test assertion, and a missing `.gitattributes`.
- Docs corrected: `docs/EVENTS.md` (`restore()` only accepts `QUARANTINED`; forgetting is terminal), `docs/FORGETTING.md` (forget drops the FTS row), `docs/TEST_LANES.md` and `README.md` (test counts), `CONTRIBUTING.md` and `docs/TEST_LANES.md` (lint commands include `scripts`), `docs/PERFORMANCE.md` and the status snapshot (the cited benchmark commit did not exist and the formatter version was mixed), `pyproject.toml` (explicit, complete sdist contents) and `ci.yml` (the sdist must contain `docs/CLI.md` and the tests; `twine check` runs in `packaging-smoke`).

### Fixed

- `write_tx`: top-level store writes use `allow_nested=False`, so a write can no longer silently join a caller's open transaction that is later rolled back (matches the previous raw `BEGIN IMMEDIATE` behavior); a nested rollback no longer masks the original SQLite error when SQLite already aborted the outer transaction.
- **`mnemocore-v3 export` on Windows.** It used `erasure._restrict_file_permissions`, which does nothing on Windows. It now calls `portable.restrict_bundle_file_permissions` on the staged file before any bytes are written: `0600` on POSIX, a current-user-only ACL through `icacls` on Windows, and it fails closed with `BundleError` if the ACL cannot be applied.
- **`mnemocore-v3 mcp` dropped most stdio flags.** The subcommand re-declared only 4 of the stdio server flags, so `--admission`, `--memory-review` and the review budgets could not be passed. It now keeps the shared scope and `--db` options and forwards every other argument to the stdio server's own parser. Other commands still reject unknown flags.
- **`mnemocore-v3 compile-context`** now honors per-model hiding (`--model`) and the same bounds as the MCP tool.
- **Dream providers** share one retry loop (`_with_retries`) instead of two copies.

### Docs

- README shortened to what MnemoCore is, who it is for, install, quickstart, honest status and links; the long feature list moved to `docs/FEATURES.md`. Synthetic benchmark tables are labeled as deterministic synthetic tests, public LongMemEval and LoCoMo numbers are stated as pending, and test counts match `pytest --collect-only`.
- `docs/PERFORMANCE.md` is the single source of latency numbers and was re-measured on 2026-12-15 (CPython 3.12.10, Windows 11, SQLite 3.49.1); the stale 6.0.0 and 6.1.0 latency figures were replaced or marked as not reproduced.
- `docs/ROADMAP.md` gains a "v7.0 (in progress)" plan and an "After v7" parking list.
- Updated for the new tooling and surfaces: `CONTRIBUTING.md`, `docs/TEST_LANES.md`, `docs/ONBOARDING.md`, `scripts/README.md`, `docs/CLI.md`, `docs/API.md`, `docs/V3_HYBRID_RUNTIME.md`, `docs/DREAM.md` (model execution is experimental, the CLI is plan-only), `docs/GLOSSARY.md`, `docs/ARCHITECTURE.md`, `docs/CONFIGURATION.md`, and the status snapshot (new v7 evidence rows).
- Corrected the `calibrate_conformal_threshold` and `apply_conformal_gate` signatures in `docs/V3_HYBRID_RUNTIME.md` to match the code.
- Earlier in this cycle: documentation aligned with the 6.2.0 code (executed README and quickstart provenance snippets, 256-bit HDV, real `memories` columns, `.env.example` variable names), and completed plans, ADR 0001 and the July baseline moved to `docs/archive/`.

### CI

- `lint` job installs `.[dev]` and runs `ruff check`, `ruff format --check`, plain `mypy`, `scripts/ops/check_links.py` and `scripts/docs/gen_reference.py --check`.
- `test-v3` matrix adds Python 3.13 and runs the whole `tests/deployment` directory.
- The packaging smoke job (wheel and sdist build, clean-venv installs, entry points, `py.typed`) lives in `ci.yml` under the same job name and gates `build-status`; the separate `test-minimal-install` job and `packaging-smoke.yml` are gone.
- The `security` job installs `bandit` through the `dev` extra instead of an unpinned `pip install`.
- `release-publish.yml` runs `tests/deployment` as a directory and drops the duplicate smoke-script step (covered by `tests/deployment/test_agent_memory_release_smoke.py`).

## [6.2.0] - 2026-12-14

### Added

- **Intent-Aware Retrieval Planning, Warm FTS5/PPR Runtime & SQLite Connection Pooling (`hybrid/planner.py`, `hybrid/runtime.py`, `agent_memory/sqlite_store.py`)**: Deterministic query-intent planning (`plan_retrieval`, temporal/entity decomposition), warm FTS5/PPR runtime caching, and SQLite connection pooling with WAL tuning.

- **1-Bit Binary Semantic Quantization, Incremental Graph Sidecar & Write-Time Contradiction Detection (`agent_memory/conflicts.py`, `hybrid/projection_store.py`, `hybrid/graph_builder.py`, `hybrid/semantic.py`)**: Two-stage 1-bit sign quantization screening with persisted float32+bitmask embeddings, incremental SQLite graph sidecar (`<db>.hybrid.db`) with GDPR erasure scrubbing, zero-LLM write-time contradiction detection (`detect_contradictions` / `find_contradictions` with optional `auto_supersede`), and 4-competency `benchmarks/long_horizon_eval.py`.
- **Guided Onboarding (`mnemocore.onboarding`, CLI `onboard`)**: Dry-run-first project setup that turns a strict JSON answers document into three pinned core blocks (`project-profile`, `engineering-conventions`, `assistant-preferences`) plus optional `fact` seed memories, then verifies the audit chain and commitments. `plan_onboarding()` is offline and idempotent (unchanged blocks and already-remembered facts are reported as `skipped`), `apply_onboarding()` takes injected writers so it never imports storage, every free-text answer passes the existing admission secret scanner (credentials refused), and limits bound blocks to context-safe sizes. Adds the agent template `integrations/onboarding/memory-onboarding.md` and the operating guide `docs/ONBOARDING.md`.
- **Bounded Memory Dreamer (`hybrid/dream.py`, `hybrid/dream_providers.py`)**: Deterministic dream planner (exact-duplicate collapse, conjunctive `min(BinaryHDV, token-Jaccard)` clustering at `0.70`, hard-slot conflict router for numeric/value-token/polarity disagreement), hard budget accounting (`DreamBudget`/`DreamLedger` on calls, tokens and USD), strict proposal validation, per-prompt response cache, and a `gate=` hook for the deterministic `run_sleep_cycle` judge. Zero-dependency providers (`OllamaDreamer`, `OpenAICompatibleDreamer` over `urllib`) let a cheap model *propose* consolidations without ever writing to storage or being trusted as a judge. New `mnemocore-v3 dream` CLI command prints the offline plan, cluster/conflict counts and token/cost estimate without network calls. Dreaming is opt-in and **off by default**: `DreamSettings` (`MNEMOCORE_DREAM`, `MNEMOCORE_DREAM_PROVIDER`, budget/model/threshold variables) gates every model-backed entry point with `DreamDisabledError`, `build_dreamer()` is the single provider factory, and the `dream` command reports the switch state in `--json` (`dreaming.enabled`). Adds an agent-facing template (`integrations/dreamer/memory-dreamer.md`) and an operational reference for agents (`docs/DREAM.md`). Supersedes the archived `enhanced_dreaming` design (see `docs/specs/2026-12-14-bounded-dreamer.md`).

### Fixed

- **F0.1 ReDoS guard**: the snake_case identifier regex is linear, and hybrid queries are capped at `MAX_QUERY_LENGTH = 100_000` in `RetrievalRequest` and `plan_retrieval`.
- **F0.2 Keyed chain**: `hmac_key` is threaded through quarantine, restore and `remember_derived`, so the keyed audit chain stays valid.
- **F0.3 FTS deletes**: FTS rows use deterministic rowids (`agent_memory/fts_rows.py`) with a fallback for legacy rows, replacing a full virtual-table scan.
- **F1.1 Commitment verification**: added `verify_commitments()` / `CommitmentVerificationResult` on the store, `AgentMemory` and `SyncAgentMemory`. It reports mismatched, missing and unanchored (v2-migrated or bundle-imported, not invalid) memories, reading memory rows and journal entries within a single consistent read-transaction snapshot.
- **C1 Commitment anchors after erase and re-import**: `verify_commitments()` anchors each memory on the earliest `remembered`/`superseded` journal entry since its last erasure, so erasing and re-importing a memory no longer reports a healthy store as invalid (it is listed in `unanchored_ids`), and forget/quarantine/restore entries no longer act as anchors.
- **F1.2 Supersede trust**: supersede replacements are always `external_untrusted` with `attested=False`; lineage and caveats are kept. **Behavior change**: replacements no longer inherit the source's trust or attestation. Migration: re-derive trust explicitly via `remember_derived` if needed.
- **F1.3 Unsigned bundle import**: unsigned bundles cannot overwrite an existing differing block unless `overwrite_blocks=True` (skips are counted in `ImportReport.blocks_skipped`), cannot create new `read_only=True` blocks, import sets `known_from` and the `remembered` event `occurred_at` to import time, caveat overflow raises `BundleError`, and the client fallback path keeps the keyed chain. An unsigned bundle's differing block is skipped and counted even when the existing block is read-only (it no longer raises), and `blocks_skipped` is recorded in the `bundle_imported` journal payload. **Behavior change**: unsigned imports no longer overwrite blocks or backdate knowledge time. Migration: sign bundles, or pass `overwrite_blocks=True`.
- **F1.4 Erasure cascade**: `erase()` follows `derived_from` edges (both `memory_relations` and metadata-only `provenance.derived_from`) downstream and transitively alongside bidirectional `supersedes` components, and requires `cascade=True` when supersession or derived dependents exist. **Behavior change**: `erase()` now fails without `cascade=True` when dependents exist. Migration: pass `cascade=True` (erases bidirectional supersession components and downstream derived summaries); inspect `trace_downstream()` first.
- **F1.5 MCP outcome model**: `memory_record_outcome` rejects a `model_id` that differs from the session model (pinned `--model` or `clientInfo.name`), and rejects any `model_id` when the session has no identity. **Behavior change**: callers can no longer attribute outcomes to an arbitrary model. Migration: omit `model_id`, or pin `--model`.

### Changed

- F1.6 was withdrawn as a false positive: the packer's redundancy filter already matches checking every selected item, so there is no packer behavior change; only packer order-invariance regression tests were added.
- **Behavior change**: `mnemocore-v3 verify` JSON is now `{"chain": ..., "commitments": ...}`, adds a commitments text line, and exits `0` only if both are valid.
- **Docs**: aligned `max_entity_df_ratio` (`0.5`, no cap), prefilter thresholds (`1,000` on `HybridRetriever`, `1,500` runtime default), the RRF boost formula (`divisor / (rrf_k + rank)`), the FTS fallback claim, and the security guarantees (`SECURITY.md`, `docs/FORGETTING.md`) with the code.

## [6.1.0] - 2026-12-14

### Added

- **Bit-Parallel `BinaryHDV.encode` + Feature Hash Cache (`hybrid/retrieval.py`)**: Replaced the 256-iteration inner Python bit-shift loop with a pure-stdlib bit-parallel ripple counter and `@functools.lru_cache(maxsize=8192)` feature hashing (`_hash_hdv_feature`), accelerating cold encoding from `6.288 ms/record` to `0.201 ms/record` (**31.3× faster** cold, `0.200 ms/record` / **31.5× faster** warm) while remaining 100% bit-for-bit identical across all inputs.
- **2-Stage FTS5 Candidate Prefiltering (`hybrid/retrieval.py`)**: Added `prefilter_threshold=1_000`, `prefilter_max_candidates=300`, and `prefilter_recent_fallback=64` (`heapq.nlargest` recency safety net) to `HybridRetriever`. On `10,000`-record scopes, retrieval speeds up from `1165.79 ms -> 72.00 ms` (**16.2× faster** cold) and `248.69 ms -> 41.95 ms` (**5.9× faster** warm) while keeping corpora `<= 1,000` records bit-identical and preserving honest `candidate_count`.
- **Pluggable `SemanticEmbedder` & Optional `mnemocore[semantic]` Extra (`hybrid/semantic.py`, `pyproject.toml`)**: Added pure-stdlib `SemanticEmbedder` protocol, `CallableEmbedder`, `cosine_similarity`, exact-scope `ScopedEmbeddingCache` (`EmbeddingCacheStats`), and lazy-imported `FastEmbedAdapter` (`pip install "mnemocore[semantic]"` -> `fastembed>=0.3.0`), plus `HybridRetriever` `embedder` / `embedding_cache` / `semantic_weight` blending strictly prior to abstention and utility reranking. Core `dependencies = []` remains zero-dependency.

## [6.0.0] - 2026-12-14

### Added

- **Prompt-Cache-Stable Context Compiler (`cache_context.py`)**: Added `CacheStableContextCompiler`, `compile_cache_stable_context()`, and `measure_prefix_stability()` combining `<25 KB / 200-line` pinned core boot blocks (`DEFAULT_MAX_PINNED_BYTES`, `DEFAULT_MAX_PINNED_LINES`) with an append-only active observation log (triple timestamps, provenance trust labels, escaped untrusted delimiters), `CACHE_BREAKPOINT_MARKER`, and a `pack_context()` dynamic per-turn tail—guaranteeing byte-for-byte append-only prefix stability.
- **OWASP ASI06 Provenance Anti-Laundering & Quarantine Forensics (`provenance.py`, `models.py`, `sqlite_store.py`, `client.py`)**: Added `SourceTrust`, `Provenance`, `derive_provenance()`, `extract_provenance()`, `extract_trust()`, `remember_derived()`, `trace_downstream()` (`DownstreamBlastRadius`), and reversible `quarantine()` / `restore()` (`MemoryStatus.QUARANTINED`) with monotonic taint propagation, caveat preservation, FTS/recall/export/review exclusion, deterministic `sqlite_rebuild` replay, and cycle-safe multi-hop blast-radius inspection.
- **Kind-Aware Decay & Single-Writer Core Blocks (`hybrid/retrieval.py`, `agent_memory/blocks.py`)**: Added `DecayConfig.kind_aware()` (`DEFAULT_KIND_HALF_LIVES_DAYS` from 14-day observations to non-decaying preferences) and optional `owner_agent_id` single-writer locks (`memory_block_owners`) on pinned core blocks with `MemoryConflictError` enforcement.
- **SQLite Schema v3 & Provable Forgetting**: Added canonical JSON serialization (`canonical.py`), per-scope immutable SHA-256 hash-chained audit journal (`hashchain.py`), 256-bit salted content commitments, self-hashing content-free `StoreManifest` (`manifest.py`), and `py.typed` (PEP 561). Physical `erase()` destroys salts and utility rows while keeping `verify_chain()` valid.
- **Counterfactual Utility Ledger & Check Receipts**: Added `UtilityLedger` (`utility.py`) tracking Beta posteriors across global, situation, and per-`(model, agent)` contexts with strict channel separation (online outcomes carry zero ranking/retirement weight), per-model `hidden_for()` isolation, reversible model-scoped `unretire()`, and deterministic `verdict_from_checks()` (`checks.py`).
- **Sleep with Ground Truth & Consequence Benchmark**: Added pure-stdlib counterfactual replay engine (`hybrid/sleep.py`) with leave-one-out, add-one, and promotion probes, plus the deterministic offline synthetic benchmark (`benchmarks/consequence_eval.py`) evaluating strictly disjoint train vs held-out splits at equal `context_size = 3`.
- **Pinned Core Memory Blocks & Portable Bundles (`mnemocore.portable/1`)**: Added always-in-context `memory_blocks` (`blocks.py`) with `char_limit`, `read_only` directives, and optimistic CAS `expected_version` concurrency, plus hash-verified portable bundles (`portable.py`) with atomic `AdmissionFilter` secret scanning, optional HMAC-SHA256 signing, scope enforcement, and `trust_ledger=False` defaults.
- **Zero-LLM Associative Graph Builder & Query Parser**: Added deterministic entity/identifier extraction and bounded `co_entity` / session `follows` / BinaryHDV `similar_to` edge inference (`hybrid/graph_builder.py`), plus signal-scored natural-language temporal query parsing, 5-mode tag matching, and parameterized SQLite `json_extract` metadata filtering (`hybrid/query_parser.py`).
- **Hybrid Ranking Extensions**: Added opt-in utility-aware ranking with evidence-sufficiency gating, soft access-aware memory decay (`DecayConfig`, 0.3x floor), and rank-space RRF strategy boosting (`HybridRetriever`), plus `ScopedHDVCache` reuse and pre-truncation hidden/kind filtering in `HybridMemoryRuntime`.
- **Assisted Memory Review Mode (Opt-In, Proposals-Only)**: Added read-only assisted review policy (`agent_memory/review.py`) with trusted out-of-band approval (`--review-approved-ids` / `--review-approved-file`), delimiter-framed untrusted payloads, revision checks, and token/batch/session budgets, exposed via `mnemocore-mcp --memory-review assisted` along with Claude Code / Codex templates and `examples/assisted_memory_review_demo.py`.
- **CLI & MCP Expansion**: Added `compile-context`, `quarantine`, `restore`, `trace-downstream`, `blocks`, `verify`, `manifest`, `export`, and `import` subcommands to `mnemocore-v3`, and `memory_compile_cache_context`, `memory_trace_downstream`, `memory_quarantine`, `memory_restore`, `memory_verify`, `memory_manifest`, `memory_export` (`--allow-export`), `memory_record_outcome` (strictly `online` over MCP), and `memory_blocks_*` tools to `mnemocore-mcp`.

### Fixed

- Unified `memory_utility` / `memory_utility_context` DDL between `schema.py` v3 and `utility.py`, bounded utility `delta` updates, and fixed global `unretire()` visibility across per-model summaries.
- Hardened `parse_temporal_query()` against out-of-range relative year offsets, reversed `between` ranges, and ISO timestamps with time components; added hex/ASCII pre-validation before `hmac.compare_digest` in `hashchain.py` and `manifest.py`.
- Fixed `README.md` `compute_idf_term_weights()` example, removed dead `benchmarks/memory_footprint.py`, updated `benchmarks/README.md`, added automatic `src/` `PYTHONPATH` propagation in `benchmarks/agent_memory_baseline.py`, strengthened `consequence_eval.py` and `retrieval_eval.py` probes, and guarded `.github/workflows/docker-publish.yml` when no `Dockerfile` is present.

## [5.0.0] — 2026-12-13

### Added

- **`ScopedHDVCache` & channel-specific abstention gates (v3.1)**: Bounded exact-scope LRU cache for precomputed 256-bit `BinaryHDV` vectors keyed by record ID, timestamp, content hash, and encoder version, paired with decoupled HDV-only vs lexical query-coverage abstention gates.
- **Order-invariant submodular context packing (v3.2)**: Monotone submodular coverage utility with `compute_idf_term_weights()` and `evaluate_packed_utility()`.
- **Conformal Risk Control (v3.3)**: `calibrate_conformal_threshold()` and `apply_conformal_gate()` with finite-sample upper-bound guarantees and small-sample `abstain_all` safety.
- **Bitemporal Personalized PageRank (v3.4)**: `bitemporal_ppr()` multi-hop associative discovery with `[valid_from, valid_to)` / `known_at` filtering, retroactive-supersession prior-interval replay (`superseded_at` / `previous_valid_to`), and `supersedes` / `contradicts` exclusion.
- **Public `erase()` & security hardening**: Async/sync/session `erase()` with `ErasureReceipt` SHA-256 digests and scope-filtered `DELETE`s, thread-safe `SyncAgentMemory`, POSIX `0600` database/lock permissions, NFKC + zero-width stripping + Shannon entropy secret detection in `AdmissionFilter`, trust-tagged stdio MCP (`mnemocore-mcp`), and lightweight CLI (`mnemocore-v3`).

### Changed

- Pure Python 3.10+ standard-library core (`dependencies = []` in `pyproject.toml`), with optional `[server]` (`create_v3_app`) and `[mcp]` (`mcp>=0.1.0,<2`) extras.
- Modularized `sqlite_store` into an acyclic 5-module DAG (`sqlite_writes`, `sqlite_rebuild`, `sqlite_explain`, `sqlite_recall`, `sqlite_store`).

### Removed

- Removed legacy v2 HAIM, Qdrant, Redis, Docker, Helm, and Kubernetes stacks, obsolete `requirements*.txt` files, and legacy v2 test suites.

## [3.0.0] — 2026-07-14

### Added

- **v3 hybrid-runtime milestone** — `HybridMemoryRuntime` and its explicit
  synchronous facade provide exact-scope lexical/BinaryHDV retrieval above
  AgentMemory, with a versioned scoring identifier and content-free retrieval
  observability.
- **Rebuildable cognitive derivatives** — tier and graph projections derive
  from AgentMemory records rather than creating another persistence path.
- **Validated cognitive plans** — plans and proposals carry provenance and
  confidence; the runtime marks each persisted cognitive output as synthetic.
  Invalid, cross-scope, low-confidence, or conflicting plans are rejected before
  an atomic AgentMemory write.
- **Scoped v3 API composition** — `create_v3_app()` accepts an injected
  `ScopeAuthorizer`; without one, memory routes fail closed.

### Changed

- `HAIMEngineAdapter` is the deprecated compatibility bridge for legacy
  store/query/delete flows. In the v3 migration path, `LiteEngine`
  and `Memory(profile="lite")` are removed and raise a migration error instead
  of creating unscoped memory.

### Security

- Replaced MD5-based duplicate detection in the legacy self-improvement worker
  with SHA-256.

## [2.0.0] — 2026-03-01

### Added

#### Phase 5.0–5.4: Cognitive Memory Architecture
- **SemanticStoreService** — Full Qdrant persistence, CLS-style hippocampus→neocortex consolidation, reliability decay, `find_nearby_concepts_qdrant()` with local fallback
- **EpisodicStoreService** — Temporal chain verification/repair, LTP calculation (`outcome × events × reward × decay`), max active episode enforcement, agent-scoped history eviction
- **ProceduralStoreService** — JSON disk persistence, word-overlap semantic matching, `create_procedure_from_episode()` bridge, outcome recording with boost/penalty, reliability decay
- **SelfImprovementWorker** — Phase 0 dry-run worker with 5 validation gates (semantic drift, fact safety, structure, policy, resource), candidate selection, rule-based proposals, 7 metrics counters, decision audit logging, backpressure detection
- **Pulse Loop** — All 7 cognitive phases implemented: WM maintenance, episodic chaining, semantic refresh, gap detection, insight generation, procedure refinement, meta self-reflection
- **Cognitive Configuration** — 6 frozen config dataclasses (`WorkingMemoryConfig`, `EpisodicConfig`, `SemanticConfig`, `ProceduralConfig`, `MetaMemoryConfig`, `SelfImprovementConfig`) wired into `HAIMConfig`
- **Engine Integration** — `procedural_store` and `meta_memory` wired via DI container; lazy-loaded cognitive accessors (`get_context_prioritizer`, `get_future_simulator`, `get_forgetting_analytics`)
- **Cognitive Health** — `cognitive_services` section added to `health_check()` with stats from all stores

#### Phase 6: Research-Backed Cognitive Services
- **StrategyBank** (Reasoning Bank) — 5-phase closed loop for strategy distillation: Evaluate→Select→Apply→Distill→Store. Bayesian confidence tracking, 60/40 positive/negative exemplar balance, category/tag indexing, disk persistence, capacity enforcement
- **KnowledgeGraph** — Bidirectional semantic graph with spreading activation, edge weight decay, reciprocal linking, community detection (label propagation), subgraph extraction, activation snapshots, max 50k nodes
- **MemoryScheduler** (MemoryOS) — Priority-queue job scheduler for memory operations: consolidation, pruning, linking, decay, health checks. Memory interrupts for critical information, system load awareness with automatic load shedding, stale job expiry, health-based lifecycle scoring (STM→MTM→LTM)
- **SAMEP** (Shared Associative Memory Exchange Protocol) — Multi-agent memory sharing with HMAC integrity verification, access control (NONE/READ/WRITE/ADMIN), tier-based visibility, semantic search via word overlap, access auditing
- **Pulse Loop Extended** — 4 new research phases: strategy refinement (Phase 8), graph maintenance (Phase 9), scheduler tick (Phase 10), exchange sync (Phase 11)

#### Subconscious AI Worker (Phase 4.4+, 2026-02-28)
- **Multi-provider support**: Ollama, LM Studio, OpenAI, Anthropic integration
- **Resource guard**: CPU usage monitoring with configurable limits
- **Pulse integration**: Background cognitive processing with configurable intervals
- **aiohttp dependency**: Added for async HTTP requests to AI providers
- **psutil dependency**: Added for CPU monitoring in ResourceGuard

#### Testing & Documentation
- **136+ dedicated tests** (2026-02-28): Added for Phase 4.3 regressions and new features
- **200+ new tests** (2026-03-01): Added across Phase 5 and Phase 6 covering all services, edge cases, integration flows, and regression guards (full test suite: **1291 tests passing**)
- **Ollama integration docs**: Complete setup guide for local AI model integration
- **Docker docs**: Environment variable configuration for subconscious AI

### Changed

- **Config system** — 41 frozen dataclasses organized with §1–§9 section markers. All cognitive service config fields aligned to match service `getattr()` reads (eliminates silent fallback-to-default bugs)
- **Pulse loop** — Expanded from 7 to 11 cognitive phases
- **Container** — `build_container()` now wires all Phase 6 services with config injection
- **Engine** — Constructor accepts 4 new DI params: `strategy_bank`, `knowledge_graph`, `memory_scheduler`, `memory_exchange`
- **Dynamic timestamps**: LLM integration now uses `datetime.now().isoformat()` instead of hardcoded timestamp `"2026-02-04"` for accurate temporal tracking
- **Phase 4.3 hardening**:
  - Chrono-weighting uses batched node lookup instead of per-node await chain
  - `include_neighbors` now preserves `top_k` result contract
  - `_dream_sem._value` private access replaced by public `locked()` API
  - Episodic chaining race reduced with serialized store path (`_store_lock`, `_last_stored_id`)
  - `engine_version` in stats updated to `4.3.0`
  - HOT-tier `time_range` filtering enforced in `TierManager.search()`
  - `orchestrate_orch_or()` made async and lock-guarded

### Deprecated

#### Float HDV deprecation (`src/core/hdv.py`)
- **HDV class**: All public methods emit `DeprecationWarning` when called
- **Migration path**: Use `BinaryHDV` from `src.core.binary_hdv` instead
- **API mappings**:
  - `HDV(dimension=N)` -> `BinaryHDV.random(dimension=N)`
  - `hdv.bind(other)` -> `hdv.xor_bind(other)`
  - `hdv.unbind(other)` -> `hdv.xor_bind(other)` (XOR is self-inverse)
  - `hdv.cosine_similarity(other)` -> `hdv.similarity(other)`
  - `hdv.permute(shift)` -> `hdv.permute(shift)`
  - `hdv.normalize()` -> No-op (binary vectors are already normalized)
- **Removal timeline**: Float HDV scheduled for removal in a future version

#### BinaryHDV compatibility shims added
- **bind()**: Alias for `xor_bind()` — for legacy API compatibility
- **unbind()**: Alias for `xor_bind()` — XOR is self-inverse
- **cosine_similarity()**: Alias for `similarity()` — returns Hamming-based similarity
- **normalize()**: No-op for binary vectors
- **__xor__()**: Enables `v1 ^ v2` syntax for binding

### Security

#### Hardening improvements
- **Thread safety**: Added proper locking in MemoryScheduler `_execute_job()`, SAMEP `discover()`, and StrategyBank `distill_from_episode()`
- **Interrupted jobs list**: Capped at 100 entries to prevent unbounded growth
- **Docker security**: Non-root user execution, read-only root filesystem, dropped capabilities
- **Network security**: Docker compose ports bound to 127.0.0.1 only, network policies in Helm chart

### Fixed

- **Config-service alignment** — 5 critical field-name mismatches fixed where YAML config values were silently ignored (services always fell back to hardcoded defaults)
- **Thread safety** — `_execute_job()` in MemoryScheduler now wraps `_active_job` and `_completed_count` mutations inside lock; `discover()` in SAMEP wraps `access_count` mutations inside lock; `distill_from_episode()` in StrategyBank moves ratio check inside lock
- **Pulse scheduler_tick** — Fixed bug where `process_tick()` dict return was logged as an integer; now extracts `result.get('processed', 0)`
- **Interrupted jobs list** — Capped at 100 entries to prevent unbounded growth
- **Unused imports** — Cleaned across 5 service files (`hashlib`, `asdict`, `Literal`, `Callable`, `Iterable`, `Set`, `Tuple`, `traceback`)
- **llm_integration.py (6 fixes)**:
  - Fixed incorrect import paths from `haim.src.core.engine` to `src.core.engine` and `haim.src.core.node` to `src.core.node`
  - Added missing `from datetime import datetime` for dynamic timestamps
  - Changed `self.haim.memory_nodes.get()` to `self.haim.tier_manager.get_memory()`
  - Replaced non-existent `superposition_query()` call with combined hypotheses retrieval path
  - Replaced non-existent `bind_concepts()` with placeholder (`bind_memories()` available on engine)
  - Integrated `orchestrate_orch_or()` from engine and removed workaround sorting path
- **api/main.py (1 fix)**: Fixed delete endpoint attribute reference from `engine.memory_nodes` to `engine.tier_manager.hot`
- **engine.py (1 fix)**: Implemented `_save_synapses()` JSONL persistence (parent directory creation, `neuron_a_id`, `neuron_b_id`, `strength`, `fire_count`, `success_count`, `last_fired`, error logging)

### Removed

- Obsolete debug/temp files: `error_log.txt`, `failed_*.txt`, `test_*.txt`, `coverage.json`, `phase 6.md.md`
- Leaked temp directories: `.tmp_phase43_tests/`, `.tmp_pytest/`, `pytest_base_temp/`, `MagicMock/`, `test_data_perf/`
- Debug scripts: `mnemocore_verify.py`, `test_qdrant_scores.py`
- Obsolete docs: `docs/Aggera som en innovatör och en senior arkitekt ino.md`
