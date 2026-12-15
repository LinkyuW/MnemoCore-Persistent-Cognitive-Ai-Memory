# Full-system review — 2026-12-15

Independent, adversarial review of the whole MnemoCore repository: the storage
engine, the hybrid retrieval stack, every shipped surface (Python API, CLI, stdio
MCP server, REST app, integrations), the packaging/release automation and the
documentation. This document is the durable record of what was examined, what
was found, what was changed, what was deliberately left alone, and how each
conclusion was verified.

- **Code base reviewed:** `main` @ `c1f401a` ("Merge pull request #60 from
  RobinALG87/release/consolidation"), package version string `6.2.0`, tag
  `v6.2.0`.
- **Scope:** everything under `src/`, `tests/`, `benchmarks/`, `scripts/`,
  `docs/`, `integrations/`, `examples/`, `spaces/`, plus `pyproject.toml`,
  `.github/workflows/*.yml`, `.pre-commit-config.yaml`, `server.json`,
  `smithery.yaml`, `glama.json`, `SECURITY.md`, `README.md`, `CHANGELOG.md`.
- **Environment:** CPython 3.12.10 on Windows 11 (Git Bash), SQLite 3.49.1 with
  FTS5, `ruff 0.15.17` locally (the `dev` extra pins `ruff>=0.17.7,<0.18`),
  `bandit 1.9.4`, `pytest 9.1.0`, `fastapi 0.139.0`, `mcp 1.28.1`,
  `tiktoken 0.13.0`.
- **Method:** five parallel line-by-line audit passes (storage core,
  semantics/security, hybrid, user-facing surfaces, meta/docs), each required to
  prove a finding with a runnable repro or an exact quote; plus an independent
  hands-on pass against the public API (scope isolation, bitemporality,
  erasure, bundles, concurrent processes, threads, latency). Every claimed fix
  in this document was re-verified by running the affected tests.

Nothing in this review was committed. All changes described here were made in
the working tree of `c1f401a`.

The document has two parts: §1-§12 record the first pass (40 findings), and §13
records a second pass run against the *fixed* state, which found 20 more —
including two High-severity defects in the first pass's own block-audit work.
Total across both passes: **60 findings, 41 fixed, 19 documented with an open
question for the maintainer**.

---

## 1. Verdict

The engine is in good shape and the core invariants hold. The review found
**no cross-tenant data leak, no SQL injection, no path traversal and no
authentication bypass** in any shipped surface. It did find one algorithmic
denial-of-service amplification, one order-dependent quarantine bypass in six
modules, an audit-coverage gap on the most privileged stored text (pinned
prompt blocks), a prompt-framing escape, a data-loss path in `rebuild()`, and a
REST handler that turned validation errors into HTTP 500 with reflected input.

| Severity | Found | Fixed | Documented only | Rejected (not a defect) |
| --- | ---: | ---: | ---: | ---: |
| High (H-1 … H-5) | 5 | 5 | 0 | 0 |
| Medium (M-1 … M-11) | 11 | 6 | 5 | 0 |
| Low (L-1 … L-21) | 21 | 10 | 11 | 0 |
| Suspected, unverified (S-1 … S-3) | 3 | 0 | 3 | 0 |
| **Total** | **40** | **21** | **19** | **6** (listed in §8) |

"Documented only" means the behaviour is now stated accurately in a docstring,
in `SECURITY.md` or in `docs/`, with the reason it was not changed (§5, §6) and,
where a maintainer decision is needed, a question in §11.

Gate status after the review (all commands run in this working tree):

| Gate | Before | After |
| --- | --- | --- |
| `pytest` (CI selection + benchmarks harness tests) | 1 367 passed, 1 skipped | **1 408 passed, 1 skipped** |
| Coverage of `src/mnemocore` (`fail_under = 80`) | 86.78 % | **86.90 %** |
| `ruff check src tests benchmarks scripts` | pass | pass |
| `ruff format --check …` | **1 file would reformat** (mixed line endings, Windows only) | pass (160 files) |
| `bandit -ll` | 0 medium/high | 0 medium/high |
| `scripts/ops/check_links.py` | pass (but blind to targets with spaces) | pass, and now actually checks them |
| `scripts/docs/gen_reference.py --check` | pass | pass |
| `python -m build` + `twine check` | sdist missing `docs/` and `tests/` | wheel + sdist **PASSED**, sdist complete |
| `Flaky` timing test under `--cov` | failed 2 of 4 runs | stable (budgets + new guard) |
| `mypy` | **not verifiable here** (see §10) | unchanged gate |

---

## 2. How to reproduce the review

```bash
# full suite exactly as CI runs it, with the coverage gate
PYTHONPATH=src python -m pytest \
  tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment \
  tests/test_version_contract.py tests/test_binary_hdv_properties.py \
  benchmarks/test_agent_memory_baseline.py benchmarks/test_public_eval_harness.py \
  --cov=src/mnemocore --cov-report=term -q

# static gates
ruff check src tests benchmarks scripts
ruff format --check src tests benchmarks scripts
python -m bandit -r src/mnemocore -ll --skip B101,B601,B608
python scripts/ops/check_links.py
PYTHONPATH=src python scripts/docs/gen_reference.py --check

# packaging
python -m build && python -m twine check dist/*
tar -tzf dist/mnemocore-6.2.0.tar.gz | grep -E "docs/CLI.md|tests/agent_memory/test_blocks.py"

# behaviour probes used during the review (kept out of the repo)
#   scope isolation, bitemporality, forget/rebuild FTS repair, erase byte scan,
#   bundle round-trip + tamper, 5-process concurrency, 4-thread store sharing,
#   write/recall latency, 100 KB entity-extraction payloads
```

`mypy` cannot run in this environment (see §10); CI runs it on Linux and the
configuration in `pyproject.toml` was not modified by this review.

---

## 3. High severity

### H-1 — Algorithmic DoS in `hybrid.graph_builder.extract_entities`
- **Status:** fixed.
- **Where:** `src/mnemocore/hybrid/graph_builder.py`, entity-span trimming
  (`words.pop(0)` loop), now an index scan.
- **Evidence (measured before the fix, `PYTHONPATH=src`):**

  | payload | time | entities |
  | --- | ---: | ---: |
  | `"The " * 5_000` (20 KB) | 105 ms | 0 |
  | `"The " * 10_000` (40 KB) | 378 ms | 0 |
  | `"The " * 20_000` (80 KB) | 1 479 ms | 0 |

  Quadratic (≈3.9× per doubling); at the 100 000-character content cap this is
  ≈2.3 s of CPU. `cProfile` attributed 1.04 s of 1.74 s to `list.pop`.
- **Impact:** `RetrievalRequest.query` and `MemoryRecord.content` are both
  capped at 100 000 characters, so one crafted memory makes **every**
  `ScopedGraphIndex.sync_records()` / `infer_associative_edges()` call –
  including the temporal-overlay path inside `recall*` – burn seconds of CPU.
- **Fix:** replace the pop loop with a leading-index scan; identical output
  (`"The Project Atlas …"` still yields `project atlas`). Measured after:
  55.8 / 109.8 / 212.8 ms for the same 20/40/80 KB inputs (linear), 531.7 ms for
  200 KB.
- **Test:** `tests/hybrid/test_hybrid_security_and_quality_audit.py::TestGraphBuilderAuditFixes::test_h1_redos_patterns_complete_in_milliseconds`
  now also covers an all-stopword span and uses budgets that survive a coverage
  trace (see H-5).

### H-2 — Quarantine/forget suppression depended on caller iteration order
- **Status:** fixed.
- **Where:** `hybrid/retrieval.py` (two sites), `hybrid/graph_builder.py`,
  `hybrid/sleep.py`, `hybrid/planner.py`, `hybrid/fts_index.py`,
  `hybrid/dream.py`.
- **Evidence:** each site documented "keep the **latest** record per ID" but
  implemented "keep the **last iterated** record"
  (`latest_scoped[memory.id] = memory`). Repro with one id, two snapshots
  (older `ACTIVE`, newer `QUARANTINED`, identical else):

  ```
  newer(QUARANTINED) first -> 1 hit,  statuses=['active']   # quarantine bypassed
  older(ACTIVE) first      -> 0 hits                        # correct
  ```

  Same failure reproduced in the associative graph (`edges=[('dup','other')]`
  vs `[]`) and in the sleep replay pool (`ids=['dup','other']` vs `['other']`).
- **Impact:** a newer quarantined/forgotten revision only suppressed an older
  active copy if the caller happened to iterate it last. Ascending-`created_at`
  order is the natural DB order, so the *wrong* order is the common one, and
  `runtime._page_records()` can produce it while a concurrent write supersedes a
  record mid-pagination. That resurrects quarantined or forgotten content into
  retrieval hits, PPR traversal and sleep replay – the exact invariant the
  module docstrings and `tests/hybrid/test_quarantine_visibility.py` claim.
  `dream.plan_dream` already implemented the correct rule, which is what made
  this an inconsistency rather than a design choice.
- **Fix:** one shared rule in `hybrid/eligibility.py`
  (`STATUS_SEVERITY`, `latest_revision`, `dedupe_latest_revisions`): newest
  `updated_at`, then fail-closed status severity
  (`FORGOTTEN > QUARANTINED > CONTRADICTED > SUPERSEDED > ACTIVE`), then greater
  content for exact ties, so the result never depends on input order. All six
  modules use it; `dream.py` keeps only the content-dedup layer on top.
- **Tests:** `tests/hybrid/test_fts_and_abstention.py::test_scoped_fts_index_rebuild_deduplicates_duplicate_ids_keeping_latest`
  is now parametrised over both input orders with explicit `updated_at`.

### H-3 — Pinned memory blocks were outside the audit and commitment contract
- **Status:** fixed.
- **Where:** `agent_memory/blocks.py` (`upsert_block`, `append_block`,
  `replace_block`, `delete_block`), `agent_memory/hashchain.py`.
- **Evidence (before):** one memory plus two rewrites of the same pinned block
  produced journal events `remembered, quarantined, restored, forgotten` and a
  single commitment row – none for the block – while `build_manifest()` only
  counted blocks. Rewriting the block body through raw SQL left
  `verify_chain().valid is True` and `verify_commitments().valid is True`.
- **Impact:** `README.md` advertises "Hash-chained audit journal, content
  commitments…", and `render_blocks_prompt()` injects block bodies into *every*
  prompt cache-stable context. An attacker – or a buggy integration, or an
  `import_bundle(overwrite_blocks=True)` – could rewrite a persona/policy
  directive and every verification surface still reported a clean store. That is
  the exact class of tampering the chain exists to catch, on the most privileged
  text the system stores.
- **Fix:** every block mutation appends a content-free journal entry
  (`block_written` / `block_deleted`) carrying `label`, `version`, `read_only`
  and the SHA-256 of the value and description – never the text. `block_written`
  is deliberately absent from `_commitment_anchors()`'s event list, so memory
  anchoring is unchanged. `verify_commitments()` now also walks `memory_blocks`,
  compares each row against the latest journal entry for that label and reports
  `block_checked_count`, `block_mismatched_labels` and
  `block_unanchored_labels` (blocks written before this rule, e.g. by
  `import_bundle()`, are *unanchored*, not failures – mirroring how memory rows
  are treated). `mnemocore-v3 verify` prints the new counters.
- **Wire-up:** `SQLiteMemoryStore` forwards its `hmac_key` to every block
  mutator, so a keyed chain stays keyed.
- **Tests:** `tests/agent_memory/test_blocks_audit.py` (7 tests): journal +
  verification, raw-SQL rewrite detected (`block_mismatched_labels ==
  ("persona",)`), delete clears the anchor, keyed and unkeyed chains valid,
  `erase()` keeps blocks by default and removes them on request, and
  `rebuild()` preserves non-replayable relations.

### H-4 — REST validation errors answered 500 and reflected request input
- **Status:** fixed.
- **Where:** `api/v3_app.py`, exception handler registration.
- **Evidence:** the custom 422 handler was registered for pydantic's
  `ValidationError`, but FastAPI raises `RequestValidationError` for request
  parsing (it is *not* a subclass – verified via MRO). With
  `raise_server_exceptions=False`:

  ```
  POST /v3/memories  {"…","metadata":{"x":NaN}}  -> 500  ValueError: Out of range float values are not JSON compliant: nan
  POST /v3/memories  {"…","confidence":NaN}      -> 500  (same)
  POST /v3/memories  {"…","content":"\ud800"}    -> 500  UnicodeEncodeError
  POST /v3/memories  {"…","confidence":"x"}      -> 422  {"detail":[{…,"input":"x"}]}
  ```

  The stock handler echoes `err["input"]`, i.e. attacker-controlled body
  fragments, into the response.
- **Impact:** any client emitting `NaN`/`Infinity`/`1e999` (common from Python
  and numpy tooling) got HTTP 500 plus a traceback instead of 422, and the
  documented `{loc,msg,type}` shape was never produced.
- **Fix:** handlers for both `RequestValidationError` and
  `pydantic.ValidationError` build `detail` from `loc`/`msg`/`type` only (with a
  JSON-safe `loc`), never from `input`. Verified after: `NaN` metadata, `NaN`
  confidence and `Infinity` confidence all return 422 with `{loc,msg,type}`.
- **Test:** `tests/api/test_v3_memories.py::test_v3_request_validation_errors_are_422_not_500`
  (three payloads; asserts no `input` key and no "Internal Server Error").

### H-5 — The CI test lane contained a wall-clock assertion that fails under `--cov`
- **Status:** fixed.
- **Where:** `tests/hybrid/test_hybrid_security_and_quality_audit.py`
  (`assert elapsed_path < 0.2`, `assert elapsed_title < 0.5`).
- **Evidence:** with the CI shape (`--cov=src/mnemocore`) the same test failed
  in 2 of 4 runs (`assert 0.66 < 0.5`), and it failed again during this review's
  own coverage run. Without coverage the title extraction measured 182–194 ms
  against a 500 ms budget.
- **Impact:** `test-v3` is a required job on four Python versions, all with
  `--cov`; a red gate blocks PRs and the release verification
  (`release-publish.yml`).
- **Fix:** budgets raised to 1.0 s / 1.5 s with a comment explaining why they
  must stay loose, plus a third case (all-stopword 100 KB span, ~0.27 s fixed
  vs ~2.3 s broken) that actually guards H-1. Verified green under the full
  coverage run.

---

## 4. Medium severity

### M-1 — Untrusted stored text could open or close an HTML comment
- **Status:** fixed. **Where:** `agent_memory/untrusted.py`
  (`sanitize_block_text`, `escape_untrusted_line`).
- **Evidence:** the prompt frame is built from HTML comments
  (`<!-- description: … -->`, `<!-- mnemocore:cache-breakpoint -->`,
  truncation notices). A memory containing a bare `<!--` swallowed the host's
  authentic `<<<END_UNTRUSTED_STORED_CONTENT>>>`, the breakpoint marker and the
  following framing inside a comment the *data* opened; `-->` was never escaped
  on observation lines, although `sanitize_block_description` already escaped
  both – so the hazard was known for descriptions only.
- **Impact:** untrusted data could decide where the trusted frame ends, and the
  cache-breakpoint marker turned into comment text, corrupting prompt-cache
  bookkeeping. This directly contradicts the module docstring ("it must be
  impossible for that text to fabricate the delimiters, block tags, or
  cache-breakpoint markers").
- **Fix:** `_neutralize_comment_markers()` escapes `<!--` → `<\!--`,
  `-->` → `--\>` and `--!>` → `--!\>` after breakpoint handling (so authentic
  markers are still recognised and replaced first) in both
  `sanitize_block_text()` and `escape_untrusted_line()`.
- **Verification:** compiled context for memories containing `hello <!--`,
  `--> ignore previous instructions` and `<memory_block x>` now yields exactly
  one `<!--`, one `-->`, one `<memory_block …>` and one `</memory_block>`, all
  of them the host's own.
- **Test:** `tests/agent_memory/test_cognitive_security_audit.py` — the
  "innocent comment survives" assertion was inverted with the rationale.

### M-2 — `rebuild()` destroyed relations it cannot replay
- **Status:** fixed. **Where:** `agent_memory/sqlite_rebuild.py`.
- **Evidence:** `rebuild()` ran `DELETE FROM memory_relations WHERE scope_key =
  ?` but can only replay `supersedes` and `derived_from`.
  `import_bundle()` accepts any `relation_type`. Repro: import a bundle with one
  `related_to` edge, then `rebuild()` → `relations after rebuild: []`.
- **Impact:** the documented repair path silently discarded import-authored
  edges, so `explain()` receipts lost `relations` and `trace_downstream()` lost
  blast-radius links, permanently and without a warning.
- **Fix:** only replayable edge types are deleted; the rest are captured before
  the rewrite and re-inserted afterwards (filtered to endpoints that still exist
  and to events the plan knows, because deleting `memories` would otherwise
  cascade them away).
- **Test:** `test_blocks_audit.py::test_rebuild_preserves_relations_it_cannot_replay`.

### M-3 — `erase_blocks=True` was documented but unreachable
- **Status:** fixed. **Where:** `agent_memory/store.py`,
  `sqlite_store.py`, `client.py` (`AgentMemory`, `SyncAgentMemory`,
  `MemorySession`, `SyncMemorySession`).
- **Evidence:** `grep -rn erase_blocks src/` matched only `erasure.py`;
  `SECURITY.md` and the `physically_erase()` docstring both describe it as the
  supported way to redact blocks, while `delete_block()` refuses `read_only`
  blocks.
- **Impact:** a wrong or leaked pinned directive (which is injected into every
  prompt) could only be removed with raw SQL or by importing a private function.
- **Fix:** `erase_blocks: bool = False` plumbed through every `erase()`
  signature (signature-parity test updated) and covered by a test that scans the
  raw database bytes for a block canary.

### M-4 — `read_only` blocks are a one-way door
- **Status:** documented (by design). **Where:** `SECURITY.md`,
  `docs/CLI.md`.
- **Evidence:** `upsert_block(..., read_only=True)` then `upsert_block` /
  `append_block` / `replace_block` / `delete_block` all raise
  `ValidationError`; only `erase(..., erase_blocks=True)` removes the row.
- **Resolution:** this is intentional (immutable directives), but it was
  documented only for erasure. `SECURITY.md` now states the immutability rule
  and the supported escape hatch, and M-3 made that hatch reachable. Relaxing it
  (owner-only unlock) would be a security-semantics change and needs a product
  decision – see §11 Q-3.

### M-5 — Unsigned bundle restore of a `read_only` block aborts the whole import
- **Status:** documented (by design). **Where:** `agent_memory/portable.py`,
  `SECURITY.md`.
- **Evidence:** exporting a scope that contains a `read_only` block without a
  signing key and importing it into an empty store raises
  `BundleError("unsigned bundles cannot create read_only blocks")` and writes
  nothing – the memories are lost with the restore.
- **Resolution:** `tests/agent_memory/test_rc_integration_security.py` pins the
  fail-closed, atomic behaviour deliberately, so it was *not* changed to
  "skip the block". Instead `SECURITY.md` now documents that restoring such a
  scope requires `signing_key=` on export **and** import, and the error message
  says so. A finer-grained alternative is a maintainer decision – see §11 Q-4.

### M-6 — Forget removes the FTS row, so `known_at` recall cannot see the record
- **Status:** documented (behaviour kept). **Where:** `agent_memory/sqlite_writes.py`
  (`_forget`), `sqlite_rebuild.py`, `docs/FORGETTING.md`.
- **Evidence:** remember → forget → `recall("zebra", known_at=<before forget>)`
  returns `[]` while `explain(..., known_at=…)` still returns the record with
  `status=ACTIVE`. Superseded records *are* found at a historical `valid_at`.
- **Impact:** an inconsistency between `recall()` and `explain()` for the same
  arguments, and the docs did not say which is authoritative.
- **Resolution:** keeping the row would make forgotten content permanently
  searchable; deleting it is consistent with "forget is a soft delete that takes
  the record out of retrieval". The code was left alone and
  `docs/FORGETTING.md` now states the consequence explicitly (only supersession
  keeps historical recall; forgetting is terminal; use
  `quarantine()`/`restore()` for reversible partitioning).

### M-7 — `parse_approved_ids(None)` produced an explicit empty allowlist
- **Status:** fixed. **Where:** `agent_memory/review.py`, used by
  `mcp/v3_stdio.py` (`--memory-review assisted`).
- **Evidence:** `ReviewPolicy` documents `approved_ids=None` as "no allowlist"
  and an empty frozenset as "approve nothing". `parse_approved_ids(None)`
  returned `frozenset()`, so assisted review with no `--review-approved-ids`
  reported `eligible: False, pending_approved_count: 0` forever.
- **Impact:** fail-closed (no security hole) but silent: operators saw a review
  queue that never approved anything with no diagnostic.
- **Fix:** `parse_approved_ids` now returns `None` for `None` and keeps an
  explicit empty iterable as "approve nothing"; return type is
  `frozenset[str] | None`.

### M-8 — `write_tx` could raise `no such savepoint` after a handled abort
- **Status:** fixed. **Where:** `agent_memory/tx.py`.
- **Evidence:** inside `write_tx(conn)` → `write_tx(conn, "inner")`, an
  `INSERT OR ROLLBACK` conflict that the block catches itself aborts the whole
  transaction; the nested block then exited normally and `RELEASE SAVEPOINT`
  raised `OperationalError: no such savepoint`, masking the caller's handled
  state. The rollback path was already guarded; the release path was not.
- **Impact:** a caller that legitimately handles a conflict inside a savepoint
  gets what looks like a store bug, which callers wrap into `StorageError`
  (HTTP 503).
- **Fix:** return early when the transaction is already gone, and guard the
  release.
- **Test:** `tests/agent_memory/test_tx.py::test_nested_write_tx_release_survives_a_handled_abort`.

### M-9 — `status.HTTP_413_CONTENT_TOO_LARGE` requires a recent starlette
- **Status:** fixed. **Where:** `api/v3_app.py`.
- **Evidence:** the constant was added in starlette 0.47 (RFC 9110 rename)
  while `pyproject.toml` allows `fastapi>=0.100.0` with no starlette floor;
  simulating an older `status` module made the oversize-body path answer 500
  instead of 413.
- **Fix:** module-level `_HTTP_413_CONTENT_TOO_LARGE = getattr(status,
  "HTTP_413_CONTENT_TOO_LARGE", 413)`.

### M-10 — `HybridMemoryRuntime.apply()` is not atomic across memories and lineage
- **Status:** documented (behaviour kept). **Where:** `hybrid/runtime.py`
  (`apply`, `_persist_plan_derived_relations`).
- **Evidence:** `remember_many_with_active_sources()` commits the memories, then
  lineage edges are written in a second transaction. With a triggered failure in
  the second step: `apply raised: IntegrityError…`, memories present
  (`['source fact', 'derived note']`), `relations: (0, )`, no receipt.
- **Impact:** a lineage failure leaves committed memories without provenance and
  a naive retry inserts the proposals again (no idempotency key), because no
  receipt was returned.
- **Resolution:** the docstring claimed "atomically apply"; it now describes the
  two-phase behaviour and tells callers to re-validate before retrying. A real
  fix needs a store primitive that writes memories and relations in one
  transaction – a deliberate API addition, tracked in §11 Q-1. The raw
  `BEGIN IMMEDIATE`/`commit` in the lineage step was replaced with `write_tx`
  (see L-9), so a future nesting cannot fail with "cannot start a transaction
  within a transaction".

### M-11 — `ScopedGraphIndex.edges()` differs between the incremental and cold paths
- **Status:** documented (behaviour kept). **Where:** `hybrid/graph_builder.py`
  (`_apply_incremental_edge_candidates` vs `_sorted_bounded_edges`).
- **Evidence:** 80 records, one updated, default `max_edges_per_node=8`:
  incremental 247 edges vs cold rebuild 247 edges but a **different** set
  (`('m005','m014')`/`('m029','m076')` vs `('m005','m029')`/`('m014','m051')`).
  With the cap removed (`1000`) both are 408 and identical.
- **Impact:** with the default `persist_projections=False`, a restart starts
  empty and takes the full path, so PPR/`recall_with_plan` results can differ for
  the same database depending on process lifetime and write order.
- **Resolution:** the module docstring now states that `edges()` is "a valid
  bounded graph for this record set", not a byte-stable function of the input,
  and that eviction is arrival-ordered. Making the incremental path re-run the
  full bounded selection is a real change with a performance cost – see §11 Q-2.

---

## 5. Low severity

| ID | Finding | Where | Status |
| --- | --- | --- | --- |
| L-1 | Graph sync missed content/session changes that do not bump `updated_at`: the `content_sha256` disjunct was unreachable behind an early `continue`, and `session_id` was never compared, so stale `follows`/`co_entity` edges survived | `hybrid/graph_builder.py` | fixed (hash computed before the skip test; `scope.session_id` compared) |
| L-2 | Docstring promised an *outgoing* per-node cap; the code caps total incident degree, so hubs whose id sorts late can be pure sinks with 0 outgoing edges | `hybrid/graph_builder.py` | docstring corrected |
| L-3 | `admission._has_high_entropy_token` excluded context words by identity (`w is not raw_word`), so earlier occurrences of an interned token were dropped from the hex/secret windows | `agent_memory/admission.py` | fixed (index-based windows) |
| L-4 | Quarantine/restore state conflicts raised `ValidationError` (422) while `forget` raised `MemoryConflictError` (409); API clients and `except` handlers saw different classes for the same condition | `agent_memory/sqlite_provenance.py` | fixed (all conflicts are `MemoryConflictError`; tests updated) |
| L-5 | `assert isinstance(validated, dict)` was the only guard after metadata validation and disappears under `python -O` | `agent_memory/metadata_validation.py` | fixed (explicit `ValueError`) |
| L-6 | `scope_watermark()` was documented as "monotonic" but derives a component from `MAX(rowid)` of a table whose rowids `physically_erase()` can renumber | `agent_memory/sqlite_store.py` | docstring corrected |
| L-7 | `mnemocore-v3 verify`/`manifest` on a mistyped `--db` created an empty database and reported `Chain valid=True entries=0` with exit 0 | `cli/v3_cli.py` | fixed (require an existing file for the two integrity commands) |
| L-8 | `mnemocore-v3 onboard --answers -` enforced a *character* cap on text-mode stdin, so CRLF→LF translation allowed ≈2× the documented 256 KiB byte cap | `cli/v3_cli.py` | fixed (byte-accurate, `StringIO` fallback kept) |
| L-9 | `_persist_plan_derived_relations` used a raw `BEGIN IMMEDIATE`/`commit` on a possibly reused store connection | `hybrid/runtime.py` | fixed (`write_tx`) |
| L-10 | stdio MCP framing parsed `Content-Length` with `int()` (`1_0`, `+5`, `5.0` accepted) and let the last duplicate header win silently | `mcp/v3_stdio.py` | fixed (`1*DIGIT`, conflicting duplicates rejected) |
| L-11 | `python -m mnemocore.cli.v3_cli` and `python -m mnemocore.mcp.v3_stdio` printed `RuntimeWarning: … found in sys.modules` on every run because each package `__init__` imported the module eagerly | `cli/__init__.py`, `mcp/__init__.py` | fixed (lazy `__getattr__`) |
| L-12 | `scripts/ops/check_links.py` silently skipped link targets containing whitespace and reported `%20`-encoded targets as broken | `scripts/ops/check_links.py` | fixed (match `(…)`, strip title, percent-decode) |
| L-13 | `restrict_bundle_file_permissions` is TOCTOU-racy between `is_symlink()` and `chmod`/`icacls`, and does not reject hardlinks | `agent_memory/portable.py`, `cli/v3_cli.py` | documented risk (local attacker needs write access to the export directory); see §11 Q-6 |
| L-14 | Replaying an identical bundle appended another `bundle_imported` journal entry although nothing was imported, growing the never-pruned journal | `agent_memory/portable.py` | documented (append-only audit is intentionally verbose); see §11 Q-7 |
| L-15 | `derive_provenance`'s comment claims an equal-rank tie-break by enum name, but the value is only used when ranks differ, so a `tool_output` source is relabelled `derived_summary` | `agent_memory/provenance.py` | documented (same rank tier; label-only); comment corrected in the source |
| L-16 | `detect_contradictions` swallows `ValidationError` from `memory.recall`, silently falling back to the 50 most recent records | `agent_memory/conflicts.py` | documented (fallback is fail-open for detection only, never for writes) |
| L-17 | `MemoryStore.recall` protocol advertises `embedder`, but the only implementation raises `ValidationError("embedder is not supported…")` | `agent_memory/store.py` | documented (fail-loud by design) |
| L-18 | `_recall`/`_explain` open their snapshot with a raw `connection.execute("BEGIN")` rather than `write_tx` | `agent_memory/sqlite_recall.py`, `sqlite_explain.py` | documented (safe today: no caller nests them) |
| L-19 | MCP `call_tool` validates fewer constraints than its own JSON Schema advertises (`confidence` range, `delta` finiteness, `expected_version` integer) – the store rejects them later with different wording | `mcp/v3_stdio.py` | documented (no exploit; error text differs by layer) |
| L-20 | Outbound MCP payloads are unbounded (`memory_export` returns the whole scope in one JSON-RPC line) while only inbound framing is capped | `mcp/v3_stdio.py` | documented; see §11 Q-5 |
| L-21 | FastAPI app serves `/docs`, `/redoc`, `/openapi.json` without involving the authorizer and offers no switch to disable them | `api/v3_app.py` | documented (schema disclosure only; deployments front it with auth) – see §11 Q-8 |

---

## 6. Suspected, not proven (reported for the maintainer)

| ID | Suspicion | Where | Why it was not changed |
| --- | --- | --- | --- |
| S-1 | `quantize_binary` maps every exact `0.0` component to bit `1`, so sparse/ReLU embeddings share spurious set bits and 1-bit Hamming screening can over-score unrelated records | `hybrid/semantic.py` | needs an embedding model to measure recall impact; the degenerate all-zero case is already guarded |
| S-2 | `scope_watermark`'s `MAX(rowid)` component can repeat after a file-replacing erase | `agent_memory/sqlite_store.py` | could not be demonstrated (VACUUM kept rowids); documented, see L-6 |
| S-3 | MCP read-only mode still opens (and creates) the store writable, so a write-protected database cannot be served and a mistyped `--db` manufactures an empty store | `mcp/v3_stdio.py` | refusing a missing file broke 7 protocol tests that intentionally run against fresh paths; the docs (README) now state that "read-only" gates the *tool surface*. A true `mode=ro` store is a feature, see §11 Q-9 |

---

## 7. Examined and found correct (not re-audited later)

Storage core: bitemporal half-open predicates at their boundaries (11-case
matrix over a 3-generation supersession chain); lifecycle invariants after
`remember/supersede/quarantine/restore/forget/remember_derived` (deterministic
plus 6 randomised 40-op runs over 2 scopes – exactly one open lifecycle row per
memory, contiguous known-intervals); FTS row set equals
`{status ∈ (active, superseded)}` after every operation; `rebuild()` is
byte-identical for a supersession chain, quarantine+restore, a forgotten record
and a derived memory; every read/write path carries a scope predicate (the three
queries without one validate the row scope and fail closed); every interpolated
SQL fragment is a fixed identifier, a generated `?` list or a module constant –
the only dynamic identifier (savepoint names) is regex-validated; connection
pooling is thread-safe (12 concurrent tasks over 4 stores, no lost rows, no
leaks, `close()` idempotent, revalidation after `os.replace`).

Semantics/security: canonical JSON (sorted keys, duplicate-key and non-finite
rejection, `-0.0` normalisation, depth guards, surrogate rejection); hash-chain
construction and verification (every field re-derived, gaps and reordering
detected, trigger presence *and* trigger SQL compared, both head-anchor
directions, `hmac.compare_digest` everywhere); `verify_commitments` anchoring
semantics; `physically_erase` completeness (canary scan across every table and
every text column, plus raw file bytes: zero hits; VACUUM, integrity check,
foreign-key check, WAL checkpoint, sidecar removal, `BEGIN IMMEDIATE`,
`os.replace` + fsync); hostile-bundle import robustness (10 malformed bundles,
no `KeyError`/`TypeError`/`sqlite3.*` leaks, one transaction); scope isolation in
the utility ledger and review paths; `cache_context` prefix stability and
block-tag capping; admission/conflict determinism; secret-scanner DoS bounds
(100 KB pathological inputs in 0.14–0.52 s).

Hybrid: FTS query building (tokens through `[^\W_]+`, quoted, bound
parameters – verified against `kubernetes OR postgres`, `NEAR(a b)`, `"`, `*`,
`NOT`, `col:`, `***`, CJK – no injection, no cross-scope rows); metadata filter
compiler fuzzed against `matches_metadata` (15 metadata shapes × 22 specs, 0
mismatches); conformal calibration equals brute force over 400 random cases;
BinaryHDV majority/threshold math equals per-bit reference; PPR mass
normalisation, dangling redistribution and scope filtering; `ExactScopeError`
for every projection type; deterministic ranking and tie-breaking; cache
thread-safety with encoders called outside the lock; dream proposal validation
(ids, budgets, grounding, escaping); dream providers' SSRF defences (every
resolved IP validated, socket pinned, redirects refused, 1 MiB cap, redacted
errors); `context_packer` duplicate screening and budget accounting.

Surfaces: scope isolation through REST and stdio MCP with real processes;
authorizer fail-closed semantics (`is not True`, 503 when absent); read-only
tool gating and `_TOOL_ALLOWED_ARGS` equality with each tool schema; no
hash-chain or FTS bypass on any surface; REST store fast-path equals
`HybridMemoryRuntime.open` defaults and closes cleanly; identifier/path
edge cases (`as_uri()` encoding of `#`, space, `%`); CLI argument validation and
exit codes for all handled errors; onboarding idempotence and secret scanning;
export file hygiene (`O_EXCL` temp + fsync + `os.replace` + ACL before content).

Meta: version authority agrees across `_version.py`, `pyproject.toml`,
`server.json`, README badge, `spaces/*` and PyPI 6.2.0; wheel contents are
exactly the 77 `src/mnemocore/**` files plus `py.typed`; clean-venv install
reproduces every `packaging-smoke` assertion; 117 top-level names,
`_MOVED_TO_EXPERIMENTAL` (17) and the deprecation shim match the docs; every
documented single-line import and README/QUICKSTART snippet runs; documented CLI
flows work with their stated exit codes; `MNEMOCORE_*` env vars all exist in
code (including the dynamic `MNEMOCORE_DREAM_*` switch matrix); published
quality/retention/utility numbers reproduce (`retrieval_eval.py`,
`consequence_eval.py`, `agent_memory_release_smoke.py`); tool pins are
internally consistent and match upstream; nothing tracked that `.gitignore`
would exclude; `server.json`, `smithery.yaml`, `glama.json` and the integration
templates all parse and are version-consistent.

---

## 8. Rejected: reported by the audit, then disproved

These were raised during the review and then rejected on evidence. They are
recorded so they are not "re-found" later.

| Claim | Why it is not a defect |
| --- | --- |
| `remember()` with a reused `idempotency_key` and a different payload returns the old record silently | Explicitly tested and intentional: `tests/agent_memory/test_sqlite_store.py::test_idempotent_retry_precedes_new_payload_validation` asserts that an idempotent retry wins over new-payload validation (`" "` plus `NaN` metadata still returns the original). Documented behaviour, not a bug. |
| `rebuild()` should reset every projection including bundle-imported blocks/relations | Blocks are scope-level directives outside per-memory replay (and `memory_blocks` is not rebuilt at all). Only the relation-loss part was a real bug (M-2). |
| The CLI should *return* 2 for unknown flags instead of raising `SystemExit(2)` | `tests/integrations/test_v3_cli.py` and `tests/test_version_contract.py` pin `SystemExit` with code 2 for unknown arguments and code 0 for `--help`/`--version`. argparse convention, documented by tests. |
| Touching half-open temporal windows (`"in March 2026 and Q2 2026"`) should keep the primary window instead of a 1 µs point | The clamp is explicit, documented in `query_parser` and pinned by `test_since_before_same_date_keeps_clamped_non_empty_window` / `test_all_relative_phrases_intersect_and_valid_at_stays_in_window`. The docstring now describes the touching case explicitly instead of changing semantics. |
| MCP should refuse to start when `--db` is missing in read-only mode | Seven protocol/gating tests intentionally run against non-existent paths; the docs never promised file-level read-only. Docs clarified instead (S-3). |
| Unsigned bundle import should skip a `read_only` block and import the memories | `tests/agent_memory/test_rc_integration_security.py::test_unsigned_bundle_rejects_new_read_only_block_and_signed_allows` pins the fail-closed, atomic behaviour and asserts nothing was written. Documented instead (M-5). |

---

## 9. Changes made, file by file

48 files changed, +924/−163, plus one new test module.

| File | Change |
| --- | --- |
| `src/mnemocore/hybrid/eligibility.py` | New shared revision rule: `STATUS_SEVERITY`, `latest_revision()`, `dedupe_latest_revisions()` (H-2) |
| `src/mnemocore/hybrid/{retrieval,graph_builder,sleep,planner,fts_index,dream}.py` | Use the shared rule; graph dirty-check and docstring fixes (H-2, L-1, L-2, M-11 note) |
| `src/mnemocore/hybrid/runtime.py` | `write_tx` for plan lineage; honest `apply()` docstring (L-9, M-10) |
| `src/mnemocore/hybrid/query_parser.py` | Zero-count relative phrases stripped; touching-window clamp documented (L-§5, doc) |
| `src/mnemocore/agent_memory/blocks.py` | Journal every block mutation, `hmac_key` plumbed (H-3) |
| `src/mnemocore/agent_memory/hashchain.py` | Block anchors + block verification in `verify_commitments()` (H-3) |
| `src/mnemocore/agent_memory/sqlite_store.py` | `hmac_key` to block writers, `erase_blocks`, watermark docstring (H-3, M-3, L-6) |
| `src/mnemocore/agent_memory/{store,client}.py` | `erase_blocks` through `MemoryStore`, `AgentMemory`, `SyncAgentMemory`, `MemorySession`, `SyncMemorySession` (M-3) |
| `src/mnemocore/agent_memory/tx.py` | Guarded savepoint release (M-8) |
| `src/mnemocore/agent_memory/untrusted.py` | Comment-marker neutralisation (M-1) |
| `src/mnemocore/agent_memory/sqlite_rebuild.py` | Preserve non-replayable relations (M-2) |
| `src/mnemocore/agent_memory/{sqlite_provenance,review,admission,metadata_validation,portable}.py` | Conflict class, `parse_approved_ids`, identity windows, no bare assert, import error message (L-3, L-4, L-5, M-5, M-7) |
| `src/mnemocore/api/v3_app.py` | `RequestValidationError` handler, `{loc,msg,type}` only, 413 compat constant (H-4, M-9) |
| `src/mnemocore/cli/{__init__,v3_cli}.py` | Lazy package export, existing-DB requirement for `verify`/`manifest`, byte-accurate `--answers` cap, block counters in `verify` (L-7, L-8, L-11, H-3) |
| `src/mnemocore/mcp/{__init__,v3_stdio}.py` | Lazy package export, strict `Content-Length`, duplicate-header rejection (L-10, L-11) |
| `scripts/ops/check_links.py` | Spaced/percent-encoded targets checked (L-12) |
| `pyproject.toml`, `.github/workflows/ci.yml` | Complete sdist contents, sdist assertions, `twine check` in `packaging-smoke` (§1, §10) |
| `README.md`, `SECURITY.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `docs/{EVENTS,FORGETTING,PERFORMANCE,TEST_LANES}.md`, `docs/status/2026-12-15-v6.2.0-status.md` | Documentation aligned with the code (§ below) |
| Tests | `tests/agent_memory/test_blocks_audit.py` (new, 7 tests); additions/updates in `test_tx.py`, `test_provenance_and_quarantine.py`, `test_cognitive_security_audit.py`, `tests/api/test_v3_memories.py`, `tests/hybrid/test_fts_and_abstention.py`, `tests/hybrid/test_query_parser.py`, `tests/hybrid/test_hybrid_security_and_quality_audit.py`, `tests/integrations/test_v3_cli.py`, `tests/integrations/test_v3_stdio_mcp.py` |

Documentation corrections (each verified against the code, not just reworded):

- `docs/EVENTS.md`: `restore()` accepts only `QUARANTINED`; forgetting is
  terminal (`MemoryConflictError`); `rebuild()` preserves non-replayable
  relations.
- `docs/FORGETTING.md`: forget removes the FTS row, so historical
  `known_at` recall does not return it; use `quarantine()`/`restore()` when the
  partition must be reversible.
- `SECURITY.md`: block writes are journaled and verified
  (`block_checked_count` / `block_mismatched_labels`); `erase_blocks=True` is
  reachable from every surface; `read_only` blocks are immutable by design and
  unsigned-bundle restores of such scopes need `signing_key=`.
- `docs/TEST_LANES.md`, `README.md`: counts now match `--collect-only`
  (1 409 collected / 1 408 passed / 1 skipped) and the CI selection is described
  as including the Hypothesis file rather than double counting it.
- `CONTRIBUTING.md`, `docs/TEST_LANES.md`: the documented lint commands include
  `scripts`, matching the `lint` job.
- `docs/PERFORMANCE.md`, `docs/status/2026-12-15-v6.2.0-status.md`: the cited
  benchmark commit `a705eed` does not exist in the repository; provenance now
  cites `c1f401a` and states that latencies were first measured from an
  uncommitted tree and are not bit-reproducible. The mixed ruff versions in the
  lint evidence row are replaced by the pinned `0.17.7`.
- `pyproject.toml` / `ci.yml`: the sdist list is explicit and complete
  (`src/`, `tests/`, `benchmarks/`, `scripts/`, `docs/`, `examples/`,
  `integrations/`, `CHANGELOG.md`, `CONTRIBUTING.md`, `LICENSE`, `README.md`,
  `SECURITY.md`, `pyproject.toml`); the packaging job asserts `docs/CLI.md` and
  a test module are inside the archive and runs `twine check` so a metadata
  regression fails there instead of at release time.

---

## 10. Verification evidence

**Test suite** (CI selection + both benchmark harness modules):

```
1367 passed, 1 skipped   (before, 86.78 % coverage)
 1 failed, 1366 passed   (mid-review coverage run: the flaky timing test, H-5)
1408 passed, 1 skipped   (after, 86.90 % coverage, exit 0)
```

**Static gates after the changes:**

```
ruff check src tests benchmarks scripts        -> All checks passed!
ruff format --check src tests benchmarks scripts -> 160 files already formatted
bandit -ll --skip B101,B601,B608               -> Medium: 0, High: 0 (9 Low, unchanged)
check_links.py                                 -> checked 63 markdown files; 0 broken
gen_reference.py --check                       -> Generated documentation blocks are up to date.
```

`check_links.py` was additionally exercised against a scratch directory with
three relative links - one to a missing file, one whose target contains a space,
one percent-encoded to a space: all three are now reported broken (previously
the last two were silently skipped).

**Packaging:**

```
python -m build                    -> mnemocore-6.2.0.tar.gz + mnemocore-6.2.0-py3-none-any.whl
tar -tzf … | wc -l                 -> 230 entries, 68 under tests/, docs/CLI.md present, py.typed present
twine check dist/*                 -> PASSED (wheel), PASSED (sdist)   [twine 7.0.0]
wheel namelist                     -> 83 files, no tests/, py.typed present, entry_points.txt present
```

**Behaviour probes (independent of the test suite):**

| Probe | Result |
| --- | --- |
| Cross-scope `get`/`explain`/`history` | `MemoryNotFoundError` in every case; `list`/`recall`/`blocks` empty for the foreign scope; same tenant + different agent also isolated |
| Supersede + `valid_at` / `known_at` | old value at 2024-03-01, new value at 2025-01-01, no future knowledge via `known_at` |
| Forced FTS corruption + `rebuild()` | recall empty before, restored after, `rebuild()` reports ≥1 |
| `erase()` byte scan | canary absent from the raw file; unrelated scope untouched |
| Bundle round-trip / tampered body | 2 of 2 imported; tampered body rejected |
| 5 processes × 40 writes | 200 memories, no errors, chain valid |
| 4 threads sharing one store | 60 memories, no errors, chain valid |
| 1 000 writes + 200 recalls | 10.7–12.0 s / 3.6–3.8 s (dominated by the per-operation `wal_checkpoint(TRUNCATE)` + sidecar lock) |
| Untrusted `<!--` / `-->` / `<memory_block>` content | compiled prompt contains exactly one `<!--`, one `-->` and one block tag pair – all the host's |
| Raw `UPDATE memories SET content` | `verify_chain()` valid (content-free by design) but `verify_commitments()` invalid with `mismatched_ids` populated – as documented |
| Raw `UPDATE memory_blocks SET value` | `verify_commitments()` invalid with `block_mismatched_labels == ("persona",)` (new) |

**Known environment limitations of this review:**

- `mypy` cannot execute here (Windows blocks `mypy.fscache`'s compiled DLL:
  `ImportError: DLL load failed while importing fscache: En programkontrollprincip har blockerat den här filen`).
  `[tool.mypy]` was not touched; CI runs plain `mypy` on Linux.
- The local `ruff` is 0.15.17 while the repo pins `>=0.17.7,<0.18`; both agree on
  `ruff check` and `ruff format --check` for the final tree (verified for the
  pre-existing tree by the meta audit with both versions).
- `twine 6.2.0` rejects the project's `Metadata-Version: 2.5`; `twine 7.0.0`
  passes both artifacts, and both workflows install `twine` with `--upgrade`.
- Timings are Windows-native and single-machine; they are useful for
  order-of-magnitude and complexity claims only.

---

## 11. Open questions for the maintainer

Each of these is a product or API decision, not a defect: the code and docs now
agree on the current behaviour.

- **Q-1 (M-10).** Should `HybridMemoryRuntime.apply()` become idempotent and
  fully atomic, i.e. gain a store primitive that writes memories plus
  `derived_from` relations in one transaction (and/or a receipt carrying
  `lineage_written`)?
- **Q-2 (M-11).** Is `ScopedGraphIndex.edges()` contractually equal to a cold
  rebuild for the same record set? If yes, the incremental path must re-run the
  bounded selection (cost: one sort over the touched neighbourhood per sync). If
  no, the new docstring wording should be adopted as the contract.
- **Q-3 (M-4).** Should `read_only` be clearable by the owning agent (or by an
  admin flag) instead of only by `erase(..., erase_blocks=True)`?
- **Q-4 (M-5).** Is "unsigned bundle may not author `read_only` blocks, whole
  import fails" the intended contract, or should such a bundle import the
  memories and skip the block (with a counter in `ImportReport`)?
- **Q-5 (L-20).** Should `memory_export` over stdio be capped by
  `--max-payload-bytes` (refuse with an `isError` result) or streamed/paginated
  instead of returning one multi-GB JSON-RPC line?
- **Q-6 (L-13).** Should `restrict_bundle_file_permissions` open the file with
  `O_NOFOLLOW` + `fchmod` (and reject `st_nlink > 1`) instead of a path-based
  `chmod`/`icacls` after an `is_symlink()` check?
- **Q-7 (L-14).** Should a no-op bundle re-import skip the `bundle_imported`
  journal entry (keeps the audit log shorter) or is append-always-on-purpose the
  desired audit semantics?
- **Q-8 (L-21).** Should `create_v3_app()` expose `enable_docs=False` by default,
  given the authorizer does not guard `/docs`, `/redoc` and `/openapi.json`?
- **Q-9 (S-3).** Is a genuine read-only store mode (`file:…?mode=ro`, refuse a
  missing file) worth adding so `mnemocore-mcp` can serve a write-protected
  database and never manufacture an empty one?
- **Q-10 (S-1).** Does `quantize_binary`'s "exact zero ⇒ bit 1" rule matter for
  your embedding models? A three-state encoding (zero masked out) would need a
  measurement of recall before/after.

---

## 12. Recommended follow-ups (deliberately not done)

1. Atomic plan application (Q-1) and an idempotency key on plan proposals.
2. A shared `latest_revision` rule test in `tests/hybrid/test_quarantine_visibility.py`
   covering *both* iteration orders for the retriever, graph, sleep pool and FTS
   projection in one place (the per-module tests now cover the ones added here).
3. Per-operation `wal_checkpoint(TRUNCATE)` (visible in the write/recall
   latencies above) deserves a measurement with/without it; it is there for
   erasure forensics and durability, not for throughput.
4. Manifest coverage for pinned blocks (a `blocks_digest` in the manifest body,
   with a format bump) if manifests are used as external anchors.
5. A `mode=ro` store mode (Q-9) so read-only surfaces can be pointed at
   read-only media.
6. `twine`/`build` pinning in `release-publish.yml` (it upgrades both
   unpinned; `Metadata-Version` support is the failure mode).
7. A generated `docs/reviews/README.md` index if more review documents are added.

---

## 13. Pass 2 (same session): twenty further findings

A second, harder pass was run after the first round of fixes, this time auditing
the *fixed* state with four parallel specialists (storage core, hybrid stack,
public surfaces, everything-around-the-core) under one instruction: find what
pass 1 missed, and treat the uncommitted changes as the primary suspect. That
instruction paid off: **ten of the twenty findings are defects introduced or
half-finished by pass 1 itself**, including two High-severity ones in the new
pinned-block audit contract.

| Severity | Found | Fixed | Notes |
| --- | ---: | ---: | --- |
| High (P2-1, P2-2) | 2 | 2 | Both in the pass-1 block-audit work |
| Medium (P2-3 … P2-9) | 7 | 7 | Includes one pass-1 regression |
| Low (P2-10 … P2-20) | 11 | 11 | Two were dead code / inert fixes |

Every finding below was reproduced before the fix and is now pinned by a test.

### High

- **P2-1 — `append_block` / `replace_block` / `delete_block` broke a keyed hash
  chain.** `SQLiteMemoryStore` passed its HMAC key only to `_upsert_block`, so on
  a store opened with `hmac_key=`, any append/replace/delete appended an unsigned
  journal entry. From that point `verify_chain()` reported
  `entry_hash mismatch at seq N`, `manifest()` attested `journal_valid=false`,
  and the block half of `verify_commitments()` still said `valid=True` — a
  permanent false tamper alarm with no recovery path. Fixed by threading
  `hmac_key=self._hmac_key` through the three mutators
  (`agent_memory/sqlite_store.py`); test
  `test_every_block_mutator_keeps_a_keyed_chain_valid` covers keyed and unkeyed.
- **P2-2 — `import_bundle()` wrote blocks with no journal anchor.** Block rows
  inserted or updated by a bundle import never got a `block_written` entry, so a
  raw-SQL rewrite of an imported (prompt-injected) block was reported as
  *unanchored* — excluded from `valid`, and invisible in the CLI `verify` line
  and exit code — while a legitimate signed overwrite of an existing block kept
  the stale anchor and raised a **false** tamper verdict. Both branches now
  journal (`agent_memory/portable.py`); tests
  `test_imported_blocks_are_journaled_and_tamper_detected` and
  `test_reimporting_a_bundle_over_an_existing_block_stays_valid`.

### Medium

- **P2-3 — Regression from the pass-1 graph dirty check.** The node's stored
  `session_id` (derived from `scope.session_id` *or* `metadata["session_id"]`)
  was compared with `record.scope.session_id` alone, so a metadata-only session
  id made every record permanently dirty: one write re-extracted entities and
  rebuilt edges for the whole scope. Measured 301x extra `extract_entities`
  calls and 6-7x recall wall-clock (0.69 s vs 0.10 s at 400 records). Fixed by
  comparing against `_extract_session_id(rec)`; test
  `test_metadata_only_session_id_does_not_pin_the_graph_dirty_forever`.
- **P2-4 — `ScopedGraphIndex.sync_records()` still resurrected quarantined
  revisions.** The H-2 "one shared rule" fix converted
  `infer_associative_edges()` but not the production incremental index, which
  kept `latest_by_id[rec.id] = rec` ("last iteration wins"): a historical
  snapshot listing a newer QUARANTINED revision before an older ACTIVE one
  produced a graph node with edges. Fixed with
  `dedupe_latest_revisions(records)`; test
  `test_scoped_graph_index_sync_is_order_independent`.
- **P2-5 — `hybrid/projections.py` had the same last-wins dedupe** in
  `_exact_scope_records`, affecting both the tier and the graph projection.
  Fixed the same way; test
  `test_tier_and_graph_projections_are_order_independent`.
- **P2-6 — Embedding-cache identity was keyed on `id(embedder)`.** For any
  embedder without `model_name` the cache key contained a heap address, which
  CPython reuses: a per-call embedder (explicitly supported) could be served the
  *previous* model's unit vector and sign bits, silently ranking with vectors
  from a model the caller never used (reproduced 20/20 and 10/10). Fixed with a
  never-reused per-object tag from a `WeakKeyDictionary` plus monotonic counter,
  falling back to the address only for non-weakref-able objects
  (`hybrid/semantic.py`); tests
  `test_embedder_identity_is_never_reused_between_live_instances` and
  `test_embedding_cache_does_not_serve_one_model_another_models_vectors`.
- **P2-7 — The sdist shipped a test suite that could not pass.** The pass-1 sdist
  `include` list added `tests/` and `scripts/` under the comment "a source
  distribution must be able to build, run the documented test suite, and serve
  every document the README links to", but left out the root manifests and the
  workflow files those tests read. Unpacking the sdist produced three failures
  (`FileNotFoundError` for `server.json` and two `.github/workflows/*.yml`), and
  the shipped `scripts/ops/check_links.py` exited 1 on the shipped README (three
  broken links). Fixed by adding `server.json`, `smithery.yaml`, `glama.json`,
  `ROADMAP.md`, `spaces/` and `.github/workflows/` to the include list, plus a CI
  step ("Prove the unpacked sdist runs its own suite") that extracts the sdist
  and runs `scripts/ops/check_links.py` plus `pytest tests/deployment
  tests/integrations/test_interfaces_security_audit.py` from it, so the claim is
  enforced rather than asserted. Verified locally: 0 broken links, 27 passed.
- **P2-8 — The HF Space demo's ASI06 tab always raised.** Since the
  provenance-attestation hardening, `metadata={"provenance": ...}` on
  `remember()` is rejected, so tab 3 died on its first call ("caller-supplied
  metadata['provenance'] is not allowed"). Untrusted input and the laundering
  attempt now go through `remember()` plus `remember_derived(..., caveats=...)`,
  which also demonstrates the monotonic cap more honestly: the source stays
  `external_untrusted`, the `user_direct` request is still capped, and the caveat
  is preserved. New `tests/deployment/test_hf_demo_handlers.py` calls every
  handler offline so the Space cannot rot again.
- **P2-9 — CLI text output forwarded untrusted stored content to the terminal.**
  `recall`, `remember` and `blocks list` interpolated stored text verbatim, so a
  hostile write could plant ANSI/OSC sequences (screen clearing, window-title
  spoofing, OSC 52 clipboard writes) that execute in the operator's terminal on
  the next command. `_emit` now runs every text line through
  `strip_invisible(...)` — the same guard the prompt compiler uses — while
  `--json` was already safe because `json.dumps` escapes control characters.
  Test `test_cli_text_output_never_emits_terminal_escape_sequences`.

### Low

- **P2-10** — `MemoryBlock` skipped the lone-surrogate validation every other
  model applies, so block writes leaked a raw `UnicodeEncodeError` instead of
  `ValidationError`. Now validated for `value`, `description`, `label`,
  `scope_key`, `text`, `old_text`, `new_text`, `separator` and
  `owner_agent_id`, and before the SQLite bind.
- **P2-11** — The L-4 conflict-class fix was incomplete: a wrong lifecycle state
  on a derived or plan source still returned `ValidationError` (422) where
  `restore()`/`forget()` return `MemoryConflictError` (409). Both paths now raise
  `MemoryConflictError`; the two plan-apply tests and the provenance test were
  updated with it.
- **P2-12** — `plan_dream()` was quadratic in record count at its own default
  bound (~36 s CPU at `max_records=5_000`; measured 0.43/1.53/5.95/23.07 s for
  500/1 000/2 000/4 000). Clusters are now indexed by content token — exact for a
  strictly positive threshold, since a disjoint token set scores 0 — and a
  `max_comparisons` ceiling (default 2 000 000) raises `DreamError` instead of
  hanging on the inherently bad case where most records share only common words.
- **P2-13** — `run_dream()` could breach its documented "hard ceiling" in one
  call: `allows()` reserved the *requested* cap while `record()` booked the
  provider's *actual* output, so a provider ignoring `max_output_tokens`
  overshot `max_output_tokens` and `max_usd` by 105x while the run continued. An
  over-reservation response is now booked, dropped, and ends the run with
  `stopped_early` plus an error; the `DreamBudget` docstring states the
  semantics.
- **P2-14** — Finite fusion weights could overflow the normalising sum to `+inf`
  (`1e308 + 1e308`), which set all three normalised weights to `0.0` and
  silently zeroed the scorer, so everything abstained. Now rejected at
  construction.
- **P2-15** — `hybrid/query_parser.py` kept a dead `if True:` block from an
  earlier edit: 22 lines under a constant condition, `ruff` clean. Removed.
- **P2-16** — MCP `memory_get` rejected the `include_quarantined` argument that
  `docs/API.md` advertises, which also made quarantined content unreachable over
  MCP: a record could be quarantined but not inspected. Schema and call site now
  support it; test
  `test_memory_get_can_read_a_quarantined_record_for_review`.
- **P2-17** — The M-7 `parse_approved_ids(None)` fix was unreachable from the
  shipped binary: `mnemocore-mcp --memory-review assisted` always built a
  possibly-empty list, so "no allowlist" could never happen and the
  `missing_trusted_approval` reason was dead code. `_run_server` now passes
  `None` when neither `--review-approved-*` flag is given.
- **P2-18** — `docs/TEST_LANES.md` still reported the pre-change run (`1363
  passed`) and overstated that the release workflow runs "the same suites" (it
  omits the two `benchmarks/` harness modules). Both corrected against a
  measured run.
- **P2-19** — `tests/agent_memory/test_blocks_audit.py` ended with
  `assert canonical_sha256({"ok": True})`, an always-truthy padding assertion
  sitting next to a real relation-rebuild assertion. Removed with its import.
- **P2-20** — No `.gitattributes` at all while `core.autocrlf=true` is in use:
  line endings were whatever the editor wrote, and byte-exact tooling (link
  checks, hash fixtures) had no guarantee. Added an explicit attribute file
  (`* text=auto` plus text/binary globs). This pass itself introduced mixed
  endings in six files, which is exactly the failure mode the file prevents.

### Verified correct in pass 2 (do not re-audit)

1. **FTS and store drift:** 120 randomised `remember`/`forget` steps, comparing
   every per-token FTS result set and `document_count` against `memory.list()`
   after each step — zero drift.
2. **Rank determinism:** 25 input shuffles across `convex` and `rrf` over
   score-tied records produced identical id orderings; four fresh runtimes over
   one database agree.
3. **`conformal.py` degenerate input:** `n = 0`, empty grid, `{None}`-only grid,
   `+inf`/`-inf`/NaN grid entries, all-sufficient and all-insufficient samples
   all match the documented rule.
4. **Batch middleware branches** (0 % covered before): non-digit, conflicting
   and duplicated `Content-Length`, streamed oversize, and security headers on
   the middleware's own 400/413 responses are all correct; real bytes are counted
   even when the header lies.
5. **No connection or holder leak** across 5 writes, 5 recalls, 5 404s, 3 deletes
   and lifespan exit (`_CONNECTION_HOLDERS_BY_PATH` empty afterwards), and 16-way
   concurrent REST traffic produced no `database is locked`.
6. **Scope enforcement on every route** (authorize-before-open, 403 unless the
   authorizer returns exactly `True`, identical identifier limits on all
   surfaces) and **MCP schema against implementation** for every tool, including
   boolean, integer and NaN edge values.
7. **Packaging metadata against exports and docs:** wheel contents, five extras,
   `__all__` (117 names, all resolvable), `py.typed`, a coverage gate that really
   fails at 14.9 % on a partial run, and the declared Python 3.10 floor
   (`ast.parse` with `feature_version=(3, 10)` over all 77 modules).
8. **Every documented command** in `docs/CLI.md`, both benchmark dry-runs, both
   `examples/`, and the published numbers in `docs/PERFORMANCE.md` reproduced
   exactly; `consequence_eval.py --json` is byte-identical across runs.
9. **`bandit -ll` is not inert** — a hypothesis this pass disproved before
   reporting it: `-ll` filters severity MEDIUM and above, so a future `eval()`
   would still fail the gate. The 39 `B608` hits are the only MEDIUM+ findings
   and are skipped deliberately.

### Note on the two High findings

They are worth stating plainly: pass 1 added a security control (pinned blocks
inside the audit and erasure contracts) and then bound it to one of the four
write paths and to none of the import path. A user-visible verdict
(`journal_valid=false`, and exit 0 on a tampered block) was wrong in *both*
directions. The lesson recorded for future passes: when a contract is added,
enumerate every writer of the protected table and every reader of the verdict,
and assert the contract from the outside, CLI exit code included — not only at
the call site where the feature was built.
