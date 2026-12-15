# Stabilization Phase 1 — Integrity & Security Claims Implementation Plan

**Status:** Completed (Tasks 0–5 and 7 landed; Task 6 was reverted as a false positive while retaining its order-invariance regression tests).

**Goal:** Make every integrity and security guarantee MnemoCore publishes actually hold, or narrow the published claim, without changing the schema version.

**Architecture:** These are targeted fixes inside the existing modules (`hashchain`, `sqlite_writes`, `portable`, `erasure`, `mcp/v3_stdio`, `hybrid/context_packer`), plus one new verification entry point (`verify_commitments`) exposed through the store, the client and the CLI. No schema changes: SCHEMA_VERSION 3 stays frozen and the manifest format stays `mnemocore-manifest-1`.

**Tech Stack:** Python 3.10+ standard library, SQLite/FTS5, pytest with `asyncio_mode = "auto"`.

**Spec:** `docs/superpowers/specs/2026-12-14-stabilization-review.md` (findings F1.1–F1.7).

## Global Constraints

- Zero runtime dependencies in core: `dependencies = []` in `pyproject.toml` stays empty.
- `SCHEMA_VERSION = 3` and `MANIFEST_FORMAT = "mnemocore-manifest-1"` are unchanged.
- Python floor is 3.10: no 3.11+ syntax or stdlib APIs.
- Every change must pass the CI lint lane on the changed files: `black --target-version py310`, `isort --profile black`, `flake8 --max-line-length=120 --extend-ignore=E203,W503,C901,E704`, `ruff check`, and `mypy src/mnemocore --ignore-missing-imports`.
- Full CI test lane after each task: `pytest tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment/test_agent_memory_release_smoke.py tests/deployment/test_release_automation_contracts.py tests/test_version_contract.py tests/test_binary_hdv_properties.py benchmarks/test_agent_memory_baseline.py -q`. On Windows add `--basetemp=<scratch dir>` to avoid the pytest-current symlink PermissionError.
- Behavior changes that break existing tests are intentional only where a task says so. Update those tests in the same commit and say why in the commit message.

## Decisions to confirm before execution

1. **F1.2:** supersede replacements become `EXTERNAL_UNTRUSTED`, the same as a plain `remember`, instead of inheriting the source's trust. The plan includes no trusted-caller opt-in (YAGNI). Add one later if a real caller needs it.
2. **F1.3b:** an unsigned bundle may *create* new blocks but never *overwrite* an existing differing block, unless `overwrite_blocks=True` is passed. Blocks that are skipped are counted in `ImportReport.blocks_skipped`.
3. **F1.3:** `trust_ledger=True` keeps working without a signature. It is already an explicit opt-in, and existing backup/restore flows rely on it. Only SECURITY.md is updated to say it trusts the bundle.

## Review Focus

- **Legacy stores migrated from schema v2, with no per-memory journal entry:** `verify_commitments` must report them as `unanchored`, not as invalid. Task 1 pins this.
- **Bundle-imported memories, which are anchored only by the bundle-level journal entry:** these must also count as unanchored and valid. Task 1 pins this.
- **Erasing a derived summary itself:** the derived cascade only goes downstream, so this must not pull in its sources. Task 4 pins this.
- **Re-importing the same bundle when a block is unchanged:** this must still count as a no-op skip, not as `blocks_skipped`. Task 3 pins this.
- **MCP client that sends no `model_id` at all:** outcomes must keep recording under the session model. Task 5 pins this.

---

### Task 0: Commit the already-landed top-3 fixes as the baseline (Completed)

**Files:** the current working tree: F0.1–F0.3 and the user's earlier uncommitted changes.

- [x] **Step 1:** Run the full CI test lane. Expected: `1052 passed, 1 skipped` (or more).
- [x] **Step 2:** Commit in two commits so history stays reviewable:
  - **First commit:** `refactor(validation): extract shared bounded metadata validator`. It contains `agent_memory/metadata_validation.py`, `api/routes/v3_memories.py`, `mcp/v3_stdio.py`, `integrations/bridge.py`, `integrations/crewai.py`, `agent_memory/blocks.py`, `hybrid/query_parser.py`, `hybrid/semantic.py`, and `hybrid/planner.py`'s entity change.
  - **Second commit:** `fix(security,perf): linear snake_case regex, hybrid query cap, keyed chain in provenance paths, rowid FTS deletes`. It contains everything else, including the three new and extended test files.
  - `planner.py` holds changes for both commits. Stage the entity hunk with the first commit (`git add -p`).

### Task 1: Commitment verification (F1.1) (Completed)

**Files:**
- Modify: `src/mnemocore/agent_memory/hashchain.py`
- Modify: `src/mnemocore/agent_memory/sqlite_store.py`
- Modify: `src/mnemocore/agent_memory/client.py`, for `AgentMemory` and `SyncAgentMemory`
- Modify: `src/mnemocore/cli/v3_cli.py`, for the `verify` command
- Modify: `src/mnemocore/agent_memory/__init__.py`, to export the new names
- Test: `tests/agent_memory/test_commitment_verification.py` (new)

**Interfaces:**
- Produces, in `hashchain.py`:
  ```python
  @dataclass(frozen=True)
  class CommitmentVerificationResult:
      scope_key: str
      valid: bool
      checked_count: int
      mismatched_ids: tuple[str, ...]   # row != stored commitment, or commitment != minting journal entry
      missing_ids: tuple[str, ...]      # memory row with no memory_commitments row
      unanchored_ids: tuple[str, ...]   # no per-memory journal entry (v2-migrated or bundle-imported); not a failure

  def verify_commitments(conn: sqlite3.Connection, scope_key: str) -> CommitmentVerificationResult
  ```
- `valid` is `not mismatched_ids and not missing_ids`. All id tuples are sorted.
- The minting journal entry is the lowest-`seq` `audit_journal` row with this `scope_key`, this `memory_id` and a non-null `commitment`. That row is the `remembered` entry, or the `superseded` entry for a replacement. Compare its `commitment` with `memory_commitments.content_hash` using `hmac.compare_digest`. When its `payload_json` has a `metadata_hash`, compare that too.
- Recompute `salted_commitment(content_salt, memories.content)` against `content_hash`, and `salted_commitment(content_salt, memories.metadata_json)` against `metadata_hash`. Use `verify_salted_commitment` for both.
- Produces: `SQLiteMemoryStore.verify_commitments(scope: MemoryScope) -> CommitmentVerificationResult` (runs via `_with_conn`), `AgentMemory.verify_commitments() -> CommitmentVerificationResult`, and the sync twin `SyncAgentMemory.verify_commitments()`.
- CLI: `mnemocore-v3 verify` runs both checks. JSON output becomes `{"chain": asdict(chain), "commitments": asdict(commitments)}`. The text output adds the line `Commitments valid=<bool> checked=<n> mismatched=<n> missing=<n> unanchored=<n>`. The exit code is 0 only if both are valid.

- [x] **Step 1: Write the failing tests** in `test_commitment_verification.py`:
  - `test_untouched_store_verifies(tmp_path)`: remember 2, supersede 1, quarantine plus restore 1. Then `verify_commitments` gives `valid is True`, `checked_count == 3`, and all id tuples `== ()`.
  - `test_content_tamper_detected(tmp_path)`: remember, then `UPDATE memories SET content='forged' WHERE id=?` via raw sqlite3. Expect `valid is False` and `mismatched_ids == (rec.id,)`.
  - `test_metadata_trust_escalation_detected(tmp_path)`: remember, then rewrite `metadata_json` to add `{"provenance": {"source_trust": "user_direct", "attested": true}}`. Expect `mismatched_ids == (rec.id,)`.
  - `test_recomputed_commitment_row_caught_by_journal_anchor(tmp_path)`: tamper with the content, then recompute `content_hash` from the stored salt and `UPDATE memory_commitments`. Expect `mismatched_ids == (rec.id,)`.
  - `test_missing_commitment_row_is_invalid(tmp_path)`: `DELETE FROM memory_commitments WHERE memory_id=?`. Expect `missing_ids == (rec.id,)` and `valid is False`.
  - `test_bundle_imported_memories_are_unanchored_not_invalid(tmp_path)`: export from one store and import into another (reuse the setup of `tests/agent_memory/test_portable_bundle.py::test_export_verify_import_roundtrip_and_rebuild`). Expect `valid is True` and `set(unanchored_ids) == imported ids`.
  - `test_cli_verify_fails_on_tampered_content(tmp_path, capsys)`: call `v3_cli.main(["verify", "--db", str(db), ...scope args..., "--json"])` after a content tamper. Expect the return value `1` and `json.loads(out)["commitments"]["valid"] is False`. Copy the argument pattern from `tests/integrations/test_v3_cli.py`.
- [x] **Step 2:** Run `pytest tests/agent_memory/test_commitment_verification.py -q`. Expected: it fails with `ImportError: cannot import name 'verify_commitments'`.
- [x] **Step 3:** Implement `verify_commitments` and the wrappers listed under Interfaces. Read rows in one query that joins `memories` with a `LEFT JOIN memory_commitments` on `memory_id`, filtered by `scope_key`. Read the anchors in one query with `MIN(seq)` grouped by `memory_id`.
- [x] **Step 4:** Run the new tests, then the full CI lane. Expected: PASS.
- [x] **Step 5:** Commit: `feat(integrity): verify salted content commitments against stored rows and journal anchors`.

### Task 2: No trust laundering through supersede (F1.2) (Completed)

**Files:**
- Modify: `src/mnemocore/agent_memory/sqlite_writes.py`, in `_derive_supersede_provenance`
- Test: `tests/agent_memory/test_provenance_and_quarantine.py`, by extending it

**Interfaces:**
- Consumes: `derive_provenance(sources, requested_trust=...)` and `extract_provenance(record)` from `provenance.py`.
- Produces: `_derive_supersede_provenance(source: MemoryRecord) -> Provenance`. It always requests `SourceTrust.EXTERNAL_UNTRUSTED` and returns `attested=False`. `derived_from` and the caveats behave as before.

- [x] **Step 1: Write the failing test** `test_supersede_never_inherits_source_trust_or_attestation`:
  - Create a `user_direct` and attested source the same way the existing signed-import test does (`tests/agent_memory/test_portable_bundle.py::test_signed_import_marks_attested_and_keeps_trust`), then supersede it.
  - Assert `extract_provenance(replacement).source_trust is SourceTrust.EXTERNAL_UNTRUSTED`.
  - Assert `.attested is False`.
  - Assert `.derived_from == (source.id,)`.
  - Assert the source caveats ⊆ the replacement caveats.
- [x] **Step 2:** Run it. Expected: FAIL, because the trust is `user_direct`.
- [x] **Step 3:** Change `_derive_supersede_provenance` as described under Interfaces, and rewrite its docstring to state the rule.
- [x] **Step 4:** Run the full CI lane. Any existing assertion that a replacement keeps the source's trust is now intentionally wrong: grep `tests/agent_memory/test_cache_context.py`, `test_portable_bundle.py` and `test_provenance_and_quarantine.py`. Update it to `EXTERNAL_UNTRUSTED`. Expected: PASS.
- [x] **Step 5:** Commit: `fix(provenance): supersede replacements no longer inherit source trust or attestation`.

### Task 3: Unsigned bundle import hardening (F1.3) (Completed)

**Files:**
- Modify: `src/mnemocore/agent_memory/portable.py`, for `import_bundle`, `ImportReport` and `_normalize_imported_provenance`
- Modify: `src/mnemocore/agent_memory/client.py`, for `AgentMemory.import_bundle` and the sync twin
- Modify: `src/mnemocore/agent_memory/sqlite_store.py`, in `import_bundle`, to forward `overwrite_blocks`
- Test: `tests/agent_memory/test_portable_bundle.py`, by extending it

**Interfaces:**
- `import_bundle(..., overwrite_blocks: bool = False)` is added after `caller_agent_id` in `portable.py`, and is forwarded by `SQLiteMemoryStore.import_bundle`, `AgentMemory.import_bundle` and `SyncAgentMemory.import_bundle`.
- `ImportReport` gains `blocks_skipped: int = 0`, which is also present in `to_dict()`.
- For an existing block with different content, an unsigned bundle without `overwrite_blocks` increments `blocks_skipped` and leaves the block unchanged. A verified `signing_key` or `overwrite_blocks=True` keeps today's behavior, with the read-only and owner checks unchanged.
- `memory_lifecycle.known_from` and the REMEMBERED event's `occurred_at` are set to the import timestamp (`now_str`). `memories.created_at`, `observed_at`, `valid_from` and `valid_to` keep the bundle values.
- If appending `IMPORTED_UNTRUSTED_CAVEAT` would exceed `MAX_CAVEAT_COUNT`, raise `BundleError(f"{loc}.metadata.provenance has too many caveats to mark as imported")` before any write.
- In the `AgentMemory.import_bundle` fallback branch that calls `portable.import_bundle` directly, pass `journal_hmac_key=self._store._hmac_key`.

- [x] **Step 1: Write the failing tests:**
  - `test_unsigned_import_does_not_overwrite_existing_block`:
    - Set up a destination that has block `persona` = "operator text", and a bundle that has `persona` = "attacker text".
    - Import unsigned. Expect `report.blocks_skipped == 1` and the block value still "operator text".
    - Import again with `overwrite_blocks=True`. Expect the value "attacker text".
  - `test_identical_block_reimport_is_not_counted_as_skipped`: the roundtrip re-import gives `blocks_imported == 0` and `blocks_skipped == 0`.
  - `test_import_sets_known_from_to_import_time`:
    - Use a bundle whose memory `created_at` is `2020-01-01T00:00:00Z`.
    - After the import, `SELECT known_from FROM memory_lifecycle WHERE memory_id=?` is ≥ the test's start time.
    - `memories.created_at` still starts with `2020-01-01`.
  - `test_caveat_overflow_raises_bundle_error`: use a provenance with exactly 64 caveats, unsigned. Expect `pytest.raises(BundleError, match="too many caveats")` and `0` memories after the call.
  - `test_client_import_fallback_keeps_keyed_chain_valid`: open a keyed store with `SQLiteMemoryStore.open(path, hmac_key=k)` and wrap it in `AgentMemory`. Force `memory._store_import_bundle_supports_extended = False`, call `import_bundle(bundle, allow_rescope=True)`, then `verify_chain()`. Expect `.valid is True`.
- [x] **Step 2:** Run them. Expected: all five FAIL.
- [x] **Step 3:** Implement the changes listed under Interfaces.
- [x] **Step 4:** Run the full CI lane. Any existing test asserting that the lifecycle `known_from` equals the bundle time is intentionally updated. Expected: PASS.
- [x] **Step 5:** Commit: `fix(portable): unsigned bundles cannot overwrite blocks or backdate knowledge time`.

### Task 4: Erasure follows derived memories (F1.4) (Completed)

**Files:**
- Modify: `src/mnemocore/agent_memory/erasure.py`, in `_component` and the error message in `physically_erase`
- Test: `tests/agent_memory/test_erasure.py`, by extending it

**Interfaces:**
- `_component(connection, scope_key, requested) -> set[str]` keeps its signature.
- It walks `supersedes` edges undirected, as today, plus `derived_from` edges downstream only. A `derived_from` row has `source_id` = the derived memory and `target_id` = its source, so it walks from a `target_id` in the set to the `source_id`. The walk is transitive.
- The error text without cascade becomes `"Erasure would leave dependent memories (supersession or derived); pass cascade=True"`, still raised as `MemoryConflictError`.

- [x] **Step 1: Write the failing tests:**
  - `test_erase_source_requires_cascade_when_derived_exists`: remember A, then `remember_derived("summary of A", source_memory_ids=[A.id])` gives D. `erase([A.id])` raises `MemoryConflictError` matching "derived". `erase([A.id], cascade=True)` gives a receipt whose `set(memory_ids) == {A.id, D.id}`, and the file bytes contain neither content string.
  - `test_erase_derived_only_does_not_pull_sources`: `erase([D.id])` succeeds without cascade, and A is still recallable.
  - `test_erase_cascades_transitively_through_derived_chain`: build A, then D1 derived from A, then D2 derived from D1. `erase([A.id], cascade=True)` erases all three.
- [x] **Step 2:** Run them. Expected: FAIL.
- [x] **Step 3:** Load both edge types in one query: `relation_type IN ('supersedes','derived_from')`. Build the undirected adjacency for `supersedes` and the directed `target → source` adjacency for `derived_from`, then run the same stack walk.
- [x] **Step 4:** Run the full CI lane. Expected: PASS.
- [x] **Step 5:** Commit: `fix(erasure): cascade erasure to derived memories downstream of erased sources`.

### Task 5: MCP outcome `model_id` bound to the session (F1.5) (Completed)

**Files:**
- Modify: `src/mnemocore/mcp/v3_stdio.py`, in the `memory_record_outcome` branch of `call_tool`
- Test: `tests/integrations/test_v3_stdio_mcp.py`, by extending it

**Interfaces:**
- When `model_id` is supplied, it must equal `self._model_id`, the pinned model or the `clientInfo.name` from `initialize`. Otherwise raise `ValueError(f"'model_id' {normalized!r} does not match this session's model {self._model_id!r}")`.
- When `self._model_id` is `None`, any supplied `model_id` is rejected with `ValueError("'model_id' is not accepted: this session has no model identity")`.
- When `model_id` is omitted, behavior is unchanged.

- [x] **Step 1: Write the failing tests:**
  - `test_record_outcome_rejects_foreign_model_id`: after `initialize` with `clientInfo.name="claude-code"`, a call with `model_id="other-model"` gives a result with `isError` true and text containing "does not match".
  - `test_record_outcome_rejects_model_id_without_session_identity`.
  - `test_record_outcome_without_model_id_uses_session_model`: the stored observation's `model_id == "claude-code"`.
  - Copy the server construction and the `--allow-write` setup from the existing outcome tests in this file.
- [x] **Step 2:** Run them. Expected: the first two FAIL.
- [x] **Step 3:** Implement the rule. Update the tool schema description of `model_id` to say it must match the session.
- [x] **Step 4:** Run the full CI lane. Expected: PASS.
- [x] **Step 5:** Commit: `fix(mcp): bind outcome model_id to the session model identity`.

### Task 6: Packer redundancy checked against the whole selection (F1.6) (Reverted — false positive)

> **Resolution:** Reverted in commit `941da79` (`revert(packer): keep original redundancy filter; retain order-invariance regression tests`). Finding F1.6 was a false positive: the original redundancy filter already satisfied the required guarantees, so the code change from `db239b0` was reverted while keeping the new order-invariance regression tests.

**Files:**
- Modify: `src/mnemocore/hybrid/context_packer.py`, in the greedy loop of `pack_context` (around lines 490–528) *(reverted)*
- Test: `tests/hybrid/test_context_packer.py`, by extending it *(regression tests retained)*

**Interfaces:**
- `pack_context` keeps its signature.
- A candidate is infeasible this round if `_is_redundant_pair(cand, s, redundancy_threshold)` holds for **any** `s` in `selected`.
- Redundant candidates are skipped for that round but are not counted again in later rounds. `skipped_redundant` counts distinct candidate ids.
- `remaining` drops only the chosen candidate and over-budget candidates. Budget only shrinks, so an over-budget candidate stays out.

- [x] **Step 1: Write the regression tests** (`tests/hybrid/test_context_packer.py`, retained after revert):
  - `test_near_duplicate_of_earlier_selection_is_excluded`: items A (score 0.9), X (0.8, unrelated) and A′ (0.7, near-duplicate of A), with a budget that fits all three. The packed ids contain A and X but not A′.
  - `test_pack_result_is_invariant_to_input_order`: the same three items in all 6 permutations give the same packed id set.
- [~] **Steps 2–5:** Initially implemented (`db239b0`) and subsequently reverted (`941da79`) after confirming F1.6 was a false positive; the original redundancy filter was kept intact with the regression tests passing.

### Task 7: Align the docs with the code and with Phase 1 guarantees (F1.7) (Completed)

**Files:**
- Modify: `README.md`, `SECURITY.md`, `docs/FORGETTING.md`, `docs/PERFORMANCE.md`, `docs/V3_HYBRID_RUNTIME.md`, `docs/CLI.md`
- Modify: the docstrings in `src/mnemocore/hybrid/retrieval.py` (~line 798) and `src/mnemocore/hybrid/fts_index.py` (line 7)
- Modify: `CHANGELOG.md`

- [x] **Step 1: Fix the numbers:**
  - `max_entity_df_ratio` is `0.5`, with no `min(500, …)` cap. This affects PERFORMANCE.md:73 and V3_HYBRID_RUNTIME.md:102.
  - The runtime prefilter default is `DEFAULT_RUNTIME_PREFILTER_THRESHOLD = 1_500`; `HybridRetriever` defaults to `1_000`. Say both.
  - The RRF boost formula is `divisor / (rrf_k + rank)`. This affects V3_HYBRID_RUNTIME.md:93 and the retrieval.py docstring.
- [x] **Step 2: Narrow the FTS claim.** In the fts_index.py docstring and the README FTS note, replace "identical exact-scope guarantees" with "the same exact-scope isolation". List the known scoring differences: the IDF formula, stopword removal, and diacritic folding.
- [x] **Step 3: Rewrite the security claims:**
  - **SECURITY.md:** document `verify_commitments` and the `verify` CLI exit code, and the rule that supersede replacements are `external_untrusted`. Also cover the unsigned-bundle rules: capped trust, no block overwrite without `overwrite_blocks`, import-time `known_from`. State explicitly that `trust_ledger=True` trusts the bundle's utility data, and that an unkeyed chain plus commitments protects only against accidents, not a DB-write attacker; for that you need `hmac_key` with an external head anchor.
  - **FORGETTING.md:** document the derived-memory cascade, that pinned blocks are retained, and that `os.replace` does not wipe the old disk blocks.
- [x] **Step 4:** In the CLI docs, document the new `verify` JSON shape `{"chain", "commitments"}`. In `CHANGELOG.md`, add an Unreleased entry listing F0.1–F0.3 and F1.1–F1.6, and mark the behavior changes of Tasks 2, 3 and 5 as **Behavior change**.
- [x] **Step 5:** Run `pytest tests/test_version_contract.py tests/deployment -q`. Some deployment contract tests read the docs. Expected: PASS.
- [x] **Step 6:** Commit: `docs: align performance numbers and security guarantees with phase 1 behavior`.

---

## Later phases (each gets its own plan once Phase 1 is merged)

- **Phase 2 — mixed-load performance**, spec section "Phase 2":
  - Make reads lock-free, and keep the cross-process lock only for erase and migration, with a timeout.
  - Drop the per-write `wal_checkpoint(TRUNCATE)`.
  - Cache entities and HDV per record and update the FTS index incrementally in the runtime.
  - Use `asyncio.to_thread` for CPU-bound retrieval.
  - Batch the UtilityLedger queries and bound the `add_one` probe in `sleep`.
  - Entry criterion: a mixed read/write benchmark at 1k, 5k and 10k records, added to `benchmarks/production_bench.py` first, so every change is measured.
- **Phase 3 — consolidation**, spec section "Phase 3":
  - A single remember write path.
  - A handler registry in MCP, with `v3_stdio.py` split into framing, tools and server.
  - Deduplicated sync and async clients.
  - Repo hygiene and strict mypy in CI.
  - The remaining lower-severity correctness items.
