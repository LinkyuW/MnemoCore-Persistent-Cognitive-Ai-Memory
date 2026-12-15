# Memory Lifecycle, Decay, Quarantine & Cryptographic Erasure — v6.2.0

MnemoCore v6.2.0 replaces legacy spaced repetition with **four explicit, auditable lifecycle and forgetting levers** designed for agent safety, counterfactual quality, and provable GDPR deletion.

---

## 1. Pre-Write Admission Control (`AdmissionFilter`)

Before untrusted or noisy text reaches SQLite, `AdmissionFilter` (or `mnemocore-mcp --admission strict|content`) filters out low-value and hazardous inputs:

- **Secrets & credentials**: Rejects provider API keys, private key headers, bounded-regex URI credentials (ReDoS-safe on multi-hundred-KB payloads), high-entropy tokens, and whitespace-split provider tokens.
- **Stack traces & raw code dumps**: Rejects uncurated multi-frame tracebacks and high-symbol-ratio code pastes.
- **Chitchat & length bounds**: Rejects conversational filler and out-of-range inputs (`AdmissionConfig(min_length=8, max_length=8000)`).
- **Near-duplicate gating**: Compares normalized tokens against up to `dedup_candidate_limit = 200` recent records (`dedup_threshold = 0.88`).

---

## 2. Kind-Aware Ebbinghaus Decay (`DecayConfig.kind_aware()`)

Instead of decaying all memories uniformly, `DecayConfig.kind_aware()` modulates recency retention by `MemoryKind`:

```python
from mnemocore.hybrid.retrieval import DecayConfig

decay = DecayConfig.kind_aware(
    enabled=True,
    min_factor=0.3,
    access_boost_per_hit=0.05,
)
```

Default per-`MemoryKind` half-lives (only `preference` is non-decaying) are listed in [CONFIGURATION.md](CONFIGURATION.md#2-kind-aware-ebbinghaus-decay-decayconfig).

> **Important**: `AbstentionConfig` runs **before** decay and counterfactual utility adjustments, so aged or high-utility memories cannot surface on irrelevant queries.

---

## 3. Bitemporal Invalidation (`supersede`) & OWASP ASI06 Quarantine

### Bitemporal Supersession (`supersede()`)

Facts evolve without destroying audit history:

- Calling `await mem.supersede(old_id, "New value", effective_at=...)` closes the old record's `[valid_from, valid_to)` window (`status = MemoryStatus.SUPERSEDED`) and links a `supersedes` edge in `memory_relations`.
- Current queries exclude `SUPERSEDED` facts; historical `as_of` / `known_at` queries reconstruct what was true at any point in time.

### Soft Deletion (`forget()`)

- Calling `await mem.forget(memory_id, reason=...)` marks `status = MemoryStatus.FORGOTTEN` while keeping immutable `memory_events` and `audit_journal` intact (recoverable via `include_forgotten=True`).
- Forget also drops the record from the FTS5 index, so a later `recall(..., known_at=...)` no longer returns it even though `explain()`/`history()` still describe it. Only supersession keeps historical `recall(..., valid_at=...)` working; forgetting is terminal (`restore()` rejects a `FORGOTTEN` record) — use `quarantine()`/`restore()` for reversible partitioning.

### OWASP ASI06 Quarantine & Blast Radius Forensics (`quarantine()` / `trace_downstream()` / `restore()`)

When a record is suspected of prompt injection, data poisoning, or unverified external taint:

```python
# 1. Inspect every downstream record derived from the suspect root
blast = await mem.trace_downstream(suspect_id)
print(blast.affected_ids, blast.depth_by_id)

# 2. Quarantine the root (blocks recall, default get, list, export, review, and remember_derived)
await mem.quarantine(suspect_id, reason="unverified external claim")

# 3. Restore back to ACTIVE after manual verification
await mem.restore(suspect_id, reason="verified against primary source")
```

- **Strict partitioning**: `QUARANTINED` records are excluded from default `get()` (use `include_quarantined=True` for forensics), `recall()`, `list()`, `export_bundle()`, `remember_derived()`, `MemoryReviewSession`, `compile_cache_stable_context()`, and `memory_fts` rebuilds.
- **Monotonic trust anti-laundering**: `remember_derived()` / `derive_provenance()` enforces the minimum `SourceTrust` rank across all parents (<!-- BEGIN GENERATED: source-trust-order -->`EXTERNAL_UNTRUSTED` < `TOOL_OUTPUT` = `DERIVED_SUMMARY` < `VERIFIED_CODE` < `USER_DIRECT`<!-- END GENERATED: source-trust-order -->), preventing untrusted content from being promoted via summarization.

---

## 4. Counterfactual Utility Retirement & Dormancy

Verified outcomes (`OutcomeSource.COUNTERFACTUAL` / `OutcomeSource.VERIFIED_CHECK`) drive automatic suppression of harmful memories without discarding audit trails:

- **2-distinct-task rule**: `PrunePolicy` requires `>= 2` distinct harmful `task_id`s and posterior `<= 0.3` before setting `retired = 1`.
- **Cross-model isolation**: If a memory helps one model while harming another, global retirement is blocked (`retired = 0`) and `memory_utility_context.hidden` hides it only for the harmed model.
- **Dormancy**: Memories accumulating `>= 30` neutral verified trials with zero helps/hurts are flagged `dormant = 1` in `memory_utility` by `UtilityLedger.prune()`.

---

## 5. Cryptographic GDPR Erasure (`erase()` / `physically_erase()`)

When soft `forget()` is insufficient and content must be **physically purged from disk**:

1. **Coordinated lock**: `database_operation_lock(path)` serializes writers cross-process (with bounded `errno.EDEADLK` retry on Windows `msvcrt.locking`).
2. **Exact-scope row & event purge**: Deletes matching rows from `memories`, `memory_events`, `memory_lifecycle`, `memory_fts`, `memory_evidence`, `memory_relations`, `memory_history`, `memory_commitments` (destroying `content_salt`!), `memory_utility`, `memory_utility_context`, and `memory_outcome_observations`.
3. **Pinned blocks (`erase_blocks`)**: Pinned blocks are retained: scope-wide directives in `memory_blocks` and `memory_block_owners` remain intact unless `physically_erase(..., erase_blocks=True)` is passed (or removed explicitly via `delete_block()`).
4. **FTS5 shadow-table scrub**: Executes `INSERT INTO memory_fts(memory_fts) VALUES('rebuild')` followed by `INSERT INTO memory_fts(memory_fts) VALUES('optimize')` before commit so `memory_fts_data` / `memory_fts_idx` retain zero erased token bytes.
5. **Sidecar scrub, reclaim & atomic swap**: Runs `VACUUM`, `PRAGMA foreign_key_check`, `PRAGMA integrity_check`, `os.fsync`, `0o600` POSIX permissions (`_restrict_file_permissions`), scrubs the `<db>.hybrid.db` projection sidecar atomically before committing the main DB swap, and performs an atomic `os.replace()` over the WAL/SHM-cleared target database. `os.replace()` swaps the file but does not wipe the old file's disk blocks: the previous database's blocks may remain on the underlying storage until the filesystem reuses them, so full-disk or snapshot-level guarantees need encryption or secure-delete at the storage layer.
6. **Content-free `ErasureReceipt`**: Appends a content-free `"erased"` entry to `audit_journal` (`journal_seq`, `journal_hash`, `source_sha256`, `replacement_sha256`, `erased_count`, `retained_count`) so the scope's hash chain stays `100%` valid even though plaintext and cryptographic salts are permanently unrecoverable.

**Supersession & derived-memory cascade**: With `cascade=True`, `erase()` removes the bidirectional `supersedes` component and follows all downstream, transitive `derived_from` links — covering both `memory_relations` `derived_from` edges and metadata-only `provenance.derived_from` references — so `remember_derived()` summaries of erased content are erased with their sources. When supersession or derived dependents exist, `cascade=True` is required; otherwise the call fails with "Erasure would leave dependent memories (supersession or derived); pass cascade=True". The derived cascade only goes downstream: erasing a derived summary does not pull in its sources.

**Limits**: pinned blocks are retained unless `erase_blocks=True`, and `os.replace()` does not wipe the old database file's disk blocks, so erased bytes may persist on the underlying storage until the filesystem reuses them.

See [EVENTS.md](EVENTS.md) for how `audit_journal` and deterministic replay work alongside erasure.
