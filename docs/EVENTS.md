# Immutable Event Log, Replay & Hash-Chained Audit Journal — v7.0.0

MnemoCore v7.0.0 persists every memory mutation as an **immutable append-only event** paired with a **content-free, hash-chained audit journal** inside SQLite Schema v3. There are no legacy Redis event buses or external webhook workers required.

---

## 1. Immutable Memory Event Log (`memory_events`)

Every lifecycle transition appends a row to `memory_events` with a `MemoryEventType`:

| `MemoryEventType` | Triggering Operation | Resulting `MemoryStatus` / Effect |
| --- | --- | --- |
| `remembered` | `remember()`, `remember_many()`, `remember_derived()`, `observe()` | Creates `ACTIVE` memory (and `derived_from` relations when derived). |
| `reinforced` | *Reserved, not emitted in 7.0.0.* No `reinforce()` method exists and no code path appends this event. | Defined in `MemoryEventType` for forward compatibility only. |
| `superseded` | `supersede()` | Closes old `[valid_from, valid_to)` window (`SUPERSEDED`) and inserts successor. |
| `contradicted` | *Reserved, not emitted in 7.0.0.* No `contradict()` method exists. Contradiction detection (`find_contradictions()` / `detect_contradictions()`) only reports candidates and never appends this event. | Defined in `MemoryEventType` for forward compatibility only. `MemoryStatus.CONTRADICTED` is likewise not set by any 7.0.0 operation. |
| `quarantined` | `quarantine()` | Partitions record (`QUARANTINED`) out of default `get()`, `recall()`, `list()`, `export_bundle()`, `remember_derived()`, and `MemoryReviewSession`. |
| `forgotten` | `forget()` | Soft-deletes record (`FORGOTTEN`); still readable with `include_forgotten=True`. |
| `restored` | `restore()` | Restores a `QUARANTINED` record back to `ACTIVE`. Forgetting is terminal: `restore()` on a `FORGOTTEN` record raises `MemoryConflictError`. |

### Immutability & Deterministic Replay (`rebuild()`)

- SQLite triggers prevent direct `UPDATE` and `DELETE` mutations on `memory_events`.
- Calling `await mem.rebuild()` (`mnemocore.agent_memory.sqlite_rebuild`) replays `memory_events` deterministically in chronological order to reconstruct `memories`, `memory_lifecycle`, `memory_history`, `memory_relations` (including `derived_from` edges for surviving sources), and `memory_fts`. Relations whose type no event records (for example a `related_to` edge stored by `import_bundle()`) are preserved unchanged, because replay cannot recreate them:
  - `QUARANTINED` status is preserved identically across rebuilds.
  - `QUARANTINED` records are excluded from `memory_fts` during rebuild.
  - Existing `memory_commitments` salts and `audit_journal` entries remain untouched.

---

## 2. Salted Content Commitments (`memory_commitments`)

On write, MnemoCore generates a per-memory 256-bit random salt (`generate_salt()`) and stores a domain-separated SHA-256 digest:

```text
commitment = SHA-256("mnemocore:commit:v1:" || salt || "\x00" || content)
```

- Verified in constant time via `verify_salted_commitment(salt, content, expected_commitment)`.
- Neither plaintext content nor `content_salt` ever enters `audit_journal` or `manifest()`.
- Physical GDPR erasure (`erase()`) deletes the `memory_commitments` row (destroying the salt) while leaving the historical digest inside `audit_journal` verifiable against the chain.

---

## 3. Hash-Chained Audit Journal (`audit_journal`)

Each `MemoryScope` maintains an independent, contiguous `seq = 1, 2, ...` chain starting from `GENESIS = "0" * 64`.

### Digest & Keying Options

- **Default (unkeyed SHA-256)**: `compute_entry_hash(...)` hashes canonical JSON (`canonical_dumps`) over `scope_key`, `seq`, `entry_id`, `event_type`, `memory_id`, `commitment`, `payload`, `prev_hash`, and `created_at`.
- **Keyed HMAC-SHA256 (`hmac_key`)**: Pass `hmac_key: bytes | str` to `append_journal_entry(..., hmac_key=key)`, `compute_entry_hash(..., hmac_key=key)`, and `verify_chain(..., hmac_key=key)`. An attacker with DB write access cannot forge or recompute valid chain links without the external HMAC key.

### Trigger & Anti-Truncation Verification (`verify_chain()`)

```python
from mnemocore.agent_memory.hashchain import verify_chain

result = verify_chain(
    conn,
    scope.scope_key,
    hmac_key=audit_key,            # optional bytes | str
    expected_head_hash=anchor,     # optional 64-hex external head anchor
    verify_triggers=True,          # default True
)
assert result.valid is True
```

`verify_chain(...)` checks:

1. **Sequence contiguity**: Rejects gaps, duplicates, or reordered `seq` values (`broken_seq`).
2. **Hash linkage & payload integrity**: Validates `prev_hash`, canonical JSON `payload_json`, and `entry_hash` in constant time (`_is_valid_hex_digest` + `hmac.compare_digest`).
3. **Immutability triggers (`verify_triggers=True`)**: Verifies both `trg_audit_journal_immutable_update` and `trg_audit_journal_immutable_delete` exist on `audit_journal` in `sqlite_master`.
4. **Head-hash anchoring (`expected_head_hash`)**: Compares the final `head_hash` against an externally stored anchor via hex-validated `hmac.compare_digest` to detect silent tail truncation.

---

## 4. Content-Free Self-Hashing Manifest (`manifest()`)

`await mem.manifest()` (`build_manifest(conn, scope)` / `mnemocore-v3 manifest`) produces a `StoreManifest` (`mnemocore-manifest-1`) containing:

- `schema_version` (`3`), exact `scope`, and counts by `MemoryStatus` (`active`, `superseded`, `contradicted`, `quarantined`, `forgotten`)
- `journal_valid`, `journal_entry_count`, `journal_head_seq`, `journal_head_hash`, and `commitment_count`
- Deterministic `manifest_hash` verified via `verify_manifest(manifest)`

No memory content, salts, or raw metadata appear anywhere in the manifest or audit journal.

See [FORGETTING.md](FORGETTING.md) for how `erase()` updates `audit_journal` cleanly via `ErasureReceipt`, and [CLI.md](CLI.md) for `mnemocore-v3 verify` and `mnemocore-v3 manifest`.
