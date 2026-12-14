# Security Policy

## Supported Versions

This repository is currently in beta.
Security fixes are handled on the latest `main` branch.

## Reporting a Vulnerability

Please report vulnerabilities privately to:
- Robin@veristatesystems.com

Include:
- Affected component/file
- Reproduction steps
- Impact assessment
- Suggested remediation (if available)

## Disclosure Policy

- Please do not open public issues for unpatched vulnerabilities.
- We aim to acknowledge reports quickly and coordinate responsible disclosure.

## Audit hash chain — exact guarantees

Each scope's `audit_journal` is an append-only hash chain. The guarantees differ
by mode, and `verify_chain()` reports which mode it ran in via the result's
`keyed` flag:

- **Unkeyed (default, backward compatible).** `entry_hash = SHA-256(canonical(entry))`.
  This is tamper-evident against **accidents and corruption outside the database
  file**, but **NOT against an attacker who can write to the database**: such an
  attacker can drop the immutability triggers, rewrite rows, and recompute the
  whole chain, and the rows alone would still verify. `verify_chain()` therefore
  reports `keyed=False` in this mode.
- **Keyed (opt-in).** Pass `hmac_key=` to `append_journal_entry()` /
  `verify_chain()` and `entry_hash = HMAC-SHA256(key, canonical(entry))`. This is
  tamper-evident against database writers **who lack the key**; verification fails
  on any mismatch. The result reports `keyed=True`.
- **Trigger presence is re-checked at verification time.** The
  `trg_audit_journal_immutable_update` / `trg_audit_journal_immutable_delete`
  triggers (`hashchain.REQUIRED_AUDIT_TRIGGERS`) are droppable by a DB writer, so
  `verify_chain(verify_triggers=True)` (the default) fails if any of them is
  missing from `sqlite_master`. "Drop trigger + rewrite history + re-hash rows"
  therefore fails verification.
- **Tail truncation needs an external anchor.** A truncated prefix is still
  internally valid, so the chain alone cannot detect tail truncation. Record an
  anchor when the chain is last known-good (`verify_chain()` returns
  `head_seq`/`head_hash`; erasure receipts carry `journal_seq`/`journal_hash`)
  and pass it back as `expected_head_seq` / `expected_head_hash`. The result
  then reports `truncated=True` (verified count below the anchored head seq)
  or a head-hash mismatch.

## Physical erasure (`erase()`) — coverage and limits

- `erase()` rewrites the database without the selected exact-scope memories
  (plus the supersession component when `cascade=True`), rebuilds and optimizes
  the FTS5 index, runs `VACUUM`, checks `integrity_check`/`foreign_key_check`,
  fsyncs, atomically replaces the file, and removes stale `-wal`/`-shm`
  sidecars. Regression tests scan the **raw file bytes**: a unique marker is
  present before `erase()` and absent after `erase()` + `VACUUM`, including in
  the FTS5 shadow tables (no erased content leaks through `VACUUM`).
- **Memory blocks are scope-level and not covered by per-memory erasure.**
  `memory_blocks` / `memory_block_owners` are shared scope-wide prompt blocks,
  not per-memory records. They are intentionally **not** redacted by a
  per-memory `erase()`; they are only removed when `erase_blocks=True` is
  passed to the physical erasure (or explicitly via `delete_block()`). This is
  a documented design decision, not an oversight.
- **Cooperative sidecar lock.** Physical erasure holds `<db>.lock`
  (`database_operation_lock`). Raw SQLite clients that do not acquire this
  lock are outside the safety contract and must not access the database during
  erasure. On Windows, lock acquisition retries `EDEADLK` with exponential
  backoff from 50 ms up to 2 s plus jitter, for a bounded number of attempts;
  on POSIX it uses `fcntl.flock` and is unchanged.

## Security Best Practices for Users

- Do not commit secrets, credentials, or private data.
- Use environment variables for sensitive configuration.
- Rotate any credential immediately if accidental exposure is suspected.
- Keep dependencies and runtime images updated.

