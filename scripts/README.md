# MnemoCore Scripts

Optional operational helpers. Nothing here is imported by the package, and the
engine keeps `dependencies = []`; the release workflow runs exactly one of them
(`ops/agent_memory_release_smoke.py`).

| Script | Purpose | Requires |
| --- | --- | --- |
| `ops/agent_memory_release_smoke.py` | Pre-publish smoke test invoked by `.github/workflows/release-publish.yml`: exercises the released entry points without installing extra packages. | stdlib |
| `ops/check_links.py` | Resolves every relative Markdown link offline; exits non-zero on a broken target. | stdlib |
| `docs/gen_reference.py` | Generates the MCP tool list, CLI command table, key constants, and SQLite schema tables inside Markdown from code (`PYTHONPATH=src python scripts/docs/gen_reference.py`); `--check` exits 1 with a diff when docs are stale. Run in the CI lint job and `tests/deployment/test_docs_generated.py`. | stdlib |

## Removed in the 2026-12 hygiene pass

The v2-era helpers were deleted because they imported modules that no longer
exist (`mnemocore.core.*`, `mnemocore.storage`, `mnemocore.cognitive`,
`core.qdrant_store`, `core.async_storage`) or embedded one-off codegen against
files that are gone:

- `scripts/debug/` (`bisect_import.py`, `debug_async.py`, `debug_imports.py`, `debug_qdrant.py`)
- `scripts/insert_rlm_endpoint.py`, `scripts/insert_rlm_integrator.py`
- `scripts/refactor_imports.py`
- `scripts/ops/sync_qdrant.py`, `scripts/ops/verify_id.py`, `scripts/ops/push_v2_safe.ps1`

If you need any of them, they remain in git history before this cleanup.
