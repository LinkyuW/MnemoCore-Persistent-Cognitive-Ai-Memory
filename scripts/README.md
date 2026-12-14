# MnemoCore Scripts

Optional operational helpers. Nothing here is imported by the package, and the
engine keeps `dependencies = []`; the release workflow runs exactly one of them
(`ops/agent_memory_release_smoke.py`).

| Script | Purpose | Requires |
| --- | --- | --- |
| `ops/agent_memory_release_smoke.py` | Post-publish smoke test invoked by `.github/workflows/release-publish.yml`: exercises the released entry points without installing extra packages. | stdlib |
| `ops/healthcheck.py` | Container healthcheck for the optional FastAPI v3 app (`GET /health`, exit code drives Docker). | stdlib |
| `ops/upload_hf.py` | Manual helper that uploads the static demo to the Hugging Face Space. Not used by CI. | `huggingface_hub` (install manually) |
| `ops/check_links.py` | Resolves every relative Markdown link offline; exits non-zero on a broken target. | stdlib |
| `docker/entrypoint.sh` | Container entrypoint used by the Docker image. | POSIX shell |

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
