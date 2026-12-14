# Bounded Dreamer — spec (2026-12-14, supersedes `enhanced_dreaming`)

**Status:** implemented (planning + providers), promotion gate pending
**Supersedes:** `docs/archive/SUBCONSCIOUS_AI.md` § Operation 2 — Enhanced Dreaming
**Modules:** `src/mnemocore/hybrid/dream.py`, `src/mnemocore/hybrid/dream_providers.py`
**CLI:** `mnemocore-v3 dream [--json]`

## 1. Problem

The archived `enhanced_dreaming` design let a model walk the whole store and
write back "insights". That breaks four properties MnemoCore relies on:

1. **Determinism** — consolidation stops being replayable, so effects cannot be
   demonstrated or audited.
2. **Cost control** — "read everything" grows linearly with the store, nightly.
3. **Injection safety** — stored text reaches a write loop.
4. **Scope isolation** — one prompt would span scopes.

## 2. Design

A *dream* is a two-phase pipeline where only the second phase is probabilistic.

```text
retrievable records of one scope (whole scope today; delta selection planned)
  -> deterministic clustering (conjunctive similarity + hard-slot router)
  -> one bounded call per cluster (budget: calls / tokens / USD)
  -> Dreamer: cheap model PROPOSES strict JSON (no writes)
  -> validate_proposals (ids, ops, lengths, duplicates)
  -> deterministic counterfactual gate (hybrid.sleep.run_sleep_cycle)
  -> caller persists accepted notes with derived_from provenance
```

### 2.1 Deterministic planner (`plan_dream`)

- Filters to `is_retrievable` records in exactly one scope (mixed scope raises).
- Keeps the latest revision per id before eligibility, so a newer quarantined
  or forgotten revision suppresses an older active copy.
- Collapses byte-identical content per kind (keeps the newest copy; ties go to
  the smallest id).
- Clusters per `MemoryKind` using a **conjunctive** score:
  `min(BinaryHDV similarity, content-token Jaccard) >= threshold` (default `0.70`).
  HDV alone over-merges short notes (`stage 0` vs `stage 1` score high);
  Jaccard alone misses reordering. Requiring both keeps paraphrases and refuses
  value swaps.
- Routes disagreement to `conflicts` instead of merging:
  `numeric_slot_mismatch`, `value_token_mismatch`, `negation_mismatch`.
- Caps the plan (`max_clusters`) and estimates input/output tokens and USD
  against a `ModelProfile`.

### 2.2 Proposer (`Dreamer` protocol)

`propose(prompt, *, max_output_tokens) -> str` returning JSON only. Memory text
is rendered inside `<untrusted_memory id="...">` envelopes: control characters
stripped, member text length-capped, every markup character (`& < > "`)
entity-escaped, member count capped. Only ids rendered in the prompt are
accepted back. Providers are zero-dependency (`urllib`):

| Provider | Endpoint | Cost model |
| --- | --- | --- |
| `OllamaDreamer` | `127.0.0.1:11434/api/generate` | free (local) |
| `OpenAICompatibleDreamer` | any `/chat/completions` (Mistral, OpenRouter, Groq, vLLM, llama.cpp) | per-token |
| `NullDreamer` | none | default, zero network |

### 2.3 Budget accounting (`DreamBudget` / `DreamLedger`)

Hard ceilings on input tokens, output tokens, USD and call count, checked before
every provider call (the full `max_output_tokens_per_cluster` is reserved). A
run that hits a ceiling stops with `stopped_early=True` instead of overrunning.
Failed provider calls count as calls; cache hits are free and are served even
when the budget is exhausted; only parseable responses are cached. Token counts
are conservative character estimates (`len/4`), never a tokenizer dependency,
and the actual output of a call is recorded after the fact, so a provider that
ignores `max_tokens` can push recorded output past the ceiling by at most one
call. `batch_size` is carried in the plan but `run_dream` does not batch yet.

Providers refuse HTTP redirects (urllib would forward the API key), accept only
`http(s)://host` URLs, cap response bodies at 1 MiB, and retry only transport
errors, 408, 429 and 5xx.

### 2.4 Validation and gating

`validate_proposals` drops unknown, non-string or repeated ids, invalid ops,
oversized texts, non-finite confidences and duplicate proposals (ids compared
order-insensitively), reads at most 32 items, and reports a missing
`proposals` key, returning errors
instead of raising so one bad batch cannot abort a run. `run_dream(..., gate=)`
accepts the deterministic gate hook; without a gate, proposals stay proposals —
nothing is written by this module.

## 3. Guarantees

- No network call unless a provider is explicitly constructed and passed.
- No writes, no schema change, no migration: the module is pure.
- Planning is deterministic and independent of input order (records sorted by
  id; clusters sorted by size then id).
- Failure asymmetry: a weak model loses *opportunities* (rejected/missed
  consolidations), never injects values, because value/negation disagreements
  never reach it as a merge candidate.

## 4. Quality and cost model

| Lever | Effect | Mitigation |
| --- | --- | --- |
| Clustering at 0.70 | ~1–3% false-merge candidate rate | hard-slot router + gate |
| Delta-only scope | stale notes persist | rotating 5% window (planned) |
| Cheap model recall | misses multi-hop contradictions | re-attempted next dream |
| Verifier coverage | caps net quality | report coverage per scope |

Cost estimate for 10k memories: ~1.2k clusters after 8:1 grouping. Without
batching that is one call per cluster; an 8-member prompt of ~60-char notes is
~390 estimated input tokens, so ≈ 470k input + 190k reserved output ≈ **$0.12**
at nano-tier list prices (0.10/0.40 USD per Mtok). The default `DreamBudget`
(20k output tokens at 160 reserved per call) therefore covers ~125 clusters per
run; the remainder is picked up on later runs. Batching (P1 follow-up) is what
would bring the per-run cost toward the original sub-cent target.

## 5. Phases

1. **P1 (done)** planner, budget, validation, cache, CLI `dream` (dry-run),
   opt-in `DreamSettings` switch (default off) and `build_dreamer` factory.
2. **P2 (done)** zero-dep providers (Ollama, OpenAI-compatible).
3. **P3 (next)** gate wiring: feed proposals to `run_sleep_cycle`, promote only
   on positive held-out delta, persist with `derived_from` provenance.
4. **P4 (partial)** agent operating reference `docs/DREAM.md` and the
   proposal-only template `integrations/dreamer/memory-dreamer.md` are in place;
   MCP tools (`memory_dream_plan`, `memory_dream_apply`) remain.
5. **P5** `benchmarks/dream_eval.py`: deterministic-only vs dreamer-augmented
   (precision/recall, false-merge rate, retention@256, tokens).

## 6. Non-goals

- LLM-as-judge: the runner stays deterministic.
- Whole-store passes: only the delta plus a rotating window.
- Cross-scope prompts: one scope per plan, enforced.
