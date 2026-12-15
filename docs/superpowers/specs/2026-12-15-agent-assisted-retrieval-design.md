# Agent-assisted retrieval (multi-query search) — design

Date: 2026-12-15 · Status: approved (owner: "kör" after Fable review, GO WITH CHANGES)

## Intent

MnemoCore should be the strongest memory *in practice* for coding agents (Claude Code,
Codex, Cowork) that use it through the MCP stdio server. Competitors get their quality
from an LLM at write or read time. MnemoCore can borrow a small amount of the **host
agent's own model** instead: the agent writes a few reformulations of its question, and
the library fuses the results. The library itself makes no LLM calls and stays
pure-stdlib.

Measured gap this targets (retrieval-only, 2026-12-15):

- zero-word-overlap paraphrase queries: 0% recall@5 on the stdlib path;
- LongMemEval-S turn-level top-5 (has_answer turn retrieved): lexical 75.8, hybrid 73.4,
  BM25 75.0; session-level R@5 is saturated (~97 for every system, BM25 included).

## Goals

1. `memory_search` accepts optional `queries` (agent-written reformulations/keywords),
   fused with the primary `query` by reciprocal rank fusion (RRF).
2. A free, deterministic replay benchmark: reformulations generated once, offline, by an
   agent that never sees answers or haystacks; cached as a fixture; replayed with no
   network. Gate on turn-level top-5 and the zero-overlap set, not session R@5.
3. A compact result option (`max_chars` per hit) so fan-out does not bloat agent context.

## Non-goals (this release)

- Write-time `keywords` — only if the replay shows a remaining gap after multi-query.
  If built later: stored in `metadata` (no schema bump), indexed only in the ephemeral
  `ScopedFTSIndex` projection in a down-weighted column, excluded from HDV, capped
  (~12 × 40 chars, token charset), admission/secret-scanned in every admission mode,
  carry-over on supersede decided explicitly.
- Static word-vector fallback (cut: fastembed already covers the no-agent case).
- Agent rerank beyond `max_chars`.
- Paid QA-accuracy runs (deferred by owner until the product is done; no QA-comparative
  claims until then).

## Anti-goals

- Any LLM call or network access from the library.
- Weakening exact-scope isolation, ASI06 untrusted-content tagging, hash chain, erasure.
- Schema change (`SCHEMA_VERSION` stays 3).

## Approaches considered

| Approach | Trade-off | Decision |
| --- | --- | --- |
| A. Agent supplies `queries`; library fuses with RRF | Stateless, reversible, no durable data, zero cost | **Chosen first** |
| B. Agent supplies write-time `keywords` | Helps when the agent can't guess stored vocabulary, but durable, hashed, exported data | Deferred, gated on replay |
| C. Library calls an LLM / ships static vectors | Breaks zero-dependency core / slow pure-Python loading | Rejected |

## Semantics (decided)

- `queries`: optional array, max 6 entries, each ≤ 500 chars, total ≤ 2,000 chars;
  duplicates (case-folded, whitespace-normalized) and copies of `query` dropped.
  Rejected with a validation error beyond caps (fail-closed, like other arguments).
- Each query runs the existing `recall_with_plan` pipeline with the same scope, filters,
  `reference_time` and `limit` per query (`min(limit*3, 100)` candidates per query).
- Fusion: RRF with k = 60 over each query's ranked list; the primary `query` gets weight
  1.0, reformulations 1.0 each. Ties broken by best single-query rank, then memory id.
- Score: the fused RRF score; responses mark `score_kind: "rrf"` so it is never compared
  with single-query scores.
- Abstention: the fused response abstains only if **every** query abstained.
- Observability: one combined record (query count, total candidates, per-query abstained
  flags); `last_retrieval_observability` reflects the fused call.
- `max_chars` (optional, 80–4,000): truncates each returned hit's content with an
  ellipsis marker; the untrusted-content tag is unchanged.
- Single-query calls are byte-for-byte unchanged.

## Left to the builder

Placement of the fusion helper (runtime method vs MCP layer), test layout, the exact
replay fixture format, and how the reformulation-writing agent is prompted (must see only
question text).
