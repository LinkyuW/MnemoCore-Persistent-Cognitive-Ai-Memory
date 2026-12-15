"""Shared harness core for the LongMemEval and LoCoMo public-benchmark runners.

Pipeline per question (identical for both benchmarks):

1. Ingest each conversation (or haystack) into its own isolated
   ``MemoryScope`` in a throw-away SQLite database. Every chunk carries the
   session timestamp as ``observed_at`` and ``valid_from``; the session date
   label is also kept in metadata so the packed context can show it to the
   answering model (temporal questions are unanswerable without dates).
2. Retrieve the top ``--top-k`` memories (mode dependent), pack them into
   ``--token-budget`` with :func:`mnemocore.hybrid.pack_context`, and render
   the packed items in chronological order.
3. Ask the answer LLM, then let the judge LLM grade it using the benchmark's
   own protocol (prompts live in the benchmark modules).

Nothing here imports a third-party package. Optional pieces (``fastembed`` for
``hybrid_fts5_semantic``) are imported lazily and fail with a clear message.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if _SRC_ROOT.is_dir() and str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from benchmarks._llm_eval import (  # noqa: E402
    BudgetExceeded,
    LLMConfigError,
    LLMError,
    LLMStack,
    MeteredLLM,
    add_llm_arguments,
    build_llm_stack,
)
from mnemocore._version import __version__ as MNEMOCORE_VERSION  # noqa: E402
from mnemocore.agent_memory import (  # noqa: E402
    MemoryKind,
    MemoryScope,
    SyncAgentMemory,
)
from mnemocore.hybrid import (  # noqa: E402
    PackableItem,
    SyncHybridMemoryRuntime,
    estimate_tokens,
    fts5_available,
    pack_context,
)

SCHEMA_VERSION = 1
MODES: tuple[str, ...] = (
    "lexical",
    "hybrid_fts5",
    "hybrid_fts5_semantic",
    "hybrid_fts5_extract",
)
GRANULARITIES: tuple[str, ...] = ("turn", "round", "session")
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_BUDGET = 3
EXIT_LLM_FAILURE = 4
EXIT_INTERRUPTED = 130
_MAX_CHUNK_CHARS = 50_000
_MAX_FACTS_PER_SESSION = 100


class DatasetFormatError(ValueError):
    """A dataset file does not match the documented official format."""


class SemanticBackendMissing(RuntimeError):
    """The optional semantic embedding backend is not importable."""


# ---------------------------------------------------------------------------
# Neutral data model produced by the dataset loaders
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Turn:
    speaker: str
    text: str
    turn_id: str
    has_answer: bool = False


@dataclass(frozen=True, slots=True)
class Session:
    session_id: str
    started_at: datetime
    date_label: str
    turns: tuple[Turn, ...]


@dataclass(frozen=True, slots=True)
class Question:
    question_id: str
    qtype: str
    question: str
    gold: str
    reference_time: datetime | None = None
    date_label: str | None = None
    evidence_session_ids: tuple[str, ...] = ()
    abstention: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Instance:
    instance_id: str
    sessions: tuple[Session, ...]
    questions: tuple[Question, ...]


@dataclass(frozen=True, slots=True)
class JudgeResult:
    correct: bool
    raw: str
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    """Everything that differs between LongMemEval and LoCoMo."""

    name: str
    type_order: tuple[str, ...]
    default_granularity: str
    headline_excluded_types: frozenset[str]
    markdown_columns: tuple[tuple[str, str], ...]
    answer_prompt: Callable[[Question, str], tuple[str, str]]
    judge: Callable[[Question, str, MeteredLLM], JudgeResult]
    protocol: Mapping[str, Any]
    extra_scores: Callable[[Question, str], Mapping[str, float]] | None = None


def iso_utc(moment: datetime) -> str:
    return (
        moment.astimezone(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def nearest_rank(values: Sequence[float], percentile: float) -> float | None:
    """Nearest-rank percentile (same convention as agent_memory_baseline)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(len(ordered) * percentile))
    return float(ordered[min(rank, len(ordered)) - 1])


def latency_stats(values_ms: Sequence[float]) -> dict[str, float | None]:
    if not values_ms:
        return {"p50": None, "p95": None, "mean": None, "max": None}
    return {
        "p50": round(nearest_rank(values_ms, 0.50) or 0.0, 3),
        "p95": round(nearest_rank(values_ms, 0.95) or 0.0, 3),
        "mean": round(sum(values_ms) / len(values_ms), 3),
        "max": round(max(values_ms), 3),
    }


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def git_info() -> dict[str, Any]:
    def run(*cmd: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *cmd],
                cwd=_REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def build_embedder(model_name: str) -> Any:
    """Return a ``SemanticEmbedder`` backed by the optional ``fastembed`` package."""
    try:
        import fastembed  # noqa: F401
    except ImportError as exc:
        raise SemanticBackendMissing(
            "mode hybrid_fts5_semantic needs the optional semantic backend. "
            'Install it with: pip install "mnemocore[semantic]" (fastembed), then re-run.'
        ) from exc
    from mnemocore.hybrid import FastEmbedAdapter

    return FastEmbedAdapter(model_name)


# ---------------------------------------------------------------------------
# Chunking and per-instance memory
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Chunk:
    text: str
    turn_ids: tuple[str, ...]
    has_answer: bool


def make_chunks(session: Session, granularity: str) -> list[_Chunk]:
    turns = [t for t in session.turns if t.text.strip()]
    if granularity == "turn":
        groups = [[t] for t in turns]
    elif granularity == "round":
        groups = [turns[i : i + 2] for i in range(0, len(turns), 2)]
    elif granularity == "session":
        groups = [turns] if turns else []
    else:
        raise ValueError(f"unknown granularity {granularity!r}")
    chunks: list[_Chunk] = []
    for group in groups:
        text = "\n".join(f"{t.speaker}: {t.text.strip()}" for t in group)
        ids = tuple(t.turn_id for t in group)
        answer = any(t.has_answer for t in group)
        if len(text) <= _MAX_CHUNK_CHARS:
            chunks.append(_Chunk(text, ids, answer))
            continue
        for start in range(0, len(text), _MAX_CHUNK_CHARS):
            chunks.append(_Chunk(text[start : start + _MAX_CHUNK_CHARS], ids, answer))
    return chunks


def session_transcript(session: Session) -> str:
    lines = [f"{t.speaker}: {t.text.strip()}" for t in session.turns if t.text.strip()]
    return "\n".join(lines)


_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d{1,3}[.)])\s*")


def parse_facts(raw: str) -> list[str]:
    seen: set[str] = set()
    facts: list[str] = []
    for line in raw.splitlines():
        fact = _BULLET_RE.sub("", line).strip()
        if len(fact) < 5 or fact.casefold() in seen:
            continue
        seen.add(fact.casefold())
        facts.append(fact[:1000])
        if len(facts) >= _MAX_FACTS_PER_SESSION:
            break
    return facts


EXTRACT_SYSTEM = (
    "You extract durable, atomic facts from a conversation for a long-term memory store. "
    "Output one self-contained fact per line, no numbering, no commentary. Each fact must "
    "name the person it is about (never use pronouns), keep concrete details (names, "
    "places, numbers, preferences, plans, changes of state), and resolve relative time "
    "expressions (yesterday, last week) to absolute dates using the session date."
)


def extract_user_prompt(session: Session, transcript: str) -> str:
    return f"Session date: {session.date_label}\n\nConversation:\n{transcript}\n\nList the atomic facts, one per line."


@dataclass(slots=True)
class Candidate:
    memory_id: str
    content: str
    score: float
    metadata: Mapping[str, Any]


class EvalMemory:
    """One isolated memory (scope + SQLite file) for a single conversation instance."""

    def __init__(
        self,
        *,
        mode: str,
        instance_id: str,
        db_path: Path,
        planning: bool,
        candidate_budget: int,
        embedder: Any | None,
        semantic_weight: float,
    ) -> None:
        safe = re.sub(r"[^A-Za-z0-9_.:-]", "_", instance_id)[:200] or "instance"
        self.scope = MemoryScope(
            tenant_id="public-eval", user_id=safe, agent_id="eval-agent"
        )
        self.mode = mode
        self.facts_only = mode == "hybrid_fts5_extract"
        self.memory = SyncAgentMemory.open(db_path, scope=self.scope)
        self.runtime: SyncHybridMemoryRuntime | None = None
        if mode != "lexical":
            try:
                self.runtime = SyncHybridMemoryRuntime(
                    self.memory,
                    scope=self.scope,
                    candidate_budget=candidate_budget,
                    enable_planning=planning,
                    embedder=embedder,
                    semantic_weight=semantic_weight if embedder is not None else 0.0,
                )
            except BaseException:
                self.memory.close()
                raise
        self.memories_written = 0
        self.facts_written = 0

    def close(self) -> None:
        if self.runtime is not None:
            self.runtime.close()  # also closes the shared SyncAgentMemory
        else:
            self.memory.close()

    def fts_backend(self) -> str | None:
        if self.runtime is None:
            return None
        return self.runtime.last_retrieval_observability.fts_backend

    def ingest(
        self,
        sessions: Sequence[Session],
        *,
        granularity: str,
        extractor: Callable[[Session], list[str]] | None,
        origin: str,
    ) -> None:
        for session_index, session in enumerate(sessions):
            source_ids: list[str] = []
            for chunk_index, chunk in enumerate(make_chunks(session, granularity)):
                stamp = iso_utc(session.started_at + timedelta(seconds=chunk_index))
                record = self.memory.remember(
                    chunk.text,
                    kind=MemoryKind.OBSERVATION,
                    metadata={
                        "session_id": session.session_id,
                        "date_label": session.date_label,
                        "ts": stamp,
                        "ord": [session_index, chunk_index],
                        "turn_ids": list(chunk.turn_ids),
                        "has_answer": chunk.has_answer,
                    },
                    observed_at=stamp,
                    valid_from=stamp,
                )
                source_ids.append(record.id)
                self.memories_written += 1
            if extractor is None or not source_ids:
                continue
            for fact_index, fact in enumerate(extractor(session)):
                self.memory.remember_derived(
                    fact,
                    source_memory_ids=source_ids,
                    kind=MemoryKind.FACT,
                    origin=origin,
                    metadata={
                        "session_id": session.session_id,
                        "date_label": session.date_label,
                        "ts": iso_utc(session.started_at),
                        "ord": [session_index, 10_000 + fact_index],
                        "has_answer": False,
                    },
                )
                self.facts_written += 1

    def retrieve(self, question: Question, top_k: int) -> list[Candidate]:
        kind = MemoryKind.FACT if self.facts_only else None
        if self.runtime is None:
            results = self.memory.recall(
                question.question, limit=top_k, kinds=(kind,) if kind else ()
            )
            return [
                Candidate(
                    r.memory.id,
                    r.memory.content,
                    float(r.score),
                    dict(r.memory.metadata),
                )
                for r in results
            ]
        response = self.runtime.recall_with_plan(
            self.scope,
            question.question,
            limit=top_k,
            kind=kind,
            reference_time=question.reference_time,
        )
        return [
            Candidate(
                r.memory.id, r.memory.content, float(r.score), dict(r.memory.metadata)
            )
            for r in response.results
        ]


def pack_candidates(
    candidates: Sequence[Candidate], token_budget: int
) -> tuple[str, list[str], dict[str, Mapping[str, Any]]]:
    """Pack within the budget and render chronologically with date labels."""
    items = []
    for cand in candidates:
        label = cand.metadata.get("date_label")
        text = f"[{label}] {cand.content}" if label else cand.content
        items.append(
            PackableItem(
                item_id=cand.memory_id,
                content=text,
                score=max(0.0, cand.score) if math.isfinite(cand.score) else 0.0,
                metadata=cand.metadata,
            )
        )
    if not items:
        return "", [], {}
    packed = pack_context(items, token_budget=token_budget)

    def order_key(item: PackableItem) -> tuple[str, list[int]]:
        meta = item.metadata
        return (str(meta.get("ts", "")), list(meta.get("ord", [0, 0])))

    ordered = tuple(sorted(packed.items, key=order_key))
    context = dataclasses.replace(packed, items=ordered).render(separator="\n\n")
    return (
        context,
        [i.item_id for i in ordered],
        {i.item_id: i.metadata for i in ordered},
    )


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def summarize(
    spec: BenchmarkSpec,
    records: Sequence[Mapping[str, Any]],
    *,
    ingest: Mapping[str, Any],
    ledger: Mapping[str, Any],
) -> dict[str, Any]:
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        by_type[str(rec["type"])].append(rec)
    ordered_types = [t for t in spec.type_order if t in by_type] + sorted(
        t for t in by_type if t not in spec.type_order
    )

    def block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        correct = sum(1 for r in rows if r["verdict"])
        return {
            "n": len(rows),
            "correct": correct,
            "accuracy": round(correct / len(rows), 6) if rows else None,
        }

    per_type = {t: block(by_type[t]) for t in ordered_types}
    for t in ordered_types:
        score_keys = sorted({k for r in by_type[t] for k in r.get("scores", {})})
        for key in score_keys:
            per_type[t][f"mean_{key}"] = _mean(
                [r["scores"][key] for r in by_type[t] if key in r.get("scores", {})]
            )

    headline_rows = [
        r for r in records if str(r["type"]) not in spec.headline_excluded_types
    ]
    abstention_rows = [r for r in records if r.get("abstention")]
    accuracies = [v["accuracy"] for v in per_type.values() if v["accuracy"] is not None]
    summary: dict[str, Any] = {
        "questions": len(records),
        "headline": {
            **block(headline_rows),
            "excluded_types": sorted(spec.headline_excluded_types),
        },
        "accuracy_all_questions": block(records)["accuracy"],
        "task_averaged_accuracy": round(sum(accuracies) / len(accuracies), 6)
        if accuracies
        else None,
        "per_type": per_type,
        "abstention": block(abstention_rows) if abstention_rows else None,
        "mean_context_tokens": _mean([float(r["context_tokens"]) for r in records]),
        "mean_answer_prompt_tokens": _mean(
            [float(r["answer_prompt_tokens"]) for r in records]
        ),
        "mean_evidence_session_recall": _mean(
            [
                float(r["evidence_session_recall"])
                for r in records
                if r["evidence_session_recall"] is not None
            ]
        ),
        "retrieval_latency_ms": latency_stats(
            [r["latency_ms"]["retrieval"] for r in records]
        ),
        "end_to_end_latency_ms": latency_stats(
            [r["latency_ms"]["end_to_end"] for r in records]
        ),
        "judge_latency_ms": latency_stats([r["latency_ms"]["judge"] for r in records]),
        "latency_definition": (
            "retrieval = retrieve + pack_context; end_to_end = retrieval + answer-LLM call "
            "(Mem0-style 'total'); judge latency excluded. Cached LLM calls replay their "
            "original latency."
        ),
        "token_definition": (
            "context_tokens = mnemocore.hybrid.estimate_tokens of the rendered packed context "
            "(heuristic, not a model tokenizer); answer_prompt_tokens = provider-reported prompt "
            "tokens of the answer call (heuristic count under MockLLM)."
        ),
        "ingest": dict(ingest),
        "llm": dict(ledger),
    }
    return summary


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}"


def _seconds(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000.0:.3f}"


def render_markdown(spec: BenchmarkSpec, report: Mapping[str, Any]) -> str:
    """Two tables in the layout of the Mem0 paper: accuracy per category, then tokens/latency."""
    summary = report["summary"]
    method = f"MnemoCore {report['config']['mode']}"
    per_type = summary["per_type"]
    headers = ["Method"] + [h for h, _ in spec.markdown_columns] + ["Overall"]
    cells = [method]
    for _, key in spec.markdown_columns:
        if key == "abstention":
            block = summary["abstention"]
        else:
            block = per_type.get(key)
        cells.append(_pct(block["accuracy"]) if block else "n/a")
    cells.append(_pct(summary["headline"]["accuracy"]))
    lines = [
        f"### {spec.name}: accuracy (LLM judge, %)"
        + (
            " [DRY RUN, MockLLM: pipeline check only, not a result]"
            if report["config"]["dry_run"]
            else ""
        ),
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        "| " + " | ".join(cells) + " |",
        "",
    ]
    retr = summary["retrieval_latency_ms"]
    e2e = summary["end_to_end_latency_ms"]
    llm = summary["llm"]
    h2 = [
        "Method",
        "Mean context tokens",
        "Search p50 (s)",
        "Search p95 (s)",
        "Total p50 (s)",
        "Total p95 (s)",
        "LLM calls",
        "Est. cost (USD)",
    ]
    ctx = summary["mean_context_tokens"]
    row2 = [
        method,
        "n/a" if ctx is None else f"{ctx:.0f}",
        _seconds(retr["p50"]),
        _seconds(retr["p95"]),
        _seconds(e2e["p50"]),
        _seconds(e2e["p95"]),
        str(llm["total_calls"]),
        f"{llm['estimated_cost_usd']:.4f}",
    ]
    lines += [
        "| " + " | ".join(h2) + " |",
        "| " + " | ".join(["---"] * len(h2)) + " |",
        "| " + " | ".join(row2) + " |",
        "",
        f"n = {summary['questions']} questions; headline excludes: "
        f"{', '.join(summary['headline']['excluded_types']) or 'nothing'}; "
        "tokens are heuristic estimates; cost is an estimate from the prices you passed.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_common_arguments(
    parser: argparse.ArgumentParser, *, default_granularity: str
) -> None:
    parser.add_argument(
        "--data", default=None, help="path to the local official dataset file"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="use the built-in synthetic fixture and MockLLM: fully offline, no key, no cost",
    )
    parser.add_argument("--mode", choices=MODES, default="hybrid_fts5")
    parser.add_argument(
        "--out",
        default="benchmark_results/public",
        help="directory for the result JSON",
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=2000,
        help="pack_context budget per question",
    )
    parser.add_argument(
        "--top-k", type=int, default=30, help="candidates retrieved before packing"
    )
    parser.add_argument(
        "--granularity", choices=GRANULARITIES, default=default_granularity
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="sampling seed and LLM seed"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="evaluate a seeded random sample of N questions",
    )
    parser.add_argument(
        "--types", nargs="+", default=None, help="only these question types/categories"
    )
    parser.add_argument(
        "--enable-planning",
        action="store_true",
        help="enable temporal query planning in the hybrid runtime",
    )
    parser.add_argument("--candidate-budget", type=int, default=5000)
    parser.add_argument("--semantic-weight", type=float, default=0.5)
    parser.add_argument("--embedder-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="rewrite the result JSON every N questions",
    )
    parser.add_argument("--quiet", action="store_true")
    add_llm_arguments(parser)


def validate_args(args: argparse.Namespace) -> None:
    if args.dry_run and args.data:
        raise LLMConfigError("use either --dry-run or --data, not both")
    if not args.dry_run and not args.data:
        raise LLMConfigError("--data PATH is required unless --dry-run is set")
    for name in ("token_budget", "top_k", "candidate_budget", "checkpoint_every"):
        if getattr(args, name) < 1:
            raise LLMConfigError(f"--{name.replace('_', '-')} must be >= 1")
    if args.limit is not None and args.limit < 1:
        raise LLMConfigError("--limit must be >= 1")
    if not 0.0 <= args.semantic_weight <= 1.0:
        raise LLMConfigError("--semantic-weight must be between 0 and 1")


def select_questions(
    instances: Sequence[Instance],
    *,
    types: Sequence[str] | None,
    limit: int | None,
    seed: int,
) -> list[Instance]:
    keep_types = {t for t in types} if types else None
    flat = [
        (inst.instance_id, q)
        for inst in instances
        for q in inst.questions
        if keep_types is None or q.qtype in keep_types
    ]
    if limit is not None and limit < len(flat):
        rng = random.Random(seed)
        chosen = set(rng.sample(range(len(flat)), limit))
        flat = [item for idx, item in enumerate(flat) if idx in chosen]
    by_instance: dict[str, list[Question]] = defaultdict(list)
    for instance_id, question in flat:
        by_instance[instance_id].append(question)
    return [
        dataclasses.replace(inst, questions=tuple(by_instance[inst.instance_id]))
        for inst in instances
        if by_instance.get(inst.instance_id)
    ]


def _evidence_recall(
    question: Question, packed_meta: Mapping[str, Mapping[str, Any]]
) -> float | None:
    gold = set(question.evidence_session_ids)
    if not gold:
        return None
    seen = {str(meta.get("session_id")) for meta in packed_meta.values()}
    return round(len(gold & seen) / len(gold), 6)


def _build_report(
    *,
    spec: BenchmarkSpec,
    args: argparse.Namespace,
    llm: LLMStack,
    dataset: Mapping[str, Any],
    records: list[dict[str, Any]],
    ingest: Mapping[str, Any],
    status: str,
    aborted: Mapping[str, Any] | None,
    started_at: str,
    fts_backend: str | None,
) -> dict[str, Any]:
    config = {
        "mode": args.mode,
        "dry_run": bool(args.dry_run),
        "granularity": args.granularity,
        "token_budget": args.token_budget,
        "top_k": args.top_k,
        "candidate_budget": args.candidate_budget,
        "planning_enabled": bool(args.enable_planning),
        "semantic_weight": args.semantic_weight
        if args.mode == "hybrid_fts5_semantic"
        else None,
        "embedder_model": args.embedder_model
        if args.mode == "hybrid_fts5_semantic"
        else None,
        "fts_backend_observed": fts_backend,
        "limit": args.limit,
        "types": list(args.types) if args.types else None,
        "llm": llm.config,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": spec.name,
        "status": status,
        "started_at": started_at,
        "config": config,
        "seed": args.seed,
        "git": git_info(),
        "environment": {
            "mnemocore_version": MNEMOCORE_VERSION,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "dataset": dict(dataset),
        "protocol": dict(spec.protocol),
        "aborted": dict(aborted) if aborted else None,
        "records": records,
        "summary": summarize(
            spec, records, ingest=ingest, ledger=llm.ledger.snapshot()
        ),
    }


def write_report(out_dir: Path, report: Mapping[str, Any], filename: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def run_eval(
    spec: BenchmarkSpec,
    args: argparse.Namespace,
    instances: Sequence[Instance],
    dataset: Mapping[str, Any],
    llm: LLMStack,
    embedder: Any | None,
) -> tuple[dict[str, Any], Path, int]:
    """Run all questions; always returns a report, its path and an exit code."""
    started = datetime.now(timezone.utc)
    started_at = iso_utc(started)
    tag = "dry" if args.dry_run else started.strftime("%Y%m%dT%H%M%SZ")
    filename = f"{spec.name}-{args.mode}-{tag}.json"
    out_dir = Path(args.out)
    records: list[dict[str, Any]] = []
    ingest = {
        "instances": 0,
        "memories_written": 0,
        "derived_facts_written": 0,
        "ingest_seconds": 0.0,
        "index_warmup_ms": [],
    }
    aborted: dict[str, Any] | None = None
    exit_code = EXIT_OK
    fts_backend: str | None = None
    extractor_origin = f"llm_extract:{llm.extract.label}"

    def snapshot(status: str) -> dict[str, Any]:
        stats = dict(ingest)
        warm = stats.pop("index_warmup_ms")
        stats["index_warmup_ms_mean"] = _mean(warm)
        stats["ingest_seconds"] = round(stats["ingest_seconds"], 3)
        return _build_report(
            spec=spec,
            args=args,
            llm=llm,
            dataset=dataset,
            records=records,
            ingest=stats,
            status=status,
            aborted=aborted,
            started_at=started_at,
            fts_backend=fts_backend,
        )

    def extractor(session: Session) -> list[str]:
        transcript = session_transcript(session)
        response = llm.extract.complete(
            EXTRACT_SYSTEM,
            extract_user_prompt(session, transcript),
            meta={"session_text": transcript},
        )
        return parse_facts(response.text)

    try:
        for instance in instances:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                memory = EvalMemory(
                    mode=args.mode,
                    instance_id=instance.instance_id,
                    db_path=Path(tmp) / "eval.db",
                    planning=bool(args.enable_planning),
                    candidate_budget=args.candidate_budget,
                    embedder=embedder,
                    semantic_weight=args.semantic_weight,
                )
                try:
                    t0 = time.perf_counter()
                    memory.ingest(
                        instance.sessions,
                        granularity=args.granularity,
                        extractor=extractor
                        if args.mode == "hybrid_fts5_extract"
                        else None,
                        origin=extractor_origin,
                    )
                    ingest["ingest_seconds"] += time.perf_counter() - t0
                    ingest["instances"] += 1
                    ingest["memories_written"] += memory.memories_written
                    ingest["derived_facts_written"] += memory.facts_written
                    # Untimed warm-up so index/embedding construction is not charged to question 1.
                    w0 = time.perf_counter()
                    memory.retrieve(
                        Question("warmup", "warmup", "memory warm up query", ""),
                        args.top_k,
                    )
                    ingest["index_warmup_ms"].append(
                        (time.perf_counter() - w0) * 1000.0
                    )
                    fts_backend = memory.fts_backend() or fts_backend

                    for question in instance.questions:
                        record = _answer_question(
                            spec, args, memory, question, llm, instance.instance_id
                        )
                        records.append(record)
                        if not args.quiet:
                            mark = "ok " if record["verdict"] else "bad"
                            print(
                                f"[{len(records):>5}] {mark} {instance.instance_id} "
                                f"{question.question_id} ({question.qtype})",
                                file=sys.stderr,
                            )
                        if len(records) % args.checkpoint_every == 0:
                            write_report(out_dir, snapshot("running"), filename)
                finally:
                    memory.close()
    except BudgetExceeded as exc:
        aborted = {
            "kind": "budget",
            "reason": exc.reason,
            "billable_calls": exc.calls,
            "spent_usd_estimate": round(exc.usd, 6),
        }
        exit_code = EXIT_BUDGET
    except LLMError as exc:
        aborted = {"kind": "llm_failure", "reason": str(exc)}
        exit_code = EXIT_LLM_FAILURE
    except KeyboardInterrupt:
        aborted = {"kind": "interrupted", "reason": "KeyboardInterrupt"}
        exit_code = EXIT_INTERRUPTED

    report = snapshot("aborted" if aborted else "complete")
    path = write_report(out_dir, report, filename)
    return report, path, exit_code


def _answer_question(
    spec: BenchmarkSpec,
    args: argparse.Namespace,
    memory: EvalMemory,
    question: Question,
    llm: LLMStack,
    instance_id: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    candidates = memory.retrieve(question, args.top_k)
    context, packed_ids, packed_meta = pack_candidates(candidates, args.token_budget)
    retrieval_ms = (time.perf_counter() - t0) * 1000.0

    system, user = spec.answer_prompt(question, context)
    answer = llm.answer.complete(
        system, user, meta={"question": question.question, "context": context}
    )
    judged = spec.judge(question, answer.text, llm.judge)
    judge_ms = float(judged.extra.get("judge_latency_ms", 0.0))
    answer_ms = answer.latency_s * 1000.0
    scores = dict(spec.extra_scores(question, answer.text)) if spec.extra_scores else {}
    return {
        "instance_id": instance_id,
        "question_id": question.question_id,
        "type": question.qtype,
        "abstention": question.abstention,
        "question": question.question,
        "gold": question.gold,
        "retrieved_ids": [c.memory_id for c in candidates],
        "packed_ids": packed_ids,
        "context_tokens": estimate_tokens(context) if context else 0,
        "answer_prompt_tokens": answer.prompt_tokens,
        "answer": answer.text,
        "verdict": bool(judged.correct),
        "judge_raw": judged.raw,
        "judge_detail": {
            k: v for k, v in judged.extra.items() if k != "judge_latency_ms"
        },
        "scores": scores,
        "evidence_session_recall": _evidence_recall(question, packed_meta),
        "latency_ms": {
            "retrieval": round(retrieval_ms, 3),
            "answer": round(answer_ms, 3),
            "judge": round(judge_ms, 3),
            "end_to_end": round(retrieval_ms + answer_ms, 3),
        },
        "cached_answer": answer.cached,
    }


def execute(
    spec: BenchmarkSpec,
    args: argparse.Namespace,
    *,
    load: Callable[[Path], list[Instance]],
    fixture: Callable[[], list[Instance]],
) -> int:
    """CLI body shared by both benchmark entry points."""
    try:
        validate_args(args)
        if args.mode != "lexical" and not fts5_available():
            raise LLMConfigError(
                "this SQLite build has no FTS5; hybrid_fts5* modes would silently fall back, so they are refused"
            )
        embedder = (
            build_embedder(args.embedder_model)
            if args.mode == "hybrid_fts5_semantic"
            else None
        )
        llm = build_llm_stack(args, dry_run=args.dry_run)
        if args.dry_run:
            instances = fixture()
            dataset: dict[str, Any] = {
                "path": None,
                "source": "builtin-synthetic-fixture",
                "sha256": sha256_json([dataclasses.asdict(i) for i in instances]),
            }
        else:
            path = Path(args.data)
            instances = load(path)
            dataset = {
                "path": str(path),
                "source": "local-file",
                "sha256": sha256_file(path),
            }
    except (LLMConfigError, DatasetFormatError, SemanticBackendMissing, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    instances = select_questions(
        instances, types=args.types, limit=args.limit, seed=args.seed
    )
    n_questions = sum(len(i.questions) for i in instances)
    if n_questions == 0:
        print("error: no questions selected (check --types / --limit)", file=sys.stderr)
        return EXIT_USAGE
    dataset = {
        **dataset,
        "instances_evaluated": len(instances),
        "questions_evaluated": n_questions,
    }

    report, path, code = run_eval(spec, args, instances, dataset, llm, embedder)
    print(render_markdown(spec, report))
    print(f"\nresults: {path}", file=sys.stderr)
    if report["aborted"]:
        print(
            f"ABORTED ({report['aborted']['kind']}): {report['aborted']['reason']}. "
            "Partial results were written; re-run with the same --cache-dir to reuse paid calls.",
            file=sys.stderr,
        )
    return code
