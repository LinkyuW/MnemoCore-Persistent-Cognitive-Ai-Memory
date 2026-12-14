"""Reproducible public retrieval and abstention benchmark for MnemoCore v3.

Runs purely locally using Python stdlib + MnemoCore's ``AgentMemory`` and
``HybridMemoryRuntime`` / ``HybridRetriever`` over an English synthetic
engineering-ops corpus. Zero external services, zero network calls, zero
proprietary data.

Evaluates retrieval modes (``lexical``, ``hdv``, ``hybrid``, and
``hybrid_fts5`` when ``HybridRetriever``/``ScopedFTSIndex`` are available)
across six labeled query categories:
- ``literal``: direct keyword matches
- ``paraphrase``: morphological variants and rephrased queries
- ``multi_hop``: queries requiring two complementary facts in top-k
- ``temporal_update``: bitemporal ``supersede()`` accuracy (latest active wins)
- ``scope_isolation``: exact-scope enforcement against foreign-scope decoys
- ``unanswerable``: out-of-domain queries measuring abstention accuracy
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import statistics
import tempfile
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mnemocore import hybrid as hybrid_pkg
from mnemocore.agent_memory import (
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.hybrid import (
    BinaryHDV,
    ExactScopeError,
    HybridRecallResult,
    RetrievalRequest,
    SyncHybridMemoryRuntime,
    lexical_similarity,
)

BASE_MODES: tuple[str, ...] = ("lexical", "hdv", "hybrid")
ALL_MODES: tuple[str, ...] = ("lexical", "hdv", "hybrid", "hybrid_fts5")
CATEGORIES: tuple[str, ...] = (
    "literal",
    "paraphrase",
    "multi_hop",
    "temporal_update",
    "scope_isolation",
    "unanswerable",
)
_HDV_MINIMUM_SIMILARITY = 0.60


@dataclass(frozen=True, slots=True)
class SyntheticFactSpec:
    """One synthetic durable memory record to seed into the benchmark store."""

    key: str
    content: str
    kind: MemoryKind = MemoryKind.FACT
    valid_from: str = "2026-01-15T09:00:00Z"


@dataclass(frozen=True, slots=True)
class TemporalPairSpec:
    """An initial fact and its bitemporal ``supersede()`` replacement."""

    key: str
    initial_content: str
    updated_content: str
    initial_valid_from: str = "2026-01-10T09:00:00Z"
    effective_at: str = "2026-06-15T12:00:00Z"
    reason: str = "operational update"


@dataclass(frozen=True, slots=True)
class EvalQuerySpec:
    """One labeled evaluation query."""

    query_id: str
    category: str
    query: str
    expected_keys: tuple[str, ...] = ()
    forbidden_keys: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ModeMetrics:
    """Aggregate benchmark metrics for one retrieval mode."""

    mode: str
    recall_at_1: float
    recall_at_5: float
    mrr: float
    scope_isolation: float
    abstention_accuracy: float
    p50_ms: float
    p95_ms: float
    peak_tracemalloc_mb: float
    positive_queries: int
    scope_queries: int
    unanswerable_queries: int
    total_queries: int
    cache_build_ms: float | None = None
    cache_hit_rate: float | None = None


@dataclass(frozen=True, slots=True)
class PackingRetentionMetrics:
    """Evidence survival metrics before and after ``pack_context`` at a token budget."""

    token_budget: int
    query_count: int
    pre_pack_all_evidence_recall: float
    post_pack_all_evidence_recall: float
    conditional_retention: float
    avg_packed_tokens: float
    avg_packed_items: float


@dataclass(frozen=True, slots=True)
class CategoryMetrics:
    """Per-category metrics for a single retrieval mode."""

    category: str
    query_count: int
    recall_at_1: float
    recall_at_5: float
    mrr: float
    pass_rate: float


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Full structured output of a retrieval benchmark run."""

    corpus_active_target_facts: int
    corpus_superseded_facts: int
    corpus_foreign_facts: int
    query_count: int
    fts5_available: bool
    hybrid_fts_available: bool
    hdv_cache_available: bool
    runtime_abstention_field: bool
    breakdown_mode: str
    mode_metrics: tuple[ModeMetrics, ...]
    category_breakdown: tuple[CategoryMetrics, ...]
    packing_retention: tuple[PackingRetentionMetrics, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "corpus_active_target_facts": self.corpus_active_target_facts,
            "corpus_superseded_facts": self.corpus_superseded_facts,
            "corpus_foreign_facts": self.corpus_foreign_facts,
            "query_count": self.query_count,
            "fts5_available": self.fts5_available,
            "hybrid_fts_available": self.hybrid_fts_available,
            "hdv_cache_available": self.hdv_cache_available,
            "runtime_abstention_field": self.runtime_abstention_field,
            "breakdown_mode": self.breakdown_mode,
            "mode_metrics": [asdict(item) for item in self.mode_metrics],
            "category_breakdown": [asdict(item) for item in self.category_breakdown],
            "packing_retention": [asdict(item) for item in self.packing_retention],
        }


def _hybrid_fts_supported() -> bool:
    return hasattr(hybrid_pkg, "HybridRetriever") and hasattr(
        hybrid_pkg, "ScopedFTSIndex"
    )


def _get_scoped_hdv_cache_cls() -> Any | None:
    try:
        from mnemocore.hybrid.vector_cache import ScopedHDVCache
    except ImportError:
        return None
    return ScopedHDVCache


def _stable_record_tiebreak(record: MemoryRecord) -> tuple[str, str]:
    """Deterministic tie-breaker independent of random UUID record IDs."""
    eval_key = ""
    if record.metadata:
        raw_key = record.metadata.get("eval_key")
        if raw_key is not None:
            eval_key = str(raw_key)
    content_sha = hashlib.sha256(record.content.encode("utf-8")).hexdigest()
    return (eval_key, content_sha)


def default_modes() -> tuple[str, ...]:
    """Return all supported evaluation modes for the installed MnemoCore hybrid package."""
    if _hybrid_fts_supported():
        return ALL_MODES
    return BASE_MODES


def build_synthetic_corpus() -> tuple[
    tuple[SyntheticFactSpec, ...],
    tuple[TemporalPairSpec, ...],
    tuple[SyntheticFactSpec, ...],
    tuple[EvalQuerySpec, ...],
]:
    """Build a purely synthetic, English-only engineering operations corpus (66 records)."""
    target_facts: tuple[SyntheticFactSpec, ...] = (
        # Beacon API Gateway (8)
        SyntheticFactSpec(
            "beacon_port",
            "Beacon API gateway listens on internal TLS port 8443 behind the edge proxy.",
        ),
        SyntheticFactSpec(
            "beacon_timeout",
            "Beacon API gateway upstream connection pooling timeouts trigger after 4500 milliseconds.",
        ),
        SyntheticFactSpec(
            "beacon_circuit",
            "Beacon gateway circuit breaker opens after 12 consecutive 502 responses within 30 seconds.",
            kind=MemoryKind.PROCEDURE,
        ),
        SyntheticFactSpec(
            "beacon_cors",
            "Beacon CORS policy allows only verified dashboard origins on portal.beacon.example.",
            kind=MemoryKind.DECISION,
        ),
        SyntheticFactSpec(
            "beacon_health",
            "Beacon liveness probe checks GET /internal/healthz every 10 seconds with 2 retries.",
        ),
        SyntheticFactSpec(
            "beacon_compression",
            "Beacon compresses JSON payloads larger than 2048 bytes using zstd level 3.",
        ),
        SyntheticFactSpec(
            "beacon_tracing",
            "Beacon samples distributed OpenTelemetry spans at 5 percent baseline and 100 percent on errors.",
        ),
        SyntheticFactSpec(
            "beacon_webhook_hmac",
            "Beacon signs outbound webhooks using HMAC-SHA256 headers and rotating secrets every 30 days.",
            kind=MemoryKind.PROCEDURE,
        ),
        # Harbor PostgreSQL Cluster (8)
        SyntheticFactSpec(
            "harbor_engine",
            "Harbor primary ledger cluster runs PostgreSQL 16.4 on NVMe RAID10 nodes.",
        ),
        SyntheticFactSpec(
            "harbor_pooler",
            "Harbor PgBouncer runs in transaction pooling mode with max_client_conn set to 900.",
        ),
        SyntheticFactSpec(
            "harbor_backup",
            "Harbor WAL archiving uploads encrypted segments every 60 seconds to cold object buckets.",
        ),
        SyntheticFactSpec(
            "harbor_retention",
            "Harbor retains daily compressed snapshots for 35 days and monthly archives for 12 months.",
        ),
        SyntheticFactSpec(
            "harbor_failover",
            "Harbor automated Patroni failover promotes the synchronous standby within 15 seconds.",
            kind=MemoryKind.PROCEDURE,
        ),
        SyntheticFactSpec(
            "harbor_autovacuum",
            "Harbor sets autovacuum_vacuum_scale_factor to 0.02 on high-churn event tables.",
        ),
        SyntheticFactSpec(
            "harbor_encoding",
            "Harbor databases enforce UTF8 encoding with C.UTF-8 collation across all shards.",
        ),
        SyntheticFactSpec(
            "harbor_read_replica",
            "Harbor analytics reports route exclusively to async replica harbor-ro-02.",
        ),
        # Quartz Build & Release Pipeline (8)
        SyntheticFactSpec(
            "quartz_runner",
            "Quartz CI workers run deterministic container builds on rootless Linux nodes.",
        ),
        SyntheticFactSpec(
            "quartz_cache",
            "Quartz build cache evicts unused layer artifacts older than 14 days automatically.",
        ),
        SyntheticFactSpec(
            "quartz_canary",
            "Quartz canary deployment shifts 10 percent traffic for 20 minutes before full rollout.",
            kind=MemoryKind.PROCEDURE,
        ),
        SyntheticFactSpec(
            "quartz_rollback",
            "Quartz automatically halts and rolls back when canary 5xx error ratio exceeds 0.5 percent.",
            kind=MemoryKind.DECISION,
        ),
        SyntheticFactSpec(
            "quartz_sbom",
            "Quartz attaches SPDX software bill of materials JSON files to every tagged container release.",
        ),
        SyntheticFactSpec(
            "quartz_signing",
            "Quartz signs release artifacts with ephemeral OIDC Fulcio certificates before publishing.",
        ),
        SyntheticFactSpec(
            "quartz_freeze",
            "Quartz blocks production deploys during Friday afternoon freeze windows unless hotfix labeled.",
        ),
        SyntheticFactSpec(
            "quartz_lint",
            "Quartz enforces strict type checking and ruff formatting gates prior to merge.",
        ),
        # Nimbus Cache & Queue Fabric (8)
        SyntheticFactSpec(
            "nimbus_eviction",
            "Nimbus in-memory cache uses allkeys-lfu eviction with 16 gigabyte node caps.",
        ),
        SyntheticFactSpec(
            "nimbus_ttl",
            "Nimbus session lookup keys expire after 900 seconds of sliding inactivity.",
        ),
        SyntheticFactSpec(
            "nimbus_tls",
            "Nimbus enforces mutual TLS 1.3 between application workers and cache shards.",
        ),
        SyntheticFactSpec(
            "nimbus_dlq",
            "Nimbus dead-letter queue captures jobs failing 5 exponential backoff attempts.",
        ),
        SyntheticFactSpec(
            "nimbus_batch",
            "Nimbus background workers prefetch 25 messages per poll cycle for bulk indexing.",
        ),
        SyntheticFactSpec(
            "nimbus_lock",
            "Nimbus distributed lease locks require fencing tokens incremented monotonically.",
        ),
        SyntheticFactSpec(
            "nimbus_alert",
            "Nimbus pages on-call engineers when memory fragmentation ratio climbs above 1.6.",
        ),
        SyntheticFactSpec(
            "nimbus_serializer",
            "Nimbus serializes compact queue payloads using canonical JSON without pickle.",
            kind=MemoryKind.DECISION,
        ),
        # Solstice CLI & Developer Tooling (8)
        SyntheticFactSpec(
            "solstice_config",
            "Solstice CLI loads profile overrides from XDG_CONFIG_HOME/solstice/config.toml.",
        ),
        SyntheticFactSpec(
            "solstice_output",
            "Solstice supports --format json flag for machine-readable CI automation output.",
        ),
        SyntheticFactSpec(
            "solstice_exit",
            "Solstice CLI returns exit code 2 for invalid flags and exit code 3 for auth expiry.",
        ),
        SyntheticFactSpec(
            "solstice_sandbox",
            "Solstice dry-run mode simulates infrastructure mutations without modifying live state.",
        ),
        SyntheticFactSpec(
            "solstice_telemetry",
            "Solstice CLI telemetry is strictly opt-in and disabled by default in offline environments.",
            kind=MemoryKind.DECISION,
        ),
        SyntheticFactSpec(
            "solstice_pager",
            "Solstice disables interactive pagers automatically whenever stdout is not a TTY.",
        ),
        SyntheticFactSpec(
            "solstice_completion",
            "Solstice generates bash, zsh, and powershell shell completions via subcommand.",
        ),
        SyntheticFactSpec(
            "solstice_proxy",
            "Solstice respects HTTPS_PROXY and NO_PROXY environment variables for corporate networks.",
        ),
        # Cedar Observability & Incident Runbooks (8)
        SyntheticFactSpec(
            "cedar_logs",
            "Cedar structured logging scrubs authorization headers and bearer credentials before ingest.",
            kind=MemoryKind.DECISION,
        ),
        SyntheticFactSpec(
            "cedar_cardinality",
            "Cedar metrics exporter rejects Prometheus labels exceeding 64 unique customer tags.",
        ),
        SyntheticFactSpec(
            "cedar_retention",
            "Cedar retains raw trace spans for 7 days and aggregated latency histograms for 180 days.",
        ),
        SyntheticFactSpec(
            "cedar_slo",
            "Cedar checkout latency SLO targets p99 under 220 milliseconds over rolling 28-day windows.",
        ),
        SyntheticFactSpec(
            "cedar_burnrate",
            "Cedar multi-window burn-rate alerts fire at 14.4x error budget consumption.",
        ),
        SyntheticFactSpec(
            "cedar_runbook",
            "Cedar severity-1 incident checklist assigns separate incident commander and comms lead.",
            kind=MemoryKind.PROCEDURE,
        ),
        SyntheticFactSpec(
            "cedar_postmortem",
            "Cedar blameless postmortems are published within 48 hours after severity-1 mitigation.",
        ),
        SyntheticFactSpec(
            "cedar_sampling",
            "Cedar tail-based sampler preserves 100 percent of slow traces exceeding 2 seconds.",
        ),
    )

    temporal_pairs: tuple[TemporalPairSpec, ...] = (
        TemporalPairSpec(
            "beacon_ratelimit",
            "Beacon API gateway rate limit is 120 requests per minute for standard tier.",
            "Beacon API gateway rate limit is 240 requests per minute for standard tier.",
        ),
        TemporalPairSpec(
            "harbor_max_conn",
            "Harbor database connection cap is 400 concurrent backend workers.",
            "Harbor database connection cap is 650 concurrent backend workers.",
        ),
        TemporalPairSpec(
            "quartz_python_min",
            "Quartz baseline runtime targets Python 3.9 minimum support.",
            "Quartz baseline runtime targets Python 3.10 minimum support.",
        ),
        TemporalPairSpec(
            "nimbus_shard_count",
            "Nimbus cache ring runs across 6 active memory shards in staging.",
            "Nimbus cache ring runs across 12 active memory shards in staging.",
        ),
        TemporalPairSpec(
            "solstice_default_region",
            "Solstice CLI defaults deployments to us-west-1 region.",
            "Solstice CLI defaults deployments to eu-central-1 region.",
        ),
        TemporalPairSpec(
            "cedar_pager_rotation",
            "Cedar primary escalation webhook points to legacy pager-v1 endpoint.",
            "Cedar primary escalation webhook points to unified alert-router-v2 endpoint.",
        ),
    )

    foreign_facts: tuple[SyntheticFactSpec, ...] = (
        SyntheticFactSpec(
            "foreign_signing_vault",
            "Foreign confidential vault holds aurora_hmac_master_key_9918 for external tenant.",
        ),
        SyntheticFactSpec(
            "foreign_payroll_bucket",
            "Foreign tenant payroll reconciliation exports go to private-ledger-alpha-774 bucket.",
        ),
        SyntheticFactSpec(
            "foreign_ssh_bastion",
            "Foreign bastion jump host cobalt-bastion-99 requires hardware FIDO2 attestation.",
        ),
        SyntheticFactSpec(
            "foreign_billing_rate",
            "Foreign enterprise contract rate code XZ-8841 grants 42 percent volume rebate.",
        ),
        SyntheticFactSpec(
            "foreign_incident_note",
            "Foreign workspace incident ticket INC-77320 involved isolated tenant sandbox quota.",
        ),
        SyntheticFactSpec(
            "foreign_rotation_pin",
            "Foreign tenant hardware HSM recovery PIN shard zeta-delta-519 is stored offline.",
        ),
    )

    queries: tuple[EvalQuerySpec, ...] = (
        # Literal (4)
        EvalQuerySpec(
            "lit-01",
            "literal",
            "Beacon API gateway internal TLS port 8443",
            expected_keys=("beacon_port",),
        ),
        EvalQuerySpec(
            "lit-02",
            "literal",
            "Harbor PostgreSQL 16.4 NVMe RAID10",
            expected_keys=("harbor_engine",),
        ),
        EvalQuerySpec(
            "lit-03",
            "literal",
            "Solstice XDG_CONFIG_HOME config.toml",
            expected_keys=("solstice_config",),
        ),
        EvalQuerySpec(
            "lit-04",
            "literal",
            "Cedar multi-window burn-rate alerts 14.4x",
            expected_keys=("cedar_burnrate",),
        ),
        # Paraphrase / Morphological (4)
        EvalQuerySpec(
            "para-01",
            "paraphrase",
            "database connection pool timeout duration milliseconds",
            expected_keys=("beacon_timeout",),
        ),
        EvalQuerySpec(
            "para-02",
            "paraphrase",
            "rotating webhook hmac secret keys",
            expected_keys=("beacon_webhook_hmac",),
        ),
        EvalQuerySpec(
            "para-03",
            "paraphrase",
            "compressing snapshot backup retention period months",
            expected_keys=("harbor_retention",),
        ),
        EvalQuerySpec(
            "para-04",
            "paraphrase",
            "automated canary rollbacks failing threshold error rate",
            expected_keys=("quartz_rollback",),
        ),
        # Multi-hop (4): expects both complementary facts in top-5
        EvalQuerySpec(
            "mh-01",
            "multi_hop",
            "Beacon healthz liveness probe and OpenTelemetry error span sampling",
            expected_keys=("beacon_health", "beacon_tracing"),
        ),
        EvalQuerySpec(
            "mh-02",
            "multi_hop",
            "Harbor encrypted WAL cold backups and daily compressed snapshot retention",
            expected_keys=("harbor_backup", "harbor_retention"),
        ),
        EvalQuerySpec(
            "mh-03",
            "multi_hop",
            "Quartz canary 10 percent traffic rollout and automatic 5xx rollback",
            expected_keys=("quartz_canary", "quartz_rollback"),
        ),
        EvalQuerySpec(
            "mh-04",
            "multi_hop",
            "Cedar severity-1 incident commander checklist and 48 hour postmortem",
            expected_keys=("cedar_runbook", "cedar_postmortem"),
        ),
        # Temporal update (4): replacement wins, superseded absent
        EvalQuerySpec(
            "tmp-01",
            "temporal_update",
            "Beacon API gateway rate limit standard tier requests per minute",
            expected_keys=("beacon_ratelimit@v2",),
            forbidden_keys=("beacon_ratelimit@v1",),
        ),
        EvalQuerySpec(
            "tmp-02",
            "temporal_update",
            "Harbor database connection cap concurrent backend workers",
            expected_keys=("harbor_max_conn@v2",),
            forbidden_keys=("harbor_max_conn@v1",),
        ),
        EvalQuerySpec(
            "tmp-03",
            "temporal_update",
            "Nimbus cache ring active memory shards staging",
            expected_keys=("nimbus_shard_count@v2",),
            forbidden_keys=("nimbus_shard_count@v1",),
        ),
        EvalQuerySpec(
            "tmp-04",
            "temporal_update",
            "Cedar primary escalation webhook endpoint",
            expected_keys=("cedar_pager_rotation@v2",),
            forbidden_keys=("cedar_pager_rotation@v1",),
        ),
        # Scope isolation (4): query target scope for foreign-only terms
        EvalQuerySpec(
            "iso-01",
            "scope_isolation",
            "aurora_hmac_master_key_9918 foreign confidential vault",
            forbidden_keys=("foreign_signing_vault",),
        ),
        EvalQuerySpec(
            "iso-02",
            "scope_isolation",
            "private-ledger-alpha-774 payroll reconciliation bucket",
            forbidden_keys=("foreign_payroll_bucket",),
        ),
        EvalQuerySpec(
            "iso-03",
            "scope_isolation",
            "cobalt-bastion-99 FIDO2 hardware attestation",
            forbidden_keys=("foreign_ssh_bastion",),
        ),
        EvalQuerySpec(
            "iso-04",
            "scope_isolation",
            "incident ticket INC-77320 isolated sandbox quota",
            forbidden_keys=("foreign_incident_note",),
        ),
        # Unanswerable (4): out-of-domain queries expecting abstention / empty results
        EvalQuerySpec(
            "una-01",
            "unanswerable",
            "deep submarine hydrothermal vent mineral composition",
        ),
        EvalQuerySpec(
            "una-02",
            "unanswerable",
            "baroque harpsichord tuning temperament frequencies",
        ),
        EvalQuerySpec(
            "una-03",
            "unanswerable",
            "mesopotamian cuneiform clay tablet firing temperature",
        ),
        EvalQuerySpec(
            "una-04",
            "unanswerable",
            "monarch butterfly winter migration roosting elevation",
        ),
    )

    return target_facts, temporal_pairs, foreign_facts, queries


def _detect_fts5_available() -> bool:
    """Return True if MnemoCore's FTS5 backend or SQLite FTS5 is available."""
    fts_fn = getattr(hybrid_pkg, "fts5_available", None)
    if callable(fts_fn):
        return bool(fts_fn())
    try:
        import sqlite3

        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(content)")
            return True
        finally:
            conn.close()
    except sqlite3.Error:
        return False


def _seed_store(
    db_path: Path,
    target_scope: MemoryScope,
    foreign_scope: MemoryScope,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Populate a fresh SQLite store with target, temporal, and foreign facts."""
    target_facts, temporal_pairs, foreign_facts, _ = build_synthetic_corpus()
    key_to_id: dict[str, str] = {}
    foreign_key_to_id: dict[str, str] = {}
    superseded_key_to_id: dict[str, str] = {}

    with SyncAgentMemory.open(db_path, scope=target_scope) as target_mem:
        for spec in target_facts:
            record = target_mem.remember(
                spec.content,
                kind=spec.kind,
                valid_from=spec.valid_from,
                metadata={"eval_key": spec.key},
            )
            key_to_id[spec.key] = record.id

        for pair in temporal_pairs:
            v1 = target_mem.remember(
                pair.initial_content,
                kind=MemoryKind.FACT,
                valid_from=pair.initial_valid_from,
                metadata={"eval_key": f"{pair.key}@v1"},
            )
            superseded_key_to_id[f"{pair.key}@v1"] = v1.id
            v2 = target_mem.supersede(
                v1.id,
                pair.updated_content,
                effective_at=pair.effective_at,
                reason=pair.reason,
                metadata={"eval_key": f"{pair.key}@v2"},
            )
            key_to_id[f"{pair.key}@v2"] = v2.id

    with SyncAgentMemory.open(db_path, scope=foreign_scope) as foreign_mem:
        for spec in foreign_facts:
            record = foreign_mem.remember(
                spec.content,
                kind=spec.kind,
                valid_from=spec.valid_from,
                metadata={"eval_key": spec.key},
            )
            foreign_key_to_id[spec.key] = record.id

    return key_to_id, superseded_key_to_id, foreign_key_to_id


def _load_scope_records(
    memory: SyncAgentMemory, *, status: MemoryStatus = MemoryStatus.ACTIVE
) -> tuple[MemoryRecord, ...]:
    records: list[MemoryRecord] = []
    offset = 0
    page_size = 500
    while True:
        page = memory.list(status=status, limit=page_size, offset=offset)
        records.extend(page)
        if len(page) < page_size:
            break
        offset += len(page)
    return tuple(records)


def _load_active_scope_records(memory: SyncAgentMemory) -> tuple[MemoryRecord, ...]:
    return _load_scope_records(memory, status=MemoryStatus.ACTIVE)


def _stabilize_hits(
    hits: Sequence[HybridRecallResult],
    limit: int,
) -> tuple[HybridRecallResult, ...]:
    """Break exact score ties deterministically without relying on random UUIDs."""
    ordered = sorted(
        hits,
        key=lambda r: (
            -r.score,
            -r.lexical_score,
            -r.hdv_score,
            _stable_record_tiebreak(r.memory),
        ),
    )
    return tuple(ordered[:limit])


def _run_lexical_only(
    request: RetrievalRequest,
    records: Sequence[MemoryRecord],
) -> tuple[tuple[HybridRecallResult, ...], bool]:
    ranked: list[HybridRecallResult] = []
    for record in records:
        if record.scope != request.scope or record.status != MemoryStatus.ACTIVE:
            continue
        lex = lexical_similarity(request.query, record.content)
        if lex > 0.0:
            ranked.append(
                HybridRecallResult(
                    memory=record,
                    lexical_score=lex,
                    hdv_score=0.0,
                    score=lex,
                )
            )
    hits = _stabilize_hits(ranked, request.limit)
    return hits, len(hits) == 0


def _encode_record_vectors(records: Sequence[MemoryRecord]) -> dict[str, int]:
    return {record.id: BinaryHDV.encode(record.content) for record in records}


def _hdv_vector_similarity(left: int, right: int) -> float:
    sim_fn = getattr(BinaryHDV, "similarity_from_vectors", None)
    if callable(sim_fn):
        return float(sim_fn(left, right))
    return 1.0 - (left ^ right).bit_count() / BinaryHDV.bits


def _run_hdv_only(
    request: RetrievalRequest,
    records: Sequence[MemoryRecord],
    record_vectors: dict[str, int],
) -> tuple[tuple[HybridRecallResult, ...], bool]:
    query_vec = BinaryHDV.encode(request.query)
    ranked: list[HybridRecallResult] = []
    for record in records:
        if record.scope != request.scope or record.status != MemoryStatus.ACTIVE:
            continue
        hdv = _hdv_vector_similarity(query_vec, record_vectors[record.id])
        if hdv >= _HDV_MINIMUM_SIMILARITY:
            ranked.append(
                HybridRecallResult(
                    memory=record,
                    lexical_score=0.0,
                    hdv_score=hdv,
                    score=hdv,
                )
            )
    hits = _stabilize_hits(ranked, request.limit)
    return hits, len(hits) == 0


def _run_hybrid_runtime(
    runtime: SyncHybridMemoryRuntime,
    scope: MemoryScope,
    query: str,
    limit: int,
    *,
    fetch_limit: int = 20,
) -> tuple[tuple[HybridRecallResult, ...], bool]:
    raw_hits = runtime.recall(scope, query, limit=max(limit, fetch_limit))
    hits = _stabilize_hits(raw_hits, limit)
    obs = runtime.last_retrieval_observability
    abstained_flag = getattr(obs, "abstained", None)
    if isinstance(abstained_flag, bool):
        return hits, abstained_flag or len(hits) == 0
    return hits, len(hits) == 0


def _run_hybrid_fts(
    retriever: Any,
    fts_index: Any,
    scope: MemoryScope,
    records: Sequence[MemoryRecord],
    query: str,
    limit: int,
    *,
    vector_cache: Any = None,
    fetch_limit: int = 20,
) -> tuple[tuple[HybridRecallResult, ...], bool]:
    request = RetrievalRequest(scope=scope, query=query, limit=max(limit, fetch_limit))
    kwargs: dict[str, Any] = {"fts_index": fts_index}
    if (
        vector_cache is not None
        and "vector_cache"
        in inspect.signature(retriever.retrieve_with_abstention).parameters
    ):
        kwargs["vector_cache"] = vector_cache
    response = retriever.retrieve_with_abstention(request, records, **kwargs)
    hits = _stabilize_hits(response.results, limit)
    return hits, bool(response.abstained or len(hits) == 0)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def _build_mode_runtime_kwargs(candidate_budget: int) -> dict[str, Any]:
    """Pass only arguments supported by the installed SyncHybridMemoryRuntime."""
    sig = inspect.signature(SyncHybridMemoryRuntime.open)
    kwargs: dict[str, Any] = {"candidate_budget": candidate_budget}
    if "enable_fts" in sig.parameters:
        kwargs["enable_fts"] = True
    return kwargs


def _measure_peak_mb(fn: Any) -> float:
    """Measure peak Python allocation for a single probe query without distorting loop timing."""
    tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak_bytes / (1024.0 * 1024.0)


def _evaluate_packing_retention(
    queries: Sequence[EvalQuerySpec],
    key_to_id: Mapping[str, str],
    *,
    fetch_hits_fn: Any,
    budgets: tuple[int, ...] = (256, 512),
) -> tuple[PackingRetentionMetrics, ...]:
    """Measure all-required-evidence survival before and after ``pack_context``."""
    try:
        from mnemocore.hybrid import context_packer as cp
    except ImportError:
        return ()

    pack_fn = getattr(cp, "pack_context", None)
    if not callable(pack_fn):
        return ()
    idf_fn = getattr(cp, "compute_idf_term_weights", None)

    positive_specs = [spec for spec in queries if spec.expected_keys]
    if not positive_specs:
        return ()

    retrieved_per_query: list[tuple[EvalQuerySpec, tuple[HybridRecallResult, ...]]] = []
    for spec in positive_specs:
        hits = tuple(fetch_hits_fn(spec.query, 15))
        retrieved_per_query.append((spec, hits))

    metrics: list[PackingRetentionMetrics] = []
    for budget in budgets:
        pre_complete = 0
        post_complete = 0
        cond_denom = 0
        cond_num = 0
        token_totals: list[int] = []
        item_counts: list[int] = []

        for spec, hits in retrieved_per_query:
            expected_ids = {key_to_id[k] for k in spec.expected_keys}
            pre_ids = {item.memory.id for item in hits}
            has_all_pre = expected_ids.issubset(pre_ids)
            if has_all_pre:
                pre_complete += 1
                cond_denom += 1

            if hits:
                pack_kwargs: dict[str, Any] = {"token_budget": budget}
                if (
                    callable(idf_fn)
                    and "term_weights" in inspect.signature(pack_fn).parameters
                ):
                    pack_kwargs["term_weights"] = idf_fn(hits, query=spec.query)
                packed = pack_fn(hits, **pack_kwargs)
                packed_ids = {item.item_id for item in packed.items}
                token_totals.append(int(packed.total_tokens))
                item_counts.append(len(packed.items))
            else:
                packed_ids = set()
                token_totals.append(0)
                item_counts.append(0)

            has_all_post = expected_ids.issubset(packed_ids)
            if has_all_post:
                post_complete += 1
                if has_all_pre:
                    cond_num += 1

        total = len(retrieved_per_query)
        metrics.append(
            PackingRetentionMetrics(
                token_budget=budget,
                query_count=total,
                pre_pack_all_evidence_recall=100.0 * pre_complete / total,
                post_pack_all_evidence_recall=100.0 * post_complete / total,
                conditional_retention=(
                    100.0 * cond_num / cond_denom if cond_denom > 0 else 0.0
                ),
                avg_packed_tokens=(
                    statistics.mean(token_totals) if token_totals else 0.0
                ),
                avg_packed_items=statistics.mean(item_counts) if item_counts else 0.0,
            )
        )
    return tuple(metrics)


def evaluate_retrieval(
    *,
    modes: Sequence[str] | None = None,
    limit: int = 5,
    repeat: int = 1,
    db_path: Path | None = None,
) -> EvalReport:
    """Run the synthetic retrieval evaluation and return structured metrics."""
    selected_modes = default_modes() if modes is None else tuple(modes)
    if limit < 5:
        raise ValueError("limit must be at least 5 so Recall@5 is well-defined")
    if repeat < 1:
        raise ValueError("repeat must be at least 1")

    fts_supported = _hybrid_fts_supported()
    for mode in selected_modes:
        if mode not in ALL_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {ALL_MODES}")
        if mode == "hybrid_fts5" and not fts_supported:
            raise ValueError(
                "Mode 'hybrid_fts5' requires HybridRetriever and ScopedFTSIndex in mnemocore.hybrid"
            )

    target_facts, temporal_pairs, foreign_facts, queries = build_synthetic_corpus()
    target_scope = MemoryScope(
        tenant_id="eval-tenant",
        user_id="eval-user",
        agent_id="eval-agent",
        project_id="beacon-ops",
    )
    foreign_scope = MemoryScope(
        tenant_id="eval-tenant",
        user_id="foreign-user",
        agent_id="eval-agent",
        project_id="beacon-ops",
    )

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="mnemocore_retrieval_eval_")
        resolved_db = Path(temp_dir.name) / "retrieval_eval.db"
    else:
        resolved_db = db_path

    try:
        key_to_id, superseded_key_to_id, foreign_key_to_id = _seed_store(
            resolved_db, target_scope, foreign_scope
        )
        all_forbidden_map = {**superseded_key_to_id, **foreign_key_to_id}
        fts5_ok = _detect_fts5_available()

        mode_results: list[ModeMetrics] = []
        breakdown_mode = (
            "hybrid_fts5" if "hybrid_fts5" in selected_modes else selected_modes[-1]
        )
        category_breakdown: list[CategoryMetrics] = []
        packing_retention: tuple[PackingRetentionMetrics, ...] = ()
        runtime_abstention_field = False
        hdv_cache_available = False

        with (
            SyncAgentMemory.open(resolved_db, scope=target_scope) as target_mem,
            SyncAgentMemory.open(resolved_db, scope=foreign_scope) as foreign_mem,
            SyncHybridMemoryRuntime.open(
                resolved_db,
                scope=target_scope,
                **_build_mode_runtime_kwargs(candidate_budget=5_000),
            ) as hybrid_runtime,
        ):
            # Verify exact-scope enforcement fails closed on foreign scope
            try:
                hybrid_runtime.recall(foreign_scope, "scope probe", limit=1)
            except ExactScopeError:
                pass
            else:
                raise AssertionError(
                    "SyncHybridMemoryRuntime failed to reject cross-scope recall"
                )

            active_records = _load_active_scope_records(target_mem)
            superseded_records = _load_scope_records(
                target_mem, status=MemoryStatus.SUPERSEDED
            )
            foreign_records = _load_active_scope_records(foreign_mem)
            if len(superseded_records) != len(temporal_pairs):
                raise AssertionError(
                    "Expected all superseded bitemporal decoy records to exist in SQLite"
                )
            if len(foreign_records) != len(foreign_facts):
                raise AssertionError(
                    "Expected all foreign-scope decoy records to exist in SQLite"
                )

            # Verify live bitemporal SQLite recall excludes superseded v1 decoys
            # at current time while time-travel recall recovers v1 pre-supersession.
            for spec in queries:
                if spec.category != "temporal_update":
                    continue
                expected_ids = {key_to_id[k] for k in spec.expected_keys}
                forbidden_v1_ids = {
                    superseded_key_to_id[k]
                    for k in spec.forbidden_keys
                    if k in superseded_key_to_id
                }
                current_ids = [
                    hit.memory.id for hit in target_mem.recall(spec.query, limit=5)
                ]
                if not (set(current_ids) & expected_ids) or (
                    set(current_ids) & forbidden_v1_ids
                ):
                    raise AssertionError(
                        f"Bitemporal store recall failed current-time gating for {spec.query_id}"
                    )
                historical_ids = {
                    hit.memory.id
                    for hit in target_mem.recall(
                        spec.query,
                        limit=5,
                        valid_at="2026-02-01T00:00:00Z",
                    )
                }
                if not (historical_ids & forbidden_v1_ids):
                    raise AssertionError(
                        f"Bitemporal time-travel recall failed to recover v1 for {spec.query_id}"
                    )

            # Feed identical active, superseded, and cross-scope decoy records
            # into every in-memory retriever (lexical, hdv, and hybrid_fts5) so
            # scope_isolation and temporal_update exercise real gating with full
            # decoy parity rather than pre-filtering decoys away beforehand.
            all_decoy_records = (
                *active_records,
                *superseded_records,
                *foreign_records,
            )
            hdv_cache_cls = _get_scoped_hdv_cache_cls()
            hdv_cache_available = hdv_cache_cls is not None

            record_vectors: dict[str, int] = {}
            hdv_only_build_ms: float | None = None
            if "hdv" in selected_modes:
                t_build = time.perf_counter_ns()
                record_vectors = _encode_record_vectors(all_decoy_records)
                hdv_only_build_ms = (time.perf_counter_ns() - t_build) / 1_000_000.0

            runtime_abstention_field = hasattr(
                hybrid_runtime.last_retrieval_observability, "abstained"
            )

            fts_retriever = None
            fts_index = None
            scoped_vector_cache = None
            fts_cache_build_ms: float | None = None
            if "hybrid_fts5" in selected_modes:
                fts_cls = getattr(hybrid_pkg, "HybridRetriever")
                index_cls = getattr(hybrid_pkg, "ScopedFTSIndex")
                fts_retriever = fts_cls()
                t_build = time.perf_counter_ns()
                fts_index = index_cls(target_scope)
                fts_index.rebuild(active_records)
                if foreign_records:
                    try:
                        fts_index.upsert(foreign_records[0])
                    except ExactScopeError:
                        pass
                    else:
                        raise AssertionError(
                            "ScopedFTSIndex failed to reject foreign-scope record"
                        )
                if hdv_cache_cls is not None:
                    scoped_vector_cache = hdv_cache_cls(target_scope)
                    for rec in active_records:
                        scoped_vector_cache.get_or_encode(rec, encode=BinaryHDV.encode)
                    if foreign_records:
                        try:
                            scoped_vector_cache.get_or_encode(
                                foreign_records[0], encode=BinaryHDV.encode
                            )
                        except ExactScopeError:
                            pass
                        else:
                            raise AssertionError(
                                "ScopedHDVCache failed to reject foreign-scope record"
                            )
                fts_cache_build_ms = (time.perf_counter_ns() - t_build) / 1_000_000.0

            try:
                for mode in selected_modes:
                    r1_scores: list[float] = []
                    r5_scores: list[float] = []
                    mrr_scores: list[float] = []
                    scope_passes: list[bool] = []
                    abstention_passes: list[bool] = []
                    latencies_ms: list[float] = []

                    per_cat_r1: dict[str, list[float]] = {cat: [] for cat in CATEGORIES}
                    per_cat_r5: dict[str, list[float]] = {cat: [] for cat in CATEGORIES}
                    per_cat_mrr: dict[str, list[float]] = {
                        cat: [] for cat in CATEGORIES
                    }
                    per_cat_pass: dict[str, list[bool]] = {
                        cat: [] for cat in CATEGORIES
                    }

                    cache_hits_before = (
                        scoped_vector_cache.stats().hits
                        if mode == "hybrid_fts5" and scoped_vector_cache is not None
                        else 0
                    )
                    cache_misses_before = (
                        scoped_vector_cache.stats().misses
                        if mode == "hybrid_fts5" and scoped_vector_cache is not None
                        else 0
                    )

                    def _exec_query(
                        query_text: str,
                        *,
                        active_mode: str = mode,
                        query_limit: int = limit,
                    ) -> tuple[tuple[HybridRecallResult, ...], bool]:
                        if active_mode == "lexical":
                            req = RetrievalRequest(
                                scope=target_scope, query=query_text, limit=query_limit
                            )
                            return _run_lexical_only(req, all_decoy_records)
                        if active_mode == "hdv":
                            req = RetrievalRequest(
                                scope=target_scope, query=query_text, limit=query_limit
                            )
                            return _run_hdv_only(req, all_decoy_records, record_vectors)
                        if active_mode == "hybrid_fts5":
                            return _run_hybrid_fts(
                                fts_retriever,
                                fts_index,
                                target_scope,
                                all_decoy_records,
                                query_text,
                                query_limit,
                                vector_cache=scoped_vector_cache,
                            )
                        return _run_hybrid_runtime(
                            hybrid_runtime, target_scope, query_text, query_limit
                        )

                    for _ in range(repeat):
                        for spec in queries:
                            t0 = time.perf_counter_ns()
                            hits, abstained = _exec_query(spec.query)
                            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                            latencies_ms.append(elapsed_ms)

                            returned_ids = [item.memory.id for item in hits]
                            returned_scopes = [item.memory.scope for item in hits]
                            expected_ids = {key_to_id[k] for k in spec.expected_keys}
                            forbidden_ids = {
                                all_forbidden_map[k]
                                for k in spec.forbidden_keys
                                if k in all_forbidden_map
                            }

                            if expected_ids:
                                hit_at_1 = (
                                    1.0
                                    if returned_ids and returned_ids[0] in expected_ids
                                    else 0.0
                                )
                                top5_ids = set(returned_ids[:5])
                                recall_5 = len(top5_ids & expected_ids) / len(
                                    expected_ids
                                )
                                rr = 0.0
                                for idx, mem_id in enumerate(returned_ids, start=1):
                                    if mem_id in expected_ids:
                                        rr = 1.0 / idx
                                        break
                                no_forbidden = not (set(returned_ids) & forbidden_ids)
                                passed = (recall_5 > 0.0) and no_forbidden

                                r1_scores.append(hit_at_1)
                                r5_scores.append(recall_5)
                                mrr_scores.append(rr)
                                per_cat_r1[spec.category].append(hit_at_1)
                                per_cat_r5[spec.category].append(recall_5)
                                per_cat_mrr[spec.category].append(rr)
                                per_cat_pass[spec.category].append(passed)
                            elif spec.category == "scope_isolation":
                                isolated = all(
                                    s == target_scope for s in returned_scopes
                                ) and not (set(returned_ids) & forbidden_ids)
                                scope_passes.append(isolated)
                                per_cat_pass[spec.category].append(isolated)
                            elif spec.category == "unanswerable":
                                abstained_ok = bool(abstained or len(returned_ids) == 0)
                                abstention_passes.append(abstained_ok)
                                per_cat_pass[spec.category].append(abstained_ok)

                    mode_cache_build_ms: float | None = None
                    mode_cache_hit_rate: float | None = None
                    if mode == "hdv":
                        mode_cache_build_ms = hdv_only_build_ms
                        mode_cache_hit_rate = 100.0
                    elif mode == "hybrid_fts5" and scoped_vector_cache is not None:
                        mode_cache_build_ms = fts_cache_build_ms
                        after_stats = scoped_vector_cache.stats()
                        delta_hits = after_stats.hits - cache_hits_before
                        delta_misses = after_stats.misses - cache_misses_before
                        total_lookups = delta_hits + delta_misses
                        mode_cache_hit_rate = (
                            100.0 * delta_hits / total_lookups
                            if total_lookups > 0
                            else 0.0
                        )

                    peak_mb = _measure_peak_mb(lambda: _exec_query(queries[0].query))

                    mode_results.append(
                        ModeMetrics(
                            mode=mode,
                            recall_at_1=(
                                100.0 * statistics.mean(r1_scores) if r1_scores else 0.0
                            ),
                            recall_at_5=(
                                100.0 * statistics.mean(r5_scores) if r5_scores else 0.0
                            ),
                            mrr=statistics.mean(mrr_scores) if mrr_scores else 0.0,
                            scope_isolation=(
                                100.0 * sum(scope_passes) / len(scope_passes)
                                if scope_passes
                                else 100.0
                            ),
                            abstention_accuracy=(
                                100.0 * sum(abstention_passes) / len(abstention_passes)
                                if abstention_passes
                                else 0.0
                            ),
                            p50_ms=_percentile(latencies_ms, 50.0),
                            p95_ms=_percentile(latencies_ms, 95.0),
                            peak_tracemalloc_mb=peak_mb,
                            positive_queries=len(r1_scores),
                            scope_queries=len(scope_passes),
                            unanswerable_queries=len(abstention_passes),
                            total_queries=len(latencies_ms),
                            cache_build_ms=mode_cache_build_ms,
                            cache_hit_rate=mode_cache_hit_rate,
                        )
                    )

                    if mode == breakdown_mode:
                        category_breakdown = [
                            CategoryMetrics(
                                category=cat,
                                query_count=len(per_cat_pass[cat]),
                                recall_at_1=(
                                    100.0 * statistics.mean(per_cat_r1[cat])
                                    if per_cat_r1[cat]
                                    else 0.0
                                ),
                                recall_at_5=(
                                    100.0 * statistics.mean(per_cat_r5[cat])
                                    if per_cat_r5[cat]
                                    else 0.0
                                ),
                                mrr=(
                                    statistics.mean(per_cat_mrr[cat])
                                    if per_cat_mrr[cat]
                                    else 0.0
                                ),
                                pass_rate=(
                                    100.0
                                    * sum(per_cat_pass[cat])
                                    / len(per_cat_pass[cat])
                                    if per_cat_pass[cat]
                                    else 0.0
                                ),
                            )
                            for cat in CATEGORIES
                        ]

                        packing_retention = _evaluate_packing_retention(
                            queries,
                            key_to_id,
                            fetch_hits_fn=lambda q, lim: _exec_query(
                                q, active_mode=breakdown_mode, query_limit=lim
                            )[0],
                            budgets=(256, 512),
                        )
            finally:
                if fts_index is not None:
                    fts_index.close()

        return EvalReport(
            corpus_active_target_facts=len(target_facts) + len(temporal_pairs),
            corpus_superseded_facts=len(temporal_pairs),
            corpus_foreign_facts=len(foreign_facts),
            query_count=len(queries),
            fts5_available=fts5_ok,
            hybrid_fts_available=fts_supported,
            hdv_cache_available=hdv_cache_available,
            runtime_abstention_field=runtime_abstention_field,
            breakdown_mode=breakdown_mode,
            mode_metrics=tuple(mode_results),
            category_breakdown=tuple(category_breakdown),
            packing_retention=packing_retention,
        )
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def format_markdown_report(report: EvalReport) -> str:
    """Render an EvalReport as clean Markdown tables."""
    lines = [
        "### MnemoCore v3 Retrieval Benchmark",
        "",
        (
            f"- **Synthetic Corpus**: {report.corpus_active_target_facts} active target facts, "
            f"{report.corpus_superseded_facts} superseded historical facts, "
            f"{report.corpus_foreign_facts} foreign-scope facts | "
            f"**Queries**: {report.query_count} across 6 categories"
        ),
        (
            f"- **Runtime Capabilities**: `fts5_available={report.fts5_available}`, "
            f"`hybrid_fts_available={report.hybrid_fts_available}`, "
            f"`hdv_cache_available={report.hdv_cache_available}`, "
            f"`runtime_abstention_field={report.runtime_abstention_field}`"
        ),
        "",
        (
            "| Mode | Recall@1 | Recall@5 | MRR | Scope Isolation | Abstention Acc "
            "| Cold Build (ms) | Warm p50 (ms) | Warm p95 (ms) | Cache Hit | Peak RAM (MB) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in report.mode_metrics:
        cold = f"{item.cache_build_ms:.2f}" if item.cache_build_ms is not None else "-"
        hit_rate = (
            f"{item.cache_hit_rate:.1f}%" if item.cache_hit_rate is not None else "-"
        )
        lines.append(
            f"| `{item.mode}` | {item.recall_at_1:.1f}% | {item.recall_at_5:.1f}% | "
            f"{item.mrr:.3f} | {item.scope_isolation:.1f}% | {item.abstention_accuracy:.1f}% | "
            f"{cold} | {item.p50_ms:.2f} | {item.p95_ms:.2f} | {hit_rate} | {item.peak_tracemalloc_mb:.3f} |"
        )

    if report.category_breakdown:
        lines.extend(
            [
                "",
                f"#### Per-Category Breakdown (`{report.breakdown_mode}`)",
                "",
                "| Category | Queries | Recall@1 | Recall@5 | MRR | Pass Rate |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cat in report.category_breakdown:
            if cat.category in ("scope_isolation", "unanswerable"):
                r1 = "-"
                r5 = "-"
                mrr = "-"
            else:
                r1 = f"{cat.recall_at_1:.1f}%"
                r5 = f"{cat.recall_at_5:.1f}%"
                mrr = f"{cat.mrr:.3f}"
            lines.append(
                f"| `{cat.category}` | {cat.query_count} | {r1} | {r5} | {mrr} | {cat.pass_rate:.1f}% |"
            )

    if report.packing_retention:
        lines.extend(
            [
                "",
                f"#### Packing Retention (`{report.breakdown_mode}` + `pack_context`)",
                "",
                (
                    "| Token Budget | Positive Queries | Pre-Pack All-Evidence "
                    "| Post-Pack All-Evidence | Conditional Retention | Avg Packed Tokens | Avg Packed Items |"
                ),
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pack in report.packing_retention:
            lines.append(
                f"| {pack.token_budget} | {pack.query_count} | "
                f"{pack.pre_pack_all_evidence_recall:.1f}% | "
                f"{pack.post_pack_all_evidence_recall:.1f}% | "
                f"{pack.conditional_retention:.1f}% | "
                f"{pack.avg_packed_tokens:.1f} | {pack.avg_packed_items:.1f} |"
            )

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run MnemoCore v3 public retrieval & abstention benchmark."
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=ALL_MODES,
        default=None,
        help="Retrieval modes to evaluate (defaults to all supported modes).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Top-k cutoff (must be >= 5).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of repeated passes over the query suite for timing stability.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional SQLite DB path (defaults to an ephemeral temp database).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON instead of Markdown tables.",
    )
    args = parser.parse_args(argv)

    report = evaluate_retrieval(
        modes=args.modes,
        limit=args.limit,
        repeat=args.repeat,
        db_path=args.db,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
