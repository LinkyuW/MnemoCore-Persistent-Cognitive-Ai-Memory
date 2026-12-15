"""Comprehensive pure-stdlib production scale, concurrency, GDPR, portability & DoS benchmark.

Exercises MnemoCore's real SQLite, FTS5/BinaryHDV hybrid retrieval, multi-threaded
SyncAgentMemory contention, physical GDPR erasure + hash-chain verification,
portable bundle round-trip, and adversarial DoS latency guards with zero
third-party dependencies.

Usage:
    python benchmarks/production_bench.py --scales 100 1000
    python benchmarks/production_bench.py --scales 100 1000 5000 --threads 4 --json
    python benchmarks/production_bench.py --scales 100 1000 --output bench_report.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import sqlite3
import sys
import tempfile
import threading
import time
import tracemalloc
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = REPOSITORY_ROOT / "src"
if _SRC_ROOT.is_dir() and str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from mnemocore.agent_memory import (  # noqa: E402
    AdmissionFilter,
    AgentMemory,
    MemoryBlock,
    MemoryKind,
    MemoryRecord,
    MemoryScope,
    SyncAgentMemory,
    compile_cache_stable_context,
    measure_prefix_stability,
    verify_bundle,
)
from mnemocore.hybrid import (  # noqa: E402
    BinaryHDV,
    HybridRetriever,
    RetrievalRequest,
    ScopedFTSIndex,
    ScopedHDVCache,
    extract_entities,
    parse_temporal_query,
)

_SERVICES = (
    "beacon-gateway",
    "harbor-postgres",
    "quartz-pipeline",
    "nimbus-cache",
    "solstice-cli",
    "cedar-observability",
)
_TOPICS = (
    "tls-rotation",
    "connection-pooling",
    "canary-rollback",
    "wal-archiving",
    "circuit-breaker",
    "rate-limiting",
    "slo-burnrate",
    "audit-hashchain",
)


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


def _sqlite_total_bytes(db_path: Path) -> int:
    total = db_path.stat().st_size if db_path.exists() else 0
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            total += sidecar.stat().st_size
    return total


def _checkpoint_db(db_path: Path) -> None:
    if not db_path.exists():
        return
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _raw_db_contains(db_path: Path, marker: bytes) -> bool:
    for candidate in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if candidate.exists() and marker in candidate.read_bytes():
            return True
    return False


def _synthetic_record_text(index: int) -> str:
    service = _SERVICES[index % len(_SERVICES)]
    topic = _TOPICS[(index // len(_SERVICES)) % len(_TOPICS)]
    shard = index % 32
    return (
        f"Service {service} shard-{shard:02d} handles {topic} with deterministic "
        f"policy tag rec{index:06d} and latency budget {50 + (index % 200)} ms."
    )


@dataclass(frozen=True, slots=True)
class ScalePointMetrics:
    scale: int
    prefilter_active: bool
    fts_backend: str
    remember_ops_per_sec: float
    remember_p50_ms: float
    remember_p95_ms: float
    remember_p99_ms: float
    recall_p50_ms: float
    recall_p95_ms: float
    recall_p99_ms: float
    hybrid_cold_build_ms: float
    hybrid_warm_p50_ms: float
    hybrid_warm_p95_ms: float
    hybrid_warm_p99_ms: float
    db_bytes: int
    bytes_per_record: float
    peak_tracemalloc_mb: float


@dataclass(frozen=True, slots=True)
class ContentionMetrics:
    threads: int
    writer_threads: int
    reader_threads: int
    total_ops: int
    write_ops: int
    read_ops: int
    ops_per_sec: float
    overall_p50_ms: float
    overall_p95_ms: float
    overall_p99_ms: float
    write_p50_ms: float
    write_p95_ms: float
    write_p99_ms: float
    read_p50_ms: float
    read_p95_ms: float
    read_p99_ms: float
    error_count: int


@dataclass(frozen=True, slots=True)
class GdprAndChainMetrics:
    total_records: int
    erased_records: int
    erase_ms: float
    bytes_before: int
    bytes_after: int
    bytes_reclaimed: int
    markers_present_before: bool
    raw_bytes_scrubbed: bool
    chain_valid: bool
    chain_entries: int
    verify_chain_ms: float
    verify_entries_per_sec: float


@dataclass(frozen=True, slots=True)
class PortableBundleMetrics:
    record_count: int
    block_count: int
    bundle_kb: float
    export_ms: float
    export_records_per_sec: float
    verify_ms: float
    verify_records_per_sec: float
    import_ms: float
    import_records_per_sec: float
    imported_memories: int
    verified_hmac: bool


@dataclass(frozen=True, slots=True)
class AdversarialGuardMetric:
    name: str
    input_bytes: int
    iterations: int
    p50_ms: float
    max_ms: float
    detail: str


@dataclass(frozen=True, slots=True)
class ProductionBenchReport:
    python_version: str
    platform: str
    sqlite_version: str
    scales: tuple[ScalePointMetrics, ...]
    contention: ContentionMetrics
    gdpr_chain: GdprAndChainMetrics
    portable_bundle: PortableBundleMetrics
    adversarial_guards: tuple[AdversarialGuardMetric, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "python_version": self.python_version,
            "platform": self.platform,
            "sqlite_version": self.sqlite_version,
            "scales": [asdict(item) for item in self.scales],
            "contention": asdict(self.contention),
            "gdpr_chain": asdict(self.gdpr_chain),
            "portable_bundle": asdict(self.portable_bundle),
            "adversarial_guards": [asdict(item) for item in self.adversarial_guards],
        }


async def _benchmark_one_scale(
    scale: int,
    *,
    query_count: int = 25,
    prefilter_threshold: int = 1000,
) -> ScalePointMetrics:
    scope = MemoryScope(
        tenant_id="prod-bench",
        user_id="bench-user",
        agent_id="bench-agent",
        project_id=f"scale-{scale}",
    )
    with tempfile.TemporaryDirectory(prefix=f"mnemocore-scale-{scale}-") as tmpdir:
        db_path = Path(tmpdir) / "scale.db"
        memory = await AgentMemory.open(db_path, scope=scope)
        active_records: list[MemoryRecord] = []
        remember_latencies: list[float] = []
        recall_latencies: list[float] = []
        try:
            t_remember_start = time.perf_counter_ns()
            for idx in range(scale):
                text = _synthetic_record_text(idx)
                t0 = time.perf_counter_ns()
                rec = await memory.remember(
                    text,
                    kind=MemoryKind.FACT if idx % 2 == 0 else MemoryKind.OBSERVATION,
                )
                remember_latencies.append((time.perf_counter_ns() - t0) / 1_000_000.0)
                active_records.append(rec)
            remember_total_s = max(
                (time.perf_counter_ns() - t_remember_start) / 1_000_000_000.0, 1e-9
            )

            queries = [
                f"{_SERVICES[i % len(_SERVICES)]} {_TOPICS[i % len(_TOPICS)]} "
                f"rec{(i * max(1, scale // query_count)) % scale:06d}"
                for i in range(query_count)
            ]
            for query in queries:
                t0 = time.perf_counter_ns()
                await memory.recall(query, limit=10)
                recall_latencies.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        finally:
            await memory.close()

        tracemalloc.start()
        try:
            retriever = HybridRetriever(prefilter_threshold=prefilter_threshold)
            fts_index = ScopedFTSIndex(scope)
            vector_cache = ScopedHDVCache(scope, max_entries=max(scale + 64, 2048))
            try:
                t_cold = time.perf_counter_ns()
                fts_index.rebuild(active_records)
                for rec in active_records:
                    vector_cache.get_or_encode(rec, encode=BinaryHDV.encode)
                hybrid_cold_build_ms = (time.perf_counter_ns() - t_cold) / 1_000_000.0

                hybrid_warm_latencies: list[float] = []
                fts_backend = fts_index.backend
                for query in queries:
                    req = RetrievalRequest(scope=scope, query=query, limit=10)
                    t0 = time.perf_counter_ns()
                    resp = retriever.retrieve_with_abstention(
                        req,
                        active_records,
                        fts_index=fts_index,
                        vector_cache=vector_cache,
                    )
                    hybrid_warm_latencies.append(
                        (time.perf_counter_ns() - t0) / 1_000_000.0
                    )
                    fts_backend = resp.fts_backend
            finally:
                fts_index.close()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        _checkpoint_db(db_path)
        db_bytes = _sqlite_total_bytes(db_path)

    return ScalePointMetrics(
        scale=scale,
        prefilter_active=scale > prefilter_threshold,
        fts_backend=fts_backend,
        remember_ops_per_sec=scale / remember_total_s,
        remember_p50_ms=_percentile(remember_latencies, 50.0),
        remember_p95_ms=_percentile(remember_latencies, 95.0),
        remember_p99_ms=_percentile(remember_latencies, 99.0),
        recall_p50_ms=_percentile(recall_latencies, 50.0),
        recall_p95_ms=_percentile(recall_latencies, 95.0),
        recall_p99_ms=_percentile(recall_latencies, 99.0),
        hybrid_cold_build_ms=hybrid_cold_build_ms,
        hybrid_warm_p50_ms=_percentile(hybrid_warm_latencies, 50.0),
        hybrid_warm_p95_ms=_percentile(hybrid_warm_latencies, 95.0),
        hybrid_warm_p99_ms=_percentile(hybrid_warm_latencies, 99.0),
        db_bytes=db_bytes,
        bytes_per_record=db_bytes / max(scale, 1),
        peak_tracemalloc_mb=peak_bytes / (1024.0 * 1024.0),
    )


def benchmark_concurrent_contention(
    *,
    threads: int = 4,
    writes_per_writer: int = 40,
    reads_per_reader: int = 60,
) -> ContentionMetrics:
    total_threads = max(2, threads)
    writer_threads = 1 if total_threads < 4 else max(1, total_threads // 4)
    reader_threads = total_threads - writer_threads
    scope = MemoryScope(
        tenant_id="prod-bench",
        user_id="bench-user",
        agent_id="bench-agent",
        project_id="contention",
    )

    with tempfile.TemporaryDirectory(prefix="mnemocore-contention-") as tmpdir:
        db_path = Path(tmpdir) / "contention.db"
        with SyncAgentMemory.open(db_path, scope=scope) as memory:
            for idx in range(80):
                memory.remember(_synthetic_record_text(idx), kind=MemoryKind.FACT)

            barrier = threading.Barrier(total_threads)
            lock = threading.Lock()
            write_latencies: list[float] = []
            read_latencies: list[float] = []
            errors: list[str] = []

            def _writer(worker_id: int) -> None:
                local_latencies: list[float] = []
                try:
                    barrier.wait()
                    for step in range(writes_per_writer):
                        t0 = time.perf_counter_ns()
                        memory.remember(
                            f"Concurrent writer {worker_id} step {step} "
                            f"{_SERVICES[step % len(_SERVICES)]} {_TOPICS[step % len(_TOPICS)]}",
                            kind=MemoryKind.OBSERVATION,
                        )
                        local_latencies.append(
                            (time.perf_counter_ns() - t0) / 1_000_000.0
                        )
                except Exception as exc:  # pragma: no cover - captured as error_count
                    with lock:
                        errors.append(f"writer-{worker_id}: {exc!r}")
                finally:
                    with lock:
                        write_latencies.extend(local_latencies)

            def _reader(worker_id: int) -> None:
                local_latencies: list[float] = []
                try:
                    barrier.wait()
                    for step in range(reads_per_reader):
                        query = f"{_SERVICES[(worker_id + step) % len(_SERVICES)]} {_TOPICS[step % len(_TOPICS)]}"
                        t0 = time.perf_counter_ns()
                        memory.recall(query, limit=10)
                        local_latencies.append(
                            (time.perf_counter_ns() - t0) / 1_000_000.0
                        )
                except Exception as exc:  # pragma: no cover - captured as error_count
                    with lock:
                        errors.append(f"reader-{worker_id}: {exc!r}")
                finally:
                    with lock:
                        read_latencies.extend(local_latencies)

            workers: list[threading.Thread] = [
                threading.Thread(target=_writer, args=(i,), name=f"bench-writer-{i}")
                for i in range(writer_threads)
            ] + [
                threading.Thread(target=_reader, args=(i,), name=f"bench-reader-{i}")
                for i in range(reader_threads)
            ]

            t_start = time.perf_counter_ns()
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join()
            elapsed_s = max((time.perf_counter_ns() - t_start) / 1_000_000_000.0, 1e-9)

    all_latencies = write_latencies + read_latencies
    total_ops = len(all_latencies)
    return ContentionMetrics(
        threads=total_threads,
        writer_threads=writer_threads,
        reader_threads=reader_threads,
        total_ops=total_ops,
        write_ops=len(write_latencies),
        read_ops=len(read_latencies),
        ops_per_sec=total_ops / elapsed_s,
        overall_p50_ms=_percentile(all_latencies, 50.0),
        overall_p95_ms=_percentile(all_latencies, 95.0),
        overall_p99_ms=_percentile(all_latencies, 99.0),
        write_p50_ms=_percentile(write_latencies, 50.0),
        write_p95_ms=_percentile(write_latencies, 95.0),
        write_p99_ms=_percentile(write_latencies, 99.0),
        read_p50_ms=_percentile(read_latencies, 50.0),
        read_p95_ms=_percentile(read_latencies, 95.0),
        read_p99_ms=_percentile(read_latencies, 99.0),
        error_count=len(errors),
    )


def benchmark_gdpr_erase_and_chain(
    *,
    normal_records: int = 100,
    sensitive_records: int = 20,
) -> GdprAndChainMetrics:
    scope = MemoryScope(
        tenant_id="prod-bench",
        user_id="gdpr-subject",
        agent_id="bench-agent",
        project_id="gdpr-audit",
    )
    marker_prefix = "GDPR_ERASE_BENCH_CANARY_9F3A7C"

    with tempfile.TemporaryDirectory(prefix="mnemocore-gdpr-") as tmpdir:
        db_path = Path(tmpdir) / "gdpr.db"
        sensitive_ids: list[str] = []
        markers: list[bytes] = []

        with SyncAgentMemory.open(db_path, scope=scope) as memory:
            for idx in range(normal_records):
                memory.remember(_synthetic_record_text(idx), kind=MemoryKind.FACT)
            for idx in range(sensitive_records):
                marker = f"{marker_prefix}_{idx:04d}"
                markers.append(marker.encode("utf-8"))
                payload = f"Personal record {marker} " + ("sensitive-payload " * 24)
                rec = memory.remember(payload, kind=MemoryKind.OBSERVATION)
                sensitive_ids.append(rec.id)

        _checkpoint_db(db_path)
        bytes_before = _sqlite_total_bytes(db_path)
        markers_present_before = all(_raw_db_contains(db_path, m) for m in markers)

        with SyncAgentMemory.open(db_path, scope=scope) as memory:
            t_erase = time.perf_counter_ns()
            receipt = memory.erase(sensitive_ids)
            erase_ms = (time.perf_counter_ns() - t_erase) / 1_000_000.0

            t_verify = time.perf_counter_ns()
            chain = memory.verify_chain()
            verify_chain_ms = (time.perf_counter_ns() - t_verify) / 1_000_000.0

        _checkpoint_db(db_path)
        bytes_after = _sqlite_total_bytes(db_path)
        raw_bytes_scrubbed = not any(_raw_db_contains(db_path, m) for m in markers)

    verify_s = max(verify_chain_ms / 1000.0, 1e-9)
    return GdprAndChainMetrics(
        total_records=normal_records + sensitive_records,
        erased_records=receipt.erased_count,
        erase_ms=erase_ms,
        bytes_before=bytes_before,
        bytes_after=bytes_after,
        bytes_reclaimed=bytes_before - bytes_after,
        markers_present_before=markers_present_before,
        raw_bytes_scrubbed=raw_bytes_scrubbed,
        chain_valid=chain.valid,
        chain_entries=chain.entry_count,
        verify_chain_ms=verify_chain_ms,
        verify_entries_per_sec=chain.entry_count / verify_s,
    )


def benchmark_portable_bundle(*, record_count: int = 200) -> PortableBundleMetrics:
    scope = MemoryScope(
        tenant_id="prod-bench",
        user_id="bundle-user",
        agent_id="bench-agent",
        project_id="portable-roundtrip",
    )
    signing_key = b"mnemocore-production-bench-hmac-key-2026"

    with tempfile.TemporaryDirectory(prefix="mnemocore-bundle-") as tmpdir:
        src_db = Path(tmpdir) / "source.db"
        dst_db = Path(tmpdir) / "target.db"

        with SyncAgentMemory.open(src_db, scope=scope) as src_mem:
            src_mem.upsert_block(
                "persona",
                "Deterministic engineering assistant with strict scope isolation.",
                description="Core persona directive",
                read_only=True,
            )
            src_mem.upsert_block(
                "runbook",
                "Always verify hash chain and run rollback checks before promotion.",
                description="Operational checklist",
            )
            for idx in range(record_count):
                src_mem.remember(_synthetic_record_text(idx), kind=MemoryKind.FACT)

            t_export = time.perf_counter_ns()
            bundle = src_mem.export_bundle(signing_key=signing_key)
            export_ms = (time.perf_counter_ns() - t_export) / 1_000_000.0

        bundle_bytes = len(
            json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )

        t_verify = time.perf_counter_ns()
        verify_bundle(bundle, signing_key=signing_key)
        verify_ms = (time.perf_counter_ns() - t_verify) / 1_000_000.0

        with SyncAgentMemory.open(dst_db, scope=scope) as dst_mem:
            t_import = time.perf_counter_ns()
            report = dst_mem.import_bundle(bundle, signing_key=signing_key)
            import_ms = (time.perf_counter_ns() - t_import) / 1_000_000.0

    return PortableBundleMetrics(
        record_count=record_count,
        block_count=2,
        bundle_kb=bundle_bytes / 1024.0,
        export_ms=export_ms,
        export_records_per_sec=record_count / max(export_ms / 1000.0, 1e-9),
        verify_ms=verify_ms,
        verify_records_per_sec=record_count / max(verify_ms / 1000.0, 1e-9),
        import_ms=import_ms,
        import_records_per_sec=record_count / max(import_ms / 1000.0, 1e-9),
        imported_memories=report.imported,
        verified_hmac="hmac_sha256" in bundle,
    )


def _measure_guard(
    name: str,
    payload_bytes: int,
    fn: Any,
    *,
    iterations: int = 5,
) -> AdversarialGuardMetric:
    samples: list[float] = []
    detail = ""
    for _ in range(iterations):
        t0 = time.perf_counter_ns()
        detail = str(fn())
        samples.append((time.perf_counter_ns() - t0) / 1_000_000.0)
    return AdversarialGuardMetric(
        name=name,
        input_bytes=payload_bytes,
        iterations=iterations,
        p50_ms=_percentile(samples, 50.0),
        max_ms=max(samples),
        detail=detail,
    )


def benchmark_adversarial_guards() -> tuple[AdversarialGuardMetric, ...]:
    path_payload_small = ".a/" * 4000
    path_payload_100k = ".a/" * 34000
    camel_payload_small = "a Word " * 8000
    camel_payload_100k = "a Word " * 14500
    temporal_repeat = "today " * 2000
    temporal_far_future = "on 9999-12-31"
    admission_100k = (
        "Regular operational telemetry observation for service node. " * 1720
    )[:102_400]
    admission_filter = AdmissionFilter()

    scope = MemoryScope(
        tenant_id="prod-bench",
        user_id="guard-user",
        agent_id="bench-agent",
        project_id="cache-stability",
    )
    base_time = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    blocks = [
        MemoryBlock(
            scope_key=scope.scope_key,
            label="system",
            value="Pinned operational directive for cache-stable prompt compilation.",
            description="System directive",
            char_limit=4000,
            read_only=True,
            version=1,
            updated_at=base_time,
        )
    ]
    base_records = [
        MemoryRecord(
            id=f"rec-{idx:04d}",
            scope=scope,
            kind=MemoryKind.OBSERVATION,
            content=_synthetic_record_text(idx),
            created_at=base_time + timedelta(seconds=idx),
            updated_at=base_time + timedelta(seconds=idx),
            valid_from=base_time + timedelta(seconds=idx),
        )
        for idx in range(200)
    ]
    appended_records = base_records + [
        MemoryRecord(
            id=f"rec-{idx:04d}",
            scope=scope,
            kind=MemoryKind.OBSERVATION,
            content=_synthetic_record_text(idx),
            created_at=base_time + timedelta(seconds=idx),
            updated_at=base_time + timedelta(seconds=idx),
            valid_from=base_time + timedelta(seconds=idx),
        )
        for idx in range(200, 205)
    ]

    def _run_cache_stability() -> str:
        turn1 = compile_cache_stable_context(base_records, blocks=blocks)
        turn2 = compile_cache_stable_context(appended_records, blocks=blocks)
        stability = measure_prefix_stability(turn1, turn2)
        if not stability["is_append_only"] or stability["preserved_ratio"] != 1.0:
            raise AssertionError(f"Prefix stability violated: {stability}")
        return (
            f"append_only={stability['is_append_only']}, "
            f"preserved={stability['preserved_ratio']:.2f}, "
            f"prefix_bytes={stability['previous_prefix_bytes']}"
        )

    cache_input_bytes = sum(len(r.content.encode("utf-8")) for r in appended_records)

    return (
        _measure_guard(
            'extract_entities(".a/" * 4000)',
            len(path_payload_small.encode("utf-8")),
            lambda: f"entities={len(extract_entities(path_payload_small))}",
        ),
        _measure_guard(
            'extract_entities(".a/" * 34000) [~100 KB]',
            len(path_payload_100k.encode("utf-8")),
            lambda: f"entities={len(extract_entities(path_payload_100k))}",
        ),
        _measure_guard(
            'extract_entities("a Word " * 8000)',
            len(camel_payload_small.encode("utf-8")),
            lambda: f"entities={len(extract_entities(camel_payload_small))}",
        ),
        _measure_guard(
            'extract_entities("a Word " * 14500) [~100 KB]',
            len(camel_payload_100k.encode("utf-8")),
            lambda: f"entities={len(extract_entities(camel_payload_100k))}",
        ),
        _measure_guard(
            'parse_temporal_query("today " * 2000)',
            len(temporal_repeat.encode("utf-8")),
            lambda: (
                f"phrases={len(parse_temporal_query(temporal_repeat).matched_phrases)}"
            ),
        ),
        _measure_guard(
            'parse_temporal_query("on 9999-12-31")',
            len(temporal_far_future.encode("utf-8")),
            lambda: f"valid_at={parse_temporal_query(temporal_far_future).valid_at!r}",
        ),
        _measure_guard(
            "AdmissionFilter.evaluate_content(100 KB)",
            len(admission_100k.encode("utf-8")),
            lambda: (
                f"admitted={admission_filter.evaluate_content(admission_100k).admitted}"
            ),
        ),
        _measure_guard(
            "compile_cache_stable_context() + prefix stability",
            cache_input_bytes,
            _run_cache_stability,
        ),
    )


def run_production_benchmarks(
    *,
    scales: Sequence[int] = (100, 1000),
    threads: int = 4,
) -> ProductionBenchReport:
    for scale in scales:
        if scale < 1:
            raise ValueError(f"scale must be >= 1, got {scale}")
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")

    scale_results = tuple(asyncio.run(_benchmark_one_scale(scale)) for scale in scales)
    contention = benchmark_concurrent_contention(threads=threads)
    gdpr_chain = benchmark_gdpr_erase_and_chain()
    portable_bundle = benchmark_portable_bundle()
    adversarial_guards = benchmark_adversarial_guards()

    return ProductionBenchReport(
        python_version=platform.python_version(),
        platform=platform.platform(),
        sqlite_version=sqlite3.sqlite_version,
        scales=scale_results,
        contention=contention,
        gdpr_chain=gdpr_chain,
        portable_bundle=portable_bundle,
        adversarial_guards=adversarial_guards,
    )


def format_markdown_report(report: ProductionBenchReport) -> str:
    lines = [
        "# MnemoCore Production Benchmark Suite",
        "",
        (
            f"- **Python**: `{report.python_version}` | **SQLite**: `{report.sqlite_version}` "
            f"| **Platform**: `{report.platform}`"
        ),
        "",
        "## 1. Scale Curve (`AgentMemory` SQLite + `HybridRetriever` FTS5/HDV)",
        "",
        (
            "| Scale | Prefilter (>1000) | FTS Backend | Remember (ops/s) "
            "| Remember p50/p95/p99 (ms) | Recall p50/p95/p99 (ms) "
            "| Hybrid Cold Build (ms) | Hybrid Warm p50/p95/p99 (ms) "
            "| DB (B/rec) | Peak RAM (MB) |"
        ),
        "| ---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report.scales:
        lines.append(
            f"| {s.scale:,} | {'yes' if s.prefilter_active else 'no'} | `{s.fts_backend}` "
            f"| {s.remember_ops_per_sec:,.1f} "
            f"| {s.remember_p50_ms:.2f} / {s.remember_p95_ms:.2f} / {s.remember_p99_ms:.2f} "
            f"| {s.recall_p50_ms:.2f} / {s.recall_p95_ms:.2f} / {s.recall_p99_ms:.2f} "
            f"| {s.hybrid_cold_build_ms:.2f} "
            f"| {s.hybrid_warm_p50_ms:.2f} / {s.hybrid_warm_p95_ms:.2f} / {s.hybrid_warm_p99_ms:.2f} "
            f"| {s.bytes_per_record:,.0f} | {s.peak_tracemalloc_mb:.2f} |"
        )

    c = report.contention
    lines.extend(
        [
            "",
            "## 2. Concurrent Read/Write Contention (`SyncAgentMemory`)",
            "",
            (
                "| Threads (W/R) | Total Ops | Throughput (ops/s) "
                "| Overall p50/p95/p99 (ms) | Write p50/p95/p99 (ms) "
                "| Read p50/p95/p99 (ms) | Errors |"
            ),
            "| :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| {c.threads} ({c.writer_threads}W/{c.reader_threads}R) | {c.total_ops} "
                f"| {c.ops_per_sec:,.1f} "
                f"| {c.overall_p50_ms:.2f} / {c.overall_p95_ms:.2f} / {c.overall_p99_ms:.2f} "
                f"| {c.write_p50_ms:.2f} / {c.write_p95_ms:.2f} / {c.write_p99_ms:.2f} "
                f"| {c.read_p50_ms:.2f} / {c.read_p95_ms:.2f} / {c.read_p99_ms:.2f} "
                f"| {c.error_count} |"
            ),
        ]
    )

    g = report.gdpr_chain
    lines.extend(
        [
            "",
            "## 3. Cryptographic GDPR `erase()` & `verify_chain()`",
            "",
            (
                "| Total Records | Erased | Erase Latency (ms) | Disk Reclaimed (B) "
                "| Pre-Erase Markers | Raw Bytes Scrubbed | Chain Valid "
                "| Chain Entries | Verify Throughput (entries/s) |"
            ),
            "| ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: |",
            (
                f"| {g.total_records} | {g.erased_records} | {g.erase_ms:.2f} "
                f"| {g.bytes_reclaimed:,} | {g.markers_present_before} "
                f"| {g.raw_bytes_scrubbed} | {g.chain_valid} "
                f"| {g.chain_entries} | {g.verify_entries_per_sec:,.0f} |"
            ),
        ]
    )

    b = report.portable_bundle
    lines.extend(
        [
            "",
            "## 4. Portable Bundle (`export_bundle` / `verify_bundle` / `import_bundle`)",
            "",
            (
                "| Records | Blocks | Bundle (KB) | Export (ms / rec/s) "
                "| Verify+HMAC (ms / rec/s) | Import (ms / rec/s) | Imported |"
            ),
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| {b.record_count} | {b.block_count} | {b.bundle_kb:.1f} "
                f"| {b.export_ms:.2f} / {b.export_records_per_sec:,.0f} "
                f"| {b.verify_ms:.2f} / {b.verify_records_per_sec:,.0f} "
                f"| {b.import_ms:.2f} / {b.import_records_per_sec:,.0f} "
                f"| {b.imported_memories} |"
            ),
        ]
    )

    lines.extend(
        [
            "",
            "## 5. Adversarial Security & DoS Latency Guards",
            "",
            "| Guard Check | Input Size (B) | p50 (ms) | Max (ms) | Verification |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for guard in report.adversarial_guards:
        lines.append(
            f"| `{guard.name}` | {guard.input_bytes:,} | {guard.p50_ms:.2f} "
            f"| {guard.max_ms:.2f} | {guard.detail} |"
        )

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run MnemoCore pure-stdlib production scale, concurrency, GDPR, bundle & DoS benchmarks."
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        type=int,
        default=[100, 1000],
        help="Corpus sizes for the scale curve (default: 100 1000; supports 5000, 10000+).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Total concurrent threads for SyncAgentMemory contention test (default: 4).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of Markdown tables.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path (writes JSON if --json or .json suffix, else Markdown).",
    )
    args = parser.parse_args(argv)

    report = run_production_benchmarks(scales=args.scales, threads=args.threads)
    json_text = json.dumps(report.to_dict(), indent=2)
    markdown_text = format_markdown_report(report)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json = args.json or args.output.suffix.lower() == ".json"
        args.output.write_text(
            (json_text if write_json else markdown_text) + "\n",
            encoding="utf-8",
        )

    print(json_text if args.json else markdown_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
