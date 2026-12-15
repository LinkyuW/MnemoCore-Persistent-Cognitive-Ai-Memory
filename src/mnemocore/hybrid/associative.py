"""Bitemporal bounded Personalized PageRank (PPR) over MnemoCore memory relations.

Pure-stdlib implementation inspired by HippoRAG 2 / MemORAI / RECON:
- Filters both memory nodes and relation edges by exact ``MemoryScope``,
  valid-time half-open intervals ``[valid_from, valid_to)``, and knowledge-time
  cutoffs ``created_at <= known_at`` BEFORE propagation.
- Excludes negative/invalidation relations (such as ``supersedes`` and
  ``contradicts``) from positive associative support.
- Builds row-stochastic transitions ``P`` weighted by confidence, redirects
  dangling rows to the normalized seed distribution ``q`` so total probability
  mass ``sum(p) == 1.0`` is conserved at every step, and reconstructs explicit
  minimum-hop evidence paths.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

from mnemocore.agent_memory import (
    MemoryRecord,
    MemoryRelation,
    MemoryScope,
    MemoryStatus,
    utc_now,
)

from .eligibility import dedupe_latest_revisions, is_retrievable

DEFAULT_EXCLUDED_RELATION_TYPES: frozenset[str] = frozenset(
    {"supersedes", "contradicts"}
)


def _normalize_optional_utc(value: datetime | None, name: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a timezone-aware datetime or None")
    try:
        offset = value.utcoffset()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a timezone-aware datetime") from error
    if value.tzinfo is None or offset is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _contains_half_open(
    instant: datetime,
    start: datetime | None,
    end: datetime | None,
) -> bool:
    return (start is None or start <= instant) and (end is None or instant < end)


@dataclass(frozen=True, slots=True)
class RelationEdge:
    """Directed typed relation edge between two memory records."""

    source_id: str
    target_id: str
    relation_type: str
    confidence: float = 1.0
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    created_at: datetime | None = None
    scope_key: str | None = None

    def __post_init__(self) -> None:
        for attr in ("source_id", "target_id", "relation_type"):
            raw = getattr(self, attr)
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"{attr} must be a non-empty string")
            object.__setattr__(self, attr, raw.strip())

        if (
            not isinstance(self.confidence, (int, float))
            or isinstance(self.confidence, bool)
            or not math.isfinite(self.confidence)
            or not 0.0 <= self.confidence <= 1.0
        ):
            raise ValueError("confidence must be between 0.0 and 1.0")
        object.__setattr__(self, "confidence", float(self.confidence))

        vf = _normalize_optional_utc(self.valid_from, "valid_from")
        vt = _normalize_optional_utc(self.valid_to, "valid_to")
        ca = _normalize_optional_utc(self.created_at, "created_at")
        if vf is not None and vt is not None and vt <= vf:
            raise ValueError("valid_to must be after valid_from")
        object.__setattr__(self, "valid_from", vf)
        object.__setattr__(self, "valid_to", vt)
        object.__setattr__(self, "created_at", ca)

        if self.scope_key is not None:
            if not isinstance(self.scope_key, str) or not self.scope_key.strip():
                raise ValueError("scope_key must be a non-empty string or None")
            object.__setattr__(self, "scope_key", self.scope_key.strip())

    @classmethod
    def from_memory_relation(cls, relation: MemoryRelation) -> RelationEdge:
        """Convert an AgentMemory :class:`MemoryRelation` into a :class:`RelationEdge`."""
        return cls(
            source_id=relation.source_id,
            target_id=relation.target_id,
            relation_type=relation.relation_type,
            confidence=relation.confidence,
            valid_from=relation.valid_from,
            valid_to=relation.valid_to,
            created_at=relation.created_at,
            scope_key=relation.scope.scope_key,
        )


@dataclass(frozen=True, slots=True)
class AssociativeHit:
    """One ranked node discovered by :func:`bitemporal_ppr` with provenance."""

    memory_id: str
    ppr_score: float
    hop_distance: int
    evidence_path: tuple[str, ...]
    edge_types: tuple[str, ...]


def _coerce_edge(edge: RelationEdge | MemoryRelation) -> RelationEdge:
    if isinstance(edge, RelationEdge):
        return edge
    if isinstance(edge, MemoryRelation):
        return RelationEdge.from_memory_relation(edge)
    raise TypeError("edges must contain RelationEdge or MemoryRelation instances")


def _record_is_active_at(
    record: MemoryRecord,
    *,
    scope: MemoryScope,
    valid_at: datetime,
    known_at: datetime,
) -> bool:
    if record.scope != scope:
        return False
    if not is_retrievable(record, historical=True):
        return False
    valid_to = record.valid_to
    if record.status == MemoryStatus.SUPERSEDED:
        if record.superseded_at is not None:
            if known_at < record.superseded_at:
                valid_to = record.previous_valid_to
            elif valid_to is None:
                return False
        elif valid_to is None:
            return False
    return record.created_at <= known_at and _contains_half_open(
        valid_at, record.valid_from, valid_to
    )


def _edge_is_active_at(
    edge: RelationEdge,
    *,
    scope_key: str,
    active_node_ids: set[str],
    valid_at: datetime,
    known_at: datetime,
    excluded_types_cf: frozenset[str],
) -> bool:
    if edge.scope_key is not None and edge.scope_key != scope_key:
        return False
    if edge.relation_type.casefold() in excluded_types_cf:
        return False
    if edge.confidence <= 0.0:
        return False
    if edge.source_id == edge.target_id:
        return False
    if edge.source_id not in active_node_ids or edge.target_id not in active_node_ids:
        return False
    if not _contains_half_open(valid_at, edge.valid_from, edge.valid_to):
        return False
    if edge.created_at is not None and edge.created_at > known_at:
        return False
    return True


def _reconstruct_shortest_paths(
    seed_ids: Iterable[str],
    adj: Mapping[str, Mapping[str, tuple[float, str]]],
) -> dict[str, tuple[int, tuple[str, ...], tuple[str, ...]]]:
    """Find deterministic min-hop, max-confidence paths from *seed_ids*."""
    # Priority key: (hops, -log_confidence_sum, node_id)
    best: dict[str, tuple[int, float, tuple[str, ...], tuple[str, ...]]] = {}
    heap: list[tuple[int, float, str, tuple[str, ...], tuple[str, ...]]] = []

    for sid in sorted(seed_ids):
        best[sid] = (0, 0.0, (sid,), ())
        heapq.heappush(heap, (0, 0.0, sid, (sid,), ()))

    while heap:
        hops, neg_log_conf, node_id, path, edge_types = heapq.heappop(heap)
        recorded = best.get(node_id)
        if recorded is not None and (hops, neg_log_conf) > (recorded[0], recorded[1]):
            continue

        for nbr_id, (conf, rel_type) in adj.get(node_id, {}).items():
            step_penalty = -math.log(max(conf, 1e-12))
            cand_hops = hops + 1
            cand_neg_log = neg_log_conf + step_penalty
            cand_path = (*path, nbr_id)
            cand_types = (*edge_types, rel_type)
            prev = best.get(nbr_id)
            if prev is None or (cand_hops, cand_neg_log, cand_path) < (
                prev[0],
                prev[1],
                prev[2],
            ):
                best[nbr_id] = (cand_hops, cand_neg_log, cand_path, cand_types)
                heapq.heappush(
                    heap, (cand_hops, cand_neg_log, nbr_id, cand_path, cand_types)
                )

    return {
        node_id: (hops, path, edge_types)
        for node_id, (hops, _neg_log, path, edge_types) in best.items()
    }


def bitemporal_ppr(
    seed_scores: Mapping[str, float],
    records: Iterable[MemoryRecord],
    edges: Iterable[RelationEdge | MemoryRelation],
    *,
    scope: MemoryScope,
    valid_at: datetime | None = None,
    known_at: datetime | None = None,
    damping: float = 0.85,
    max_iter: int = 20,
    tol: float = 1e-6,
    limit: int = 10,
    excluded_relation_types: frozenset[str] = DEFAULT_EXCLUDED_RELATION_TYPES,
    bidirectional: bool = True,
    include_seeds: bool = True,
) -> list[AssociativeHit]:
    """Run scope-locked bitemporal Personalized PageRank over memory relations.

    Parameters
    ----------
    seed_scores:
        Mapping of seed ``memory_id`` to non-negative relevance weight.
    records:
        Candidate :class:`MemoryRecord` nodes (filtered by exact *scope* and
        bitemporal validity before propagation).
    edges:
        Relation edges (filtered by *scope*, ``[valid_from, valid_to)``,
        ``created_at <= known_at``, and *excluded_relation_types*).
    scope:
        Exact :class:`MemoryScope` to enforce on both nodes and edges.
    valid_at:
        Valid-time evaluation timestamp (defaults to current UTC time).
    known_at:
        Knowledge-time cutoff (defaults to current UTC time). When explicitly
        supplied, historical ``SUPERSEDED`` records whose validity interval
        contains *valid_at* remain eligible for time-travel queries.
        For retroactive corrections, pass the superseded source from get()
        or list(status=MemoryStatus.SUPERSEDED) alongside the replacement.
        Without superseded_at only the supplied validity interval is used.
    damping:
        Transition propagation factor in ``(0.0, 1.0)`` (default ``0.85``).
    max_iter:
        Maximum power-iteration steps (default ``20``).
    tol:
        L1 convergence tolerance ``||p_{k+1} - p_k||_1 < tol`` (default ``1e-6``).
    limit:
        Maximum number of :class:`AssociativeHit` entries to return.
    excluded_relation_types:
        Relation types excluded from positive associative support
        (default ``{"supersedes", "contradicts"}``).
    bidirectional:
        Whether relation edges propagate symmetrically in both directions
        (default ``True`` so multi-hop entity chains traverse seamlessly).
    include_seeds:
        Whether seed nodes (``hop_distance == 0``) are included in the returned
        hits (default ``True`` so returned probabilities reflect the full
        normalized distribution).
    """
    if not isinstance(scope, MemoryScope):
        raise TypeError("scope must be a MemoryScope")
    if (
        not isinstance(damping, (int, float))
        or isinstance(damping, bool)
        or not math.isfinite(damping)
        or not 0.0 < damping < 1.0
    ):
        raise ValueError("damping must be strictly between 0.0 and 1.0")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if (
        not isinstance(tol, (int, float))
        or isinstance(tol, bool)
        or not math.isfinite(tol)
        or tol < 0.0
    ):
        raise ValueError("tol must be a non-negative finite number")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if isinstance(excluded_relation_types, (str, bytes)) or not isinstance(
        excluded_relation_types, Iterable
    ):
        raise TypeError(
            "excluded_relation_types must be an iterable of strings, not a single string"
        )
    excluded_list: list[str] = []
    for rel in excluded_relation_types:
        if not isinstance(rel, str):
            raise TypeError("excluded_relation_types must contain only strings")
        cleaned_rel = rel.strip().casefold()
        if cleaned_rel:
            excluded_list.append(cleaned_rel)
    excluded_cf = frozenset(excluded_list)

    now = utc_now()
    eff_valid_at = (
        now if valid_at is None else _normalize_optional_utc(valid_at, "valid_at")
    )
    eff_known_at = (
        now if known_at is None else _normalize_optional_utc(known_at, "known_at")
    )
    assert eff_valid_at is not None
    assert eff_known_at is not None

    # Resolve each id to its latest revision *before* the activity filter, so
    # a stale ACTIVE copy cannot stand in for a newer quarantined/forgotten one.
    latest_in_scope = dedupe_latest_revisions(
        record for record in records if record.scope == scope
    )
    active_nodes: dict[str, MemoryRecord] = {}
    for record in latest_in_scope.values():
        if _record_is_active_at(
            record,
            scope=scope,
            valid_at=eff_valid_at,
            known_at=eff_known_at,
        ):
            active_nodes[record.id] = record

    if not active_nodes:
        return []

    raw_seeds: dict[str, float] = {}
    for mem_id, score in seed_scores.items():
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or score < 0.0
        ):
            raise ValueError("seed_scores values must be non-negative finite numbers")
        if mem_id in active_nodes and score > 0.0:
            raw_seeds[mem_id] = float(score)

    seed_total = sum(raw_seeds.values())
    if seed_total <= 0.0:
        return []

    node_ids = sorted(active_nodes.keys())
    scope_key = scope.scope_key
    active_node_ids = set(node_ids)

    # Accumulate transition weights and track strongest confidence edge label per pair.
    outgoing_weights: dict[str, dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    best_edge_for_path: dict[str, dict[str, tuple[float, str]]] = defaultdict(dict)

    def _register_directed(src: str, dst: str, conf: float, rel_type: str) -> None:
        outgoing_weights[src][dst] += conf
        existing = best_edge_for_path[src].get(dst)
        if existing is None or (conf, rel_type) > (existing[0], existing[1]):
            best_edge_for_path[src][dst] = (conf, rel_type)

    for raw_edge in edges:
        edge = _coerce_edge(raw_edge)
        if not _edge_is_active_at(
            edge,
            scope_key=scope_key,
            active_node_ids=active_node_ids,
            valid_at=eff_valid_at,
            known_at=eff_known_at,
            excluded_types_cf=excluded_cf,
        ):
            continue
        _register_directed(
            edge.source_id, edge.target_id, edge.confidence, edge.relation_type
        )
        if bidirectional:
            _register_directed(
                edge.target_id, edge.source_id, edge.confidence, edge.relation_type
            )

    # Restrict power iteration to the directed component reachable from raw_seeds
    # (unreachable nodes always have 0 probability mass at every step).
    reachable: set[str] = set(raw_seeds.keys())
    bfs_queue: deque[str] = deque(sorted(raw_seeds.keys()))
    while bfs_queue:
        cur = bfs_queue.popleft()
        for dst in outgoing_weights.get(cur, ()):
            if dst not in reachable:
                reachable.add(dst)
                bfs_queue.append(dst)
    reachable_ids = sorted(reachable)

    q: dict[str, float] = {
        nid: raw_seeds.get(nid, 0.0) / seed_total for nid in reachable_ids
    }

    # Row-normalize transitions P and identify dangling nodes (no outgoing edges).
    transitions: dict[str, tuple[tuple[str, float], ...]] = {}
    dangling_nodes: list[str] = []
    for nid in reachable_ids:
        nbrs = outgoing_weights.get(nid)
        if not nbrs:
            dangling_nodes.append(nid)
            continue
        total_w = sum(nbrs.values())
        if total_w <= 0.0:
            dangling_nodes.append(nid)
            continue
        transitions[nid] = tuple(
            (dst, weight / total_w) for dst, weight in sorted(nbrs.items())
        )

    # Power iteration: p_{k+1} = (1 - d) * q + d * P^T p_k
    p: dict[str, float] = dict(q)
    d = float(damping)
    teleport = 1.0 - d
    for _ in range(max_iter):
        dangling_mass = sum(p[nid] for nid in dangling_nodes)
        seed_coef = teleport + d * dangling_mass
        p_next: dict[str, float] = {nid: seed_coef * q[nid] for nid in reachable_ids}

        for src, row in transitions.items():
            mass = d * p[src]
            if mass == 0.0:
                continue
            for dst, prob in row:
                p_next[dst] += mass * prob

        l1_diff = sum(abs(p_next[nid] - p[nid]) for nid in reachable_ids)
        p = p_next
        if l1_diff < tol:
            break

    shortest_paths = _reconstruct_shortest_paths(raw_seeds.keys(), best_edge_for_path)

    hits: list[AssociativeHit] = []
    for nid in reachable_ids:
        score = p[nid]
        if score <= 0.0:
            continue
        path_info = shortest_paths.get(nid)
        if path_info is None:
            continue
        hops, path, edge_types = path_info
        if not include_seeds and hops == 0:
            continue
        hits.append(
            AssociativeHit(
                memory_id=nid,
                ppr_score=score,
                hop_distance=hops,
                evidence_path=path,
                edge_types=edge_types,
            )
        )

    hits.sort(key=lambda h: (-h.ppr_score, h.hop_distance, h.memory_id))
    return hits[:limit]


__all__ = [
    "AssociativeHit",
    "DEFAULT_EXCLUDED_RELATION_TYPES",
    "RelationEdge",
    "bitemporal_ppr",
]
