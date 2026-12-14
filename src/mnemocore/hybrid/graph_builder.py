"""Zero-LLM automatic associative graph builder for MnemoCore.

Pure-stdlib entity/identifier extraction and associative edge inference
designed to feed :func:`mnemocore.hybrid.associative.bitemporal_ppr` without
requiring an LLM or external embedding model:

- Extracts deterministic entities and identifiers (backticked symbols,
  issue/PR/CVE IDs, file paths, CamelCase/PascalCase, ``snake_case``,
  ``kebab-case``, acronyms, and Proper Noun spans) filtered against common
  stopwords.
- Infers three bounded, exact-scope relation types:
  1. ``co_entity``: IDF-weighted edges between records sharing rare entities.
  2. ``follows``: chronological lineage edges within the same ``session_id``.
  3. ``similar_to``: BinaryHDV synonymy edges for semantically close
     non-duplicate records (``synonymy_threshold <= sim < duplicate_ceiling``).
- Enforces exact ``MemoryScope`` isolation, bitemporal interval overlap checks,
  and a per-node outgoing edge cap ``max_edges_per_node``.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime

from mnemocore.agent_memory import MemoryRecord

from .associative import RelationEdge
from .eligibility import is_retrievable
from .fts_index import DEFAULT_STOPWORDS, _tokenize
from .retrieval import BinaryHDV
from .vector_cache import ScopedHDVCache

_EXTRA_ENTITY_STOPWORDS: frozenset[str] = frozenset(
    {
        "after",
        "again",
        "also",
        "always",
        "another",
        "before",
        "both",
        "check",
        "could",
        "current",
        "does",
        "done",
        "during",
        "each",
        "either",
        "ensure",
        "every",
        "first",
        "fixed",
        "here",
        "keep",
        "last",
        "make",
        "many",
        "might",
        "more",
        "most",
        "must",
        "neither",
        "never",
        "next",
        "none",
        "note",
        "only",
        "other",
        "please",
        "previous",
        "same",
        "second",
        "shall",
        "should",
        "since",
        "some",
        "still",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "third",
        "this",
        "those",
        "through",
        "todo",
        "under",
        "until",
        "update",
        "updated",
        "used",
        "using",
        "very",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "would",
    }
)

_ENTITY_STOPWORDS: frozenset[str] = DEFAULT_STOPWORDS | _EXTRA_ENTITY_STOPWORDS

_ACRONYM_STOPWORDS: frozenset[str] = frozenset(
    {
        "am",
        "an",
        "as",
        "at",
        "be",
        "by",
        "do",
        "go",
        "he",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "no",
        "of",
        "ok",
        "on",
        "or",
        "pm",
        "so",
        "to",
        "up",
        "us",
        "we",
    }
)

_BACKTICK_RE = re.compile(r"`([^`\r\n]{2,120})`")
_TICKET_ID_RE = re.compile(
    r"\b(?:CVE-\d{4}-\d{4,7}|(?:PR|GH|ISSUE|RFC|ADR|INC|BUG|TICKET|JIRA|[A-Z]{2,8})(?:-|#[ ]?)\d+)\b"
)
_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.:/-])(?:\.{1,2}/)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,10}\b"
)
_CAMEL_CASE_RE = re.compile(
    r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z][A-Za-z0-9]*)\b"
)
_SNAKE_CASE_RE = re.compile(r"\b[^\W\d_][\w]*(?:_[^\W_]+)+\b", re.UNICODE)
_KEBAB_CASE_RE = re.compile(r"\b[^\W\d_][\w]*(?:-[^\W_]+)+\b", re.UNICODE)
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,7}\b")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CJK_SPAN_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]{2,16}"
)
_URL_RE = re.compile(r"https?://\S+")

_FOLLOWS_CONFIDENCE = 0.85
# Total co_entity pair-generation budget: rare entities are processed first
# (ascending df), so once the corpus-scaled budget is exhausted the remaining
# entities are the most expensive hubs and are dropped instead of letting
# O(df^2) pair generation blow up at scale.
_PAIR_BUDGET_BASE = 100_000
_PAIR_BUDGET_PER_DOC = 64


def _is_at_sentence_boundary(text: str, pos: int) -> bool:
    """Return True if *pos* is at start-of-text or immediately follows sentence punctuation."""
    idx = pos - 1
    while idx >= 0 and text[idx].isspace():
        if text[idx] == "\n":
            return True
        idx -= 1
    if idx < 0:
        return True
    return text[idx] in ".!?\n:"


def _consider_edge(
    best_candidates: dict[tuple[str, str, str], RelationEdge],
    edge: RelationEdge,
) -> None:
    key = (edge.source_id, edge.target_id, edge.relation_type)
    prev = best_candidates.get(key)
    if prev is None or edge.confidence > prev.confidence:
        best_candidates[key] = edge


def _evaluate_hdv_pair(
    vectors: Sequence[tuple[MemoryRecord, int]],
    idx_i: int,
    idx_j: int,
    *,
    synonymy_threshold: float,
    duplicate_ceiling: float,
    scope_key: str,
    best_candidates: dict[tuple[str, str, str], RelationEdge],
) -> None:
    left_rec, left_vec = vectors[idx_i]
    right_rec, right_vec = vectors[idx_j]
    sim = BinaryHDV.similarity_from_vectors(left_vec, right_vec)
    if synonymy_threshold <= sim < duplicate_ceiling:
        bounds = _edge_temporal_bounds(left_rec, right_rec)
        if bounds is None:
            return
        valid_from, valid_to, created_at = bounds
        _consider_edge(
            best_candidates,
            RelationEdge(
                source_id=left_rec.id,
                target_id=right_rec.id,
                relation_type="similar_to",
                confidence=round(sim, 6),
                valid_from=valid_from,
                valid_to=valid_to,
                created_at=created_at,
                scope_key=scope_key,
            ),
        )


def _is_title_word(word: str) -> bool:
    return len(word) >= 2 and word[0].isupper() and any(ch.islower() for ch in word[1:])


def _is_unicode_acronym(word: str) -> bool:
    return (
        2 <= len(word) <= 8
        and any(ch.isupper() for ch in word)
        and all(ch.isupper() or ch.isdigit() for ch in word)
    )


def _clean_entity(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw.strip()).strip(".,;:!?()[]{}\"'")
    return cleaned.casefold()


def _is_valid_entity(token: str) -> bool:
    if len(token) < 2:
        return False
    if token in _ENTITY_STOPWORDS:
        return False
    if token.isdigit():
        return False
    return True


def extract_entities(text: str) -> tuple[str, ...]:
    """Deterministically extract canonical lowercase entities from *text*.

    Extracts backticked symbols, issue/PR/CVE identifiers, file paths,
    CamelCase/PascalCase identifiers, ``snake_case``, ``kebab-case``,
    meaningful uppercase acronyms, and Proper Noun spans while filtering out
    common English stopwords.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        return ()

    entities: set[str] = set()

    # 1. Backticked code symbols / identifiers
    for match in _BACKTICK_RE.finditer(text):
        cand = _clean_entity(match.group(1))
        if _is_valid_entity(cand) and len(cand.split()) <= 4:
            entities.add(cand)

    # Strip full URLs before matching paths/tokens so URL segments don't pollute paths.
    scrubbed = _URL_RE.sub(" ", text)

    # 2. Issue / PR / CVE / ticket IDs
    for match in _TICKET_ID_RE.finditer(scrubbed):
        cand = re.sub(r"\s+", "", match.group(0)).casefold()
        if _is_valid_entity(cand):
            entities.add(cand)

    # 3. File paths (e.g. src/mnemocore/hybrid/retrieval.py)
    for match in _FILE_PATH_RE.finditer(scrubbed):
        cand = match.group(0).lstrip("./").casefold()
        if _is_valid_entity(cand):
            entities.add(cand)

    # 4. CamelCase / PascalCase / acronym+Word identifiers
    for match in _CAMEL_CASE_RE.finditer(scrubbed):
        cand = _clean_entity(match.group(0))
        if _is_valid_entity(cand):
            entities.add(cand)

    # 5. snake_case identifiers
    for match in _SNAKE_CASE_RE.finditer(scrubbed):
        cand = _clean_entity(match.group(0))
        if _is_valid_entity(cand):
            entities.add(cand)

    # 6. kebab-case identifiers (e.g. eu-central-1, zero-dep)
    for match in _KEBAB_CASE_RE.finditer(scrubbed):
        cand = _clean_entity(match.group(0))
        if _is_valid_entity(cand):
            entities.add(cand)

    # 7. Uppercase acronyms / alphanumeric codes (ASCII + Unicode, e.g. FTS5, WAL, МЦП)
    word_matches = list(_WORD_RE.finditer(scrubbed))
    for match in _ACRONYM_RE.finditer(scrubbed):
        cand = match.group(0).casefold()
        if (
            len(cand) >= 2
            and cand not in _ACRONYM_STOPWORDS
            and cand not in _ENTITY_STOPWORDS
            and not cand.isdigit()
        ):
            entities.add(cand)
    for match in word_matches:
        word = match.group(0)
        if _is_unicode_acronym(word):
            cand = word.casefold()
            if (
                cand not in _ACRONYM_STOPWORDS
                and cand not in _ENTITY_STOPWORDS
                and not cand.isdigit()
            ):
                entities.add(cand)

    # 8. Proper Noun spans (ASCII + Unicode scripts: Swedish ÅÄÖ, Cyrillic, etc.)
    idx = 0
    while idx < len(word_matches):
        first = word_matches[idx]
        if not _is_title_word(first.group(0)):
            idx += 1
            continue
        span_matches = [first]
        end_pos = first.end()
        nxt = idx + 1
        while nxt < len(word_matches):
            cand_m = word_matches[nxt]
            gap = scrubbed[end_pos : cand_m.start()]
            if (
                gap
                and gap.isspace()
                and "\n" not in gap
                and _is_title_word(cand_m.group(0))
            ):
                span_matches.append(cand_m)
                end_pos = cand_m.end()
                nxt += 1
            else:
                break
        idx = nxt

        words = [m.group(0) for m in span_matches]
        span_start = span_matches[0].start()
        # Trim leading stopwords from multi-word capitalized phrases (e.g., "The Project Atlas").
        while words and words[0].casefold() in _ENTITY_STOPWORDS:
            words.pop(0)
        if not words:
            continue
        if len(words) >= 2:
            cand = " ".join(w.casefold() for w in words)
            if _is_valid_entity(cand):
                entities.add(cand)
        else:
            at_sentence_start = _is_at_sentence_boundary(scrubbed, span_start)
            cand = words[0].casefold()
            if not at_sentence_start and len(cand) >= 3 and _is_valid_entity(cand):
                entities.add(cand)

    # 9. CJK / Hangul / Kana compound entity runs (scripts without letter case)
    for match in _CJK_SPAN_RE.finditer(scrubbed):
        cand = match.group(0)
        if _is_valid_entity(cand):
            entities.add(cand)

    return tuple(sorted(entities))


def _edge_temporal_bounds(
    left: MemoryRecord, right: MemoryRecord
) -> tuple[datetime | None, datetime | None, datetime] | None:
    """Compute overlapping validity window and creation time for an inferred edge."""
    starts = [dt for dt in (left.valid_from, right.valid_from) if dt is not None]
    ends = [dt for dt in (left.valid_to, right.valid_to) if dt is not None]
    valid_from = max(starts) if starts else None
    valid_to = min(ends) if ends else None
    if valid_from is not None and valid_to is not None and valid_to <= valid_from:
        return None
    created_at = max(left.created_at, right.created_at)
    return valid_from, valid_to, created_at


def _extract_session_id(record: MemoryRecord) -> str | None:
    if record.scope.session_id is not None and record.scope.session_id.strip():
        return record.scope.session_id.strip()
    raw = record.metadata.get("session_id")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _validate_infer_params(
    *,
    synonymy_threshold: float,
    duplicate_ceiling: float,
    max_edges_per_node: int,
    min_shared_entities: int,
    max_entity_df: int,
    max_entity_df_ratio: float,
    max_hdv_candidates: int,
) -> None:
    for name, value in (
        ("synonymy_threshold", synonymy_threshold),
        ("duplicate_ceiling", duplicate_ceiling),
    ):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or not 0.0 < value <= 1.0
        ):
            raise ValueError(f"{name} must be a finite number in (0.0, 1.0]")
    if duplicate_ceiling <= synonymy_threshold:
        raise ValueError("duplicate_ceiling must be greater than synonymy_threshold")
    if (
        not isinstance(max_entity_df_ratio, (int, float))
        or isinstance(max_entity_df_ratio, bool)
        or not math.isfinite(max_entity_df_ratio)
        or not 0.0 <= max_entity_df_ratio <= 1.0
    ):
        raise ValueError("max_entity_df_ratio must be a finite number in [0.0, 1.0]")
    for name, int_val in (
        ("max_edges_per_node", max_edges_per_node),
        ("min_shared_entities", min_shared_entities),
        ("max_entity_df", max_entity_df),
        ("max_hdv_candidates", max_hdv_candidates),
    ):
        if not isinstance(int_val, int) or isinstance(int_val, bool) or int_val < 1:
            raise ValueError(f"{name} must be a positive integer")


def infer_associative_edges(
    records: Sequence[MemoryRecord],
    *,
    hdv_cache: ScopedHDVCache | None = None,
    synonymy_threshold: float = 0.78,
    duplicate_ceiling: float = 0.95,
    max_edges_per_node: int = 8,
    min_shared_entities: int = 1,
    max_entity_df: int = 50,
    max_entity_df_ratio: float = 0.5,
    max_hdv_candidates: int = 256,
) -> tuple[RelationEdge, ...]:
    """Infer bounded, exact-scope associative :class:`RelationEdge` links.

    Emits:
    - ``co_entity`` edges weighted by per-scope entity IDF overlap (skipping
      high-frequency hub entities above
      ``max(max_entity_df, ceil(n_docs * max_entity_df_ratio))``; the df cap
      scales with the corpus instead of freezing, and total pair generation
      is bounded by a corpus-scaled budget processed rarest-entity-first so
      edges survive corpora of thousands of records).
    - ``follows`` edges linking chronological records within the same
      ``session_id`` (from ``record.metadata["session_id"]`` or
      ``record.scope.session_id``).
    - ``similar_to`` edges for BinaryHDV Hamming similarities in
      ``[synonymy_threshold, duplicate_ceiling)``, using prefix-prefiltered
      candidate sets capped at ``max_hdv_candidates`` per node when a scope
      exceeds ``max_hdv_candidates`` records.

    Only active and historical superseded records within the same scope
    can be linked. Outgoing edges per source node are capped at
    ``max_edges_per_node`` by descending confidence.
    """
    _validate_infer_params(
        synonymy_threshold=synonymy_threshold,
        duplicate_ceiling=duplicate_ceiling,
        max_edges_per_node=max_edges_per_node,
        min_shared_entities=min_shared_entities,
        max_entity_df=max_entity_df,
        max_entity_df_ratio=max_entity_df_ratio,
        max_hdv_candidates=max_hdv_candidates,
    )

    # Deduplicate keeping the latest record per (scope_key, id) BEFORE
    # eligibility filtering so a later QUARANTINED/FORGOTTEN revision
    # cleanly suppresses any earlier ACTIVE snapshot.
    latest_by_scope_and_id: dict[tuple[str, str], MemoryRecord] = {}
    for record in records:
        latest_by_scope_and_id[(record.scope.scope_key, record.id)] = record

    by_scope: dict[str, list[MemoryRecord]] = defaultdict(list)
    for (skey, _rid), record in latest_by_scope_and_id.items():
        if not is_retrievable(record, historical=True):
            continue
        by_scope[skey].append(record)

    all_edges: list[RelationEdge] = []

    for scope_key in sorted(by_scope.keys()):
        scope_records = sorted(by_scope[scope_key], key=lambda r: r.id)
        n_docs = len(scope_records)
        if n_docs < 2:
            continue

        rec_by_id = {rec.id: rec for rec in scope_records}
        # Deduplicated best candidate per (source_id, target_id, relation_type)
        best_candidates: dict[tuple[str, str, str], RelationEdge] = {}

        # 1. IDF-weighted co_entity edges via inverted entity index
        rec_entities: dict[str, frozenset[str]] = {}
        entity_to_ids: dict[str, list[str]] = defaultdict(list)
        for rec in scope_records:
            ents = frozenset(extract_entities(rec.content))
            rec_entities[rec.id] = ents
            for ent in ents:
                entity_to_ids[ent].append(rec.id)

        idf: dict[str, float] = {}
        for ent, doc_ids in entity_to_ids.items():
            df = len(doc_ids)
            idf[ent] = math.log((n_docs + 1.0) / (df + 1.0)) + 0.1
        max_idf = math.log((n_docs + 1.0) / 2.0) + 0.1

        rec_idf_sum: dict[str, float] = {
            rid: sum(idf[e] for e in ents) for rid, ents in rec_entities.items()
        }

        # Scale the hub-entity df cap with the corpus size (no fixed ceiling):
        # an entity shared by more than ``max_entity_df_ratio`` of the scope
        # (default: half) is a hub and skipped.
        effective_max_df = max(
            max_entity_df,
            math.ceil(n_docs * max_entity_df_ratio),
        )
        # Bound O(df^2) pair generation: walk entities rarest-first and stop
        # once the corpus-scaled budget is exhausted; later entities are the
        # costliest hubs, so edges from rare/medium entities always survive.
        pair_budget = _PAIR_BUDGET_BASE + _PAIR_BUDGET_PER_DOC * n_docs
        pair_cost = 0

        pair_shared: dict[tuple[str, str], set[str]] = defaultdict(set)
        for ent, doc_ids in sorted(
            entity_to_ids.items(), key=lambda item: (len(item[1]), item[0])
        ):
            df = len(doc_ids)
            if df < 2 or df > effective_max_df:
                continue
            cost = df * (df - 1) // 2
            if pair_cost + cost > pair_budget:
                break
            pair_cost += cost
            for idx_i in range(len(doc_ids)):
                left_id = doc_ids[idx_i]
                for idx_j in range(idx_i + 1, len(doc_ids)):
                    right_id = doc_ids[idx_j]
                    pair_shared[(left_id, right_id)].add(ent)

        for (left_id, right_id), shared in pair_shared.items():
            if len(shared) < min_shared_entities:
                continue
            left_rec = rec_by_id[left_id]
            right_rec = rec_by_id[right_id]
            bounds = _edge_temporal_bounds(left_rec, right_rec)
            if bounds is None:
                continue
            valid_from, valid_to, created_at = bounds
            shared_idf = sum(idf[e] for e in shared)
            denom = math.sqrt(max(rec_idf_sum[left_id] * rec_idf_sum[right_id], 1e-12))
            overlap = min(1.0, shared_idf / denom)
            mean_rarity = min(1.0, (shared_idf / len(shared)) / max(max_idf, 1e-12))
            confidence = round(
                min(1.0, max(0.05, 0.5 * overlap + 0.5 * mean_rarity)), 6
            )
            _consider_edge(
                best_candidates,
                RelationEdge(
                    source_id=left_id,
                    target_id=right_id,
                    relation_type="co_entity",
                    confidence=confidence,
                    valid_from=valid_from,
                    valid_to=valid_to,
                    created_at=created_at,
                    scope_key=scope_key,
                ),
            )

        # 2. Chronological session lineage ("follows")
        by_session: dict[str, list[MemoryRecord]] = defaultdict(list)
        for rec in scope_records:
            sid = _extract_session_id(rec)
            if sid is not None:
                by_session[sid].append(rec)

        for sid in sorted(by_session.keys()):
            ordered = sorted(
                by_session[sid],
                key=lambda r: (r.observed_at, r.created_at, r.id),
            )
            for idx in range(len(ordered) - 1):
                prev_rec = ordered[idx]
                next_rec = ordered[idx + 1]
                bounds = _edge_temporal_bounds(prev_rec, next_rec)
                if bounds is None:
                    continue
                valid_from, valid_to, created_at = bounds
                _consider_edge(
                    best_candidates,
                    RelationEdge(
                        source_id=prev_rec.id,
                        target_id=next_rec.id,
                        relation_type="follows",
                        confidence=_FOLLOWS_CONFIDENCE,
                        valid_from=valid_from,
                        valid_to=valid_to,
                        created_at=created_at,
                        scope_key=scope_key,
                    ),
                )

        # 3. BinaryHDV synonymy edges ("similar_to")
        vectors: list[tuple[MemoryRecord, int]] = []
        for rec in scope_records:
            if hdv_cache is not None and hdv_cache.scope == rec.scope:
                vec = hdv_cache.get_or_encode(rec, encode=BinaryHDV.encode)
            else:
                vec = BinaryHDV.encode(rec.content)
            vectors.append((rec, vec))

        if n_docs <= max_hdv_candidates:
            for idx_i in range(n_docs):
                for idx_j in range(idx_i + 1, n_docs):
                    _evaluate_hdv_pair(
                        vectors,
                        idx_i,
                        idx_j,
                        synonymy_threshold=synonymy_threshold,
                        duplicate_ceiling=duplicate_ceiling,
                        scope_key=scope_key,
                        best_candidates=best_candidates,
                    )
        else:
            # Prefilter candidate pairs by shared 4-char token prefixes (skipping
            # hub prefixes; a prefix shared by more than max_hdv_candidates docs
            # cannot help pick <= max_hdv_candidates candidates per node) and
            # cap comparisons per node so large scopes avoid O(n^2) BinaryHDV
            # blowups.
            prefix_postings: dict[str, list[int]] = defaultdict(list)
            doc_prefixes: list[tuple[str, ...]] = []
            for idx, rec in enumerate(scope_records):
                toks = _tokenize(rec.content, DEFAULT_STOPWORDS)
                prefixes = tuple(
                    dict.fromkeys(tok[:4] if len(tok) >= 4 else tok for tok in toks)
                )
                doc_prefixes.append(prefixes)
                for pref in prefixes:
                    prefix_postings[pref].append(idx)

            prefix_df_cap = min(effective_max_df, max_hdv_candidates)
            for idx_i in range(n_docs):
                peer_overlap: dict[int, int] = defaultdict(int)
                for pref in doc_prefixes[idx_i]:
                    posting = prefix_postings[pref]
                    if len(posting) < 2 or len(posting) > prefix_df_cap:
                        continue
                    for idx_j in posting:
                        if idx_j > idx_i:
                            peer_overlap[idx_j] += 1
                if not peer_overlap:
                    continue
                if len(peer_overlap) > max_hdv_candidates:
                    top_peers = sorted(
                        peer_overlap.items(), key=lambda item: (-item[1], item[0])
                    )[:max_hdv_candidates]
                    candidate_indices = [peer_idx for peer_idx, _ in top_peers]
                else:
                    candidate_indices = sorted(peer_overlap.keys())
                for idx_j in candidate_indices:
                    _evaluate_hdv_pair(
                        vectors,
                        idx_i,
                        idx_j,
                        synonymy_threshold=synonymy_threshold,
                        duplicate_ceiling=duplicate_ceiling,
                        scope_key=scope_key,
                        best_candidates=best_candidates,
                    )

        # 4. Enforce max_edges_per_node symmetrically on total incident degree
        # (both endpoints) in descending confidence order to eliminate ID bias
        # and prevent unbounded in-degree hubs.
        ranked_edges = sorted(
            best_candidates.values(),
            key=lambda e: (-e.confidence, e.relation_type, e.source_id, e.target_id),
        )
        incident_degree: dict[str, int] = defaultdict(int)
        for edge in ranked_edges:
            if (
                incident_degree[edge.source_id] < max_edges_per_node
                and incident_degree[edge.target_id] < max_edges_per_node
            ):
                incident_degree[edge.source_id] += 1
                incident_degree[edge.target_id] += 1
                all_edges.append(edge)

    all_edges.sort(
        key=lambda e: (
            e.scope_key or "",
            e.source_id,
            -e.confidence,
            e.relation_type,
            e.target_id,
        )
    )
    return tuple(all_edges)


__all__ = [
    "extract_entities",
    "infer_associative_edges",
]
