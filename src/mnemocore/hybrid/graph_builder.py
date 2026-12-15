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

import hashlib
import math
import re
import threading
from collections import defaultdict
from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from mnemocore.agent_memory import MemoryRecord, MemoryScope

from .associative import RelationEdge
from .contracts import ExactScopeError
from .eligibility import dedupe_latest_revisions, is_retrievable
from .fts_index import DEFAULT_STOPWORDS, _tokenize
from .projection_store import ScopedProjectionStore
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
    r"(?<![A-Za-z0-9_.:/-])(?:\.{1,2}/)?(?:[A-Za-z0-9_.-]{1,64}/){1,24}[A-Za-z0-9_.-]{1,64}\.[A-Za-z0-9]{1,10}\b"
)
_CAMEL_CASE_RE = re.compile(
    r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z][A-Za-z0-9]*)\b"
)
# Unambiguous forms so the regex engine cannot backtrack quadratically on
# adversarial underscore/hyphen runs like "a_a_a..._" or "a-a-a...-".
_SNAKE_CASE_RE = re.compile(r"\b[^\W\d_][^\W_]*(?:_+[^\W_]+)+\b", re.UNICODE)
_KEBAB_CASE_RE = re.compile(r"\b[^\W\d_][^\W-]*(?:-[^\W-]+)+\b", re.UNICODE)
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
        # Trim leading stopwords from multi-word capitalized phrases (e.g., "The
        # Project Atlas"). Bounded by an index scan: ``words.pop(0)`` here made a
        # single greedy title-case span quadratic (a 100 KB run of "The " cost
        # seconds of CPU), which is reachable from untrusted record content.
        first_kept = 0
        while (
            first_kept < len(words)
            and words[first_kept].casefold() in _ENTITY_STOPWORDS
        ):
            first_kept += 1
        if first_kept:
            words = words[first_kept:]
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

    Determinism note: with a persistent projection store the incremental path
    keeps the documented bounds, but its eviction policy is arrival-ordered, so
    a long-lived process can hold a slightly different edge set than a cold
    rebuild of the same records. Treat ``edges()`` as "a valid bounded graph for
    this record set", not as a byte-stable function of the input.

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
    can be linked. Each node's total incident degree (in + out) is capped at
    ``max_edges_per_node`` by descending confidence, applied symmetrically so a
    hub cannot monopolise the graph from either side.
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

    # Deduplicate keeping the latest revision per (scope_key, id) BEFORE
    # eligibility filtering so a QUARANTINED/FORGOTTEN revision cleanly
    # suppresses an earlier ACTIVE snapshot, whatever the input order is.
    latest_by_scope_and_id = dedupe_latest_revisions(
        records, key=lambda record: (record.scope.scope_key, record.id)
    )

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


def _node_temporal_bounds(
    left_vf: datetime | None,
    left_vt: datetime | None,
    left_ca: datetime,
    right_vf: datetime | None,
    right_vt: datetime | None,
    right_ca: datetime,
) -> tuple[datetime | None, datetime | None, datetime] | None:
    starts = [dt for dt in (left_vf, right_vf) if dt is not None]
    ends = [dt for dt in (left_vt, right_vt) if dt is not None]
    valid_from = max(starts) if starts else None
    valid_to = min(ends) if ends else None
    if valid_from is not None and valid_to is not None and valid_to <= valid_from:
        return None
    return valid_from, valid_to, max(left_ca, right_ca)


@dataclass(frozen=True, slots=True)
class _GraphNode:
    memory_id: str
    updated_at: str
    content_sha256: str
    status: str
    observed_at: datetime
    created_at: datetime
    valid_from: datetime | None
    valid_to: datetime | None
    session_id: str | None
    entities: tuple[str, ...]
    hdv: int


class ScopedGraphIndex:
    """Exact-scope incremental associative graph index with optional sidecar persistence.

    Maintains entity postings, session lineage, and bounded BinaryHDV synonymy
    links incrementally across writes/deletes so cold restarts and single-record
    updates avoid full ``O(N^2)`` recomputation.
    """

    def __init__(
        self,
        scope: MemoryScope,
        *,
        projection_store: ScopedProjectionStore | None = None,
        synonymy_threshold: float = 0.78,
        duplicate_ceiling: float = 0.95,
        max_edges_per_node: int = 8,
        min_shared_entities: int = 1,
        max_entity_df: int = 50,
        max_entity_df_ratio: float = 0.5,
        max_hdv_candidates: int = 256,
        max_entities_per_record: int = 64,
        max_records: int = 50_000,
    ) -> None:
        if not isinstance(scope, MemoryScope):
            raise TypeError("scope must be a MemoryScope")
        _validate_infer_params(
            synonymy_threshold=synonymy_threshold,
            duplicate_ceiling=duplicate_ceiling,
            max_edges_per_node=max_edges_per_node,
            min_shared_entities=min_shared_entities,
            max_entity_df=max_entity_df,
            max_entity_df_ratio=max_entity_df_ratio,
            max_hdv_candidates=max_hdv_candidates,
        )
        if (
            not isinstance(max_entities_per_record, int)
            or isinstance(max_entities_per_record, bool)
            or max_entities_per_record < 1
        ):
            raise ValueError("max_entities_per_record must be a positive integer")
        if (
            not isinstance(max_records, int)
            or isinstance(max_records, bool)
            or max_records < 1
        ):
            raise ValueError("max_records must be a positive integer")
        if projection_store is not None:
            if not isinstance(projection_store, ScopedProjectionStore):
                raise TypeError("projection_store must be a ScopedProjectionStore")
            if projection_store.scope != scope:
                raise ExactScopeError(
                    "projection_store scope does not match ScopedGraphIndex scope"
                )

        self._scope = scope
        self._projection_store = projection_store
        self._synonymy_threshold = synonymy_threshold
        self._duplicate_ceiling = duplicate_ceiling
        self._max_edges_per_node = max_edges_per_node
        self._min_shared_entities = min_shared_entities
        self._max_entity_df = max_entity_df
        self._max_entity_df_ratio = max_entity_df_ratio
        self._max_hdv_candidates = max_hdv_candidates
        self._max_entities_per_record = max_entities_per_record
        self._max_records = max_records
        self._lock = threading.RLock()
        self._hydrated = False
        self._nodes: dict[str, _GraphNode] = {}
        self._entity_postings: dict[str, set[str]] = defaultdict(set)
        self._session_nodes: dict[str, set[str]] = defaultdict(set)
        self._edges_by_key: dict[tuple[str, str, str], RelationEdge] = {}
        self._incident_edges: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
        self._edges_cache: tuple[RelationEdge, ...] = ()
        self._persisted_watermark: tuple[int, int, str] | None = None
        self._needs_reconcile: bool = False

    @property
    def scope(self) -> MemoryScope:
        return self._scope

    @property
    def node_count(self) -> int:
        with self._lock:
            return len(self._nodes)

    def _hydrate_if_needed(self) -> None:
        if self._hydrated or self._projection_store is None:
            self._hydrated = True
            return
        nodes_raw, edges_raw, watermark = self._projection_store.load_graph_state()
        self._hydrated = True
        if not nodes_raw:
            return
        for mid, payload in nodes_raw.items():
            node = _GraphNode(
                memory_id=str(payload["memory_id"]),
                updated_at=str(payload["updated_at"]),
                content_sha256=str(payload["content_sha256"]),
                status=str(payload["status"]),
                observed_at=payload["observed_at"],
                created_at=payload["created_at"],
                valid_from=payload["valid_from"],
                valid_to=payload["valid_to"],
                session_id=payload["session_id"],
                entities=tuple(payload["entities"]),
                hdv=int(payload["hdv"]),
            )
            self._nodes[mid] = node
            for ent in node.entities:
                self._entity_postings[ent].add(mid)
            if node.session_id is not None:
                self._session_nodes[node.session_id].add(mid)
        for edge in edges_raw:
            ekey = (edge.source_id, edge.target_id, edge.relation_type)
            self._edges_by_key[ekey] = edge
            self._incident_edges[edge.source_id].add(ekey)
            self._incident_edges[edge.target_id].add(ekey)
        # Edges persisted to projection_store are already bounded and ordered.
        self._edges_cache = tuple(edges_raw)
        self._persisted_watermark = watermark

    def _drop_edge_unlocked(self, ekey: tuple[str, str, str]) -> None:
        self._edges_by_key.pop(ekey, None)
        for endpoint in (ekey[0], ekey[1]):
            bucket = self._incident_edges.get(endpoint)
            if bucket is not None:
                bucket.discard(ekey)
                if not bucket:
                    del self._incident_edges[endpoint]

    def _insert_edge_unlocked(self, edge: RelationEdge) -> None:
        ekey = (edge.source_id, edge.target_id, edge.relation_type)
        self._edges_by_key[ekey] = edge
        self._incident_edges[edge.source_id].add(ekey)
        self._incident_edges[edge.target_id].add(ekey)

    def _remove_node_unlocked(self, memory_id: str) -> str | None:
        existing = self._nodes.pop(memory_id, None)
        if existing is None:
            return None
        for ent in existing.entities:
            bucket = self._entity_postings.get(ent)
            if bucket is not None:
                bucket.discard(memory_id)
                if not bucket:
                    del self._entity_postings[ent]
        if existing.session_id is not None:
            sbucket = self._session_nodes.get(existing.session_id)
            if sbucket is not None:
                sbucket.discard(memory_id)
                if not sbucket:
                    del self._session_nodes[existing.session_id]
        stale_keys = list(self._incident_edges.get(memory_id, ()))
        for key in stale_keys:
            self._drop_edge_unlocked(key)
        return existing.session_id

    def _sorted_bounded_edges(self) -> tuple[RelationEdge, ...]:
        ranked = sorted(
            self._edges_by_key.values(),
            key=lambda e: (-e.confidence, e.relation_type, e.source_id, e.target_id),
        )
        self._edges_by_key.clear()
        self._incident_edges.clear()
        selected: list[RelationEdge] = []
        for edge in ranked:
            if (
                len(self._incident_edges[edge.source_id]) < self._max_edges_per_node
                and len(self._incident_edges[edge.target_id]) < self._max_edges_per_node
            ):
                self._insert_edge_unlocked(edge)
                selected.append(edge)
        selected.sort(
            key=lambda e: (
                e.scope_key or "",
                e.source_id,
                -e.confidence,
                e.relation_type,
                e.target_id,
            )
        )
        return tuple(selected)

    def _weakest_incident_unlocked(
        self, node_id: str
    ) -> tuple[tuple[str, str, str], RelationEdge] | None:
        inc = self._incident_edges.get(node_id)
        if not inc:
            return None
        weakest_key = max(
            inc,
            key=lambda k: (
                -self._edges_by_key[k].confidence,
                self._edges_by_key[k].relation_type,
                self._edges_by_key[k].source_id,
                self._edges_by_key[k].target_id,
            ),
        )
        return weakest_key, self._edges_by_key[weakest_key]

    def _apply_incremental_edge_candidates(
        self,
        candidates: Sequence[RelationEdge],
    ) -> tuple[list[RelationEdge], set[str]]:
        """Insert *candidates* incrementally while preserving degree <= max_edges_per_node.

        When an endpoint is already at ``max_edges_per_node``, evicts its weakest
        incident edge if *edge* is strictly stronger so high-confidence links are
        never permanently blocked by earlier low-confidence links.
        """
        ranked = sorted(
            candidates,
            key=lambda e: (-e.confidence, e.relation_type, e.source_id, e.target_id),
        )
        added_or_updated: list[RelationEdge] = []
        touched_endpoints: set[str] = set()
        for edge in ranked:
            ekey = (edge.source_id, edge.target_id, edge.relation_type)
            existing = self._edges_by_key.get(ekey)
            if existing is not None:
                if edge.confidence > existing.confidence:
                    self._insert_edge_unlocked(edge)
                    added_or_updated.append(edge)
                    touched_endpoints.update((edge.source_id, edge.target_id))
                continue

            src_edges = self._incident_edges.get(edge.source_id, set())
            dst_edges = self._incident_edges.get(edge.target_id, set())
            evict_keys: list[tuple[str, str, str]] = []
            can_insert = True

            if len(src_edges) >= self._max_edges_per_node:
                weakest_src = self._weakest_incident_unlocked(edge.source_id)
                if weakest_src is None or edge.confidence <= weakest_src[1].confidence:
                    can_insert = False
                else:
                    evict_keys.append(weakest_src[0])

            if can_insert and len(dst_edges) >= self._max_edges_per_node:
                weakest_dst = self._weakest_incident_unlocked(edge.target_id)
                if weakest_dst is None or edge.confidence <= weakest_dst[1].confidence:
                    can_insert = False
                elif weakest_dst[0] not in evict_keys:
                    evict_keys.append(weakest_dst[0])

            if not can_insert:
                continue

            for ev_key in evict_keys:
                self._drop_edge_unlocked(ev_key)
                touched_endpoints.update((ev_key[0], ev_key[1]))

            self._insert_edge_unlocked(edge)
            added_or_updated.append(edge)
            touched_endpoints.update((edge.source_id, edge.target_id))
        return added_or_updated, touched_endpoints

    def invalidate(self, memory_id: str) -> None:
        """Remove *memory_id* and all incident edges from memory and sidecar."""
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("memory_id must be a non-empty string")
        with self._lock:
            self._remove_node_unlocked(memory_id)
            self._edges_cache = ()
            self._persisted_watermark = None
            self._needs_reconcile = True
            if self._projection_store is not None:
                self._projection_store.delete_graph_node(memory_id)

    def prune_missing(self, active_ids: AbstractSet[str]) -> int:
        """Remove any indexed nodes not present in *active_ids*."""
        with self._lock:
            stale_ids = [mid for mid in self._nodes if mid not in active_ids]
            if not stale_ids:
                return 0
            for mid in stale_ids:
                self._remove_node_unlocked(mid)
                if self._projection_store is not None:
                    self._projection_store.delete_graph_node(mid)
            self._edges_cache = ()
            self._persisted_watermark = None
            self._needs_reconcile = True
            return len(stale_ids)

    def edges(self) -> tuple[RelationEdge, ...]:
        """Return currently indexed exact-scope associative edges."""
        with self._lock:
            self._hydrate_if_needed()
            return self._edges_cache

    def has_watermark(self, watermark: tuple[int, int, str] | None) -> bool:
        with self._lock:
            self._hydrate_if_needed()
            return (
                watermark is not None
                and self._persisted_watermark is not None
                and self._persisted_watermark == watermark
            )

    def sync_records(
        self,
        records: Iterable[MemoryRecord],
        *,
        hdv_cache: ScopedHDVCache | None = None,
        watermark: tuple[int, int, str] | None = None,
    ) -> tuple[RelationEdge, ...]:
        """Incrementally synchronize graph state with exact-scope *records*."""
        with self._lock:
            self._hydrate_if_needed()
            if (
                watermark is not None
                and self._persisted_watermark == watermark
                and self._nodes
                and not self._needs_reconcile
            ):
                return self._edges_cache

            # Materialize once: ``records`` may be a one-shot iterator and is
            # read twice below (scope check, then revision collapse).
            scoped_records = list(records)
            for rec in scoped_records:
                if rec.scope != self._scope:
                    raise ExactScopeError(
                        "record scope does not match the ScopedGraphIndex scope"
                    )
            # Order-independent revision collapse: a historical snapshot may
            # carry an older ACTIVE revision after a newer QUARANTINED one, and
            # "last iteration wins" would resurrect the quarantined record as a
            # graph node (see mnemocore.hybrid.eligibility).
            latest_by_id = dedupe_latest_revisions(scoped_records)

            eligible_list = [
                rec
                for rec in latest_by_id.values()
                if is_retrievable(rec, historical=True)
            ]
            eligible_list.sort(key=lambda r: (-r.updated_at.timestamp(), r.id))
            eligible: dict[str, MemoryRecord] = {
                rec.id: rec for rec in eligible_list[: self._max_records]
            }

            removed_ids = [mid for mid in self._nodes if mid not in eligible]
            dirty_records: list[tuple[MemoryRecord, str]] = []
            for mid, rec in eligible.items():
                updated_iso = rec.updated_at.isoformat()
                prev = self._nodes.get(mid)
                content_hash = hashlib.sha256(rec.content.encode("utf-8")).hexdigest()
                # Content hash is a real dirty signal: an imported/restored
                # snapshot can change content or session without bumping
                # `updated_at`, and stale edges would keep pointing at the old
                # lineage.
                if (
                    prev is None
                    or prev.updated_at != updated_iso
                    or prev.status != rec.status.value
                    or prev.content_sha256 != content_hash
                    or prev.session_id != _extract_session_id(rec)
                ):
                    dirty_records.append((rec, content_hash))

            needs_reconcile = self._needs_reconcile or (
                watermark is not None
                and self._persisted_watermark is None
                and bool(self._nodes)
            )
            if not removed_ids and not dirty_records and not needs_reconcile:
                if watermark is not None and self._persisted_watermark != watermark:
                    self._persisted_watermark = watermark
                    if self._projection_store is not None:
                        self._projection_store.save_graph_snapshot(
                            upserted_nodes=(),
                            removed_node_ids=(),
                            edges=(),
                            watermark=watermark,
                            full_edge_replace=False,
                            touched_node_ids=(),
                        )
                return self._edges_cache

            touched_sessions: set[str] = set()
            if needs_reconcile:
                touched_sessions.update(self._session_nodes.keys())
            for mid in removed_ids:
                old_sid = self._remove_node_unlocked(mid)
                if old_sid is not None:
                    touched_sessions.add(old_sid)

            dirty_ids: list[str] = []
            upserted_payloads: list[dict[str, Any]] = []
            for rec, content_hash in dirty_records:
                old_sid = self._remove_node_unlocked(rec.id)
                if old_sid is not None:
                    touched_sessions.add(old_sid)
                ents = extract_entities(rec.content)[: self._max_entities_per_record]
                hdv = (
                    hdv_cache.get_or_encode(rec, encode=BinaryHDV.encode)
                    if hdv_cache is not None
                    else BinaryHDV.encode(rec.content)
                )
                sid = _extract_session_id(rec)
                node = _GraphNode(
                    memory_id=rec.id,
                    updated_at=rec.updated_at.isoformat(),
                    content_sha256=content_hash,
                    status=rec.status.value,
                    observed_at=rec.observed_at,
                    created_at=rec.created_at,
                    valid_from=rec.valid_from,
                    valid_to=rec.valid_to,
                    session_id=sid,
                    entities=ents,
                    hdv=hdv,
                )
                self._nodes[rec.id] = node
                for ent in ents:
                    self._entity_postings[ent].add(rec.id)
                if sid is not None:
                    self._session_nodes[sid].add(rec.id)
                    touched_sessions.add(sid)
                dirty_ids.append(rec.id)
                upserted_payloads.append(
                    {
                        "memory_id": node.memory_id,
                        "updated_at": node.updated_at,
                        "content_sha256": node.content_sha256,
                        "status": node.status,
                        "observed_at": node.observed_at,
                        "created_at": node.created_at,
                        "valid_from": node.valid_from,
                        "valid_to": node.valid_to,
                        "session_id": node.session_id,
                        "entities": node.entities,
                        "hdv": node.hdv,
                    }
                )

            n_docs = len(self._nodes)
            scope_key = self._scope.scope_key
            is_small_delta = (
                not needs_reconcile
                and bool(self._edges_by_key)
                and (len(dirty_records) + len(removed_ids)) <= 32
                and n_docs > 64
            )
            delta_candidates: dict[tuple[str, str, str], RelationEdge] = {}
            target_edge_map = delta_candidates if is_small_delta else self._edges_by_key

            if n_docs >= 2 and dirty_ids:
                effective_max_df = max(
                    self._max_entity_df,
                    math.ceil(n_docs * self._max_entity_df_ratio),
                )
                idf: dict[str, float] = {}
                max_idf = math.log((n_docs + 1.0) / 2.0) + 0.1
                if not is_small_delta:
                    for ent, posting in self._entity_postings.items():
                        idf[ent] = math.log((n_docs + 1.0) / (len(posting) + 1.0)) + 0.1

                def _ent_idf(ent_name: str) -> float:
                    val = idf.get(ent_name)
                    if val is None:
                        posting = self._entity_postings.get(ent_name)
                        val = (
                            math.log(
                                (n_docs + 1.0)
                                / ((len(posting) if posting else 0) + 1.0)
                            )
                            + 0.1
                        )
                        idf[ent_name] = val
                    return val

                # 1. Incremental co_entity edges incident to dirty_ids
                max_coentity_peers = max(32, self._max_edges_per_node * 8)
                for left_id in dirty_ids:
                    left_node = self._nodes[left_id]
                    if not left_node.entities:
                        continue
                    left_idf_sum = sum(_ent_idf(e) for e in left_node.entities)
                    peer_shared: dict[str, set[str]] = defaultdict(set)
                    sorted_ents = sorted(
                        left_node.entities,
                        key=lambda e: (len(self._entity_postings.get(e, ())), e),
                    )
                    for ent in sorted_ents:
                        posting = self._entity_postings.get(ent)
                        if not posting:
                            continue
                        df = len(posting)
                        if df < 2 or df > effective_max_df:
                            continue
                        for right_id in posting:
                            if right_id == left_id:
                                continue
                            peer_shared[right_id].add(ent)
                            if len(peer_shared) >= max_coentity_peers * 4:
                                break
                        if len(peer_shared) >= max_coentity_peers * 4:
                            break

                    ranked_peers = sorted(
                        peer_shared.items(),
                        key=lambda item: (
                            -sum(_ent_idf(e) for e in item[1]),
                            item[0],
                        ),
                    )[:max_coentity_peers]
                    for right_id, shared in ranked_peers:
                        if len(shared) < self._min_shared_entities:
                            continue
                        right_node = self._nodes[right_id]
                        bounds = _node_temporal_bounds(
                            left_node.valid_from,
                            left_node.valid_to,
                            left_node.created_at,
                            right_node.valid_from,
                            right_node.valid_to,
                            right_node.created_at,
                        )
                        if bounds is None:
                            continue
                        valid_from, valid_to, created_at = bounds
                        right_idf_sum = sum(_ent_idf(e) for e in right_node.entities)
                        shared_idf = sum(_ent_idf(e) for e in shared)
                        denom = math.sqrt(max(left_idf_sum * right_idf_sum, 1e-12))
                        overlap = min(1.0, shared_idf / denom)
                        mean_rarity = min(
                            1.0, (shared_idf / len(shared)) / max(max_idf, 1e-12)
                        )
                        confidence = round(
                            min(1.0, max(0.05, 0.5 * overlap + 0.5 * mean_rarity)), 6
                        )
                        src_id, dst_id = (
                            (left_id, right_id)
                            if left_id < right_id
                            else (right_id, left_id)
                        )
                        _consider_edge(
                            target_edge_map,
                            RelationEdge(
                                source_id=src_id,
                                target_id=dst_id,
                                relation_type="co_entity",
                                confidence=confidence,
                                valid_from=valid_from,
                                valid_to=valid_to,
                                created_at=created_at,
                                scope_key=scope_key,
                            ),
                        )

                # 2. Incremental BinaryHDV synonymy edges incident to dirty_ids
                max_hdv_peers = 32
                if n_docs <= self._max_hdv_candidates:
                    all_ids = sorted(self._nodes.keys())
                    for left_id in dirty_ids:
                        left_node = self._nodes[left_id]
                        for right_id in all_ids:
                            if right_id == left_id:
                                continue
                            right_node = self._nodes[right_id]
                            sim = BinaryHDV.similarity_from_vectors(
                                left_node.hdv, right_node.hdv
                            )
                            if (
                                self._synonymy_threshold
                                <= sim
                                < self._duplicate_ceiling
                            ):
                                bounds = _node_temporal_bounds(
                                    left_node.valid_from,
                                    left_node.valid_to,
                                    left_node.created_at,
                                    right_node.valid_from,
                                    right_node.valid_to,
                                    right_node.created_at,
                                )
                                if bounds is None:
                                    continue
                                valid_from, valid_to, created_at = bounds
                                src_id, dst_id = (
                                    (left_id, right_id)
                                    if left_id < right_id
                                    else (right_id, left_id)
                                )
                                _consider_edge(
                                    target_edge_map,
                                    RelationEdge(
                                        source_id=src_id,
                                        target_id=dst_id,
                                        relation_type="similar_to",
                                        confidence=round(sim, 6),
                                        valid_from=valid_from,
                                        valid_to=valid_to,
                                        created_at=created_at,
                                        scope_key=scope_key,
                                    ),
                                )
                else:
                    # Large corpus: candidate peers from shared rare entities only
                    for left_id in dirty_ids:
                        left_node = self._nodes[left_id]
                        peer_counts: dict[str, int] = defaultdict(int)
                        for ent in left_node.entities:
                            posting = self._entity_postings.get(ent)
                            if posting and 2 <= len(posting) <= min(
                                effective_max_df, 64
                            ):
                                for pid in posting:
                                    if pid != left_id:
                                        peer_counts[pid] += 1
                        if not peer_counts:
                            continue
                        top_peers = sorted(
                            peer_counts.items(), key=lambda item: (-item[1], item[0])
                        )[:max_hdv_peers]
                        for right_id, _cnt in top_peers:
                            right_node = self._nodes[right_id]
                            sim = BinaryHDV.similarity_from_vectors(
                                left_node.hdv, right_node.hdv
                            )
                            if (
                                self._synonymy_threshold
                                <= sim
                                < self._duplicate_ceiling
                            ):
                                bounds = _node_temporal_bounds(
                                    left_node.valid_from,
                                    left_node.valid_to,
                                    left_node.created_at,
                                    right_node.valid_from,
                                    right_node.valid_to,
                                    right_node.created_at,
                                )
                                if bounds is None:
                                    continue
                                valid_from, valid_to, created_at = bounds
                                src_id, dst_id = (
                                    (left_id, right_id)
                                    if left_id < right_id
                                    else (right_id, left_id)
                                )
                                _consider_edge(
                                    target_edge_map,
                                    RelationEdge(
                                        source_id=src_id,
                                        target_id=dst_id,
                                        relation_type="similar_to",
                                        confidence=round(sim, 6),
                                        valid_from=valid_from,
                                        valid_to=valid_to,
                                        created_at=created_at,
                                        scope_key=scope_key,
                                    ),
                                )

            # 3. Rebuild chronological "follows" edges for touched sessions only
            session_touched_ids: set[str] = set()
            for sid in touched_sessions:
                member_ids = self._session_nodes.get(sid)
                if not member_ids:
                    continue
                stale_follows: list[tuple[str, str, str]] = []
                for mid in member_ids:
                    for ekey in self._incident_edges.get(mid, ()):
                        if (
                            ekey[2] == "follows"
                            and ekey[0] in member_ids
                            and ekey[1] in member_ids
                        ):
                            stale_follows.append(ekey)
                for ekey in set(stale_follows):
                    self._drop_edge_unlocked(ekey)
                    session_touched_ids.update((ekey[0], ekey[1]))
                if len(member_ids) < 2:
                    continue
                ordered = sorted(
                    (self._nodes[mid] for mid in member_ids),
                    key=lambda n: (n.observed_at, n.created_at, n.memory_id),
                )
                for idx in range(len(ordered) - 1):
                    prev_n = ordered[idx]
                    next_n = ordered[idx + 1]
                    bounds = _node_temporal_bounds(
                        prev_n.valid_from,
                        prev_n.valid_to,
                        prev_n.created_at,
                        next_n.valid_from,
                        next_n.valid_to,
                        next_n.created_at,
                    )
                    if bounds is None:
                        continue
                    valid_from, valid_to, created_at = bounds
                    _consider_edge(
                        target_edge_map,
                        RelationEdge(
                            source_id=prev_n.memory_id,
                            target_id=next_n.memory_id,
                            relation_type="follows",
                            confidence=_FOLLOWS_CONFIDENCE,
                            valid_from=valid_from,
                            valid_to=valid_to,
                            created_at=created_at,
                            scope_key=scope_key,
                        ),
                    )

            if is_small_delta:
                added_edges, touched_endpoints = (
                    self._apply_incremental_edge_candidates(
                        tuple(delta_candidates.values())
                    )
                )
                self._edges_cache = tuple(
                    sorted(
                        self._edges_by_key.values(),
                        key=lambda e: (
                            e.scope_key or "",
                            e.source_id,
                            -e.confidence,
                            e.relation_type,
                            e.target_id,
                        ),
                    )
                )
                self._persisted_watermark = watermark
                self._needs_reconcile = False
                if self._projection_store is not None:
                    all_touched = (
                        set(dirty_ids) | session_touched_ids | touched_endpoints
                    )
                    persist_edges_map: dict[tuple[str, str, str], RelationEdge] = {}
                    for nid in all_touched:
                        for ekey in self._incident_edges.get(nid, ()):
                            edge_obj = self._edges_by_key.get(ekey)
                            if edge_obj is not None:
                                persist_edges_map[ekey] = edge_obj
                    for edge_obj in added_edges:
                        ekey = (
                            edge_obj.source_id,
                            edge_obj.target_id,
                            edge_obj.relation_type,
                        )
                        if ekey in self._edges_by_key:
                            persist_edges_map[ekey] = self._edges_by_key[ekey]
                    self._projection_store.save_graph_snapshot(
                        upserted_nodes=upserted_payloads,
                        removed_node_ids=removed_ids,
                        edges=tuple(persist_edges_map.values()),
                        watermark=watermark,
                        full_edge_replace=False,
                        touched_node_ids=tuple(sorted(all_touched)),
                    )
                return self._edges_cache

            self._edges_cache = self._sorted_bounded_edges()
            self._persisted_watermark = watermark
            self._needs_reconcile = False
            if self._projection_store is not None:
                self._projection_store.save_graph_snapshot(
                    upserted_nodes=upserted_payloads,
                    removed_node_ids=removed_ids,
                    edges=self._edges_cache,
                    watermark=watermark,
                    full_edge_replace=True,
                )
            return self._edges_cache


__all__ = [
    "ScopedGraphIndex",
    "extract_entities",
    "infer_associative_edges",
]
