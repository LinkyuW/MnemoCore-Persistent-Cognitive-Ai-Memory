"""Zero-LLM deterministic contradiction and supersession candidate detection.

Experimental: the public helpers here (``find_contradictions``, ``detect_contradictions``
and their config/candidate types) are not called by any shipped surface; they may change
or be removed in any minor release (see ``mnemocore.experimental``). The opt-in
``AdmissionConfig.detect_contradictions`` / ``auto_supersede`` flags (default off) use
them internally.

Detects active stateful memories (``FACT``, ``PREFERENCE``, ``DECISION``,
``PROCEDURE``) that conflict with a candidate write via three explicit,
high-precision signals without requiring an LLM:

1. ``transition_update``: explicit transition phrasing (``migrated from X to Y``,
   ``switched to``, ``now uses``, ``replaced X with Y``) targeting an active
   record with matching subject/slot or prior value.
2. ``polarity_inversion``: shared subject + topic tokens with opposing polarity
   (e.g. ``enabled`` / ``always`` / ``uses`` vs ``disabled`` / ``never`` /
   ``no longer uses``).
3. ``singular_slot_conflict``: identical ``(subject, singular_slot)`` pair with
   distinct canonical values (e.g. ``primary region is us-east-1`` vs
   ``primary region is eu-central-1``), while intentionally avoiding false
   positives on additive multi-valued facts (e.g. ``speaks French`` +
   ``speaks Spanish``).

Pure detection is strictly separated from persistence; callers opt in to
write-time detection or ``supersede()`` explicitly.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .errors import ValidationError
from .models import MemoryKind, MemoryRecord, MemoryScope, MemoryStatus

if TYPE_CHECKING:
    from .client import AgentMemory

STATEFUL_CONTRADICTION_KINDS: frozenset[MemoryKind] = frozenset(
    {
        MemoryKind.FACT,
        MemoryKind.PREFERENCE,
        MemoryKind.DECISION,
        MemoryKind.PROCEDURE,
    }
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ENTITY_LIKE_RE = re.compile(
    r"(?:`[^`\r\n]{2,120}`|"
    r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z][A-Za-z0-9]*)\b|"
    r"\b[^\W\d_][^\W_]*(?:_[^\W_]+)+\b|"
    r"\b[^\W\d_][^\W-]*(?:-[^\W-]+)+\b|"
    r"\b[A-Z][A-Z0-9]{1,7}\b)"
)
_LEADING_PROPER_RE = re.compile(r"^\s*([A-Z][a-z]{1,31})\b")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "we",
        "were",
        "will",
        "with",
    }
)

_NEGATIVE_MARKERS: frozenset[str] = frozenset(
    {
        "not",
        "never",
        "disabled",
        "disable",
        "deprecated",
        "removed",
        "avoid",
        "forbidden",
        "disallowed",
        "prohibited",
    }
)
_NEGATIVE_PHRASES_RE = re.compile(
    r"\b(?:no\s+longer|do\s+not|does\s+not|don't|doesn't|did\s+not|didn't|"
    r"stopped\s+using|stop\s+using|turned\s+off|switched\s+off|not\s+using)\b",
    re.IGNORECASE,
)
_POSITIVE_MARKERS: frozenset[str] = frozenset(
    {
        "always",
        "enabled",
        "enable",
        "active",
        "required",
        "uses",
        "use",
        "prefer",
        "prefers",
        "allowed",
    }
)
_POSITIVE_PHRASES_RE = re.compile(
    r"\b(?:turned\s+on|switched\s+on)\b",
    re.IGNORECASE,
)
_POLARITY_STRIP: frozenset[str] = (
    _NEGATIVE_MARKERS
    | _POSITIVE_MARKERS
    | frozenset(
        {
            "no",
            "longer",
            "do",
            "does",
            "did",
            "stopped",
            "stop",
            "turned",
            "switched",
            "on",
            "off",
            "using",
        }
    )
)
_SLOT_BOILERPLATE_TOKENS: frozenset[str] = frozenset(
    {
        "active",
        "api",
        "auth",
        "backend",
        "based",
        "branch",
        "connection",
        "current",
        "database",
        "db",
        "default",
        "deployment",
        "endpoint",
        "env",
        "environment",
        "external",
        "host",
        "idle",
        "internal",
        "journal",
        "lead",
        "listen",
        "listening",
        "listens",
        "lives",
        "located",
        "main",
        "maintainer",
        "manager",
        "mode",
        "model",
        "owner",
        "pinned",
        "points",
        "pool",
        "port",
        "primary",
        "provider",
        "region",
        "request",
        "runs",
        "set",
        "status",
        "target",
        "timeout",
        "url",
        "version",
        "webhook",
        "works",
    }
)
_NON_SUBJECT_LEADING_WORDS: frozenset[str] = (
    _STOPWORDS
    | _POLARITY_STRIP
    | _SLOT_BOILERPLATE_TOKENS
    | frozenset(
        {
            "after",
            "all",
            "any",
            "before",
            "can",
            "cannot",
            "currently",
            "during",
            "each",
            "every",
            "he",
            "here",
            "if",
            "important",
            "must",
            "my",
            "note",
            "now",
            "only",
            "our",
            "please",
            "remember",
            "she",
            "should",
            "some",
            "there",
            "these",
            "they",
            "those",
            "today",
            "update",
            "when",
            "you",
            "your",
        }
    )
)

_TRANSITION_FROM_TO_RE = re.compile(
    r"\b(?:migrated|moved|switched|changed|upgraded|downgraded|transitioned|updated)\s+"
    r"from\s+(?P<old>[A-Za-z0-9_.:/-]{1,80})\s+to\s+(?P<new>[A-Za-z0-9_.:/-]{1,80})\b",
    re.IGNORECASE,
)
_TRANSITION_REPLACED_RE = re.compile(
    r"\breplaced\s+(?P<old>[A-Za-z0-9_.:/-]{1,80})\s+with\s+(?P<new>[A-Za-z0-9_.:/-]{1,80})\b",
    re.IGNORECASE,
)
_TRANSITION_CUE_RE = re.compile(
    r"\b(?:migrated\s+to|switched\s+to|changed\s+to|moved\s+to|upgraded\s+to|"
    r"now\s+uses|instead\s+of)\b",
    re.IGNORECASE,
)

_SINGULAR_SLOT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "region",
        re.compile(
            r"\b(?:(?:primary|default|active|main|current)\s+)?region\s+"
            r"(?:is|are|set\s+to|runs\s+in|points\s+to|[:=])\s*"
            r"(?P<val>[A-Za-z0-9_.:/-]{2,64})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "port",
        re.compile(
            r"\b(?:(?:default|listen|listening|internal|external|primary)\s+)?port"
            r"(?:\s+(?:is|runs\s+on|listens\s+on|set\s+to)|\s*[:=])?\s+"
            r"(?P<val>\d{2,5})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "database",
        re.compile(
            r"\b(?:(?:primary|default|main|backend)\s+)?(?:database|db)\s*"
            r"(?:is|uses|runs|set\s+to|[:=])\s*"
            r"(?P<val>[A-Za-z0-9_.:/-]{2,64})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "endpoint",
        re.compile(
            r"\b(?:(?:primary|default|main|webhook|api)\s+)?(?:endpoint|host|url)\s*"
            r"(?:is|points\s+to|set\s+to|[:=])\s*"
            r"(?P<val>[A-Za-z0-9_.:/@-]{2,96})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "version",
        re.compile(
            r"\b(?:(?:current|target|pinned|default)\s+)?version\s*"
            r"(?:is|set\s+to|pinned\s+to|[:=])\s*"
            r"(?P<val>v?\d+(?:\.\d+){0,3}[A-Za-z0-9_.-]{0,16})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "timeout",
        re.compile(
            r"\b(?:(?:default|request|connection|pool|idle)\s+)?timeout"
            r"(?:\s+(?:is|set\s+to)\s+|\s*[:=]\s*|\s+)"
            r"(?P<val>\d+(?:\.\d+)?(?:\s*(?:ms|s|sec|seconds|m|min|minutes|h|hours))?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "location",
        re.compile(
            r"\b(?:lives\s+in|based\s+in|located\s+in|works\s+at)\s+"
            r"(?P<val>[A-Za-z0-9][A-Za-z0-9_., -]{1,48})(?:[.!?\n]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "owner",
        re.compile(
            r"\b(?:(?:primary|current)\s+)?(?:owner|lead|manager|maintainer)\s*"
            r"(?:is|set\s+to|[:=])\s*"
            r"(?P<val>[A-Za-z0-9][A-Za-z0-9_.-]{1,48})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "status",
        re.compile(
            r"\b(?:current\s+)?status\s*(?:is|set\s+to|[:=])\s*"
            r"(?P<val>[A-Za-z0-9_-]{2,32})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "mode",
        re.compile(
            r"\b(?:(?:default|journal|auth|deployment)\s+)?mode\s*"
            r"(?:is|set\s+to|[:=])\s*"
            r"(?P<val>[A-Za-z0-9_-]{2,32})\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class ContradictionConfig:
    """Configuration controlling zero-LLM contradiction detection."""

    min_confidence: float = 0.65
    stateful_kinds: frozenset[MemoryKind] = STATEFUL_CONTRADICTION_KINDS

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_confidence, bool)
            or not isinstance(self.min_confidence, (int, float))
            or not 0.0 <= self.min_confidence <= 1.0
        ):
            raise ValidationError("min_confidence must be between 0.0 and 1.0")
        if (
            isinstance(self.stateful_kinds, (str, bytes))
            or not isinstance(self.stateful_kinds, (frozenset, set, tuple, list))
            or not self.stateful_kinds
            or not all(isinstance(k, MemoryKind) for k in self.stateful_kinds)
        ):
            raise ValidationError(
                "stateful_kinds must be a non-empty collection of MemoryKind values"
            )


@dataclass(frozen=True, slots=True)
class ContradictionCandidate:
    """One active memory candidate flagged as potentially superseded by new content."""

    memory_id: str
    confidence: float
    reason: str
    shared_entities: tuple[str, ...] = ()
    matched_slot: str | None = None
    target_kind: MemoryKind | None = None


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(
        tok for tok in _TOKEN_RE.findall(text.casefold()) if tok not in _STOPWORDS
    )


def _extract_subject_entities(text: str) -> frozenset[str]:
    found: set[str] = set()
    for m in _ENTITY_LIKE_RE.finditer(text):
        cleaned = m.group(0).strip("`.,;:!?()[]{}\"'").casefold()
        if len(cleaned) >= 2 and cleaned not in _STOPWORDS:
            found.add(cleaned)
    return frozenset(found)


def _extract_leading_proper_subject(text: str) -> str | None:
    """Extract a leading capitalized single-word proper name (e.g. ``Alice``)."""
    m = _LEADING_PROPER_RE.match(text)
    if m is None:
        return None
    word = m.group(1).casefold()
    if word in _NON_SUBJECT_LEADING_WORDS:
        return None
    return word


def _polarity(text: str) -> int:
    """Return -1 (negative), +1 (positive), or 0 (neutral)."""
    if _NEGATIVE_PHRASES_RE.search(text):
        return -1
    toks = frozenset(_TOKEN_RE.findall(text.casefold()))
    if toks & _NEGATIVE_MARKERS:
        return -1
    if _POSITIVE_PHRASES_RE.search(text):
        return 1
    if toks & _POSITIVE_MARKERS:
        return 1
    return 0


def _extract_slots(text: str) -> dict[str, str]:
    slots: dict[str, str] = {}
    for slot_name, pattern in _SINGULAR_SLOT_PATTERNS:
        m = pattern.search(text)
        if m is not None:
            val = re.sub(r"\s+", " ", m.group("val").strip()).strip(".,;:!?").casefold()
            if val:
                slots[slot_name] = val
    return slots


def _kind_compatible(new_kind: MemoryKind, existing_kind: MemoryKind) -> bool:
    if new_kind == existing_kind:
        return True
    fact_decision = {MemoryKind.FACT, MemoryKind.DECISION}
    return new_kind in fact_decision and existing_kind in fact_decision


def _contains_exact_term(haystack_cf: str, term_cf: str) -> bool:
    """Return True when *term_cf* appears as a whole identifier, not a substring."""
    if not term_cf:
        return False
    pattern = rf"(?<![a-z0-9_.:/-]){re.escape(term_cf)}(?![a-z0-9_.:/-])"
    return re.search(pattern, haystack_cf) is not None


def _score_pair(
    new_content: str,
    new_tokens: frozenset[str],
    new_entities: frozenset[str],
    new_polarity: int,
    new_slots: dict[str, str],
    candidate: MemoryRecord,
) -> ContradictionCandidate | None:
    cand_norm = re.sub(r"\s+", " ", candidate.content.strip()).casefold()
    new_norm = re.sub(r"\s+", " ", new_content.strip()).casefold()
    if cand_norm == new_norm:
        return None

    cand_tokens = frozenset(_tokens(candidate.content))
    if not cand_tokens or not new_tokens:
        return None

    cand_entities = _extract_subject_entities(candidate.content)
    shared_entities = tuple(sorted(new_entities & cand_entities))
    shared_non_entity = (
        (new_tokens & cand_tokens) - _POLARITY_STRIP - _SLOT_BOILERPLATE_TOKENS
    )

    has_subject_overlap = bool(shared_entities) or len(shared_non_entity) >= 2
    if not has_subject_overlap:
        return None

    # 1. Explicit transition / replacement phrasing
    for pat in (_TRANSITION_FROM_TO_RE, _TRANSITION_REPLACED_RE):
        m = pat.search(new_content)
        if m is not None:
            old_val = m.group("old").strip(".,;:!?").casefold()
            new_val = m.group("new").strip(".,;:!?").casefold()
            if (
                old_val
                and old_val != new_val
                and _contains_exact_term(cand_norm, old_val)
                and not _contains_exact_term(cand_norm, new_val)
            ):
                trans_excluded = {old_val, new_val}
                trans_new_entities = new_entities - trans_excluded
                trans_cand_entities = cand_entities - trans_excluded
                trans_shared_entities = tuple(
                    sorted(trans_new_entities & trans_cand_entities)
                )
                trans_shared_non_entity = shared_non_entity - trans_excluded
                if (
                    trans_new_entities
                    and trans_cand_entities
                    and not trans_shared_entities
                ):
                    continue
                if not trans_shared_entities and len(trans_shared_non_entity) < 2:
                    continue
                return ContradictionCandidate(
                    memory_id=candidate.id,
                    confidence=0.92,
                    reason="transition_update",
                    shared_entities=trans_shared_entities,
                    target_kind=candidate.kind,
                )

    # 2. Singular attribute slot conflict
    cand_slots = _extract_slots(candidate.content)
    for slot_name, new_val in new_slots.items():
        old_val = cand_slots.get(slot_name)
        if old_val is not None and old_val != new_val:
            slot_excluded = {old_val, new_val}
            slot_new_entities = new_entities - slot_excluded
            slot_cand_entities = cand_entities - slot_excluded
            slot_shared_entities = tuple(sorted(slot_new_entities & slot_cand_entities))
            slot_shared_non_entity = shared_non_entity - slot_excluded
            # Guard against multi-entity collisions where subjects differ entirely.
            if slot_new_entities and slot_cand_entities and not slot_shared_entities:
                continue
            if not slot_shared_entities and len(slot_shared_non_entity) < 2:
                continue
            conf = 0.88 if slot_shared_entities else 0.76
            if _TRANSITION_CUE_RE.search(new_content):
                conf = min(0.95, conf + 0.05)
            return ContradictionCandidate(
                memory_id=candidate.id,
                confidence=round(conf, 4),
                reason="singular_slot_conflict",
                shared_entities=slot_shared_entities,
                matched_slot=slot_name,
                target_kind=candidate.kind,
            )

    # 3. Polarity inversion on shared subject + topic
    cand_polarity = _polarity(candidate.content)
    if new_polarity != 0 and cand_polarity != 0 and new_polarity != cand_polarity:
        new_pol_subjects = set(new_entities)
        cand_pol_subjects = set(cand_entities)
        if not new_pol_subjects:
            lead_new = _extract_leading_proper_subject(new_content)
            if lead_new is not None:
                new_pol_subjects.add(lead_new)
        if not cand_pol_subjects:
            lead_cand = _extract_leading_proper_subject(candidate.content)
            if lead_cand is not None:
                cand_pol_subjects.add(lead_cand)
        if (
            new_pol_subjects
            and cand_pol_subjects
            and not (new_pol_subjects & cand_pol_subjects)
        ):
            return None
        new_core = new_tokens - _POLARITY_STRIP
        cand_core = cand_tokens - _POLARITY_STRIP
        core_union = len(new_core | cand_core)
        core_jaccard = len(new_core & cand_core) / core_union if core_union else 0.0
        if core_jaccard >= 0.30 and len(new_core & cand_core) >= 2:
            conf = min(0.92, 0.65 + 0.25 * core_jaccard)
            return ContradictionCandidate(
                memory_id=candidate.id,
                confidence=round(conf, 4),
                reason="polarity_inversion",
                shared_entities=shared_entities,
                target_kind=candidate.kind,
            )

    return None


def find_contradictions(
    content: str,
    candidates: Sequence[MemoryRecord],
    *,
    kind: MemoryKind = MemoryKind.FACT,
    config: ContradictionConfig | None = None,
) -> tuple[ContradictionCandidate, ...]:
    """Identify active *candidates* contradicted by *content* (pure, zero-LLM)."""
    if not isinstance(content, str) or not content.strip():
        return ()
    if not isinstance(kind, MemoryKind):
        raise ValidationError("kind must be a MemoryKind")
    cfg = ContradictionConfig() if config is None else config
    if kind not in cfg.stateful_kinds:
        return ()

    new_tokens = frozenset(_tokens(content))
    if not new_tokens:
        return ()
    new_entities = _extract_subject_entities(content)
    new_polarity = _polarity(content)
    new_slots = _extract_slots(content)

    matches: list[ContradictionCandidate] = []
    for candidate in candidates:
        if not isinstance(candidate, MemoryRecord):
            continue
        if candidate.status is not MemoryStatus.ACTIVE:
            continue
        if candidate.kind not in cfg.stateful_kinds:
            continue
        if not _kind_compatible(kind, candidate.kind):
            continue
        scored = _score_pair(
            content,
            new_tokens,
            new_entities,
            new_polarity,
            new_slots,
            candidate,
        )
        if scored is not None and scored.confidence >= cfg.min_confidence:
            matches.append(scored)

    matches.sort(key=lambda item: (-item.confidence, item.memory_id))
    return tuple(matches)


async def detect_contradictions(
    memory: "AgentMemory",
    scope: MemoryScope,
    content: str,
    *,
    kind: MemoryKind = MemoryKind.FACT,
    candidate_limit: int = 32,
    config: ContradictionConfig | None = None,
) -> tuple[ContradictionCandidate, ...]:
    """Fetch full-scope FTS + recent active candidates and detect contradictions."""
    from .client import AgentMemory
    from .errors import ScopeError

    if not isinstance(memory, AgentMemory):
        raise ValidationError("memory must be an AgentMemory")
    if not isinstance(scope, MemoryScope):
        raise ValidationError("scope must be a MemoryScope")
    if memory._scope != scope:  # noqa: SLF001
        raise ScopeError("contradiction scope does not match the AgentMemory scope")
    if (
        not isinstance(candidate_limit, int)
        or isinstance(candidate_limit, bool)
        or candidate_limit < 1
    ):
        raise ValidationError("candidate_limit must be a positive integer")

    cfg = ContradictionConfig() if config is None else config
    if kind not in cfg.stateful_kinds:
        return ()

    candidates_by_id: dict[str, MemoryRecord] = {}
    search_kinds = tuple(sorted(cfg.stateful_kinds, key=lambda k: k.value))

    # Full-scope FTS lookup finds contradicted memories even thousands of turns back.
    if re.search(r"\w", content):
        try:
            recall_hits = await memory.recall(
                content,
                kinds=search_kinds,
                limit=candidate_limit,
            )
            for hit in recall_hits:
                if (
                    hit.memory.scope == scope
                    and hit.memory.status is MemoryStatus.ACTIVE
                ):
                    candidates_by_id[hit.memory.id] = hit.memory
        except ValidationError:
            pass

    # Also inspect recent active records for short/non-FTS entity overlap.
    for rec in await memory.list(
        status=MemoryStatus.ACTIVE,
        limit=min(candidate_limit, 50),
    ):
        if rec.scope == scope and rec.kind in cfg.stateful_kinds:
            candidates_by_id.setdefault(rec.id, rec)

    return find_contradictions(
        content,
        tuple(candidates_by_id.values()),
        kind=kind,
        config=cfg,
    )


__all__ = [
    "ContradictionCandidate",
    "ContradictionConfig",
    "STATEFUL_CONTRADICTION_KINDS",
    "detect_contradictions",
    "find_contradictions",
]
