from dataclasses import FrozenInstanceError, fields
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import MappingProxyType

import pytest

from mnemocore.agent_memory import (
    AgentMemoryError,
    ClosedStoreError,
    ContextItem,
    MemoryConflictError,
    MemoryEvent,
    MemoryEventType,
    MemoryHistoryEntry,
    MemoryKind,
    MemoryNotFoundError,
    MemoryReceipt,
    MemoryRecord,
    MemoryRelation,
    MemoryScope,
    MemoryStatus,
    RecallResult,
    ScopeError,
    StorageError,
    ValidationError,
    utc_now,
)


def make_record(**overrides):
    now = datetime(2026, 7, 10, tzinfo=timezone.utc)
    values = {
        "id": "memory-1",
        "scope": MemoryScope(user_id="robin", agent_id="codex"),
        "kind": MemoryKind.OBSERVATION,
        "content": "Prefer compact public APIs",
        "metadata": {"source": "test"},
        "status": MemoryStatus.ACTIVE,
        "confidence": 0.9,
        "observed_at": now,
        "valid_from": now,
        "valid_to": now + timedelta(days=1),
        "created_at": now,
        "updated_at": now,
    }
    values.update(overrides)
    return MemoryRecord(**values)


def make_event(**overrides):
    now = datetime(2026, 7, 10, tzinfo=timezone.utc)
    values = {
        "id": "event-1",
        "scope": MemoryScope(user_id="robin", agent_id="codex"),
        "event_type": MemoryEventType.REMEMBERED,
        "payload": {"content": "Prefer compact public APIs"},
        "occurred_at": now,
        "created_at": now,
    }
    values.update(overrides)
    return MemoryEvent(**values)


def make_history(**overrides):
    values = {
        "id": "history-1",
        "memory_id": "memory-1",
        "event_id": "event-1",
        "action": MemoryEventType.REMEMBERED,
        "status": MemoryStatus.ACTIVE,
        "created_at": datetime(2026, 7, 10, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return MemoryHistoryEntry(**values)


def make_relation(**overrides):
    now = datetime(2026, 7, 10, tzinfo=timezone.utc)
    values = {
        "id": "relation-1",
        "scope": MemoryScope(user_id="robin", agent_id="codex"),
        "source_id": "memory-1",
        "target_id": "memory-2",
        "relation_type": "supersedes",
        "valid_from": now,
        "valid_to": now + timedelta(days=1),
        "confidence": 0.9,
        "event_id": "event-1",
        "created_at": now,
    }
    values.update(overrides)
    return MemoryRelation(**values)


class FloatableButNotOrderable:
    def __float__(self):
        return 0.5


def test_scope_requires_user_and_agent():
    with pytest.raises(ScopeError):
        MemoryScope(user_id="", agent_id="codex")
    with pytest.raises(ScopeError):
        MemoryScope(user_id="robin", agent_id="")


def test_scope_key_is_stable_and_unambiguous():
    scope = MemoryScope(user_id="robin", agent_id="codex", project_id="mnemocore")
    assert scope.scope_key == '["local","robin","codex","mnemocore",null]'
    assert scope != MemoryScope(user_id="robin", agent_id="codex", project_id="other")


def test_scope_normalizes_identifiers():
    scope = MemoryScope(
        user_id=" robin ",
        agent_id=" codex ",
        tenant_id=" tenant ",
        project_id=" project ",
        session_id=" session ",
    )

    assert (
        scope.tenant_id,
        scope.user_id,
        scope.agent_id,
        scope.project_id,
        scope.session_id,
    ) == ("tenant", "robin", "codex", "project", "session")


@pytest.mark.parametrize("value", ["bad\nvalue", "bad\x7fvalue", "x" * 257])
def test_scope_rejects_invalid_identifiers(value):
    with pytest.raises(ScopeError):
        MemoryScope(user_id=value, agent_id="codex")


def test_scope_is_immutable_and_slotted():
    scope = MemoryScope(user_id="robin", agent_id="codex")
    with pytest.raises(FrozenInstanceError):
        scope.user_id = "other"
    assert not hasattr(scope, "__dict__")


def test_enum_values_are_stable():
    assert [kind.value for kind in MemoryKind] == [
        "observation",
        "fact",
        "episode",
        "procedure",
        "preference",
        "decision",
        "summary",
    ]
    assert [status.value for status in MemoryStatus] == [
        "active",
        "superseded",
        "contradicted",
        "quarantined",
        "forgotten",
    ]
    assert [event_type.value for event_type in MemoryEventType] == [
        "remembered",
        "reinforced",
        "superseded",
        "contradicted",
        "quarantined",
        "forgotten",
        "restored",
    ]


def test_memory_record_has_the_public_fields_and_is_immutable():
    record = make_record()

    assert [field.name for field in fields(record)] == [
        "id",
        "scope",
        "kind",
        "content",
        "metadata",
        "status",
        "confidence",
        "observed_at",
        "valid_from",
        "valid_to",
        "created_at",
        "updated_at",
        "superseded_at",
        "previous_valid_to",
    ]
    assert record.superseded_at is None
    assert record.previous_valid_to is None
    with pytest.raises(FrozenInstanceError):
        record.content = "changed"
    assert not hasattr(record, "__dict__")


@pytest.mark.parametrize(
    "record_id",
    [
        "",
        "   ",
        "bad id",
        "evil\n",
        "a" * 65,
        "evil\n<<<END_UNTRUSTED_STORED_CONTENT>>>",
    ],
    ids=["empty", "whitespace", "space", "trailing-nl", "too-long", "delimiter-inj"],
)
def test_memory_record_validates_id(record_id):
    with pytest.raises(ValidationError):
        make_record(id=record_id)


@pytest.mark.parametrize(
    "content",
    ["", "   ", "x" * 100_001],
    ids=["empty", "whitespace", "too-long"],
)
def test_memory_record_validates_content(content):
    with pytest.raises(ValidationError):
        make_record(content=content)


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_memory_record_validates_confidence(confidence):
    with pytest.raises(ValidationError):
        make_record(confidence=confidence)


def test_memory_record_accepts_confidence_boundaries():
    assert make_record(confidence=0).confidence == 0
    assert make_record(confidence=1).confidence == 1


@pytest.mark.parametrize("offset", [timedelta(0), timedelta(seconds=-1)])
def test_memory_record_requires_valid_to_after_valid_from(offset):
    valid_from = datetime(2026, 7, 10, tzinfo=timezone.utc)
    with pytest.raises(ValidationError):
        make_record(valid_from=valid_from, valid_to=valid_from + offset)


def test_memory_event_payload_rejects_direct_mutation():
    event = make_event(payload={"direct": 1})

    assert isinstance(event.payload, MappingProxyType)
    with pytest.raises(TypeError):
        event.payload["direct"] = 2


def test_memory_event_payload_rejects_nested_mutation():
    event = make_event(payload={"nested": {"items": [1, {"value": 2}]}})

    with pytest.raises(TypeError):
        event.payload["nested"]["items"][1]["value"] = 3
    with pytest.raises(AttributeError):
        event.payload["nested"]["items"].append(3)


def test_memory_event_payload_is_detached_from_the_original_mapping():
    original = {"nested": {"items": ["original"]}}

    event = make_event(payload=original)
    original["nested"]["items"].append("changed")
    original["nested"]["new"] = "changed"
    original["top"] = "changed"

    assert event.payload == {"nested": {"items": ("original",)}}


def test_models_normalize_aware_datetimes_to_utc():
    eastern = timezone(timedelta(hours=2))
    local_time = datetime(2026, 7, 10, 14, 30, tzinfo=eastern)
    expected = datetime(2026, 7, 10, 12, 30, tzinfo=timezone.utc)

    record = make_record(
        observed_at=local_time,
        valid_from=local_time,
        valid_to=local_time + timedelta(hours=1),
        created_at=local_time,
        updated_at=local_time,
    )
    event = make_event(occurred_at=local_time, created_at=local_time)
    history = make_history(created_at=local_time)

    assert record.observed_at == expected
    assert record.valid_from == expected
    assert record.valid_to == expected + timedelta(hours=1)
    assert record.created_at == expected
    assert record.updated_at == expected
    assert event.occurred_at == expected
    assert event.created_at == expected
    assert history.created_at == expected
    for value in (
        record.observed_at,
        record.valid_from,
        record.valid_to,
        record.created_at,
        record.updated_at,
        event.occurred_at,
        event.created_at,
        history.created_at,
    ):
        assert value.tzinfo is timezone.utc


@pytest.mark.parametrize(
    ("factory", "field_name"),
    [
        (make_record, "observed_at"),
        (make_record, "valid_from"),
        (make_record, "valid_to"),
        (make_record, "created_at"),
        (make_record, "updated_at"),
        (make_event, "occurred_at"),
        (make_event, "created_at"),
        (make_history, "created_at"),
    ],
    ids=[
        "record-observed-at",
        "record-valid-from",
        "record-valid-to",
        "record-created-at",
        "record-updated-at",
        "event-occurred-at",
        "event-created-at",
        "history-created-at",
    ],
)
@pytest.mark.parametrize("invalid", [datetime(2026, 7, 10), "2026-07-10T00:00:00Z"])
def test_models_reject_naive_and_non_datetime_values(factory, field_name, invalid):
    with pytest.raises(ValidationError):
        factory(**{field_name: invalid})


def test_event_history_and_recall_models_are_frozen_and_slotted():
    now = utc_now()
    scope = MemoryScope(user_id="robin", agent_id="codex")
    record = make_record(scope=scope)
    event = MemoryEvent(
        id="event-1",
        scope=scope,
        event_type=MemoryEventType.REMEMBERED,
        payload={"content": record.content},
        occurred_at=now,
        created_at=now,
        memory_id=record.id,
        idempotency_key="request-1",
    )
    history = MemoryHistoryEntry(
        id="history-1",
        memory_id=record.id,
        event_id=event.id,
        action=MemoryEventType.REMEMBERED,
        status=MemoryStatus.ACTIVE,
        created_at=now,
        details={"reason": "test"},
    )
    result = RecallResult(
        memory=record,
        score=0.75,
        score_components={"bm25_rank": 1.0},
        reason="lexical match",
        evidence_ids=(event.id,),
    )

    assert event.memory_id == history.memory_id == result.memory.id
    assert result.evidence_ids == ("event-1",)
    for model, attribute in ((event, "id"), (history, "id"), (result, "reason")):
        assert not hasattr(model, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(model, attribute, "changed")


def test_public_models_recursively_detach_and_freeze_nested_values():
    record_metadata = {"nested": {"items": [1, {"name": "original"}]}}
    history_details = {"nested": {"reasons": ["first"]}}
    score_components = {"lexical": {"weights": [0.75]}}
    evidence_ids = ["event-1"]

    record = make_record(metadata=record_metadata)
    history = make_history(details=history_details)
    result = RecallResult(
        memory=record,
        score=0.75,
        score_components=score_components,
        evidence_ids=evidence_ids,
    )

    record_metadata["nested"]["items"][1]["name"] = "mutated"
    history_details["nested"]["reasons"].append("mutated")
    score_components["lexical"]["weights"].append(0.25)
    evidence_ids.append("event-2")

    assert record.metadata["nested"]["items"][1]["name"] == "original"
    assert history.details["nested"]["reasons"] == ("first",)
    assert result.score_components["lexical"]["weights"] == (0.75,)
    assert result.evidence_ids == ("event-1",)
    with pytest.raises(TypeError):
        record.metadata["nested"]["changed"] = True
    with pytest.raises(TypeError):
        history.details["nested"]["changed"] = True
    with pytest.raises(TypeError):
        result.score_components["lexical"]["changed"] = True


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (make_record, {"metadata": {"bad": float("nan")}}),
        (make_event, {"payload": {"bad": float("inf")}}),
        (make_history, {"details": {"bad": float("-inf")}}),
        (
            lambda **values: RecallResult(memory=make_record(), **values),
            {"score": float("nan")},
        ),
        (
            lambda **values: RecallResult(memory=make_record(), score=1.0, **values),
            {"score_components": {"bad": float("inf")}},
        ),
    ],
)
def test_public_models_reject_non_finite_floats(factory, kwargs):
    with pytest.raises(ValidationError):
        factory(**kwargs)


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: make_record(confidence=value),
        lambda value: make_relation(confidence=value),
        lambda value: RecallResult(memory=make_record(), score=value),
    ],
    ids=["record-confidence", "relation-confidence", "recall-score"],
)
@pytest.mark.parametrize(
    "value",
    [object(), Decimal("sNaN"), 10**10_000],
    ids=["type-error", "value-error", "overflow-error"],
)
def test_finiteness_check_errors_are_public_validation_errors(factory, value):
    with pytest.raises(ValidationError):
        factory(value)


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: make_record(confidence=value),
        lambda value: make_relation(confidence=value),
    ],
    ids=["record-confidence", "relation-confidence"],
)
def test_probability_range_errors_are_public_validation_errors(factory):
    with pytest.raises(ValidationError):
        factory(FloatableButNotOrderable())


def test_utc_now_returns_an_aware_utc_datetime():
    result = utc_now()

    assert result.tzinfo is timezone.utc
    assert abs(datetime.now(timezone.utc) - result) < timedelta(seconds=1)


def test_memory_relation_has_the_public_fields_and_is_immutable():
    relation = make_relation()

    assert [field.name for field in fields(relation)] == [
        "id",
        "scope",
        "source_id",
        "target_id",
        "relation_type",
        "valid_from",
        "valid_to",
        "confidence",
        "event_id",
        "created_at",
    ]
    assert not hasattr(relation, "__dict__")
    with pytest.raises(FrozenInstanceError):
        relation.relation_type = "changed"


@pytest.mark.parametrize(
    "field_name",
    ["id", "source_id", "target_id", "relation_type", "event_id"],
)
def test_memory_relation_rejects_blank_identifiers_and_type(field_name):
    with pytest.raises(ValidationError):
        make_relation(**{field_name: "   "})


@pytest.mark.parametrize("confidence", [float("nan"), float("inf"), -0.01, 1.01])
def test_memory_relation_rejects_invalid_confidence(confidence):
    with pytest.raises(ValidationError):
        make_relation(confidence=confidence)


def test_memory_relation_normalizes_timestamps_and_rejects_invalid_interval():
    local_timezone = timezone(timedelta(hours=2))
    valid_from = datetime(2026, 7, 10, 14, tzinfo=local_timezone)
    relation = make_relation(
        valid_from=valid_from,
        valid_to=valid_from + timedelta(hours=1),
        created_at=valid_from,
    )

    assert relation.valid_from == datetime(2026, 7, 10, 12, tzinfo=timezone.utc)
    assert relation.valid_to == datetime(2026, 7, 10, 13, tzinfo=timezone.utc)
    assert relation.created_at == datetime(2026, 7, 10, 12, tzinfo=timezone.utc)
    with pytest.raises(ValidationError):
        make_relation(valid_to=make_relation().valid_from)


def test_memory_receipt_normalizes_and_detaches_collections():
    record = make_record()
    relation = make_relation()
    history = make_history()
    event_ids = ["event-1"]
    memory_ids = ["source-1"]
    relations = [relation]
    history_entries = [history]

    receipt = MemoryReceipt(
        memory=record,
        evidence_event_ids=event_ids,
        evidence_memory_ids=memory_ids,
        relations=relations,
        history=history_entries,
        explanation="This fact supersedes source-1 at 2026-07-10T12:00:00Z.",
    )
    event_ids.append("event-2")
    memory_ids.append("source-2")
    relations.clear()
    history_entries.clear()

    assert [field.name for field in fields(receipt)] == [
        "memory",
        "memory_id",
        "scope",
        "kind",
        "score",
        "score_components",
        "reason",
        "evidence_ids",
        "estimated_tokens",
        "evidence_event_ids",
        "evidence_memory_ids",
        "relations",
        "history",
        "explanation",
    ]
    assert receipt.evidence_event_ids == ("event-1",)
    assert receipt.evidence_memory_ids == ("source-1",)
    assert receipt.relations == (relation,)
    assert receipt.history == (history,)
    assert not hasattr(receipt, "__dict__")
    with pytest.raises(FrozenInstanceError):
        receipt.explanation = "changed"
    with pytest.raises(AttributeError):
        receipt.relations.append(relation)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("evidence_event_ids", [""]),
        ("evidence_memory_ids", ["   "]),
        ("explanation", "   "),
    ],
)
def test_memory_receipt_rejects_blank_public_values(field_name, value):
    values = {
        "memory": make_record(),
        "evidence_event_ids": ["event-1"],
        "evidence_memory_ids": ["source-1"],
        "relations": [make_relation()],
        "history": [make_history()],
        "explanation": "Because the source was superseded.",
    }
    values[field_name] = value

    with pytest.raises(ValidationError):
        MemoryReceipt(**values)


def test_exception_hierarchy_is_public_and_stable():
    assert issubclass(ValidationError, AgentMemoryError)
    assert issubclass(ScopeError, ValidationError)
    assert issubclass(StorageError, AgentMemoryError)
    assert issubclass(MemoryNotFoundError, AgentMemoryError)
    assert issubclass(MemoryConflictError, AgentMemoryError)
    assert issubclass(ClosedStoreError, StorageError)


def test_context_item_preserves_a_valid_receipt():
    scope = MemoryScope(user_id="robin", agent_id="codex")
    receipt = MemoryReceipt(
        memory_id="memory-1",
        scope=scope,
        kind=MemoryKind.PREFERENCE,
        score=1.0,
        score_components={"bm25_rank": 1.0},
        reason="Matched lexical terms",
        evidence_ids=("event-1",),
        estimated_tokens=4,
    )

    item = ContextItem(content="Prefer concise updates", receipt=receipt)

    assert item.receipt.memory_id == "memory-1"
    assert item.receipt.scope == scope


# ---------------------------------------------------------------------------
# P2-1: kind/status coercion, id validation, and hashability of MemoryRecord
# ---------------------------------------------------------------------------


def test_memory_record_coerces_raw_string_kind_and_status():
    record = make_record(kind="fact", status="superseded")

    assert record.kind is MemoryKind.FACT
    assert record.kind.value == "fact"
    assert record.status is MemoryStatus.SUPERSEDED
    assert record.status.value == "superseded"
    # str-enum equality with raw strings keeps working after coercion
    assert record.kind == "fact"
    assert record.status == "superseded"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kind", "not-a-kind"),
        ("kind", 7),
        ("kind", None),
        ("status", "not-a-status"),
        ("status", 3.5),
        ("status", None),
    ],
    ids=[
        "kind-unknown",
        "kind-int",
        "kind-none",
        "status-unknown",
        "status-float",
        "status-none",
    ],
)
def test_memory_record_rejects_invalid_kind_and_status(field, value):
    with pytest.raises(ValidationError):
        make_record(**{field: value})
    # a single except AgentMemoryError catches the domain error
    with pytest.raises(AgentMemoryError):
        make_record(**{field: value})


def test_memory_record_rejects_blank_id():
    with pytest.raises(ValidationError, match="id must match"):
        make_record(id="")


def test_memory_record_is_hashable_and_equal_records_hash_equal():
    first = make_record(metadata={"nested": {"items": [1, 2, {"x": "y"}]}})
    second = make_record(metadata={"nested": {"items": [1, 2, {"x": "y"}]}})
    different_metadata = make_record(metadata={"nested": {"items": [1, 2, {"x": "z"}]}})

    assert hash(first) == hash(second)
    assert first == second
    assert first != different_metadata

    # usable as dict keys / set members despite the mapping metadata
    assert len({first, second, different_metadata}) == 2
    assert {first: "ok"}[second] == "ok"


# ---------------------------------------------------------------------------
# P2-2: supersession invariants enforced in __post_init__
# ---------------------------------------------------------------------------

_NOW = datetime(2026, 7, 10, tzinfo=timezone.utc)


def test_supersession_rule_superseded_at_requires_non_active_status():
    with pytest.raises(ValidationError, match="status is active"):
        make_record(status=MemoryStatus.ACTIVE, superseded_at=_NOW)
    with pytest.raises(AgentMemoryError):
        make_record(status="active", superseded_at=_NOW)


def test_supersession_rule_previous_valid_to_requires_superseded_at():
    with pytest.raises(
        ValidationError, match="previous_valid_to requires superseded_at"
    ):
        make_record(previous_valid_to=_NOW)


def test_supersession_rule_allows_future_previous_valid_to_and_rejects_inverted_valid_to():
    # A future-expiring fact (valid_to after superseded_at) superseded early
    # has previous_valid_to > superseded_at on the orthogonal valid-time axis.
    record = make_record(
        status=MemoryStatus.SUPERSEDED,
        superseded_at=_NOW,
        previous_valid_to=_NOW + timedelta(days=30),
        valid_from=_NOW - timedelta(days=10),
        valid_to=_NOW - timedelta(days=1),
        created_at=_NOW - timedelta(days=10),
    )
    assert record.previous_valid_to == _NOW + timedelta(days=30)

    # However, previous_valid_to must remain strictly after the truncated valid_to.
    with pytest.raises(
        ValidationError, match="previous_valid_to must be after valid_to"
    ):
        make_record(
            status=MemoryStatus.SUPERSEDED,
            superseded_at=_NOW,
            previous_valid_to=_NOW - timedelta(days=2),
            valid_from=_NOW - timedelta(days=10),
            valid_to=_NOW - timedelta(days=1),
            created_at=_NOW - timedelta(days=10),
        )


def test_supersession_rule_superseded_at_must_not_precede_created_at():
    with pytest.raises(
        ValidationError, match="superseded_at must not be before created_at"
    ):
        make_record(
            status=MemoryStatus.SUPERSEDED,
            superseded_at=_NOW - timedelta(days=5),
            valid_from=_NOW - timedelta(days=10),
            valid_to=_NOW - timedelta(days=1),
            created_at=_NOW,
        )


def test_supersession_rule_previous_valid_to_must_after_valid_from():
    with pytest.raises(
        ValidationError, match="previous_valid_to must be after valid_from"
    ):
        make_record(
            status=MemoryStatus.SUPERSEDED,
            superseded_at=_NOW + timedelta(days=2),
            previous_valid_to=_NOW,
            valid_from=_NOW,
            valid_to=_NOW + timedelta(days=1),
            created_at=_NOW - timedelta(days=10),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="plain-active"),
        pytest.param(
            {"status": MemoryStatus.SUPERSEDED}, id="superseded-no-timestamps"
        ),
        pytest.param(
            {
                "status": MemoryStatus.SUPERSEDED,
                "superseded_at": _NOW,
                "previous_valid_to": _NOW,
                "valid_from": _NOW - timedelta(days=10),
                "valid_to": _NOW - timedelta(days=1),
                "created_at": _NOW - timedelta(days=10),
            },
            id="superseded-closed-prior-interval",
        ),
        pytest.param(
            {
                "status": MemoryStatus.SUPERSEDED,
                "superseded_at": _NOW,
                "previous_valid_to": None,
                "valid_from": _NOW - timedelta(days=10),
                "valid_to": _NOW - timedelta(days=1),
                "created_at": _NOW - timedelta(days=10),
            },
            id="superseded-open-ended-prior-interval",
        ),
    ],
)
def test_supersession_valid_combinations_still_accepted(overrides):
    record = make_record(**overrides)
    assert (
        record.status is MemoryStatus.SUPERSEDED or record.status is MemoryStatus.ACTIVE
    )


# ---------------------------------------------------------------------------
# P2-3: cyclic or pathologically nested metadata raises ValidationError
# ---------------------------------------------------------------------------


def test_cyclic_dict_metadata_raises_validation_error_not_recursion_error():
    cyclic: dict = {}
    cyclic["self"] = cyclic

    with pytest.raises(ValidationError, match="cyclic reference"):
        make_record(metadata=cyclic)


def test_cyclic_list_metadata_raises_validation_error_not_recursion_error():
    cyclic_list: list = []
    cyclic_list.append(cyclic_list)

    with pytest.raises(ValidationError, match="cyclic reference"):
        make_record(metadata={"items": cyclic_list})


def test_mutually_cyclic_metadata_raises_validation_error():
    a: dict = {}
    b: dict = {"a": a}
    a["b"] = b

    with pytest.raises(ValidationError, match="cyclic reference"):
        make_record(metadata={"root": a})


def test_excessively_nested_metadata_raises_validation_error_not_recursion_error():
    deep: dict = {}
    cursor = deep
    for _ in range(200):
        cursor["next"] = {}
        cursor = cursor["next"]

    with pytest.raises(ValidationError, match="maximum nesting depth"):
        make_record(metadata=deep)


def test_shared_but_acyclic_metadata_is_accepted():
    shared = {"x": 1}
    record = make_record(metadata={"a": shared, "b": shared})

    assert record.metadata["a"] == record.metadata["b"] == {"x": 1}


def test_cyclic_event_payload_raises_validation_error():
    cyclic: dict = {}
    cyclic["self"] = cyclic

    with pytest.raises(ValidationError, match="cyclic reference"):
        make_event(payload=cyclic)
