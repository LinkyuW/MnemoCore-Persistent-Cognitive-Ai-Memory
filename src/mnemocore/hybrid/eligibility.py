"""Lifecycle rules shared by search projections and graph traversal."""

from mnemocore.agent_memory.models import MemoryRecord, MemoryStatus


def is_retrievable(record: MemoryRecord, *, historical: bool = False) -> bool:
    """Only time-aware callers may consider superseded records as candidates."""
    return record.status == MemoryStatus.ACTIVE or (
        historical and record.status == MemoryStatus.SUPERSEDED
    )
