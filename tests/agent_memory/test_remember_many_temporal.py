"""remember_many carries the same bitemporal inputs as remember()."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryScope,
    MemoryWrite,
    SyncAgentMemory,
    ValidationError,
)

SCOPE = MemoryScope(tenant_id="t", user_id="u", agent_id="a")


def test_batch_writes_keep_historical_timestamps(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "m.db", scope=SCOPE) as memory:
        records = memory.remember_many(
            [
                MemoryWrite(
                    "moved to Lisbon",
                    MemoryKind.FACT,
                    1.0,
                    observed_at="2023-05-01T10:00:00+00:00",
                    valid_from="2023-04-15T00:00:00Z",
                    valid_to="2024-01-01T00:00:00Z",
                ),
                MemoryWrite("plain write", MemoryKind.OBSERVATION, 0.9),
            ]
        )
        historical, plain = records
        assert historical.observed_at == datetime(2023, 5, 1, 10, tzinfo=timezone.utc)
        assert historical.valid_from == datetime(2023, 4, 15, tzinfo=timezone.utc)
        assert historical.valid_to == datetime(2024, 1, 1, tzinfo=timezone.utc)
        assert plain.valid_from is None and plain.valid_to is None

        stored = memory.get(historical.id)
        assert stored.observed_at == historical.observed_at
        assert stored.valid_from == historical.valid_from
        assert stored.valid_to == historical.valid_to

        # Same values as a single remember() and still verifiable after a rebuild.
        assert memory.verify_commitments().valid is True
        memory.rebuild()
        rebuilt = memory.get(historical.id)
        assert rebuilt.valid_from == historical.valid_from
        assert rebuilt.observed_at == historical.observed_at


@pytest.mark.parametrize(
    "kwargs",
    [
        {"observed_at": "2023-05-01T10:00:00"},  # naive
        {"valid_from": "not a date"},
        {"valid_from": "2024-01-02T00:00:00Z", "valid_to": "2024-01-01T00:00:00Z"},
    ],
)
def test_invalid_batch_timestamps_are_rejected_before_any_write(
    tmp_path: Path, kwargs: dict[str, str]
) -> None:
    with pytest.raises(ValidationError):
        MemoryWrite("x", MemoryKind.FACT, 1.0, **kwargs)
