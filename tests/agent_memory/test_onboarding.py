"""Tests for guided, idempotent scope onboarding."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from typing import Any

import pytest

from mnemocore.agent_memory import (
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    SyncAgentMemory,
)
from mnemocore.cli import v3_cli
from mnemocore.onboarding import (
    MAX_SEED_FACTS,
    OnboardingAnswers,
    OnboardingError,
    apply_onboarding,
    plan_onboarding,
    render_block_values,
)

_ANSWERS: dict[str, Any] = {
    "project_name": "MnemoCore",
    "stack": ["python 3.12", "sqlite"],
    "conventions": ["ruff + black", "no new dependencies"],
    "preferences": ["answer in Swedish", "short replies"],
    "seed_facts": ["We deploy on Fridays only"],
}


def _scope(user_id: str = "onboard-u1") -> MemoryScope:
    return MemoryScope(tenant_id="acme", user_id=user_id, agent_id="ops-bot")


def test_plan_covers_blocks_and_seed_facts() -> None:
    answers = OnboardingAnswers.from_mapping(_ANSWERS)
    plan = plan_onboarding(answers)

    assert plan.writes == 4
    assert [step.action for step in plan.steps] == [
        "set_block",
        "set_block",
        "set_block",
        "remember",
    ]
    assert [step.target for step in plan.steps[:3]] == [
        "project-profile",
        "engineering-conventions",
        "assistant-preferences",
    ]
    values = render_block_values(answers)
    assert "Project: MnemoCore" in values["project-profile"]
    assert "- no new dependencies" in values["engineering-conventions"]
    assert plan.skipped == ()


def test_plan_is_idempotent_against_existing_blocks() -> None:
    answers = OnboardingAnswers.from_mapping(_ANSWERS)
    existing = [
        {
            "label": "project-profile",
            "value": render_block_values(answers)["project-profile"],
        },
        {
            "label": "engineering-conventions",
            "value": render_block_values(answers)["engineering-conventions"],
        },
        {
            "label": "assistant-preferences",
            "value": render_block_values(answers)["assistant-preferences"],
        },
    ]
    plan = plan_onboarding(
        answers,
        existing_blocks=existing,
        existing_contents=["We deploy on Fridays only"],
    )

    assert plan.writes == 0
    assert {reason for _target, reason in plan.skipped} == {
        "unchanged",
        "already remembered",
    }


def test_answers_roundtrip() -> None:
    answers = OnboardingAnswers.from_mapping(_ANSWERS)
    assert OnboardingAnswers.from_mapping(answers.to_mapping()) == answers


def test_unknown_keys_are_refused() -> None:
    with pytest.raises(OnboardingError, match="unknown answers keys"):
        OnboardingAnswers.from_mapping({"project_name": "x", "extra": True})


def test_blank_project_name_is_refused() -> None:
    with pytest.raises(OnboardingError, match="must not be blank"):
        OnboardingAnswers.from_mapping({"project_name": "   "})


def test_missing_project_name_is_refused() -> None:
    with pytest.raises(OnboardingError, match="must include project_name"):
        OnboardingAnswers.from_mapping({"stack": ["python"]})


def test_secrets_are_refused() -> None:
    with pytest.raises(OnboardingError, match="secret scanner"):
        OnboardingAnswers.from_mapping(
            {
                "project_name": "x",
                "preferences": [
                    "use OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz0123456789"
                ],
            }
        )


def test_item_limits_are_enforced() -> None:
    with pytest.raises(OnboardingError, match="at most 300 characters"):
        OnboardingAnswers.from_mapping(
            {"project_name": "x", "conventions": ["x" * 301]}
        )
    with pytest.raises(OnboardingError, match="at most 12 items"):
        OnboardingAnswers.from_mapping(
            {
                "project_name": "x",
                "seed_facts": [f"fact {i}" for i in range(MAX_SEED_FACTS + 1)],
            }
        )


def test_duplicate_seed_facts_are_skipped() -> None:
    plan = plan_onboarding(
        OnboardingAnswers.from_mapping(
            {"project_name": "x", "seed_facts": ["We use SQLite", "we use sqlite"]}
        )
    )
    assert [step.target for step in plan.steps if step.action == "remember"] == [
        "seed_facts[0]"
    ]
    assert ("seed_facts[1]", "duplicate within answers") in plan.skipped


def test_apply_writes_only_planned_steps() -> None:
    plan = plan_onboarding(OnboardingAnswers.from_mapping(_ANSWERS))
    block_calls: list[tuple[str, str, dict[str, Any]]] = []
    remembered: list[str] = []

    receipt = apply_onboarding(
        plan,
        upsert_block=lambda label, value, **kwargs: block_calls.append(
            (label, value, kwargs)
        ),
        remember=remembered.append,
    )

    assert receipt.applied == tuple(step.target for step in plan.steps)
    assert [label for label, _value, _kwargs in block_calls] == [
        "project-profile",
        "engineering-conventions",
        "assistant-preferences",
    ]
    assert block_calls[0][2]["char_limit"] == 1200
    assert block_calls[0][2]["read_only"] is False
    assert remembered == ["We deploy on Fridays only"]


def test_apply_requires_a_plan_and_callables() -> None:
    with pytest.raises(OnboardingError, match="plan must be an OnboardingPlan"):
        apply_onboarding(  # type: ignore[arg-type]
            "not a plan", upsert_block=lambda *a, **k: None, remember=lambda t: None
        )
    plan = plan_onboarding(OnboardingAnswers.from_mapping(_ANSWERS))
    with pytest.raises(OnboardingError, match="must be callable"):
        apply_onboarding(plan, upsert_block=None, remember=None)  # type: ignore[arg-type]


def _run_cli(tmp_path: Path, args: list[str]) -> dict[str, Any]:
    out = StringIO()
    code = v3_cli.main(args, stdout=out)
    assert code == 0
    return json.loads(out.getvalue())


def test_cli_dry_run_writes_nothing(tmp_path: Path) -> None:
    db_path = tmp_path / "onboard.db"
    answers_path = tmp_path / "answers.json"
    answers_path.write_text(json.dumps(_ANSWERS), encoding="utf-8")
    scope = _scope("cli-onboard")

    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        before_records = len(memory.list(limit=10))
        before_entries = memory.verify_chain().entry_count
        assert memory.list_blocks() == []

    payload = _run_cli(
        tmp_path,
        [
            "onboard",
            "--db",
            str(db_path),
            "--tenant",
            "acme",
            "--user",
            "cli-onboard",
            "--agent",
            "ops-bot",
            "--answers",
            str(answers_path),
            "--json",
        ],
    )

    assert payload["applied"] is False
    assert payload["plan"]["writes"] == 4
    assert payload["receipt"] is None
    # The manifest hash also covers file-level metadata and changes on reopen,
    # so "no writes" is proven with the audit chain and the record/block counts.
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        assert memory.verify_chain().entry_count == before_entries
        assert len(memory.list(limit=10)) == before_records
        assert memory.list_blocks() == []


def test_cli_apply_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "onboard.db"
    answers_path = tmp_path / "answers.json"
    answers_path.write_text(json.dumps(_ANSWERS), encoding="utf-8")
    base_args = [
        "onboard",
        "--db",
        str(db_path),
        "--tenant",
        "acme",
        "--user",
        "cli-apply",
        "--agent",
        "ops-bot",
        "--answers",
        str(answers_path),
        "--json",
    ]

    first = _run_cli(tmp_path, [*base_args, "--apply"])
    assert first["applied"] is True
    assert first["receipt"]["applied_count"] == 4
    assert first["verification"]["valid"] is True

    scope = _scope("cli-apply")
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        blocks = {block.label: block for block in memory.list_blocks()}
        assert "Project: MnemoCore" in blocks["project-profile"].value
        assert len(memory.list(limit=10)) == 1

    second = _run_cli(tmp_path, [*base_args, "--apply"])
    assert second["plan"]["writes"] == 0
    assert second["receipt"] is None
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        assert len(memory.list(limit=10)) == 1


def test_cli_reads_answers_from_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "onboard.db"
    monkeypatch.setattr(
        "sys.stdin", StringIO(json.dumps({"project_name": "stdin-project"}))
    )

    payload = _run_cli(
        tmp_path,
        [
            "onboard",
            "--db",
            str(db_path),
            "--tenant",
            "acme",
            "--user",
            "cli-stdin",
            "--agent",
            "ops-bot",
            "--answers",
            "-",
            "--json",
        ],
    )

    assert payload["answers"]["project_name"] == "stdin-project"
    assert payload["plan"]["writes"] == 1
    # Dry-run on a non-existent DB must NOT create the SQLite file or lock sidecar.
    assert not db_path.exists()
    assert not Path(f"{db_path}.lock").exists()


def test_onboarding_rejects_rendered_block_char_limit_overflow() -> None:
    huge_stack = [f"component-{idx:02d}-" + ("x" * 180) for idx in range(10)]
    with pytest.raises(OnboardingError, match="exceeds char_limit"):
        OnboardingAnswers.from_mapping({"project_name": "big", "stack": huge_stack})


def test_onboarding_rejects_non_string_json_coercion_and_control_chars() -> None:
    for bad in (
        {"project_name": None},
        {"project_name": 123},
        {"project_name": "ok", "stack": [None]},
        {"project_name": "ok", "stack": [42]},
        {"project_name": "bad\x1b[31m"},
        {"project_name": "ok", "conventions": ["invisible\u202ehidden"]},
    ):
        with pytest.raises(OnboardingError):
            OnboardingAnswers.from_mapping(bad)


def test_onboarding_handles_read_only_owner_and_locking_transitions() -> None:
    answers_rw = OnboardingAnswers.from_mapping({"project_name": "MnemoCore"})
    answers_ro = OnboardingAnswers.from_mapping(
        {"project_name": "MnemoCore", "read_only_blocks": True}
    )

    # Existing read_only block with different content is skipped (no mid-apply crash).
    ro_plan = plan_onboarding(
        answers_rw,
        existing_blocks=[
            {"label": "project-profile", "value": "Project: Old", "read_only": True}
        ],
    )
    assert ro_plan.writes == 0
    assert ("project-profile", "read_only") in ro_plan.skipped
    assert any("read_only" in w for w in ro_plan.warnings)

    # Transitioning mutable matching block to read_only_blocks=True schedules a lock write.
    lock_plan = plan_onboarding(
        answers_ro,
        existing_blocks=[
            {
                "label": "project-profile",
                "value": "Project: MnemoCore",
                "read_only": False,
            }
        ],
    )
    assert lock_plan.writes == 1
    assert lock_plan.steps[0].payload["read_only"] is True

    # Block owned by another agent is skipped cleanly.
    foreign_plan = plan_onboarding(
        answers_rw,
        existing_blocks=[
            {
                "label": "project-profile",
                "value": "Project: Other",
                "read_only": False,
                "owner_agent_id": "other-agent",
            }
        ],
        caller_agent_id="ops-bot",
    )
    assert foreign_plan.writes == 0
    assert ("project-profile", "owned by another agent") in foreign_plan.skipped


def test_onboarding_apply_revalidates_tampered_plans_and_freezes_payload() -> None:
    from mnemocore.onboarding import OnboardingPlan, OnboardingStep

    step = OnboardingStep(
        action="set_block",
        target="project-profile",
        payload={"value": "Project: Safe", "char_limit": 1200, "read_only": False},
        reason="test",
    )
    with pytest.raises(TypeError):
        step.payload["value"] = "mutated"  # type: ignore[index]

    bad_target_plan = OnboardingPlan(
        steps=(
            OnboardingStep(
                action="set_block",
                target="arbitrary-block",
                payload={"value": "hello", "char_limit": 100, "read_only": False},
                reason="forged",
            ),
        ),
        skipped=(),
        warnings=(),
    )
    with pytest.raises(OnboardingError, match="disallowed onboarding block target"):
        apply_onboarding(
            bad_target_plan, upsert_block=lambda *a, **k: None, remember=lambda *a: None
        )

    secret_plan = OnboardingPlan(
        steps=(
            OnboardingStep(
                action="remember",
                target="seed_facts[0]",
                payload={
                    "content": "Use token ghp_0123456789abcdefghijklmnopqrstuvwxyz for CI"
                },
                reason="forged",
            ),
        ),
        skipped=(),
        warnings=(),
    )
    with pytest.raises(OnboardingError, match="secret scanner"):
        apply_onboarding(
            secret_plan, upsert_block=lambda *a, **k: None, remember=lambda *a: None
        )


def test_cli_onboard_skips_quarantined_facts_and_bounds_answers(tmp_path: Path) -> None:
    db_path = tmp_path / "quarantined.db"
    scope = _scope("cli-q")
    fact = "SQLite schema stays at version 3."
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        rec = memory.remember(fact, kind=MemoryKind.FACT)
        memory.quarantine(rec.id, reason="bad test seed")

    answers_path = tmp_path / "answers.json"
    answers_path.write_text(
        json.dumps({"project_name": "MnemoCore", "seed_facts": [fact]}),
        encoding="utf-8",
    )
    applied = _run_cli(
        tmp_path,
        [
            "onboard",
            "--db",
            str(db_path),
            "--tenant",
            "acme",
            "--user",
            "cli-q",
            "--agent",
            "ops-bot",
            "--answers",
            str(answers_path),
            "--apply",
            "--json",
        ],
    )
    assert applied["commitments"]["valid"] is True
    assert any(
        entry["reason"] == "previously quarantined"
        for entry in applied["plan"]["skipped"]
    )
    with SyncAgentMemory.open(db_path, scope=scope) as memory:
        assert memory.list(status=MemoryStatus.ACTIVE, limit=10) == []

    oversized = tmp_path / "huge.json"
    oversized.write_text(" " * (300 * 1024), encoding="utf-8")
    err = StringIO()
    rc = v3_cli.main(
        [
            "onboard",
            "--db",
            str(db_path),
            "--answers",
            str(oversized),
        ],
        stderr=err,
    )
    assert rc == 1
    assert "exceeds maximum size" in err.getvalue()
