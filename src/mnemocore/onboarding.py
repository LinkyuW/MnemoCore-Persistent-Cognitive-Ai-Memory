"""Guided, idempotent onboarding for one exact MnemoCore scope.

Onboarding is the first thing an AI assistant does in a new project: it asks a
small number of questions, turns the answers into *pinned core blocks* (always
in context) plus optional seed facts, and verifies the store afterwards.

Design rules:

- **Plan first.** :func:`plan_onboarding` is offline and read-only; it returns the
  exact steps, what would be skipped because it is already true, and warnings.
- **Idempotent.** Re-running onboarding after the blocks match produces no
  writes; every no-op is reported as *skipped* with a reason.
- **Secret-free by construction.** Every free-text answer and rendered block
  passes the existing admission secret scanner before it can become a step;
  credentials are refused.
- **Bounded.** Item counts, lengths, and rendered block sizes are capped so a
  block can never exceed its ``char_limit`` or dominate the context window.
- **No hidden scope.** The scope always comes from the caller (CLI flags or the
  client), never from the answers file.

Applying is done through two injected callables, so this module stays free of
storage imports and is trivially testable:

    receipt = apply_onboarding(
        plan,
        upsert_block=lambda label, value, **kw: memory.upsert_block(
            label, value, caller_agent_id=scope.agent_id, **kw
        ),
        remember=lambda text: memory.remember(text, kind=MemoryKind.FACT),
    )
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from mnemocore.agent_memory.admission import AdmissionConfig, AdmissionFilter

ONBOARDING_SCHEMA_VERSION = 1
MAX_LIST_ITEMS = 24
MAX_ITEM_CHARS = 300
MAX_PROJECT_NAME_CHARS = 120
MAX_SEED_FACTS = 12

KNOWN_KEYS = frozenset(
    {
        "schema_version",
        "project_name",
        "stack",
        "conventions",
        "preferences",
        "seed_facts",
        "read_only_blocks",
    }
)

BLOCK_SPECS: Mapping[str, tuple[str, int]] = MappingProxyType(
    {
        "project-profile": (
            "Project name and stack, so every session starts oriented.",
            1200,
        ),
        "engineering-conventions": (
            "Conventions the assistant must follow in this repository.",
            2000,
        ),
        "assistant-preferences": (
            "Tone, language and interaction preferences for this scope.",
            1200,
        ),
    }
)

_WHITESPACE_RE = re.compile(r"\s+")


class OnboardingError(ValueError):
    """Raised when onboarding answers or a plan violate their contract."""


def _reject_control_or_format(text: str, *, field_name: str) -> None:
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            raise OnboardingError(
                f"{field_name} must not contain invisible Unicode format characters"
            )
        if cat == "Cc" and ch not in ("\n", "\r", "\t"):
            raise OnboardingError(f"{field_name} must not contain control characters")


def _normalize(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _normalize_block_lines(text: str) -> str:
    return "\n".join(line.strip() for line in text.strip().splitlines())


def _secret_filter() -> AdmissionFilter:
    # Only the secret scan is relevant here: onboarding text is short and
    # declarative, so chitchat / stack-trace / code-dump heuristics would only
    # create false positives.
    return AdmissionFilter(
        AdmissionConfig(
            min_length=1,
            reject_chitchat=False,
            reject_stack_traces=False,
            reject_code_dumps=False,
            reject_secrets=True,
        )
    )


def _scan_text_for_secrets(scanner: AdmissionFilter, *, path: str, text: str) -> None:
    decision = scanner.evaluate_content(text)
    if not decision.admitted:
        raise OnboardingError(
            f"{path} was rejected by the secret scanner ({decision.reason}); "
            "never store credentials in memory"
        )


@dataclass(frozen=True, slots=True)
class OnboardingAnswers:
    """What an assistant collects before it writes anything."""

    project_name: str
    stack: tuple[str, ...] = ()
    conventions: tuple[str, ...] = ()
    preferences: tuple[str, ...] = ()
    seed_facts: tuple[str, ...] = ()
    read_only_blocks: bool = False
    schema_version: int = ONBOARDING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.project_name, str):
            raise OnboardingError("project_name must be a string")
        _reject_control_or_format(self.project_name, field_name="project_name")
        name = _normalize(self.project_name)
        if not name:
            raise OnboardingError("project_name must not be blank")
        if len(name) > MAX_PROJECT_NAME_CHARS:
            raise OnboardingError(
                f"project_name must be at most {MAX_PROJECT_NAME_CHARS} characters"
            )
        object.__setattr__(self, "project_name", name)

        for field_name, limit, maximum_items in (
            ("stack", MAX_ITEM_CHARS, MAX_LIST_ITEMS),
            ("conventions", MAX_ITEM_CHARS, MAX_LIST_ITEMS),
            ("preferences", MAX_ITEM_CHARS, MAX_LIST_ITEMS),
            ("seed_facts", MAX_ITEM_CHARS, MAX_SEED_FACTS),
        ):
            value = getattr(self, field_name)
            if not isinstance(value, tuple):
                raise OnboardingError(f"{field_name} must be a tuple of strings")
            if len(value) > maximum_items:
                raise OnboardingError(
                    f"{field_name} accepts at most {maximum_items} items"
                )
            normalized: list[str] = []
            for index, item in enumerate(value):
                if not isinstance(item, str):
                    raise OnboardingError(f"{field_name} items must be strings")
                _reject_control_or_format(item, field_name=f"{field_name}[{index}]")
                clean = _normalize(item)
                if not clean:
                    raise OnboardingError(f"{field_name} items must not be blank")
                if len(clean) > limit:
                    raise OnboardingError(
                        f"{field_name} items must be at most {limit} characters"
                    )
                normalized.append(clean)
            object.__setattr__(self, field_name, tuple(normalized))

        if not isinstance(self.read_only_blocks, bool):
            raise OnboardingError("read_only_blocks must be a bool")
        if (
            not isinstance(self.schema_version, int)
            or isinstance(self.schema_version, bool)
            or self.schema_version != ONBOARDING_SCHEMA_VERSION
        ):
            raise OnboardingError(f"schema_version must be {ONBOARDING_SCHEMA_VERSION}")
        self._validate_rendered_blocks_and_secrets()

    def _validate_rendered_blocks_and_secrets(self) -> None:
        scanner = _secret_filter()
        candidates: list[tuple[str, str]] = [("project_name", self.project_name)]
        for field_name in ("stack", "conventions", "preferences", "seed_facts"):
            for index, item in enumerate(getattr(self, field_name)):
                candidates.append((f"{field_name}[{index}]", item))
        for path, text in candidates:
            _scan_text_for_secrets(scanner, path=path, text=text)

        for label, rendered in render_block_values(self).items():
            _desc, char_limit = BLOCK_SPECS[label]
            if len(rendered) > char_limit:
                raise OnboardingError(
                    f"rendered block {label!r} length ({len(rendered)}) exceeds "
                    f"char_limit ({char_limit}); condense items before applying"
                )
            _scan_text_for_secrets(scanner, path=f"block:{label}", text=rendered)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> OnboardingAnswers:
        """Strictly parse an answers document (unknown keys and non-strings refused)."""
        if not isinstance(payload, Mapping):
            raise OnboardingError("answers must be a JSON object")
        unknown = sorted(set(payload) - KNOWN_KEYS)
        if unknown:
            raise OnboardingError(f"unknown answers keys: {', '.join(unknown)}")
        if "project_name" not in payload:
            raise OnboardingError("answers must include project_name")
        project_name = payload["project_name"]
        if not isinstance(project_name, str):
            raise OnboardingError("project_name must be a string")

        def _tuple_of(name: str) -> tuple[str, ...]:
            raw = payload.get(name, [])
            if not isinstance(raw, (list, tuple)):
                raise OnboardingError(f"{name} must be a list of strings")
            items: list[str] = []
            for item in raw:
                if not isinstance(item, str):
                    raise OnboardingError(f"{name} items must be strings")
                items.append(item)
            return tuple(items)

        read_only = payload.get("read_only_blocks", False)
        if not isinstance(read_only, bool):
            raise OnboardingError("read_only_blocks must be a bool")
        schema_version = payload.get("schema_version", ONBOARDING_SCHEMA_VERSION)
        if not isinstance(schema_version, int) or isinstance(schema_version, bool):
            raise OnboardingError("schema_version must be an integer")
        return cls(
            project_name=project_name,
            stack=_tuple_of("stack"),
            conventions=_tuple_of("conventions"),
            preferences=_tuple_of("preferences"),
            seed_facts=_tuple_of("seed_facts"),
            read_only_blocks=read_only,
            schema_version=schema_version,
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_name": self.project_name,
            "stack": list(self.stack),
            "conventions": list(self.conventions),
            "preferences": list(self.preferences),
            "seed_facts": list(self.seed_facts),
            "read_only_blocks": self.read_only_blocks,
        }


def render_block_values(answers: OnboardingAnswers) -> dict[str, str]:
    """Render the deterministic block bodies for *answers* (empty lists skip)."""
    values: dict[str, str] = {}
    profile_lines = [f"Project: {answers.project_name}"]
    if answers.stack:
        profile_lines.append("Stack:")
        profile_lines.extend(f"- {item}" for item in answers.stack)
    values["project-profile"] = "\n".join(profile_lines)
    if answers.conventions:
        values["engineering-conventions"] = "\n".join(
            f"- {item}" for item in answers.conventions
        )
    if answers.preferences:
        values["assistant-preferences"] = "\n".join(
            f"- {item}" for item in answers.preferences
        )
    return values


@dataclass(frozen=True, slots=True)
class OnboardingStep:
    """One planned write action (``set_block`` or ``remember``)."""

    action: Literal["set_block", "remember"]
    target: str
    payload: Mapping[str, Any]
    reason: str

    def __post_init__(self) -> None:
        if self.action not in ("set_block", "remember"):
            raise OnboardingError(f"unknown onboarding action {self.action!r}")
        if not isinstance(self.target, str) or not self.target.strip():
            raise OnboardingError("step target must be a non-empty string")
        if not isinstance(self.payload, Mapping):
            raise OnboardingError("step payload must be a mapping")
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "target": self.target,
            "payload": dict(self.payload),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class OnboardingPlan:
    """Offline plan produced by :func:`plan_onboarding`."""

    steps: tuple[OnboardingStep, ...]
    skipped: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]
    schema_version: int = ONBOARDING_SCHEMA_VERSION

    @property
    def writes(self) -> int:
        return len(self.steps)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "writes": self.writes,
            "steps": [step.as_dict() for step in self.steps],
            "skipped": [
                {"target": target, "reason": reason} for target, reason in self.skipped
            ],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class OnboardingReceipt:
    """Outcome of :func:`apply_onboarding`."""

    applied: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "applied": list(self.applied),
            "applied_count": len(self.applied),
            "skipped": [
                {"target": target, "reason": reason} for target, reason in self.skipped
            ],
        }


@dataclass(frozen=True, slots=True)
class _ExistingBlockInfo:
    normalized_lines: str
    read_only: bool
    owner_agent_id: str | None


def _existing_block_info(
    existing_blocks: Iterable[Any],
) -> dict[str, _ExistingBlockInfo]:
    info: dict[str, _ExistingBlockInfo] = {}
    for block in existing_blocks:
        if isinstance(block, Mapping):
            label = block.get("label")
            value = block.get("value")
            read_only = bool(block.get("read_only", False))
            owner = block.get("owner_agent_id")
        else:
            label = getattr(block, "label", None)
            value = getattr(block, "value", None)
            read_only = bool(getattr(block, "read_only", False))
            owner = getattr(block, "owner_agent_id", None)
        if isinstance(label, str) and isinstance(value, str):
            info[label] = _ExistingBlockInfo(
                normalized_lines=_normalize_block_lines(value),
                read_only=read_only,
                owner_agent_id=owner if isinstance(owner, str) else None,
            )
    return info


def plan_onboarding(
    answers: OnboardingAnswers,
    *,
    existing_blocks: Iterable[Any] = (),
    existing_contents: Iterable[str] = (),
    quarantined_contents: Iterable[str] = (),
    caller_agent_id: str | None = None,
) -> OnboardingPlan:
    """Build the idempotent onboarding plan for *answers*.

    ``existing_blocks`` accepts ``MemoryBlock`` instances or mappings with
    ``label``/``value`` (and optional ``read_only``/``owner_agent_id``);
    ``existing_contents`` skips seed facts already remembered;
    ``quarantined_contents`` skips and warns on seed facts previously
    quarantined so onboarding never resurrects them.
    """
    if not isinstance(answers, OnboardingAnswers):
        raise OnboardingError("answers must be OnboardingAnswers")

    current_blocks = _existing_block_info(existing_blocks)
    existing_normalized = {_normalize(text).casefold() for text in existing_contents}
    quarantined_normalized = {
        _normalize(text).casefold() for text in quarantined_contents
    }
    block_values = render_block_values(answers)
    steps: list[OnboardingStep] = []
    skipped: list[tuple[str, str]] = []
    warnings: list[str] = []

    for label, value in block_values.items():
        description, char_limit = BLOCK_SPECS[label]
        if len(value) > char_limit:
            raise OnboardingError(
                f"rendered block {label!r} length ({len(value)}) exceeds "
                f"char_limit ({char_limit})"
            )
        existing = current_blocks.get(label)
        target_lines = _normalize_block_lines(value)

        if existing is not None:
            same_content = existing.normalized_lines == target_lines
            # Already locked read_only: cannot be modified through upsert_block.
            if existing.read_only:
                if same_content and answers.read_only_blocks:
                    skipped.append((label, "unchanged"))
                elif same_content:
                    skipped.append((label, "read_only"))
                    warnings.append(
                        f"block {label!r} is read_only and already matches; "
                        "leaving it read_only"
                    )
                else:
                    skipped.append((label, "read_only"))
                    warnings.append(
                        f"block {label!r} is read_only with different content; "
                        "skipped to avoid failing mid-apply"
                    )
                continue

            # Owned by a different agent: upsert_block would fail with conflict.
            if (
                existing.owner_agent_id is not None
                and caller_agent_id != existing.owner_agent_id
            ):
                skipped.append((label, "owned by another agent"))
                warnings.append(
                    f"block {label!r} is owned by agent {existing.owner_agent_id!r}; "
                    "skipped to avoid failing mid-apply"
                )
                continue

            if same_content and not (
                answers.read_only_blocks and not existing.read_only
            ):
                skipped.append((label, "unchanged"))
                continue

            reason = (
                "locking block read_only"
                if same_content and answers.read_only_blocks
                else "block content differs"
            )
            if not same_content:
                warnings.append(
                    f"block {label!r} exists with different content; onboarding "
                    "will overwrite it"
                )
        else:
            reason = "block is missing"

        steps.append(
            OnboardingStep(
                action="set_block",
                target=label,
                payload={
                    "value": value,
                    "description": description,
                    "char_limit": char_limit,
                    "read_only": answers.read_only_blocks,
                },
                reason=reason,
            )
        )

    seen: set[str] = set()
    for index, fact in enumerate(answers.seed_facts):
        normalized = _normalize(fact)
        key = normalized.casefold()
        if key in seen:
            skipped.append((f"seed_facts[{index}]", "duplicate within answers"))
            continue
        seen.add(key)
        if key in quarantined_normalized:
            skipped.append((f"seed_facts[{index}]", "previously quarantined"))
            warnings.append(
                f"seed_facts[{index}] matches a quarantined memory and was skipped "
                "to avoid resurrecting quarantined content"
            )
            continue
        if key in existing_normalized:
            skipped.append((f"seed_facts[{index}]", "already remembered"))
            continue
        steps.append(
            OnboardingStep(
                action="remember",
                target=f"seed_facts[{index}]",
                payload={"content": normalized},
                reason="seed fact is new",
            )
        )

    return OnboardingPlan(
        steps=tuple(steps),
        skipped=tuple(skipped),
        warnings=tuple(warnings),
    )


def apply_onboarding(
    plan: OnboardingPlan,
    *,
    upsert_block: Callable[..., Any],
    remember: Callable[[str], Any],
) -> OnboardingReceipt:
    """Execute *plan* through the injected writers after re-validating every step.

    ``upsert_block`` is called as
    ``upsert_block(label, value, description=..., char_limit=..., read_only=...)``;
    ``remember`` receives the seed-fact text. Steps are validated up front
    against ``BLOCK_SPECS``, ``char_limit``, control characters, and the secret
    scanner before any write runs.
    """
    if not isinstance(plan, OnboardingPlan):
        raise OnboardingError("plan must be an OnboardingPlan")
    if not callable(upsert_block) or not callable(remember):
        raise OnboardingError("upsert_block and remember must be callable")

    scanner = _secret_filter()
    validated_steps: list[tuple[str, str, dict[str, Any]]] = []
    for step in plan.steps:
        if not isinstance(step, OnboardingStep):
            raise OnboardingError("plan steps must be OnboardingStep instances")
        if step.action == "set_block":
            if step.target not in BLOCK_SPECS:
                raise OnboardingError(
                    f"disallowed onboarding block target {step.target!r}"
                )
            expected_desc, max_limit = BLOCK_SPECS[step.target]
            raw_val = step.payload.get("value")
            if not isinstance(raw_val, str) or not raw_val.strip():
                raise OnboardingError(
                    f"set_block {step.target!r} requires a non-empty string value"
                )
            _reject_control_or_format(raw_val, field_name=f"block:{step.target}")
            raw_limit = step.payload.get("char_limit", max_limit)
            if (
                not isinstance(raw_limit, int)
                or isinstance(raw_limit, bool)
                or raw_limit < 1
                or raw_limit > max_limit
            ):
                raise OnboardingError(
                    f"set_block {step.target!r} char_limit must be in 1..{max_limit}"
                )
            if len(raw_val) > raw_limit:
                raise OnboardingError(
                    f"set_block {step.target!r} length ({len(raw_val)}) exceeds "
                    f"char_limit ({raw_limit})"
                )
            raw_ro = step.payload.get("read_only", False)
            if not isinstance(raw_ro, bool):
                raise OnboardingError(
                    f"set_block {step.target!r} read_only must be a bool"
                )
            raw_desc = step.payload.get("description", expected_desc)
            if not isinstance(raw_desc, str):
                raise OnboardingError(
                    f"set_block {step.target!r} description must be a string"
                )
            _scan_text_for_secrets(scanner, path=f"block:{step.target}", text=raw_val)
            validated_steps.append(
                (
                    "set_block",
                    step.target,
                    {
                        "value": raw_val,
                        "description": raw_desc,
                        "char_limit": raw_limit,
                        "read_only": raw_ro,
                    },
                )
            )
        elif step.action == "remember":
            raw_content = step.payload.get("content")
            if not isinstance(raw_content, str) or not raw_content.strip():
                raise OnboardingError(
                    f"remember {step.target!r} requires non-empty string content"
                )
            _reject_control_or_format(raw_content, field_name=step.target)
            if len(raw_content) > MAX_ITEM_CHARS:
                raise OnboardingError(
                    f"remember {step.target!r} exceeds {MAX_ITEM_CHARS} characters"
                )
            _scan_text_for_secrets(scanner, path=step.target, text=raw_content)
            validated_steps.append(("remember", step.target, {"content": raw_content}))
        else:  # pragma: no cover - guarded by __post_init__
            raise OnboardingError(f"unknown onboarding action {step.action!r}")

    applied: list[str] = []
    for action, target, kwargs in validated_steps:
        if action == "set_block":
            upsert_block(
                target,
                kwargs["value"],
                description=kwargs["description"],
                char_limit=kwargs["char_limit"],
                read_only=kwargs["read_only"],
            )
        else:
            remember(kwargs["content"])
        applied.append(target)
    return OnboardingReceipt(applied=tuple(applied), skipped=plan.skipped)


__all__ = [
    "BLOCK_SPECS",
    "KNOWN_KEYS",
    "MAX_ITEM_CHARS",
    "MAX_LIST_ITEMS",
    "MAX_PROJECT_NAME_CHARS",
    "MAX_SEED_FACTS",
    "ONBOARDING_SCHEMA_VERSION",
    "OnboardingAnswers",
    "OnboardingError",
    "OnboardingPlan",
    "OnboardingReceipt",
    "OnboardingStep",
    "apply_onboarding",
    "plan_onboarding",
    "render_block_values",
]
