"""Tests for deterministic pre-write AgentMemory admission filtering."""

from __future__ import annotations

from pathlib import Path

import pytest

from mnemocore.agent_memory import (
    AgentMemory,
    AgentMemoryError,
    MemoryKind,
    MemoryScope,
    MemoryStatus,
    ScopeError,
    ValidationError,
)
from mnemocore.agent_memory.admission import (
    AdmissionConfig,
    AdmissionDecision,
    AdmissionFilter,
    AdmissionResult,
    admit_or_skip,
    evaluate,
)


def _scope(user_id: str = "alice", agent_id: str = "assistant") -> MemoryScope:
    return MemoryScope(
        tenant_id="acme",
        user_id=user_id,
        agent_id=agent_id,
        project_id="mnemocore",
    )


class TestAdmissionConfig:
    def test_rejects_invalid_config_values(self) -> None:
        with pytest.raises(ValidationError, match="min_length"):
            AdmissionConfig(min_length=0)
        with pytest.raises(ValidationError, match="min_length"):
            AdmissionConfig(min_length=True)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="max_length"):
            AdmissionConfig(min_length=20, max_length=10)
        with pytest.raises(ValidationError, match="dedup_threshold"):
            AdmissionConfig(dedup_threshold=0.4)
        with pytest.raises(ValidationError, match="dedup_threshold"):
            AdmissionConfig(dedup_threshold=float("nan"))
        with pytest.raises(ValidationError, match="max_code_symbol_ratio"):
            AdmissionConfig(max_code_symbol_ratio=0.0)
        with pytest.raises(ValidationError, match="min_code_dump_lines"):
            AdmissionConfig(min_code_dump_lines=1)
        with pytest.raises(ValidationError, match="dedup_candidate_limit"):
            AdmissionConfig(dedup_candidate_limit=0)

    def test_invalid_config_errors_are_agent_memory_errors(self) -> None:
        # A single ``except AgentMemoryError`` must catch config validation
        # failures instead of leaking raw ValueError/TypeError.
        with pytest.raises(AgentMemoryError):
            AdmissionConfig(min_length=0)
        with pytest.raises(AgentMemoryError):
            AdmissionConfig(dedup_candidate_limit=0)


class TestSecretDetection:
    @pytest.mark.parametrize(
        "secret_text, expected_label, leaked_fragment",
        [
            (
                "AWS access key is " + "AKIA" + "IOSFODNN7EXAMPLE for prod deploy",
                "aws_access_key",
                "AKIA" + "IOSFODNN7EXAMPLE",
            ),
            (
                "Use OpenAI key "
                + "sk-proj-"
                + "abcdefghijklmnopqrstuvwxyz123456 for evals",
                "openai_api_key",
                "abcdefghijklmnopqrstuvwxyz123456",
            ),
            (
                "Anthropic token " + "sk-ant-" + "api03-abcdefghijklmnopqrstuvwxyz1234",
                "anthropic_api_key",
                "abcdefghijklmnopqrstuvwxyz1234",
            ),
            (
                "GitHub PAT " + "ghp_" + "1234567890abcdefghijklmnopqrstuvwx",
                "github_token",
                "ghp_" + "1234567890",
            ),
            (
                "Fine-grained token "
                + "github_pat_"
                + "11ABCDEF0123456789_abcdef0123456789",
                "github_token",
                "github_pat_" + "11ABCDEF",
            ),
            (
                "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc123",
                "bearer_token",
                "eyJhbGciOiJIUzI1Ni",
            ),
            (
                "-----BEGIN OPENSSH "
                + "PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjE=\n-----END OPENSSH "
                + "PRIVATE KEY-----",
                "private_key",
                "b3BlbnNzaC1rZXktdjE",
            ),
            (
                "Configured database password=SuperSecretPassword99! in staging",
                "generic_credential",
                "SuperSecretPassword99",
            ),
            (
                "Connect via postgres://admin:Sup3rS3cret!@db.internal:5432/prod",
                "uri_credential",
                "Sup3rS3cret!",
            ),
            (
                "Authorization: Basic dXNlcjpzZWNyZXRwYXNz",
                "authorization_header",
                "dXNlcjpzZWNyZXRwYXNz",
            ),
            (
                "Session eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
                "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
                "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
                "jwt_token",
                "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
            ),
            (
                "Concatenated key="
                + "AKIA"
                + "IOSFODNN7EXAMPLEprod and temp="
                + "ASIA"
                + "IOSFODNN7EXAMPLE",
                "aws_access_key",
                "AKIA" + "IOSFODNN7EXAMPLE",
            ),
            (
                "Slack bot "
                + "xoxb"
                + "-123456789012-1234567890123-AbCdEfGhIjKlMnOpQrStUvWx",
                "slack_token",
                "AbCdEfGhIjKlMnOpQrStUvWx",
            ),
            (
                "Stripe key " + "sk_live" + "_1234567890abcdef123456 for checkout",
                "stripe_api_key",
                "1234567890abcdef123456",
            ),
            (
                "Stripe restricted key " + "rk_live" + "_1234567890abcdef123456",
                "stripe_api_key",
                "1234567890abcdef123456",
            ),
            (
                "Google Maps " + "AIza" + "SyDummyKeyForTesting1234567890abcd",
                "google_api_key",
                "DummyKeyForTesting1234567890abcd",
            ),
            (
                "HuggingFace " + "hf" + "_AbCdEfGhIjKlMnOpQrStUvWxYz1234",
                "huggingface_token",
                "AbCdEfGhIjKlMnOpQrStUvWxYz1234",
            ),
            (
                "PyPI upload " + "pypi" + "-AgEIcHlwaS5vcmcCJDEyMzQ1Njc4OTA",
                "pypi_token",
                "AgEIcHlwaS5vcmcCJDEyMzQ1Njc4OTA",
            ),
            (
                "npm registry token " + "npm" + "_AbCdEfGhIjKlMnOpQrStUvWxYz1234567890",
                "npm_token",
                "AbCdEfGhIjKlMnOpQrStUvWxYz1234567890",
            ),
            (
                "Staging service password=Pass1234 configured",
                "generic_credential",
                "Pass1234",
            ),
        ],
    )
    def test_rejects_secrets_without_leaking_value(
        self,
        secret_text: str,
        expected_label: str,
        leaked_fragment: str,
    ) -> None:
        decision = evaluate(secret_text)
        assert not decision.admitted
        assert decision.reason == f"contains_secret:{expected_label}"
        assert decision.duplicate_of is None
        assert leaked_fragment not in decision.reason
        assert leaked_fragment not in repr(decision)

    def test_rejects_unicode_nfkc_and_zero_width_evasion(self) -> None:
        zero_width = "AWS \u200bAKIA\u200cIOSF\u200dODNN7\ufeffEXAMPLE\x00key"
        decision_zw = evaluate(zero_width)
        assert not decision_zw.admitted
        assert decision_zw.reason == "contains_secret:aws_access_key"
        assert "AKIA" not in decision_zw.reason

        fullwidth = (
            "Staging \uff50\uff41\uff53\uff53\uff57\uff4f\uff52\uff44\uff1dPass1234"
        )
        decision_fw = evaluate(fullwidth)
        assert not decision_fw.admitted
        assert decision_fw.reason == "contains_secret:generic_credential"

    def test_high_entropy_token_detection_and_url_uuid_exclusions(self) -> None:
        high_entropy = evaluate("Provisioned token aB9kL2mP8qR4tV6xZ1wY3nC5 for worker")
        assert not high_entropy.admitted
        assert high_entropy.reason == "high_entropy_token"
        assert "aB9kL2mP8qR4tV6xZ1wY3nC5" not in high_entropy.reason

        hex_entropy = evaluate("Hex secret 9f86d081884c7d659a2feaa0c55ad015 rotated")
        assert not hex_entropy.admitted
        assert hex_entropy.reason == "high_entropy_token"

        url_ok = evaluate(
            "Docs moved to https://api.example.com/v1/resource/aB9kL2mP8qR4tV6xZ1wY3nC5 yesterday."
        )
        assert url_ok.admitted is True

        uuid_ok = evaluate(
            "Correlation id 550e8400-e29b-41d4-a716-446655440000 recorded for incident."
        )
        assert uuid_ok.admitted is True

        snake_ok = evaluate(
            "Enable mnemocore_v3_deterministic_retrieval across local evaluations."
        )
        assert snake_ok.admitted is True

    def test_allows_security_guidance_without_literal_secret(self) -> None:
        decision = evaluate(
            "Rotate API keys every 90 days and never store passwords in plaintext."
        )
        assert decision == AdmissionDecision(admitted=True, reason="admitted")


class TestNoiseAndDumpFilters:
    @pytest.mark.parametrize(
        "text",
        ["", "   ", "\n\t  ", "abc", "short"],
    )
    def test_rejects_empty_and_too_short(self, text: str) -> None:
        decision = evaluate(text)
        assert not decision.admitted
        assert decision.reason == "empty_or_too_short"

    def test_rejects_exceeds_max_length(self) -> None:
        cfg = AdmissionConfig(max_length=100)
        decision = evaluate("A durable sentence repeated. " * 10, config=cfg)
        assert not decision.admitted
        assert decision.reason == "exceeds_max_length"

    @pytest.mark.parametrize(
        "text",
        [
            "ok",
            "Okay!",
            "Thanks!",
            "Thank you so much.",
            "LGTM",
            "Sounds good!",
            "Got it, thanks",
            "Hello there",
            "Good morning!",
            "No problem.",
        ],
    )
    def test_rejects_trivial_chitchat(self, text: str) -> None:
        decision = evaluate(text)
        assert not decision.admitted
        assert decision.reason == "chitchat"

    def test_rejects_python_stack_trace(self) -> None:
        trace = (
            "Traceback (most recent call last):\n"
            '  File "/app/service.py", line 42, in handle\n'
            "    return run_query(req)\n"
            '  File "/app/db.py", line 18, in run_query\n'
            "    raise ValueError('bad input')\n"
            "ValueError: bad input"
        )
        decision = evaluate(trace)
        assert not decision.admitted
        assert decision.reason == "stack_trace"

    def test_rejects_js_stack_trace(self) -> None:
        trace = (
            "TypeError: Cannot read properties of undefined\n"
            "    at renderPanel (src/ui/panel.js:112:15)\n"
            "    at dispatchEvent (src/ui/events.js:44:9)\n"
        )
        decision = evaluate(trace)
        assert not decision.admitted
        assert decision.reason == "stack_trace"

    def test_rejects_fenced_and_raw_code_dumps(self) -> None:
        fenced = (
            "```python\n"
            "import os\n"
            "import sys\n"
            "def compute(a, b):\n"
            "    if a > b:\n"
            "        return a - b\n"
            "    return b - a\n"
            "```"
        )
        assert evaluate(fenced).reason == "code_dump"

        raw_code = (
            "import json\n"
            "from pathlib import Path\n"
            "class Loader:\n"
            "    def read(self, p):\n"
            "        const x = [1, 2, 3];\n"
            "        return json.loads(Path(p).read_text());\n"
        )
        assert evaluate(raw_code).reason == "code_dump"

    @pytest.mark.parametrize(
        "durable_fact",
        [
            "User prefers concise bullet-point implementation summaries.",
            "PostgreSQL 16 is the primary production database for the billing service.",
            "Use `SyncAgentMemory` only in synchronous code; prefer `AgentMemory` inside asyncio loops.",
            "Launch date was moved from July 20 to July 27 after security review.",
            "Team deploys on Tuesdays and Thursdays before 15:00 UTC.",
        ],
    )
    def test_admits_valid_durable_facts(self, durable_fact: str) -> None:
        decision = evaluate(durable_fact)
        assert decision.admitted is True
        assert decision.reason == "admitted"
        assert decision.duplicate_of is None


class TestNearDuplicateDetection:
    def test_rejects_exact_and_near_duplicate_via_binary_hdv(self) -> None:
        existing = [
            ("mem-1", "User prefers dark mode across the editor and terminal."),
            ("mem-2", "Production releases run on Tuesdays at 14:00 UTC."),
        ]

        exact = evaluate(
            "  user prefers   dark mode across the editor and terminal.  ",
            existing_memories=existing,
        )
        assert not exact.admitted
        assert exact.reason == "near_duplicate"
        assert exact.duplicate_of == "mem-1"
        assert exact.similarity == 1.0

        near = evaluate(
            "User prefers dark mode across the editor and terminals.",
            existing_memories=existing,
        )
        assert not near.admitted
        assert near.reason == "near_duplicate"
        assert near.duplicate_of == "mem-1"
        assert near.similarity is not None
        assert near.similarity >= AdmissionConfig().dedup_threshold

        distinct = evaluate(
            "SQLite WAL mode is enabled for local agent memory storage.",
            existing_memories=existing,
        )
        assert distinct.admitted is True
        assert distinct.reason == "admitted"

    def test_dedup_can_be_disabled_via_config(self) -> None:
        existing = [("mem-1", "User prefers concise code reviews.")]
        decision = evaluate(
            "User prefers concise code reviews.",
            existing_memories=existing,
            config=AdmissionConfig(dedup_enabled=False),
        )
        assert decision.admitted is True


class TestAdmitOrSkipIntegration:
    async def test_admit_or_skip_persists_valid_and_skips_noise_and_duplicates(
        self, tmp_path: Path
    ) -> None:
        scope = _scope()
        db_path = tmp_path / "admission.db"

        async with await AgentMemory.open(db_path, scope=scope) as memory:
            # 1. Valid durable preference -> admitted and persisted
            res1 = await admit_or_skip(
                memory,
                scope,
                "User prefers dark mode across the editor and terminal.",
                kind=MemoryKind.PREFERENCE,
            )
            assert isinstance(res1, AdmissionResult)
            assert res1.admitted is True
            assert res1.decision.reason == "admitted"
            assert res1.record is not None
            assert res1.record.kind == MemoryKind.PREFERENCE

            # 2. Near-duplicate -> rejected without writing a second record
            res2 = await admit_or_skip(
                memory,
                scope,
                "User prefers dark mode across the editor and terminals.",
                kind=MemoryKind.PREFERENCE,
            )
            assert res2.admitted is False
            assert res2.decision.reason == "near_duplicate"
            assert res2.decision.duplicate_of == res1.record.id
            assert res2.record is None

            # 3. Secret -> rejected without touching storage
            res3 = await admit_or_skip(
                memory,
                scope,
                "AWS key " + "AKIA" + "IOSFODNN7EXAMPLE used by CI runner",
            )
            assert res3.admitted is False
            assert res3.decision.reason == "contains_secret:aws_access_key"
            assert res3.record is None

            # 4. Chitchat -> rejected
            res4 = await admit_or_skip(memory, scope, "Sounds good, thanks!")
            assert res4.admitted is False
            assert res4.decision.reason == "chitchat"
            assert res4.record is None

            # 5. Forgotten memory should not block re-admitting the same content
            await memory.forget(res1.record.id, reason="reset preference")
            res5 = await admit_or_skip(
                memory,
                scope,
                "User prefers dark mode across the editor and terminal.",
                kind=MemoryKind.PREFERENCE,
            )
            assert res5.admitted is True
            assert res5.record is not None
            assert res5.record.id != res1.record.id

            active = await memory.list(status=MemoryStatus.ACTIVE)
            assert [r.id for r in active] == [res5.record.id]

    async def test_admit_or_skip_enforces_exact_scope(self, tmp_path: Path) -> None:
        scope_a = _scope(user_id="alice")
        scope_b = _scope(user_id="bob")
        db_path = tmp_path / "scope.db"

        async with await AgentMemory.open(db_path, scope=scope_a) as memory:
            with pytest.raises(ScopeError, match="does not match"):
                await admit_or_skip(
                    memory,
                    scope_b,
                    "This should fail due to scope mismatch.",
                )

    async def test_admit_or_skip_rejects_both_filter_and_config(
        self, tmp_path: Path
    ) -> None:
        scope = _scope()
        async with await AgentMemory.open(tmp_path / "both.db", scope=scope) as memory:
            with pytest.raises(ValidationError, match="not both"):
                await admit_or_skip(
                    memory,
                    scope,
                    "A valid durable engineering fact about SQLite.",
                    admission_filter=AdmissionFilter(),
                    config=AdmissionConfig(),
                )

    def test_uri_credential_no_redos_on_256kb_input(self) -> None:
        import time

        flt = AdmissionFilter(AdmissionConfig(max_length=300_000))
        adversarial = "http://" + ("a:b:" * 64_000)
        start = time.perf_counter()
        decision = flt.evaluate_content(adversarial)
        elapsed = time.perf_counter() - start
        assert decision.admitted is True
        assert elapsed < 2.0

    @pytest.mark.parametrize(
        "split_secret",
        [
            "Token " + "sk-ant-" + "api03- A1b2C3d4 E5f6G7h8 I9j0K1l2M3",
            "PAT " + "ghp_" + " A1b2C3d4E5f6G7h8I9j0K1l2M3",
            "Fine PAT " + "github_pat_" + " 11ABCDEF 0123456789abcdef12",
            "AWS " + "AKIA" + " IOSFODNN 7EXAMPLE",
            "Slack " + "xoxb-" + " 12345678 901234 abcdef5678",
        ],
    )
    def test_whitespace_split_provider_secrets_rejected(
        self, split_secret: str
    ) -> None:
        flt = AdmissionFilter()
        decision = flt.evaluate_content(split_secret)
        assert decision.admitted is False
        assert decision.reason.startswith("contains_secret:")

    @pytest.mark.parametrize(
        "benign_text",
        [
            "Note: " + "ghp_" + " my personal access token naming note in docs",
            "Discussion of " + "AKIA" + " prefix format specification",
        ],
    )
    def test_whitespace_split_benign_english_not_false_positive(
        self, benign_text: str
    ) -> None:
        flt = AdmissionFilter()
        decision = flt.evaluate_content(benign_text)
        assert decision.admitted is True

    @pytest.mark.parametrize(
        "split_secret, expected_reason",
        [
            (
                "credential " + "hf_" + " abcdefghijklmnopqrstuvwxyz",
                "contains_secret:huggingface_token",
            ),
            (
                "token is " + "ghp_" + " abcdefghijklmnopqrstuvwx",
                "contains_secret:github_token",
            ),
            (
                "token is " + "ghp_" + " abcdefghijklmnopqrstuvwx for prod",
                "contains_secret:github_token",
            ),
        ],
    )
    def test_lowercase_whitespace_split_provider_secrets_rejected(
        self, split_secret: str, expected_reason: str
    ) -> None:
        decision = AdmissionFilter().evaluate_content(split_secret)
        assert decision.admitted is False
        assert decision.reason == expected_reason

    @pytest.mark.parametrize("chunk_size", [8, 16, 19, 20, 21])
    def test_split_provider_token_chunk_sizes_rejected(self, chunk_size: int) -> None:
        body = "abcdefghijklmnopqrstuvwxyz012345"[:24]
        chunked = " ".join(
            body[i : i + chunk_size] for i in range(0, len(body), chunk_size)
        )
        # Ensure all chunks have >= 2 chars when remainder is 1 char.
        parts = chunked.split()
        if len(parts) >= 2 and len(parts[-1]) < 2:
            parts[-2] += parts[-1]
            parts.pop()
            chunked = " ".join(parts)

        for prefix, expected in (
            ("ghp_", "contains_secret:github_token"),
            ("hf_", "contains_secret:huggingface_token"),
        ):
            decision = AdmissionFilter().evaluate_content(f"leaked {prefix} {chunked}")
            assert decision.admitted is False
            assert decision.reason == expected

    def test_passphrase_and_entropy_escape_hatches_rejected(self) -> None:
        flt = AdmissionFilter()

        for text in (
            "password=Correct Horse Battery Staple",
            "passphrase: 'correct horse battery staple'",
            "password = correct-horse-battery-staple",
        ):
            decision = flt.evaluate_content(text)
            assert decision.admitted is False
            assert decision.reason == "contains_secret:generic_credential"

        single_case_secret = flt.evaluate_content(
            "Rotated token xkmqzpwrvbnltjhgfdcsyauioeplmknj in prod"
        )
        assert single_case_secret.admitted is False
        assert single_case_secret.reason == "high_entropy_token"

        abusive_snake = flt.evaluate_content(
            "Leaked secret aB1cD2eF_gH3iJ4kL_mN5oP6qR_sT7uV8wX"
        )
        assert abusive_snake.admitted is False

        long_snake_secret = flt.evaluate_content(
            "Token ab12cd34ef56gh78ij90_kl12mn34op56qr78st90_uv12wx34yz56"
        )
        assert long_snake_secret.admitted is False
        assert long_snake_secret.reason == "high_entropy_token"

    def test_max_length_checked_before_secret_scan_fast_path(self) -> None:
        import time

        flt = AdmissionFilter(AdmissionConfig(max_length=100))
        oversized = ("http://example.com/" + "a:b:" * 40) * 10_000  # >1.7 MB
        start = time.perf_counter()
        decision = flt.evaluate_content(oversized)
        elapsed = time.perf_counter() - start
        assert decision.admitted is False
        assert decision.reason == "exceeds_max_length"
        assert elapsed < 0.05

    @pytest.mark.parametrize(
        "coding_agent_note",
        [
            "Reverted commit a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0 in main.",
            "Verified artifact sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.",
            "SHA-256 checksum e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 matched.",
            "Set MNEMOCORE_CACHE_TTL=3600 for local development.",
            "Configured LOG_OUTPUT_FORMAT=structured_json in staging.",
            "Embedded icon data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk",
            "Updated handler in src/mnemocore/api/routes/v3_memories.py yesterday.",
        ],
    )
    def test_coding_agent_artifacts_admitted_without_false_positive(
        self, coding_agent_note: str
    ) -> None:
        decision = AdmissionFilter().evaluate_content(coding_agent_note)
        assert (
            decision.admitted is True
        ), f"Unexpected rejection ({decision.reason}) for: {coding_agent_note}"

    def test_real_hex_and_config_secrets_still_rejected(self) -> None:
        flt = AdmissionFilter()
        for secret_note in (
            "Hex secret 9f86d081884c7d659a2feaa0c55ad015 rotated.",
            "Digest token 9f86d081884c7d659a2feaa0c55ad0159f86d081884c7d659a2feaa0c55ad015 leaked.",
            "API_TOKEN=aB9kL2mP8qR4tV6xZ1wY3nC5pQ7rS9tU",
        ):
            decision = flt.evaluate_content(secret_note)
            assert decision.admitted is False


class TestAdmissionErrorTaxonomy:
    """P2-4: admission entry points raise AgentMemoryError subclasses only."""

    def test_evaluate_content_rejects_non_string_with_validation_error(self) -> None:
        with pytest.raises(ValidationError, match="text must be a str"):
            AdmissionFilter().evaluate_content(123)  # type: ignore[arg-type]
        with pytest.raises(AgentMemoryError):
            evaluate(123)  # type: ignore[arg-type]

    def test_evaluate_dedup_rejects_bad_existing_items_with_validation_error(
        self,
    ) -> None:
        with pytest.raises(ValidationError, match="existing_memories items"):
            AdmissionFilter().evaluate_dedup("some text", [123])  # type: ignore[list-item]

    @pytest.mark.asyncio
    async def test_admit_or_skip_rejects_bad_argument_types_with_validation_error(
        self, tmp_path: Path
    ) -> None:
        scope = _scope()
        async with await AgentMemory.open(tmp_path / "types.db", scope=scope) as memory:
            with pytest.raises(ValidationError, match="memory must be an AgentMemory"):
                await admit_or_skip(
                    "not-a-memory",  # type: ignore[arg-type]
                    scope,
                    "Some durable engineering fact.",
                )
            with pytest.raises(ValidationError, match="scope must be a MemoryScope"):
                await admit_or_skip(
                    memory,
                    "not-a-scope",  # type: ignore[arg-type]
                    "Some durable engineering fact.",
                )
            with pytest.raises(AgentMemoryError):
                await admit_or_skip(
                    "not-a-memory",  # type: ignore[arg-type]
                    scope,
                    "Some durable engineering fact.",
                )
