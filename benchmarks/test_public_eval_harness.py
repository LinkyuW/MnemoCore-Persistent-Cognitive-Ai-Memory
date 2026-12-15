"""Offline tests for the LongMemEval / LoCoMo harnesses (no network, no optional deps)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

from benchmarks import _llm_eval, _public_eval, locomo_eval, longmemeval_eval
from benchmarks._llm_eval import (
    BudgetExceeded,
    BudgetGuard,
    LLMConfigError,
    LLMError,
    LLMResponse,
    MeteredLLM,
    MockLLM,
    OpenAICompatibleClient,
    Price,
    ResponseCache,
    UsageLedger,
)
from benchmarks._public_eval import DatasetFormatError

_REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = {
    "longmemeval": longmemeval_eval,
    "locomo": locomo_eval,
}
BENCHMARK_SPECS = {name: module.SPEC for name, module in BENCHMARKS.items()}
OFFLINE_MODES = ("lexical", "hybrid_fts5", "hybrid_fts5_extract")
TOP_LEVEL_KEYS = {
    "schema_version",
    "benchmark",
    "status",
    "config",
    "seed",
    "git",
    "environment",
    "dataset",
    "protocol",
    "aborted",
    "records",
    "summary",
}
RECORD_KEYS = {
    "instance_id",
    "question_id",
    "type",
    "question",
    "gold",
    "retrieved_ids",
    "packed_ids",
    "context_tokens",
    "answer",
    "verdict",
    "latency_ms",
}


def run_dry(
    module, tmp_path: Path, *extra: str, mode: str = "hybrid_fts5"
) -> tuple[int, dict | None]:
    out = tmp_path / "out"
    code = module.main(
        ["--dry-run", "--mode", mode, "--out", str(out), "--quiet", *extra]
    )
    files = sorted(out.glob("*.json")) if out.exists() else []
    report = json.loads(files[-1].read_text(encoding="utf-8")) if files else None
    return code, report


@pytest.fixture(scope="module")
def dry_reports(tmp_path_factory):
    """Run each (benchmark, mode) dry run at most once for the whole module (keeps tests fast)."""
    cache: dict[tuple[str, str], tuple[int, dict | None]] = {}

    def get(name: str, mode: str) -> tuple[int, dict | None]:
        key = (name, mode)
        if key not in cache:
            cache[key] = run_dry(
                BENCHMARKS[name], tmp_path_factory.mktemp(f"{name}-{mode}"), mode=mode
            )
        return cache[key]

    return get


@pytest.mark.parametrize("mode", OFFLINE_MODES)
@pytest.mark.parametrize("name", sorted(BENCHMARKS))
def test_dry_run_schema_and_per_type_accuracy(name, mode, dry_reports):
    code, report = dry_reports(name, mode)

    assert code == 0
    assert report is not None
    assert TOP_LEVEL_KEYS <= set(report)
    assert report["benchmark"] == name
    assert report["status"] == "complete"
    assert report["aborted"] is None
    assert report["seed"] == 0
    assert report["config"]["mode"] == mode
    assert report["config"]["dry_run"] is True
    assert report["config"]["llm"]["temperature"] == 0.0
    assert report["config"]["llm"]["seed"] == 0
    assert len(report["dataset"]["sha256"]) == 64
    assert report["protocol"]["judge_prompts_verified_against_official_repo"] is False
    assert "git" in report and "commit" in report["git"]

    records = report["records"]
    summary = report["summary"]
    assert records and summary["questions"] == len(records)
    for rec in records:
        assert RECORD_KEYS <= set(rec)
        assert set(rec["latency_ms"]) == {"retrieval", "answer", "judge", "end_to_end"}
        assert isinstance(rec["verdict"], bool)

    per_type = summary["per_type"]
    assert sum(block["n"] for block in per_type.values()) == len(records)
    for type_name, block in per_type.items():
        expected = [r["verdict"] for r in records if r["type"] == type_name]
        assert block["n"] == len(expected)
        assert block["correct"] == sum(expected)
        assert block["accuracy"] == pytest.approx(
            sum(expected) / len(expected), abs=1e-6
        )
    assert summary["accuracy_all_questions"] is not None
    assert summary["mean_context_tokens"] is not None
    for key in ("retrieval_latency_ms", "end_to_end_latency_ms"):
        assert summary[key]["p50"] <= summary[key]["p95"]
    llm = summary["llm"]
    assert llm["total_calls"] == sum(role["calls"] for role in llm["per_role"].values())
    assert llm["cost_is_estimate"] is True and llm["estimated_cost_usd"] == 0.0
    assert (llm["per_role"]["extract"]["calls"] > 0) == (mode == "hybrid_fts5_extract")
    assert (summary["ingest"]["derived_facts_written"] > 0) == (
        mode == "hybrid_fts5_extract"
    )
    if mode != "lexical":
        assert report["config"]["fts_backend_observed"] == "fts5"

    spec = BENCHMARK_SPECS[name]
    table = _public_eval.render_markdown(spec, report)
    assert (
        "| Method |" in table
        and "p50" in table
        and "p95" in table
        and "DRY RUN" in table
    )


def test_dry_run_covers_required_question_kinds(dry_reports):
    _, lme = dry_reports("longmemeval", "hybrid_fts5")
    types = {r["type"] for r in lme["records"]}
    assert {"temporal-reasoning", "multi-session", "knowledge-update"} <= types
    assert any(r["abstention"] for r in lme["records"])
    assert lme["summary"]["abstention"]["n"] >= 1

    _, loc = dry_reports("locomo", "hybrid_fts5")
    assert {"single-hop", "multi-hop", "open-domain", "temporal", "adversarial"} == {
        r["type"] for r in loc["records"]
    }
    summary = loc["summary"]
    # adversarial is reported on its own and excluded from the headline number
    assert "adversarial" in summary["headline"]["excluded_types"]
    assert (
        summary["headline"]["n"]
        == summary["questions"] - summary["per_type"]["adversarial"]["n"]
    )
    assert all(
        "f1" in r["scores"] for r in loc["records"] if r["type"] != "adversarial"
    )


def test_empty_context_makes_accuracy_differ_per_type(tmp_path):
    # A 1-token budget packs nothing: MockLLM must abstain, so answerable types score 0
    # while adversarial (abstention) scores 1. Proves verdicts feed per-type accuracy.
    code, report = run_dry(locomo_eval, tmp_path, "--token-budget", "1", mode="lexical")
    assert code == 0
    per_type = report["summary"]["per_type"]
    assert per_type["temporal"]["accuracy"] == 0.0
    assert per_type["single-hop"]["accuracy"] == 0.0
    assert per_type["adversarial"]["accuracy"] == 1.0
    assert report["summary"]["headline"]["accuracy"] == 0.0
    assert report["summary"]["accuracy_all_questions"] == pytest.approx(2 / 8)
    assert all(r["context_tokens"] == 0 for r in report["records"])


def test_type_filter_and_seeded_limit_are_deterministic(tmp_path):
    _, only = run_dry(
        locomo_eval, tmp_path / "t", "--types", "temporal", mode="lexical"
    )
    assert {r["type"] for r in only["records"]} == {"temporal"}

    _, first = run_dry(
        locomo_eval, tmp_path / "x", "--limit", "3", "--seed", "7", mode="lexical"
    )
    _, second = run_dry(
        locomo_eval, tmp_path / "y", "--limit", "3", "--seed", "7", mode="lexical"
    )
    ids = [r["question_id"] for r in first["records"]]
    assert len(ids) == 3
    assert ids == [r["question_id"] for r in second["records"]]


def test_budget_max_calls_aborts_cleanly_before_exceeding(tmp_path, capsys):
    code, report = run_dry(locomo_eval, tmp_path, "--max-calls", "3", mode="lexical")
    assert code == _public_eval.EXIT_BUDGET
    assert report["status"] == "aborted"
    assert report["aborted"]["kind"] == "budget"
    assert report["summary"]["llm"]["total_calls"] == 3
    assert report["summary"]["questions"] < 8
    printed = capsys.readouterr().out
    assert "| Method |" in printed and "p50" in printed and "p95" in printed


def test_data_and_dry_run_are_exclusive_and_loader_reads_real_file(tmp_path):
    raw = tmp_path / "locomo10.json"
    raw.write_text(json.dumps(locomo_eval.synthetic_raw_fixture()), encoding="utf-8")
    code = locomo_eval.main(
        ["--data", str(raw), "--out", str(tmp_path / "o"), "--quiet", "--dry-run"]
    )
    assert code == 2

    instances = locomo_eval.load_locomo(raw)
    assert [i.instance_id for i in instances] == ["fx-conv-1", "fx-conv-2"]
    assert _public_eval.sha256_file(raw) == hashlib.sha256(raw.read_bytes()).hexdigest()


def test_semantic_mode_exits_clearly_when_backend_missing(tmp_path, capsys):
    try:
        import fastembed  # noqa: F401
    except ImportError:
        pass
    else:  # pragma: no cover - only when the optional extra is installed
        pytest.skip("fastembed is installed")
    code = locomo_eval.main(
        [
            "--dry-run",
            "--mode",
            "hybrid_fts5_semantic",
            "--out",
            str(tmp_path),
            "--quiet",
        ]
    )
    assert code == 2
    assert "mnemocore[semantic]" in capsys.readouterr().err


def test_semantic_mode_wiring_with_injected_embedder(tmp_path, monkeypatch):
    from mnemocore.hybrid import CallableEmbedder

    def embed(text: str) -> list[float]:
        vec = [0.0] * 32
        for token in text.casefold().split():
            vec[hash(token) % 32] += 1.0
        return vec if any(vec) else [1.0] + [0.0] * 31

    monkeypatch.setattr(
        _public_eval,
        "build_embedder",
        lambda model: CallableEmbedder(embed, model_name="test-embedder"),
    )
    code, report = run_dry(locomo_eval, tmp_path, mode="hybrid_fts5_semantic")
    assert code == 0
    assert report["config"]["mode"] == "hybrid_fts5_semantic"
    assert report["config"]["semantic_weight"] == 0.5
    assert report["summary"]["questions"] == len(report["records"])


# ---------------------------------------------------------------------------
# Loader validation
# ---------------------------------------------------------------------------


def test_longmemeval_loader_rejects_bad_structures():
    with pytest.raises(DatasetFormatError, match="JSON list"):
        longmemeval_eval.parse_instances({"not": "a list"})
    with pytest.raises(DatasetFormatError, match="missing keys"):
        longmemeval_eval.parse_instances([{"question_id": "q1"}])
    raw = longmemeval_eval.synthetic_raw_fixture()
    raw[0]["haystack_dates"] = raw[0]["haystack_dates"][:-1]
    with pytest.raises(DatasetFormatError, match="differ in length"):
        longmemeval_eval.parse_instances(raw)
    raw = longmemeval_eval.synthetic_raw_fixture()
    raw[0]["question_type"] = "mystery"
    with pytest.raises(DatasetFormatError, match="unknown question_type"):
        longmemeval_eval.parse_instances(raw)
    raw = longmemeval_eval.synthetic_raw_fixture()
    raw[0]["haystack_dates"][0] = "yesterday-ish"
    with pytest.raises(DatasetFormatError, match="unrecognised date"):
        longmemeval_eval.parse_instances(raw)


def test_locomo_loader_rejects_bad_structures():
    with pytest.raises(DatasetFormatError, match="JSON list"):
        locomo_eval.parse_instances({})
    raw = locomo_eval.synthetic_raw_fixture()
    del raw[0]["conversation"]["session_1_date_time"]
    with pytest.raises(DatasetFormatError, match="session_1_date_time"):
        locomo_eval.parse_instances(raw)
    raw = locomo_eval.synthetic_raw_fixture()
    raw[0]["qa"][0]["category"] = 9
    with pytest.raises(DatasetFormatError, match="unknown category"):
        locomo_eval.parse_instances(raw)


def test_date_parsing_and_session_mapping():
    lme = longmemeval_eval.parse_date("2023/05/20 (Sat) 02:21", "t")
    assert (lme.year, lme.month, lme.day, lme.hour, lme.minute) == (2023, 5, 20, 2, 21)
    loc = locomo_eval.parse_date("1:56 pm on 8 May, 2023", "t")
    assert (loc.year, loc.month, loc.day, loc.hour, loc.minute) == (2023, 5, 8, 13, 56)
    instances = locomo_eval.fixture()
    question = instances[0].questions[2]
    assert question.evidence_session_ids == ("session_2",)


def test_cli_reports_clear_errors_for_missing_or_malformed_data(tmp_path, capsys):
    code = longmemeval_eval.main(
        [
            "--data",
            str(tmp_path / "nope.json"),
            "--out",
            str(tmp_path),
            "--answer-model",
            "m",
        ]
    )
    assert code == 2 and "error:" in capsys.readouterr().err

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    monkey_env = "MNEMO_TEST_KEY_PRESENT"
    import os

    os.environ[monkey_env] = "k"
    try:
        code = longmemeval_eval.main(
            [
                "--data",
                str(bad),
                "--out",
                str(tmp_path),
                "--answer-model",
                "m",
                "--api-key-env",
                monkey_env,
            ]
        )
    finally:
        del os.environ[monkey_env]
    assert code == 2 and "not valid JSON" in capsys.readouterr().err


def test_missing_key_and_missing_prices_are_clear_config_errors(tmp_path, capsys):
    code = locomo_eval.main(
        [
            "--data",
            "x.json",
            "--answer-model",
            "m",
            "--api-key-env",
            "MNEMO_TEST_NO_SUCH_KEY_VAR",
        ]
    )
    assert code == 2 and "MNEMO_TEST_NO_SUCH_KEY_VAR" in capsys.readouterr().err

    code = locomo_eval.main(
        ["--data", "x.json", "--answer-model", "m", "--max-usd", "1"]
    )
    assert code == 2 and "prices" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# LLM client, budget guard, cache
# ---------------------------------------------------------------------------


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError(
        "http://x", code, "err", headers, io.BytesIO(b'{"error":"boom"}')
    )  # type: ignore[arg-type]


def _ok(text: str = "hi", prompt: int = 11, completion: int = 3) -> _FakeHTTPResponse:
    return _FakeHTTPResponse(
        {
            "model": "m-1",
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
        }
    )


def _client(script: list, **kwargs) -> tuple[OpenAICompatibleClient, list, list]:
    calls: list = []
    sleeps: list[float] = []

    def opener(request, timeout):
        calls.append(request)
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    client = OpenAICompatibleClient(
        base_url="https://example.invalid/v1/",
        model="m",
        api_key="sk-secret-value",
        sleep=sleeps.append,
        opener=opener,
        seed=42,
        **kwargs,
    )
    return client, calls, sleeps


def test_client_retries_with_backoff_and_captures_usage():
    client, calls, sleeps = _client(
        [_http_error(429, "2"), urllib.error.URLError("down"), _ok("answer")]
    )
    response = client.complete("answer", "sys", "user", max_tokens=16)

    assert response.text == "answer"
    assert (response.prompt_tokens, response.completion_tokens) == (11, 3)
    assert response.usage_estimated is False
    assert len(calls) == 3 and len(sleeps) == 2
    assert sleeps[0] == 2.0  # honours Retry-After
    sent = json.loads(calls[-1].data)
    assert (
        sent["temperature"] == 0.0 and sent["seed"] == 42 and sent["max_tokens"] == 16
    )
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert calls[-1].full_url == "https://example.invalid/v1/chat/completions"
    assert calls[-1].get_header("Authorization") == "Bearer sk-secret-value"


def test_client_does_not_retry_client_errors_and_never_leaks_key():
    client, calls, _ = _client([_http_error(401)])
    with pytest.raises(LLMError, match="HTTP 401"):
        client.complete("answer", "", "q", max_tokens=8)
    assert len(calls) == 1
    assert "sk-secret-value" not in repr(client)
    assert "sk-secret-value" not in json.dumps(client.identity())


def test_client_gives_up_after_max_retries_and_can_omit_temperature():
    client, calls, sleeps = _client(
        [_http_error(503), _http_error(503), _http_error(503)],
        max_retries=2,
        send_temperature=False,
        token_param="max_completion_tokens",
    )
    with pytest.raises(LLMError, match="giving up after 3 attempts"):
        client.complete("judge", "", "q", max_tokens=8)
    assert len(calls) == 3 and len(sleeps) == 2
    body = json.loads(calls[0].data)
    assert "temperature" not in body and body["max_completion_tokens"] == 8


def test_client_estimates_usage_when_provider_omits_it():
    payload = {"choices": [{"message": {"content": "abcd" * 10}}]}
    client, _, _ = _client([_FakeHTTPResponse(payload)])
    response = client.complete("answer", "", "hello world", max_tokens=8)
    assert response.usage_estimated is True and response.prompt_tokens >= 1


def test_budget_guard_blocks_before_a_call_could_exceed_max_usd():
    class Backend:
        model = "b"
        calls = 0

        def identity(self):
            return {"kind": "test"}

        def complete(self, role, system, user, *, max_tokens, meta=None):
            Backend.calls += 1
            return LLMResponse("ok", 1000, 100, 0.01, "b")

    guard = BudgetGuard(max_usd=0.01)
    metered = MeteredLLM(
        role="answer",
        backend=Backend(),
        price=Price(
            10.0, 30.0
        ),  # worst case for max_tokens=1000: 0.03 USD for output alone
        guard=guard,
        ledger=UsageLedger(),
        max_tokens=1000,
    )
    with pytest.raises(BudgetExceeded, match="max-usd"):
        metered.complete("", "hello")
    assert Backend.calls == 0 and guard.calls == 0 and guard.usd == 0.0


def _fake_chat_server(monkeypatch):
    """Patch urllib so the real client code path runs end to end without a network."""
    seen: list[dict] = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data)
        user = body["messages"][-1]["content"]
        seen.append(body)
        if "Generated answer:" in user:
            text = '{"label": "CORRECT"}'
        elif "Session date:" in user:
            text = "Maya: I adopted a puppy named Biscuit today."
        else:
            text = "No information available"
        return _ok(text, prompt=100, completion=10)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return seen


def test_real_client_path_end_to_end_with_prices_and_budget(tmp_path, monkeypatch):
    seen = _fake_chat_server(monkeypatch)
    monkeypatch.setenv("MNEMO_TEST_API_KEY", "sk-test-not-real")
    raw = tmp_path / "locomo10.json"
    raw.write_text(json.dumps(locomo_eval.synthetic_raw_fixture()), encoding="utf-8")
    base = [
        "--data", str(raw), "--mode", "lexical", "--quiet",
        "--answer-model", "test-model", "--api-key-env", "MNEMO_TEST_API_KEY",
        "--answer-price-in", "1.0", "--answer-price-out", "2.0",
    ]  # fmt: skip

    code = locomo_eval.main([*base, "--out", str(tmp_path / "full")])
    report = json.loads(
        next((tmp_path / "full").glob("*.json")).read_text(encoding="utf-8")
    )
    assert code == 0 and report["status"] == "complete"
    assert (
        report["dataset"]["path"] == str(raw) and len(report["dataset"]["sha256"]) == 64
    )
    assert report["config"]["dry_run"] is False
    assert report["config"]["llm"]["api_key_env"] == "MNEMO_TEST_API_KEY"
    assert "sk-test-not-real" not in json.dumps(report)
    llm = report["summary"]["llm"]
    assert llm["total_calls"] == 16 and len(seen) == 16  # 8 answers + 8 judgements
    assert llm["estimated_cost_usd"] == pytest.approx(16 * (100 * 1.0 + 10 * 2.0) / 1e6)
    assert all(body["temperature"] == 0.0 and body["seed"] == 0 for body in seen)

    seen.clear()
    code = locomo_eval.main(
        [*base, "--out", str(tmp_path / "capped"), "--max-usd", "0.0012"]
    )
    capped = json.loads(
        next((tmp_path / "capped").glob("*.json")).read_text(encoding="utf-8")
    )
    assert code == _public_eval.EXIT_BUDGET and capped["aborted"]["kind"] == "budget"
    assert 0 < capped["summary"]["llm"]["total_calls"] < 16
    assert capped["summary"]["llm"]["estimated_cost_usd"] <= 0.0012


def test_budget_guard_counts_spend_and_calls():
    guard = BudgetGuard(max_usd=1.0, max_calls=2)
    guard.reserve(0.1)
    guard.commit(0.4)
    guard.reserve(0.1)
    guard.commit(0.4)
    with pytest.raises(BudgetExceeded, match="max-calls"):
        guard.reserve(0.0)
    with pytest.raises(LLMConfigError):
        BudgetGuard(max_usd=-1.0)


def test_response_cache_replays_original_latency_and_costs_nothing(tmp_path):
    ledger = UsageLedger()
    guard = BudgetGuard(max_calls=1)
    backend = MockLLM()
    metered = MeteredLLM(
        role="answer",
        backend=backend,
        price=Price(),
        guard=guard,
        ledger=ledger,
        max_tokens=16,
        cache=ResponseCache(tmp_path / "cache"),
    )
    meta = {
        "question": "Where do I live?",
        "context": "[d] user: I live in Berlin and work.",
    }
    first = metered.complete("s", "u", meta=meta)
    second = metered.complete(
        "s", "u", meta=meta
    )  # would exceed --max-calls 1 if billed
    assert first.cached is False and second.cached is True
    assert second.text == first.text
    assert ledger.roles["answer"].calls == 1 and ledger.roles["answer"].cache_hits == 1


def test_mock_llm_is_deterministic_and_abstains_without_support():
    mock = MockLLM()
    context = (
        "[d1] user: I adopted a greyhound named Biscuit.\n\n[d2] user: I like pasta."
    )
    meta = {"question": "Which greyhound did I adopt?", "context": context}
    one = mock.complete("answer", "", "", max_tokens=8, meta=meta)
    two = mock.complete("answer", "", "", max_tokens=8, meta=meta)
    assert one.text == two.text and "Biscuit" in one.text
    none = mock.complete(
        "answer",
        "",
        "",
        max_tokens=8,
        meta={"question": "Tell me about quasars", "context": context},
    )
    assert _llm_eval.is_abstention(none.text)
    verdict = mock.complete(
        "judge", "", "", max_tokens=8, meta={"gold": "Biscuit", "response": one.text}
    )
    assert verdict.text == "yes"
    with pytest.raises(ValueError):
        mock.complete("answer", "", "", max_tokens=8)


# ---------------------------------------------------------------------------
# Prompts and scoring helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("qtype", longmemeval_eval.QUESTION_TYPES)
def test_longmemeval_judge_prompt_per_type_and_abstention(qtype):
    question = longmemeval_eval.Question("q1", qtype, "Q?", "GOLD", abstention=False)
    prompt = longmemeval_eval.build_judge_prompt(question, "RESP")
    assert (
        "Q?" in prompt
        and "GOLD" in prompt
        and "RESP" in prompt
        and "yes or no" in prompt
    )
    assert ("off-by-one" in prompt) == (qtype == "temporal-reasoning")
    assert ("updated answer" in prompt) == (qtype == "knowledge-update")
    assert ("Rubric" in prompt) == (qtype == "single-session-preference")
    abstain = longmemeval_eval.Question("q1_abs", qtype, "Q?", "WHY", abstention=True)
    assert "unanswerable" in longmemeval_eval.build_judge_prompt(abstain, "RESP")


def test_locomo_label_parsing_and_scoring():
    assert locomo_eval.parse_label('{"label": "CORRECT"}') is True
    assert locomo_eval.parse_label('Reasoning. {"label": "WRONG"}') is False
    assert locomo_eval.parse_label("It is CORRECT") is True
    assert locomo_eval.parse_label("CORRECT and also WRONG") is None
    assert locomo_eval.token_f1("the Lisbon trip", "Lisbon") == pytest.approx(2 / 3)
    assert locomo_eval.multi_hop_f1("cello, marathon", "cello, marathon") == 1.0
    assert locomo_eval.adversarial_rule("Not mentioned in the conversation") == 1.0
    assert locomo_eval.adversarial_rule("She adopted a dog") == 0.0


def test_percentiles_use_nearest_rank():
    assert _public_eval.nearest_rank(list(range(1, 101)), 0.95) == 95
    assert _public_eval.latency_stats([])["p50"] is None


# ---------------------------------------------------------------------------
# Hygiene
# ---------------------------------------------------------------------------


def test_modules_import_without_optional_dependencies():
    code = (
        "import sys; sys.path[:0] = [r'%s', r'%s']; "
        "import benchmarks.longmemeval_eval, benchmarks.locomo_eval; "
        "assert 'fastembed' not in sys.modules, 'fastembed imported at import time'"
    ) % (str(_REPO_ROOT), str(_REPO_ROOT / "src"))
    subprocess.run([sys.executable, "-I", "-c", code], check=True, timeout=60)


def test_new_files_contain_no_em_dash():
    names = [
        "_llm_eval.py",
        "_public_eval.py",
        "longmemeval_eval.py",
        "locomo_eval.py",
        "test_public_eval_harness.py",
        "README.md",
    ]
    for name in names:
        text = (_REPO_ROOT / "benchmarks" / name).read_text(encoding="utf-8")
        assert chr(0x2014) not in text, name


def test_build_llm_stack_in_dry_run_never_reads_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    parser = argparse.ArgumentParser()
    _llm_eval.add_llm_arguments(parser)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args([])
    stack = _llm_eval.build_llm_stack(args, dry_run=True)
    assert stack.config["api_key_env"] is None
    assert stack.answer.backend.model == "mock-deterministic-v1"
