"""Shared, zero-dependency LLM plumbing for the public-benchmark harnesses.

Used by ``longmemeval_eval.py`` and ``locomo_eval.py``. Nothing here imports a
third-party package and nothing touches the network at import time.

Contents
--------
* :class:`OpenAICompatibleClient` - a tiny ``/chat/completions`` client over
  ``urllib`` (base URL, model, API key read from an environment variable whose
  *name* is passed by flag, timeout, retry with exponential backoff, token
  usage capture). Temperature is fixed at 0 and a ``seed`` is sent and recorded.
* :class:`MockLLM` - deterministic offline stand-in for dry runs and tests.
  It answers by lookup in the packed context, judges by normalized string
  comparison and "extracts" facts by sentence splitting.
* :class:`BudgetGuard` / :class:`MeteredLLM` - ``--max-usd`` and ``--max-calls``
  enforcement. A call is refused *before* it is sent when its worst-case cost
  (conservative prompt estimate plus the full ``max_tokens`` allowance at the
  prices passed by flag) would exceed the budget. There are no hard-coded
  vendor prices: prices are always supplied by the caller.
* :class:`ResponseCache` - optional on-disk cache keyed by the full request, so
  re-running after an abort or comparing retrieval modes never pays twice for
  an identical judge or extraction call. The original latency is stored and
  replayed so latency statistics are not distorted by cache hits.

The harnesses pass a ``meta`` dict with each call. Real clients ignore it;
:class:`MockLLM` uses it to stay deterministic without parsing prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
ROLES: tuple[str, ...] = ("answer", "judge", "extract")
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class LLMError(RuntimeError):
    """A non-recoverable LLM transport or protocol failure."""


class LLMConfigError(ValueError):
    """Invalid or incomplete LLM configuration (missing key, missing prices)."""


class BudgetExceeded(RuntimeError):
    """Raised before a call that would exceed ``--max-usd`` or ``--max-calls``."""

    def __init__(self, reason: str, *, calls: int, usd: float) -> None:
        super().__init__(reason)
        self.reason = reason
        self.calls = calls
        self.usd = usd


# ---------------------------------------------------------------------------
# Text helpers shared with the harnesses
# ---------------------------------------------------------------------------

_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+")


def normalize_text(text: str) -> str:
    """Lowercase, replace punctuation with spaces and collapse whitespace."""
    return _NON_ALNUM_RE.sub(" ", text.casefold()).strip()


def rough_token_count(text: str) -> int:
    """Cheap whitespace token count used only for MockLLM usage numbers."""
    return max(1, len(text.split()))


def conservative_prompt_tokens(text: str) -> int:
    """Deliberately high prompt-token estimate used by the budget guard.

    Real English averages about four characters per token; three keeps the
    guard on the safe side without needing a tokenizer dependency.
    """
    return max(1, math.ceil(len(text) / 3.0))


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """One completed chat call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str
    usage_estimated: bool = False
    cached: bool = False


@dataclass(frozen=True, slots=True)
class Price:
    """USD per one million tokens, always supplied by the caller."""

    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0

    def __post_init__(self) -> None:
        for name in ("input_per_mtok", "output_per_mtok"):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise LLMConfigError(f"{name} must be a non-negative finite number")

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_per_mtok
            + completion_tokens * self.output_per_mtok
        ) / 1_000_000.0

    @property
    def is_zero(self) -> bool:
        return self.input_per_mtok == 0.0 and self.output_per_mtok == 0.0


class ChatBackend(Protocol):
    """Anything that can complete a chat turn."""

    model: str

    def complete(
        self,
        role: str,
        system: str,
        user: str,
        *,
        max_tokens: int,
        meta: Mapping[str, Any] | None = None,
    ) -> LLMResponse: ...

    def identity(self) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# OpenAI-compatible client over urllib
# ---------------------------------------------------------------------------


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible ``/chat/completions`` client (stdlib only).

    The API key is read from the environment variable *named* by
    ``api_key_env`` at construction time. The key is never logged, never
    stored in ``identity()`` and never written to result files.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        timeout: float = 120.0,
        max_retries: int = 5,
        backoff_base: float = 1.0,
        backoff_max: float = 60.0,
        temperature: float = 0.0,
        send_temperature: bool = True,
        seed: int = 0,
        token_param: str = "max_tokens",
        sleep: Callable[[float], None] = time.sleep,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        if not base_url.strip():
            raise LLMConfigError("base_url must not be empty")
        if not model.strip():
            raise LLMConfigError("model must not be empty")
        if not api_key:
            raise LLMConfigError("API key is empty")
        if token_param not in {"max_tokens", "max_completion_tokens"}:
            raise LLMConfigError(
                "token_param must be max_tokens or max_completion_tokens"
            )
        if max_retries < 0:
            raise LLMConfigError("max_retries must be >= 0")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.backoff_base = float(backoff_base)
        self.backoff_max = float(backoff_max)
        self.temperature = float(temperature)
        self.send_temperature = bool(send_temperature)
        self.seed = int(seed)
        self.token_param = token_param
        self._sleep = sleep
        self._opener = opener
        self._jitter = random.Random(self.seed)

    def __repr__(self) -> str:  # never leak the key
        return (
            f"OpenAICompatibleClient(base_url={self.base_url!r}, model={self.model!r})"
        )

    @classmethod
    def from_env(
        cls, *, base_url: str, model: str, api_key_env: str, **kwargs: Any
    ) -> OpenAICompatibleClient:
        key = os.environ.get(api_key_env, "").strip()
        if not key:
            raise LLMConfigError(
                f"environment variable {api_key_env!r} is not set or empty; "
                "export your API key there (the harness only reads the variable name "
                "from --api-key-env) or use --dry-run"
            )
        return cls(base_url=base_url, model=model, api_key=key, **kwargs)

    def identity(self) -> dict[str, Any]:
        return {
            "kind": "openai_compatible",
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature if self.send_temperature else None,
            "seed": self.seed,
            "token_param": self.token_param,
        }

    def _request_body(self, system: str, user: str, max_tokens: int) -> bytes:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "seed": self.seed,
            self.token_param: int(max_tokens),
        }
        if self.send_temperature:
            body["temperature"] = self.temperature
        return json.dumps(body).encode("utf-8")

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None and retry_after >= 0:
            return min(self.backoff_max, retry_after)
        base = min(self.backoff_max, self.backoff_base * (2.0**attempt))
        return base * (0.5 + 0.5 * self._jitter.random())

    def complete(
        self,
        role: str,
        system: str,
        user: str,
        *,
        max_tokens: int,
        meta: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        del role, meta  # transport does not need them
        url = f"{self.base_url}/chat/completions"
        payload = self._request_body(system, user, max_tokens)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        opener = self._opener or urllib.request.urlopen
        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                url, data=payload, headers=headers, method="POST"
            )
            started = time.perf_counter()
            retry_after: float | None = None
            try:
                with opener(request, timeout=self.timeout) as http_response:
                    raw = http_response.read()
                latency = time.perf_counter() - started
                return self._parse(raw, latency, user, system)
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                detail = _safe_error_body(exc)
                last_error = f"HTTP {status}: {detail}"
                if status not in _RETRYABLE_STATUS:
                    raise LLMError(last_error) from exc
                header = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    retry_after = float(header) if header is not None else None
                except ValueError:
                    retry_after = None
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                OSError,
            ) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt >= self.max_retries:
                break
            self._sleep(self._delay(attempt, retry_after))
        raise LLMError(
            f"giving up after {self.max_retries + 1} attempts ({last_error})"
        )

    def _parse(self, raw: bytes, latency: float, user: str, system: str) -> LLMResponse:
        try:
            data = json.loads(raw.decode("utf-8"))
            choice = data["choices"][0]
            content = choice["message"].get("content")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError(f"malformed chat completion response: {exc}") from exc
        text = content if isinstance(content, str) else ""
        usage = data.get("usage") if isinstance(data, dict) else None
        estimated = False
        prompt_tokens = completion_tokens = 0
        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
        if prompt_tokens <= 0 and completion_tokens <= 0:
            estimated = True
            prompt_tokens = conservative_prompt_tokens(system + user)
            completion_tokens = max(1, math.ceil(len(text) / 4.0))
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_s=latency,
            model=str(data.get("model") or self.model),
            usage_estimated=estimated,
        )


def _safe_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        text = exc.read().decode("utf-8", errors="replace")
    except Exception:  # pragma: no cover - defensive
        return "<unreadable body>"
    return text[:300].replace("\n", " ")


# ---------------------------------------------------------------------------
# Deterministic MockLLM
# ---------------------------------------------------------------------------

_MOCK_STOPWORDS = frozenset(
    """a an the and or but if then of to in on at by for with from as is are was were be
    been being do does did done have has had i me my mine we our you your he she it its
    they them their this that these those what which who whom whose when where why how
    many much any some about into out up down over under again also not no yes can could
    would should will just than so very there here""".split()
)
_ABSTAIN_PHRASES = (
    "don t have enough information",
    "no information available",
    "not mentioned",
    "cannot be determined",
    "can t be determined",
    "unanswerable",
    "not enough information",
)
MOCK_ABSTENTION_TEXT = (
    "No information available. I don't have enough information to answer that question."
)
_DATE_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TURN_LINE_RE = re.compile(r"^(?:\[[^\]]*\]\s*)?([^:\n]{1,40}):\s*(.+)$")


def _mock_stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _mock_tokens(text: str) -> frozenset[str]:
    return frozenset(
        _mock_stem(tok)
        for tok in normalize_text(text).split()
        if len(tok) >= 2 and tok not in _MOCK_STOPWORDS
    )


def is_abstention(text: str) -> bool:
    """True when *text* declines to answer (shared by the mock judges)."""
    norm = normalize_text(text)
    return any(phrase in norm for phrase in _ABSTAIN_PHRASES)


class MockLLM:
    """Deterministic offline LLM for ``--dry-run`` and tests. No network, no randomness."""

    model = "mock-deterministic-v1"

    def identity(self) -> dict[str, Any]:
        return {"kind": "mock", "model": self.model, "temperature": 0.0, "seed": 0}

    def complete(
        self,
        role: str,
        system: str,
        user: str,
        *,
        max_tokens: int,
        meta: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        if meta is None:
            raise ValueError("MockLLM requires the meta dict supplied by the harness")
        if role == "answer":
            text = self._answer(str(meta["question"]), str(meta["context"]))
        elif role == "judge":
            text = self._judge(meta)
        elif role == "extract":
            text = self._extract(str(meta["session_text"]))
        else:
            raise ValueError(f"unknown role {role!r}")
        return LLMResponse(
            text=text,
            prompt_tokens=rough_token_count(system + " " + user),
            completion_tokens=rough_token_count(text),
            latency_s=0.0,
            model=self.model,
            usage_estimated=True,
        )

    @staticmethod
    def _answer(question: str, context: str) -> str:
        q_tokens = _mock_tokens(question)
        blocks = [b.strip() for b in context.split("\n\n") if b.strip()]
        scored: list[tuple[int, int, str]] = []
        for position, block in enumerate(blocks):
            overlap = len(q_tokens & _mock_tokens(_DATE_PREFIX_RE.sub("", block)))
            scored.append((overlap, position, block))
        best = max((s[0] for s in scored), default=0)
        if best < 2:
            return MOCK_ABSTENTION_TEXT
        floor = max(2, math.ceil(best / 2))
        keep = [s for s in scored if s[0] >= floor]
        keep.sort(key=lambda s: (-s[0], -s[1]))
        return "\n".join(block for _, _, block in keep[:3])

    @staticmethod
    def _judge(meta: Mapping[str, Any]) -> str:
        response = str(meta["response"])
        if bool(meta.get("abstention")):
            correct = is_abstention(response)
        else:
            gold = normalize_text(str(meta["gold"]))
            resp_norm = normalize_text(response)
            gold_tokens = [t for t in gold.split() if t not in _MOCK_STOPWORDS]
            if gold_tokens:
                resp_tokens = set(resp_norm.split())
                correct = all(t in resp_tokens for t in gold_tokens)
            else:
                correct = bool(gold) and gold in resp_norm
        style = str(meta.get("format", "yesno"))
        if style == "label":
            return json.dumps({"label": "CORRECT" if correct else "WRONG"})
        return "yes" if correct else "no"

    @staticmethod
    def _extract(session_text: str) -> str:
        facts: list[str] = []
        for line in session_text.splitlines():
            match = _TURN_LINE_RE.match(line.strip())
            if not match:
                continue
            speaker, body = match.group(1).strip(), match.group(2).strip()
            for sentence in _SENTENCE_SPLIT_RE.split(body):
                if len(sentence.split()) >= 4:
                    facts.append(f"{speaker}: {sentence.strip()}")
        return "\n".join(facts)


# ---------------------------------------------------------------------------
# Budget guard, usage ledger, cache, metered wrapper
# ---------------------------------------------------------------------------


class BudgetGuard:
    """Shared ``--max-usd`` / ``--max-calls`` limit across all roles."""

    def __init__(
        self, max_usd: float | None = None, max_calls: int | None = None
    ) -> None:
        if max_usd is not None and (not math.isfinite(max_usd) or max_usd < 0):
            raise LLMConfigError("--max-usd must be a non-negative finite number")
        if max_calls is not None and max_calls < 0:
            raise LLMConfigError("--max-calls must be >= 0")
        self.max_usd = max_usd
        self.max_calls = max_calls
        self.calls = 0
        self.usd = 0.0

    def reserve(self, worst_case_usd: float) -> None:
        if self.max_calls is not None and self.calls + 1 > self.max_calls:
            raise BudgetExceeded(
                f"--max-calls {self.max_calls} reached", calls=self.calls, usd=self.usd
            )
        if (
            self.max_usd is not None
            and self.usd + worst_case_usd > self.max_usd + 1e-12
        ):
            raise BudgetExceeded(
                f"next call could exceed --max-usd {self.max_usd:.4f} "
                f"(spent {self.usd:.4f}, worst case for this call {worst_case_usd:.4f})",
                calls=self.calls,
                usd=self.usd,
            )

    def commit(self, usd: float) -> None:
        self.calls += 1
        self.usd += usd


@dataclass(slots=True)
class RoleUsage:
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd: float = 0.0
    usage_estimated_calls: int = 0


class UsageLedger:
    """Per-role accounting of billable calls, tokens and estimated USD."""

    def __init__(self) -> None:
        self.roles: dict[str, RoleUsage] = {role: RoleUsage() for role in ROLES}

    def record(self, role: str, response: LLMResponse, usd: float) -> None:
        usage = self.roles[role]
        usage.calls += 1
        usage.prompt_tokens += response.prompt_tokens
        usage.completion_tokens += response.completion_tokens
        usage.usd += usd
        if response.usage_estimated:
            usage.usage_estimated_calls += 1

    def record_cache_hit(self, role: str) -> None:
        self.roles[role].cache_hits += 1

    def snapshot(self) -> dict[str, Any]:
        per_role = {
            role: {
                "calls": u.calls,
                "cache_hits": u.cache_hits,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "estimated_cost_usd": round(u.usd, 6),
                "usage_estimated_calls": u.usage_estimated_calls,
            }
            for role, u in self.roles.items()
        }
        return {
            "total_calls": sum(u.calls for u in self.roles.values()),
            "total_cache_hits": sum(u.cache_hits for u in self.roles.values()),
            "prompt_tokens": sum(u.prompt_tokens for u in self.roles.values()),
            "completion_tokens": sum(u.completion_tokens for u in self.roles.values()),
            "estimated_cost_usd": round(sum(u.usd for u in self.roles.values()), 6),
            "cost_is_estimate": True,
            "per_role": per_role,
        }


class ResponseCache:
    """On-disk cache of chat responses keyed by the complete request."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(
        identity: Mapping[str, Any], system: str, user: str, max_tokens: int
    ) -> str:
        blob = json.dumps(
            [dict(identity), system, user, int(max_tokens)],
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> LLMResponse | None:
        path = self._path(key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(
                text=str(data["text"]),
                prompt_tokens=int(data["prompt_tokens"]),
                completion_tokens=int(data["completion_tokens"]),
                latency_s=float(data["latency_s"]),
                model=str(data["model"]),
                usage_estimated=bool(data.get("usage_estimated", False)),
                cached=True,
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def put(self, key: str, response: LLMResponse) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "text": response.text,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "latency_s": response.latency_s,
            "model": response.model,
            "usage_estimated": response.usage_estimated,
        }
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            os.replace(tmp_name, path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)


@dataclass(slots=True)
class MeteredLLM:
    """Backend plus budget guard, usage ledger, optional cache and fixed role settings."""

    role: str
    backend: ChatBackend
    price: Price
    guard: BudgetGuard
    ledger: UsageLedger
    max_tokens: int
    cache: ResponseCache | None = None
    label: str = field(default="")

    def complete(
        self, system: str, user: str, *, meta: Mapping[str, Any] | None = None
    ) -> LLMResponse:
        key = None
        if self.cache is not None:
            key = ResponseCache.key(
                self.backend.identity(), system, user, self.max_tokens
            )
            hit = self.cache.get(key)
            if hit is not None:
                self.ledger.record_cache_hit(self.role)
                return hit
        worst = self.price.cost(
            conservative_prompt_tokens(system + user), self.max_tokens
        )
        self.guard.reserve(worst)
        response = self.backend.complete(
            self.role, system, user, max_tokens=self.max_tokens, meta=meta
        )
        usd = self.price.cost(response.prompt_tokens, response.completion_tokens)
        self.guard.commit(usd)
        self.ledger.record(self.role, response, usd)
        if self.cache is not None and key is not None:
            self.cache.put(key, response)
        return replace(response, cached=False)


@dataclass(slots=True)
class LLMStack:
    """The three metered roles plus shared accounting."""

    answer: MeteredLLM
    judge: MeteredLLM
    extract: MeteredLLM
    guard: BudgetGuard
    ledger: UsageLedger
    dry_run: bool
    config: dict[str, Any]


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


def add_llm_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the LLM, pricing and budget flags shared by both harnesses."""
    group = parser.add_argument_group(
        "LLM endpoint (OpenAI-compatible /chat/completions)"
    )
    group.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="API root for the answer/extract model",
    )
    group.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help="NAME of the environment variable holding the API key (the key itself is never a flag)",
    )
    group.add_argument(
        "--answer-model",
        default=None,
        help="model that answers questions (required unless --dry-run)",
    )
    group.add_argument(
        "--judge-model",
        default=None,
        help="model that grades answers (default: --answer-model)",
    )
    group.add_argument(
        "--extract-model",
        default=None,
        help="model for write-time fact extraction (default: --answer-model)",
    )
    group.add_argument(
        "--judge-base-url",
        default=None,
        help="API root for the judge (default: --base-url)",
    )
    group.add_argument(
        "--judge-api-key-env",
        default=None,
        help="env var NAME for the judge key (default: --api-key-env)",
    )
    group.add_argument(
        "--timeout", type=float, default=120.0, help="per-request timeout in seconds"
    )
    group.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="retries with exponential backoff on 429/5xx/timeouts",
    )
    group.add_argument(
        "--token-param",
        choices=("max_tokens", "max_completion_tokens"),
        default="max_tokens",
        help="request field for the output limit (newer reasoning models need max_completion_tokens)",
    )
    group.add_argument(
        "--no-temperature",
        action="store_true",
        help="omit the temperature field for models that reject it (default sends temperature 0)",
    )
    group.add_argument("--answer-max-tokens", type=int, default=256)
    group.add_argument("--judge-max-tokens", type=int, default=128)
    group.add_argument("--extract-max-tokens", type=int, default=1024)
    group.add_argument(
        "--cache-dir",
        default=None,
        help="reuse identical LLM responses across runs (zero cost on hit)",
    )

    prices = parser.add_argument_group(
        "pricing and budget (USD per 1M tokens; supplied by you, nothing is hard-coded)"
    )
    for role in ROLES:
        suffix = "" if role == "answer" else " (default: answer price)"
        prices.add_argument(
            f"--{role}-price-in",
            type=float,
            default=None,
            help=f"{role} input USD per 1M tokens{suffix}",
        )
        prices.add_argument(
            f"--{role}-price-out",
            type=float,
            default=None,
            help=f"{role} output USD per 1M tokens{suffix}",
        )
    prices.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="abort cleanly before a call could exceed this spend",
    )
    prices.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="abort cleanly before exceeding this many billable calls",
    )


def build_llm_stack(args: argparse.Namespace, *, dry_run: bool) -> LLMStack:
    """Build metered answer/judge/extract LLMs from parsed CLI flags."""
    guard = BudgetGuard(max_usd=args.max_usd, max_calls=args.max_calls)
    ledger = UsageLedger()
    cache = ResponseCache(Path(args.cache_dir)) if args.cache_dir else None

    def price_for(role: str) -> Price:
        answer_in = args.answer_price_in
        answer_out = args.answer_price_out
        p_in = getattr(args, f"{role}_price_in")
        p_out = getattr(args, f"{role}_price_out")
        return Price(
            input_per_mtok=float(p_in if p_in is not None else (answer_in or 0.0)),
            output_per_mtok=float(p_out if p_out is not None else (answer_out or 0.0)),
        )

    prices = {role: price_for(role) for role in ROLES}
    models = {
        "answer": args.answer_model,
        "judge": args.judge_model or args.answer_model,
        "extract": args.extract_model or args.answer_model,
    }
    max_tokens = {
        "answer": args.answer_max_tokens,
        "judge": args.judge_max_tokens,
        "extract": args.extract_max_tokens,
    }
    backends: dict[str, ChatBackend]
    if dry_run:
        mock = MockLLM()
        backends = {role: mock for role in ROLES}
        prices = {role: Price() for role in ROLES}
        models = {role: mock.model for role in ROLES}
    else:
        if not args.answer_model:
            raise LLMConfigError("--answer-model is required unless --dry-run is set")
        if args.max_usd is not None and any(p.is_zero for p in prices.values()):
            raise LLMConfigError(
                "--max-usd needs prices to be enforceable: pass --answer-price-in and "
                "--answer-price-out (and judge/extract prices if they differ)"
            )
        judge_env = args.judge_api_key_env or args.api_key_env
        judge_url = args.judge_base_url or args.base_url
        common: dict[str, Any] = {
            "timeout": args.timeout,
            "max_retries": args.max_retries,
            "temperature": 0.0,
            "send_temperature": not args.no_temperature,
            "seed": args.seed,
            "token_param": args.token_param,
        }
        answer_client = OpenAICompatibleClient.from_env(
            base_url=args.base_url,
            model=models["answer"],
            api_key_env=args.api_key_env,
            **common,
        )
        extract_client = (
            answer_client
            if models["extract"] == models["answer"]
            else OpenAICompatibleClient.from_env(
                base_url=args.base_url,
                model=models["extract"],
                api_key_env=args.api_key_env,
                **common,
            )
        )
        judge_client = (
            answer_client
            if (
                models["judge"] == models["answer"]
                and judge_url == args.base_url
                and judge_env == args.api_key_env
            )
            else OpenAICompatibleClient.from_env(
                base_url=judge_url,
                model=models["judge"],
                api_key_env=judge_env,
                **common,
            )
        )
        backends = {
            "answer": answer_client,
            "judge": judge_client,
            "extract": extract_client,
        }

    metered = {
        role: MeteredLLM(
            role=role,
            backend=backends[role],
            price=prices[role],
            guard=guard,
            ledger=ledger,
            max_tokens=int(max_tokens[role]),
            cache=cache,
            label=str(models[role]),
        )
        for role in ROLES
    }
    config = {
        "dry_run": dry_run,
        "temperature": 0.0 if not getattr(args, "no_temperature", False) else None,
        "seed": args.seed,
        "api_key_env": None if dry_run else args.api_key_env,
        "roles": {
            role: {
                **backends[role].identity(),
                "max_tokens": int(max_tokens[role]),
                "price_input_per_mtok": prices[role].input_per_mtok,
                "price_output_per_mtok": prices[role].output_per_mtok,
            }
            for role in ROLES
        },
        "budget": {"max_usd": args.max_usd, "max_calls": args.max_calls},
        "cache_dir": str(args.cache_dir) if args.cache_dir else None,
    }
    return LLMStack(
        answer=metered["answer"],
        judge=metered["judge"],
        extract=metered["extract"],
        guard=guard,
        ledger=ledger,
        dry_run=dry_run,
        config=config,
    )
