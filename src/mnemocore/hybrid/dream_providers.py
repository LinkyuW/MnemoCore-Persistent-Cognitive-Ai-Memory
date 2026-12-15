"""Zero-dependency transports for :mod:`mnemocore.hybrid.dream`.

Stable: :func:`resolve_model` and :class:`DreamProviderError` (used by the
``mnemocore-v3 dream`` plan command). Experimental: :func:`build_dreamer`,
:class:`OpenAICompatibleDreamer` and :class:`OllamaDreamer` are not called by any
shipped surface and may change or be removed in any minor release (see
``mnemocore.experimental``).

Two providers cover both deployment shapes:

- :class:`OllamaDreamer` talks to a local Ollama daemon (``127.0.0.1:11434``),
  so a user with a local model pays nothing and sends nothing off-box.
- :class:`OpenAICompatibleDreamer` speaks the OpenAI ``/chat/completions``
  shape, which is also implemented by Mistral, OpenRouter, Groq, Together,
  llama.cpp's server and vLLM — one adapter, many vendors.

Both use pinned ``http.client`` connections from the standard library: no new
dependency, in line with MnemoCore's zero-dependency promise. DNS is resolved
once, every returned IP is validated against SSRF rules before connecting, the
socket connects directly to the validated IP (preventing DNS rebinding and
implicit ``HTTP_PROXY``/``HTTPS_PROXY`` hijacking), HTTP redirects are refused,
and error messages never echo credentials, query strings, or remote error
bodies. Both only *propose*; validation and the deterministic gate live in
:mod:`mnemocore.hybrid.dream`.

Prices in :data:`MODEL_CATALOG` are approximate list prices in USD per million
tokens, kept only so a run can be budgeted. Verify before relying on them.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import time
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .dream import Dreamer, DreamSettings, ModelProfile, NullDreamer

DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_RETRIES = 2
MAX_RETRIES_LIMIT = 5
RETRY_BACKOFF_SECONDS = 0.5
MAX_RESPONSE_BYTES = 1_048_576
_READ_CHUNK_BYTES = 16_384
ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "::1", "localhost"})
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
# 408/429 and 5xx are transient; any other HTTP status (401 bad key, 400 bad
# request, 3xx redirect) fails fast instead of re-sending a possibly billed call.
_RETRYABLE_HTTP_STATUS = frozenset({408, 429})

MODEL_CATALOG: Mapping[str, ModelProfile] = {
    # Hosted, cheap tiers (approximate list prices; verify before budgeting).
    "gpt-4.1-nano": ModelProfile("gpt-4.1-nano", 0.10, 0.40),
    "gpt-4o-mini": ModelProfile("gpt-4o-mini", 0.15, 0.60),
    "gemini-2.0-flash-lite": ModelProfile("gemini-2.0-flash-lite", 0.075, 0.30),
    "mistral-small-latest": ModelProfile("mistral-small-latest", 0.10, 0.30),
    "openrouter/auto:free": ModelProfile("openrouter/auto:free", 0.0, 0.0),
    # Local models: no per-token cost.
    "llama3.1:8b": ModelProfile("llama3.1:8b", 0.0, 0.0),
    "qwen2.5:7b": ModelProfile("qwen2.5:7b", 0.0, 0.0),
    "phi4:mini": ModelProfile("phi4:mini", 0.0, 0.0),
}


class DreamProviderError(RuntimeError):
    """Raised when a dream transport cannot produce a response.

    ``retryable`` is False for errors a retry cannot fix (client errors,
    refused redirects, disallowed URLs, oversized responses, invalid keys,
    200 OK schema errors).
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


def _validate_timeout(timeout: float) -> float:
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
        raise DreamProviderError(
            "timeout must be a finite number in (0, 300]", retryable=False
        )
    value = float(timeout)
    if not math.isfinite(value) or value <= 0.0 or value > MAX_TIMEOUT_SECONDS:
        raise DreamProviderError(
            f"timeout must be in (0, {MAX_TIMEOUT_SECONDS}]", retryable=False
        )
    return value


def _validate_max_retries(max_retries: int) -> int:
    if (
        not isinstance(max_retries, int)
        or isinstance(max_retries, bool)
        or max_retries < 0
        or max_retries > MAX_RETRIES_LIMIT
    ):
        raise DreamProviderError(
            f"max_retries must be an integer in [0, {MAX_RETRIES_LIMIT}]",
            retryable=False,
        )
    return max_retries


def _has_control_or_non_ascii(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) >= 0x7F for ch in value)


def _validate_header(name: str, value: str) -> None:
    if not isinstance(name, str) or not _HEADER_NAME_RE.match(name):
        raise DreamProviderError("invalid HTTP header name", retryable=False)
    if not isinstance(value, str) or _has_control_or_non_ascii(value):
        raise DreamProviderError("invalid HTTP header value", retryable=False)


def _unwrap_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _is_public_ip(ip_str: str) -> bool:
    if "%" in ip_str:
        return False
    try:
        raw_ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [
        _unwrap_ip(raw_ip)
    ]
    if isinstance(raw_ip, ipaddress.IPv6Address):
        if raw_ip.sixtofour is not None:
            candidates.append(raw_ip.sixtofour)
        if raw_ip.teredo is not None:
            candidates.extend(raw_ip.teredo)
    for ip in candidates:
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
            or not ip.is_global
        ):
            return False
        if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NETWORK:
            return False
    return True


def _is_loopback_ip(ip_str: str) -> bool:
    if "%" in ip_str:
        return False
    try:
        ip = _unwrap_ip(ipaddress.ip_address(ip_str))
    except ValueError:
        return False
    return ip.is_loopback


def _format_safe_url(scheme: str, hostname: str, port: int, path: str) -> str:
    """Return ``scheme://host[:port]/path`` with no userinfo or query string."""
    host_display = f"[{hostname}]" if ":" in hostname else hostname
    default_port = 443 if scheme == "https" else 80
    port_suffix = "" if port == default_port else f":{port}"
    clean_path = path or "/"
    return f"{scheme}://{host_display}{port_suffix}{clean_path}"


def _parse_and_validate_url(
    url: str,
    *,
    allow_insecure_http: bool = False,
    allow_private_hosts: bool = False,
    loopback_only: bool = False,
) -> tuple[str, str, int, str, str]:
    """Validate *url* syntax and policy, returning ``(scheme, host, port, target, safe_url)``."""
    if not isinstance(url, str) or not url:
        raise DreamProviderError(
            "dream provider URL must be a non-empty http(s)://host string",
            retryable=False,
        )
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in url):
        raise DreamProviderError(
            "dream provider URL must not contain whitespace or control characters",
            retryable=False,
        )
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_URL_SCHEMES:
        raise DreamProviderError(
            f"dream provider URL must be http(s)://host, got scheme "
            f"{parsed.scheme or '(none)'!r}",
            retryable=False,
        )
    if parsed.username is not None or parsed.password is not None:
        raise DreamProviderError(
            "dream provider URL must not contain embedded credentials",
            retryable=False,
        )
    hostname = parsed.hostname
    if not hostname or "%" in hostname:
        raise DreamProviderError(
            "dream provider URL must be http(s)://host with a valid hostname",
            retryable=False,
        )
    try:
        raw_port = parsed.port
    except ValueError as error:
        raise DreamProviderError(
            "dream provider URL has an invalid port", retryable=False
        ) from error
    if raw_port is not None and not (1 <= raw_port <= 65535):
        raise DreamProviderError(
            "dream provider URL port must be in 1..65535", retryable=False
        )
    port = raw_port if raw_port is not None else (443 if scheme == "https" else 80)
    if scheme == "http" and not allow_insecure_http:
        raise DreamProviderError(
            "dream provider URL requires https:// unless allow_insecure_http=True",
            retryable=False,
        )
    if loopback_only and hostname.lower() not in _LOOPBACK_HOSTNAMES:
        raise DreamProviderError(
            "ollama host is restricted to loopback (127.0.0.1, ::1, localhost) "
            "unless allow_remote_host=True",
            retryable=False,
        )
    # Reject disallowed literal IPs immediately before any DNS lookup.
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        if loopback_only:
            if not _is_loopback_ip(hostname):
                raise DreamProviderError(
                    "ollama host must resolve to a loopback IP", retryable=False
                )
        elif not allow_private_hosts and not _is_public_ip(hostname):
            raise DreamProviderError(
                "dream provider host resolves to a disallowed non-public IP",
                retryable=False,
            )

    path = parsed.path or "/"
    target = f"{path}?{parsed.query}" if parsed.query else path
    safe_url = _format_safe_url(scheme, hostname, port, path)
    return scheme, hostname, port, target, safe_url


def _resolve_and_validate_addresses(
    hostname: str,
    port: int,
    *,
    safe_url: str,
    allow_private_hosts: bool,
    loopback_only: bool,
) -> list[tuple[int, int, int, tuple[Any, ...]]]:
    """Resolve DNS once and validate EVERY returned IP before connecting."""
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as error:
        raise DreamProviderError(
            f"request to {safe_url} failed: DNS resolution error"
        ) from error
    if not infos:
        raise DreamProviderError(
            f"request to {safe_url} failed: DNS returned no addresses"
        )
    validated: list[tuple[int, int, int, tuple[Any, ...]]] = []
    for family, socktype, proto, _canonname, sockaddr in infos:
        ip_str = str(sockaddr[0])
        if loopback_only:
            if not _is_loopback_ip(ip_str):
                raise DreamProviderError(
                    f"refusing connection to {safe_url}: resolved to non-loopback IP",
                    retryable=False,
                )
        elif not allow_private_hosts and not _is_public_ip(ip_str):
            raise DreamProviderError(
                f"refusing connection to {safe_url}: resolved to disallowed non-public IP",
                retryable=False,
            )
        validated.append((family, socktype, proto, sockaddr))
    return validated


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection pinned to a pre-resolved, pre-validated socket address."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        pinned_family: int,
        pinned_socktype: int,
        pinned_proto: int,
        pinned_sockaddr: tuple[Any, ...],
        timeout: float,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout)
        self._pinned_family = pinned_family
        self._pinned_socktype = pinned_socktype
        self._pinned_proto = pinned_proto
        self._pinned_sockaddr = pinned_sockaddr

    def connect(self) -> None:
        sock = socket.socket(
            self._pinned_family, self._pinned_socktype, self._pinned_proto
        )
        try:
            sock.settimeout(self.timeout)
            sock.connect(self._pinned_sockaddr)
        except BaseException:
            sock.close()
            raise
        self.sock = sock


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinned to a pre-resolved IP while preserving TLS SNI."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        pinned_family: int,
        pinned_socktype: int,
        pinned_proto: int,
        pinned_sockaddr: tuple[Any, ...],
        timeout: float,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout, context=context)
        self._pinned_family = pinned_family
        self._pinned_socktype = pinned_socktype
        self._pinned_proto = pinned_proto
        self._pinned_sockaddr = pinned_sockaddr
        self._ssl_context = context

    def connect(self) -> None:
        raw_sock = socket.socket(
            self._pinned_family, self._pinned_socktype, self._pinned_proto
        )
        try:
            raw_sock.settimeout(self.timeout)
            raw_sock.connect(self._pinned_sockaddr)
            self.sock = self._ssl_context.wrap_socket(
                raw_sock, server_hostname=self.host
            )
        except BaseException:
            raw_sock.close()
            raise


def build_dreamer(
    settings: DreamSettings,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    host: str | None = None,
    allow_insecure_http: bool = False,
    allow_private_hosts: bool = False,
    allow_remote_host: bool = False,
) -> Dreamer:
    """Construct the dreamer a :class:`DreamSettings` selects.

    Experimental: no shipped surface calls this; may change or be removed in any minor release (see ``mnemocore.experimental``).

    Refuses to build anything while dreaming is disabled, so a billable
    transport can never exist by accident. ``provider="none"`` returns
    :class:`~mnemocore.hybrid.dream.NullDreamer` (a no-op proposer) instead of
    raising, but only when dreaming was explicitly enabled.
    """
    settings.ensure_enabled("build a dream provider")
    provider = settings.provider
    if provider == "none":
        return NullDreamer()
    if provider == "ollama":
        return OllamaDreamer(
            host=host or "http://127.0.0.1:11434",
            model=settings.model or "llama3.1:8b",
            allow_remote_host=allow_remote_host,
        )
    if provider == "openai-compat":
        return OpenAICompatibleDreamer(
            base_url=base_url or "https://api.openai.com/v1",
            model=settings.model or "gpt-4.1-nano",
            api_key=api_key,
            allow_insecure_http=allow_insecure_http,
            allow_private_hosts=allow_private_hosts,
        )
    raise DreamProviderError(
        f"unsupported provider {provider!r}; expected one of "
        "'none', 'ollama', 'openai-compat'",
        retryable=False,
    )


def resolve_model(
    name: str | None = None,
    *,
    catalog: Mapping[str, ModelProfile] = MODEL_CATALOG,
) -> ModelProfile:
    """Return the profile for *name*, defaulting to the cheapest remote tier."""
    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise DreamProviderError(
                "model name must be a non-empty string", retryable=False
            )
        if name in catalog:
            return catalog[name]
        # Unknown model: keep going with a conservative hosted-tier estimate.
        return ModelProfile(name, 0.15, 0.60)
    remote = [
        profile
        for profile in catalog.values()
        if profile.usd_per_mtok_input > 0 or profile.usd_per_mtok_output > 0
    ]
    if not remote:
        raise DreamProviderError(
            "model catalog contains no billable profile", retryable=False
        )
    return min(
        remote,
        key=lambda profile: profile.usd_per_mtok_input + profile.usd_per_mtok_output,
    )


def _with_retries(max_retries: int, request: Callable[[], str]) -> str:
    """Run *request*, retrying retryable :class:`DreamProviderError` with backoff."""
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return request()
        except DreamProviderError as error:
            last_error = error
            if not error.retryable:
                break
            if attempt < max_retries:
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
    raise last_error or DreamProviderError("request failed")


def _read_bounded_response(
    response: http.client.HTTPResponse,
    conn: http.client.HTTPConnection,
    *,
    deadline: float,
    safe_url: str,
) -> bytes:
    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("response read timed out")
        if conn.sock is not None:
            conn.sock.settimeout(remaining)
        to_read = min(_READ_CHUNK_BYTES, MAX_RESPONSE_BYTES + 1 - len(buf))
        chunk = response.read(to_read)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > MAX_RESPONSE_BYTES:
            raise DreamProviderError(
                f"response from {safe_url} exceeds {MAX_RESPONSE_BYTES} bytes",
                retryable=False,
            )
    return bytes(buf)


def _post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    allow_insecure_http: bool = False,
    allow_private_hosts: bool = False,
    loopback_only: bool = False,
) -> dict[str, Any]:
    validated_timeout = _validate_timeout(timeout)
    scheme, hostname, port, target, safe_url = _parse_and_validate_url(
        url,
        allow_insecure_http=allow_insecure_http,
        allow_private_hosts=allow_private_hosts,
        loopback_only=loopback_only,
    )
    req_headers: dict[str, str] = {"Content-Type": "application/json"}
    for key, value in (headers or {}).items():
        _validate_header(key, value)
        req_headers[key] = value
    try:
        body = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError) as error:
        raise DreamProviderError(
            f"failed to serialize request payload for {safe_url}", retryable=False
        ) from error

    addresses = _resolve_and_validate_addresses(
        hostname,
        port,
        safe_url=safe_url,
        allow_private_hosts=allow_private_hosts,
        loopback_only=loopback_only,
    )
    ssl_context = ssl.create_default_context() if scheme == "https" else None
    deadline = time.monotonic() + validated_timeout
    last_net_error: Exception | None = None

    for index, (family, socktype, proto, sockaddr) in enumerate(addresses):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DreamProviderError(f"request to {safe_url} timed out")
        conn: http.client.HTTPConnection
        if scheme == "https":
            assert ssl_context is not None
            conn = _PinnedHTTPSConnection(
                hostname,
                port,
                pinned_family=family,
                pinned_socktype=socktype,
                pinned_proto=proto,
                pinned_sockaddr=sockaddr,
                timeout=remaining,
                context=ssl_context,
            )
        else:
            conn = _PinnedHTTPConnection(
                hostname,
                port,
                pinned_family=family,
                pinned_socktype=socktype,
                pinned_proto=proto,
                pinned_sockaddr=sockaddr,
                timeout=remaining,
            )
        try:
            conn.request("POST", target, body=body, headers=req_headers)
            response = conn.getresponse()
            status = response.status
            if status in (301, 302, 303, 307, 308) or 300 <= status < 400:
                raise DreamProviderError(
                    f"HTTP {status} from {safe_url} (redirects are refused)",
                    retryable=False,
                )
            if status < 200 or status >= 300:
                retryable = status in _RETRYABLE_HTTP_STATUS or status >= 500
                raise DreamProviderError(
                    f"HTTP {status} from {safe_url}", retryable=retryable
                )
            data = _read_bounded_response(
                response, conn, deadline=deadline, safe_url=safe_url
            )
        except DreamProviderError:
            raise
        except OSError as error:
            last_net_error = error
            if index + 1 < len(addresses) and conn.sock is None:
                continue
            raise DreamProviderError(
                f"request to {safe_url} failed: {type(error).__name__}"
            ) from error
        except (
            http.client.HTTPException,
            ValueError,
            UnicodeEncodeError,
            RecursionError,
        ) as error:
            raise DreamProviderError(
                f"request to {safe_url} failed: {type(error).__name__}",
                retryable=False,
            ) from error
        finally:
            conn.close()

        raw = data.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, RecursionError) as error:
            raise DreamProviderError(
                f"non-JSON response from {safe_url}", retryable=False
            ) from error
        if not isinstance(parsed, dict):
            raise DreamProviderError(
                f"unexpected response shape from {safe_url}", retryable=False
            )
        return parsed

    raise DreamProviderError(
        f"request to {safe_url} failed: {type(last_net_error).__name__ if last_net_error else 'network error'}"
    )


@dataclass
class OpenAICompatibleDreamer:
    """Chat-completions dreamer for any OpenAI-compatible endpoint.

    Experimental: no shipped surface calls this; may change or be removed in any minor release (see ``mnemocore.experimental``).
    """

    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4.1-nano"
    api_key: str | None = field(default=None, repr=False)
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    temperature: float = 0.0
    allow_insecure_http: bool = False
    allow_private_hosts: bool = False

    def __post_init__(self) -> None:
        self.timeout = _validate_timeout(self.timeout)
        self.max_retries = _validate_max_retries(self.max_retries)
        if (
            not isinstance(self.temperature, (int, float))
            or isinstance(self.temperature, bool)
            or not math.isfinite(self.temperature)
        ):
            raise DreamProviderError(
                "temperature must be a finite number", retryable=False
            )
        if not isinstance(self.allow_insecure_http, bool):
            raise DreamProviderError(
                "allow_insecure_http must be a bool", retryable=False
            )
        if not isinstance(self.allow_private_hosts, bool):
            raise DreamProviderError(
                "allow_private_hosts must be a bool", retryable=False
            )

    def _resolved_key(self) -> str:
        key = (
            self.api_key
            if self.api_key is not None
            else os.environ.get(self.api_key_env)
        )
        if not isinstance(key, str) or not key:
            raise DreamProviderError(
                f"missing API key: pass api_key or set {self.api_key_env}",
                retryable=False,
            )
        if not key.strip() or _has_control_or_non_ascii(key):
            raise DreamProviderError("invalid API key format", retryable=False)
        return key

    def propose(self, prompt: str, *, max_output_tokens: int) -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You consolidate memories and reply with JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": int(max_output_tokens),
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self._resolved_key()}"}

        def _request() -> str:
            response = _post_json(
                url,
                payload,
                headers=headers,
                timeout=self.timeout,
                allow_insecure_http=self.allow_insecure_http,
                allow_private_hosts=self.allow_private_hosts,
            )
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                raise DreamProviderError("response has no choices", retryable=False)
            message = (
                choices[0].get("message") if isinstance(choices[0], dict) else None
            )
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str):
                raise DreamProviderError(
                    "response has no message content", retryable=False
                )
            return content

        return _with_retries(self.max_retries, _request)


@dataclass
class OllamaDreamer:
    """Local Ollama dreamer (default ``http://127.0.0.1:11434``).

    Experimental: no shipped surface calls this; may change or be removed in any minor release (see ``mnemocore.experimental``).
    """

    host: str = "http://127.0.0.1:11434"
    model: str = "llama3.1:8b"
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    allow_remote_host: bool = False

    def __post_init__(self) -> None:
        self.timeout = _validate_timeout(self.timeout)
        self.max_retries = _validate_max_retries(self.max_retries)
        if not isinstance(self.allow_remote_host, bool):
            raise DreamProviderError(
                "allow_remote_host must be a bool", retryable=False
            )

    def propose(self, prompt: str, *, max_output_tokens: int) -> str:
        url = self.host.rstrip("/") + "/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_predict": int(max_output_tokens),
            },
        }

        def _request() -> str:
            response = _post_json(
                url,
                payload,
                timeout=self.timeout,
                allow_insecure_http=True,
                allow_private_hosts=False,
                loopback_only=not self.allow_remote_host,
            )
            content = response.get("response")
            if not isinstance(content, str):
                raise DreamProviderError(
                    "ollama response has no 'response' text", retryable=False
                )
            return content

        return _with_retries(self.max_retries, _request)


__all__ = [
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_TIMEOUT_SECONDS",
    "DreamProviderError",
    "MAX_RESPONSE_BYTES",
    "MAX_RETRIES_LIMIT",
    "MAX_TIMEOUT_SECONDS",
    "MODEL_CATALOG",
    "OllamaDreamer",
    "OpenAICompatibleDreamer",
    "build_dreamer",
    "resolve_model",
]
