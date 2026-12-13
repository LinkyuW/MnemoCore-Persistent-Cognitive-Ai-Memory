import sys
from functools import lru_cache
from pathlib import Path

import pytest

# Ensure local src/ package imports work without editable install.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line(
        "markers",
        "integration: mark test as integration test (requires Docker or external services)",
    )
    config.addinivalue_line(
        "markers",
        "slow: mark test as slow-running (use pytest -m 'not slow' to skip)",
    )
    config.addinivalue_line(
        "markers",
        "requires_redis: mark test as requiring a running Redis instance",
    )
    config.addinivalue_line(
        "markers",
        "requires_qdrant: mark test as requiring a running Qdrant instance",
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to skip gated integration/slow tests automatically."""
    run_integration = config.getoption("--run-integration", default=False)
    run_slow = config.getoption("--run-slow", default=False)

    orphaned_requirements = [
        marker
        for item in items
        if "integration" not in item.keywords
        for marker in ("requires_redis", "requires_qdrant")
        if marker in item.keywords
    ]
    if orphaned_requirements:
        markers = ", ".join(sorted(set(orphaned_requirements)))
        raise pytest.UsageError(
            f"{markers} markers must also declare the integration marker"
        )

    needs_redis = run_integration and any(
        "requires_redis" in item.keywords for item in items
    )
    needs_qdrant = run_integration and any(
        "requires_qdrant" in item.keywords for item in items
    )
    redis_available = _check_redis_available() if needs_redis else None
    qdrant_available = _check_qdrant_available() if needs_qdrant else None

    skip_integration = pytest.mark.skip(
        reason="Integration test skipped. Use --run-integration to run."
    )
    skip_slow = pytest.mark.skip(reason="Slow test skipped. Use --run-slow to run.")
    skip_redis = pytest.mark.skip(
        reason="Redis not available. Start Redis with: docker run -p 6379:6379 redis"
    )
    skip_qdrant = pytest.mark.skip(
        reason="Qdrant not available. Start Qdrant with: docker run -p 6333:6333 qdrant/qdrant"
    )

    for item in items:
        if "integration" in item.keywords and not run_integration:
            item.add_marker(skip_integration)

        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)

        if (
            run_integration
            and "requires_redis" in item.keywords
            and not redis_available
        ):
            item.add_marker(skip_redis)

        if (
            run_integration
            and "requires_qdrant" in item.keywords
            and not qdrant_available
        ):
            item.add_marker(skip_qdrant)


@lru_cache(maxsize=1)
def _check_redis_available() -> bool:
    """Check if Redis is available for integration tests."""
    try:
        import redis

        client = redis.Redis(host="localhost", port=6379, socket_timeout=2)
        client.ping()
        client.close()
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _check_qdrant_available() -> bool:
    """Check if Qdrant is available for integration tests."""
    try:
        import requests

        response = requests.get("http://localhost:6333/health", timeout=2)
        return response.status_code == 200
    except Exception:
        return False


def pytest_addoption(parser):
    """Add custom command-line options for pytest."""
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests (requires Docker services)",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run slow tests",
    )
