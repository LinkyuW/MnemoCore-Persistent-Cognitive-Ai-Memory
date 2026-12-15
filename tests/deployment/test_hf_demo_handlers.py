"""Offline smoke tests for the Hugging Face Space demo handlers.

The Space is not covered by the ``tests/`` lanes CI runs against the package, so
its handlers silently rotted once already: after the OWASP ASI06
provenance-attestation hardening, tab 3 always raised because it built its
untrusted record with a caller-supplied ``metadata["provenance"]``. These tests
import ``spaces/hf_demo/app.py`` directly (Gradio is imported lazily there) and
call each handler once.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

APP_PATH = Path(__file__).resolve().parents[2] / "spaces" / "hf_demo" / "app.py"


def _load_demo() -> ModuleType:
    if not APP_PATH.is_file():
        pytest.skip(f"Space demo not shipped in this tree: {APP_PATH}")
    module_name = "mnemocore_hf_demo_app"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The module is registered before execution so dataclasses/typing can resolve
    # its own module-level names.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    return _load_demo()


def test_recall_and_remember_handlers_still_work(demo: ModuleType) -> None:
    session = demo.create_demo_session()

    recalled = demo.handle_recall(session, "pytest before merging")
    assert isinstance(recalled["hits"], list)
    assert recalled["fts_backend"]
    assert recalled["elapsed_ms"] >= 0.0

    message, records_markdown = demo.handle_remember(
        session, "A fresh note from the smoke test."
    )
    assert "A fresh note from the smoke test." in records_markdown
    assert message


def test_asi06_tab_runs_end_to_end(demo: ModuleType) -> None:
    """Tab 3 must complete: taint, quarantine, blast radius, GDPR erase."""
    session = demo.create_demo_session()
    result = demo.handle_asi06_and_erasure(session)

    assert result["requested_trust"] == "user_direct"
    assert result["effective_derived_trust"] == "external_untrusted"
    assert "unverified external input" in result["preserved_caveats"]
    assert result["quarantined_status"] == "quarantined"
    assert result["excluded_from_active_list"] is True
    assert result["derived_in_blast_radius"] is True
    assert result["canary_present_before_erase"] is True
    assert result["canary_present_after_erase"] is False
    assert result["audit_chain_valid_after_erase"] is True


def test_mcp_quick_config_documents_the_stdio_binary(demo: ModuleType) -> None:
    markdown = demo.mcp_quick_config_markdown()
    assert "mnemocore-mcp" in markdown
    assert "--workspace" in markdown
