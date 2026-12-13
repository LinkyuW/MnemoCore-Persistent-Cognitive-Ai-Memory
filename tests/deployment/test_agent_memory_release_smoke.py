"""Contract for the standalone v3 AgentMemory release smoke script."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from mnemocore._version import __version__

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ops" / "agent_memory_release_smoke.py"


def test_v3_release_smoke_runs_with_source_checkout() -> None:
    """The local-only smoke reports the current package version."""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")

    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert f"AgentMemory release smoke passed for {__version__}" in result.stdout
