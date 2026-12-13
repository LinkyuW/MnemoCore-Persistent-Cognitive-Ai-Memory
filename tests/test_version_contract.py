"""Contract tests for canonical v3 package version and runtime entrypoints."""

import pytest

from mnemocore import __version__ as package_version
from mnemocore._version import __version__ as source_version
from mnemocore.api import create_v3_app as api_create_v3_app
from mnemocore.api.v3_app import create_v3_app
from mnemocore.api.version import __version__ as api_version
from mnemocore.api.version import get_version
from mnemocore.cli import main as cli_package_main
from mnemocore.cli.v3_cli import main as v3_cli_main
from mnemocore.mcp import main as mcp_package_main
from mnemocore.mcp.v3_stdio import main as v3_mcp_main


def test_version_modules_agree():
    assert package_version == source_version
    assert api_version == source_version
    assert get_version() == source_version


def test_v3_package_reexports_canonical_entrypoints():
    assert cli_package_main is v3_cli_main
    assert mcp_package_main is v3_mcp_main
    assert api_create_v3_app is create_v3_app


def test_v3_cli_help_exits_cleanly():
    with pytest.raises(SystemExit) as exc:
        v3_cli_main(["--help"])
    assert exc.value.code == 0


def test_v3_mcp_help_exits_cleanly():
    with pytest.raises(SystemExit) as exc:
        v3_mcp_main(["--help"])
    assert exc.value.code == 0


def test_v3_app_mounts_v3_memories_route(tmp_path):
    app = create_v3_app(tmp_path / "v3.sqlite")
    assert any(path.startswith("/v3/memories") for path in app.openapi()["paths"])
