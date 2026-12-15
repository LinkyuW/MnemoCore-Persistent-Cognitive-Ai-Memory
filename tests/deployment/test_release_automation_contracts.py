"""Release-pipeline contracts kept independent of GitHub Actions execution."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def test_container_publish_workflow_only_exists_with_a_dockerfile() -> None:
    has_dockerfile = (ROOT / "Dockerfile").exists()
    has_workflow = (ROOT / ".github/workflows/docker-publish.yml").exists()

    assert has_dockerfile or not has_workflow


def test_ci_lints_with_ruff_only_and_gates_on_packaging_smoke() -> None:
    workflow = read(".github/workflows/ci.yml")

    assert "ruff check" in workflow
    assert "ruff format --check" in workflow
    for legacy_tool in ("black", "isort", "flake8"):
        assert legacy_tool not in workflow
    assert "tests/deployment" in workflow
    assert "packaging-smoke:" in workflow
    assert "needs.packaging-smoke.result" in workflow


def test_published_release_pipeline_builds_then_publishes_to_pypi_and_huggingface() -> (
    None
):
    workflow = read(".github/workflows/release-publish.yml")

    assert "release:" in workflow
    assert "python -m build" in workflow
    assert "twine check dist/*" in workflow
    assert "tests/agent_memory tests/integrations" in workflow
    assert "tests/deployment" in workflow
    assert "benchmarks/test_agent_memory_baseline.py" in workflow
    assert "pypa/gh-action-pypi-publish" in workflow
    assert "secrets.PYPI_API_TOKEN" in workflow
    assert "Granis87/MnemoCore" in workflow
    assert "secrets.HF_TOKEN" in workflow
