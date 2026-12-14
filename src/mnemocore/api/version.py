"""Runtime version lookup without importing optional integrations."""

from mnemocore._version import __version__ as _SOURCE_VERSION


def get_version() -> str:
    """Return the canonical package version from ``mnemocore._version``."""
    return _SOURCE_VERSION


__version__ = get_version()

__all__ = ["get_version", "__version__"]
