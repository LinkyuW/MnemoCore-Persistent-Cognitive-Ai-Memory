"""MnemoCore v3 stdio MCP server package.

The names below are resolved lazily so ``python -m mnemocore.mcp.v3_stdio``
does not import the server module twice (once as a package attribute, once as
``__main__``), which printed a ``RuntimeWarning`` into every MCP host's stderr.
"""

from typing import Any

__all__ = ["DEFAULT_DB_PATH", "main"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import v3_stdio

        return getattr(v3_stdio, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
