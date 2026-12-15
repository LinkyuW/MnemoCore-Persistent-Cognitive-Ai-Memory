"""MnemoCore v3 CLI package.

``main`` is resolved lazily: importing :mod:`mnemocore.cli.v3_cli` eagerly here
made ``python -m mnemocore.cli.v3_cli`` import the module twice (as
``mnemocore.cli.v3_cli`` and as ``__main__``) and print a ``RuntimeWarning`` on
stderr before any output.
"""

from typing import Any

__all__ = ["main"]


def __getattr__(name: str) -> Any:
    if name == "main":
        from .v3_cli import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
