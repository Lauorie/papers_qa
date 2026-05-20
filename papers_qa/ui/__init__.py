"""papers_qa.ui -- Gradio UI subsystem.

Public exports (lazy):
    build_theme    -- requires gradio
    make_chat_handler -- requires gradio (added in Task 5)
"""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["build_theme"]

if TYPE_CHECKING:
    from papers_qa.ui.theme import build_theme  # noqa: F401


def __getattr__(name: str):
    if name == "build_theme":
        from papers_qa.ui.theme import build_theme as _build_theme

        return _build_theme
    raise AttributeError(f"module 'papers_qa.ui' has no attribute {name!r}")
