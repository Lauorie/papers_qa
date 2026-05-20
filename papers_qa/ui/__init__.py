"""papers_qa.ui -- Gradio UI subsystem.

Public exports (lazy):
    build_theme       -- requires gradio
    make_chat_handler -- requires gradio
"""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["build_theme", "make_chat_handler"]

if TYPE_CHECKING:
    from papers_qa.ui.handler import make_chat_handler  # noqa: F401
    from papers_qa.ui.theme import build_theme  # noqa: F401


def __getattr__(name: str):
    if name == "build_theme":
        from papers_qa.ui.theme import build_theme as _build_theme

        return _build_theme
    if name == "make_chat_handler":
        from papers_qa.ui.handler import make_chat_handler as _make_handler

        return _make_handler
    raise AttributeError(f"module 'papers_qa.ui' has no attribute {name!r}")
