"""Tests for papers_qa.ui.theme."""
from __future__ import annotations

import gradio as gr

from papers_qa.ui.theme import build_theme


def test_build_theme_returns_base_subclass():
    theme = build_theme()
    assert isinstance(theme, gr.themes.Base)


def test_build_theme_sets_claude_palette():
    theme = build_theme()
    # Gradio 6.14: to_dict() nests tokens under "theme"
    raw = theme.to_dict()
    d = raw.get("theme", raw)
    # body bg in dark-mode-disabled context (we run as light)
    assert d.get("body_background_fill") == "#FAF9F5"
    assert d.get("body_text_color") == "#3D3D3A"
    # accent
    assert d.get("color_accent") == "#C96442" or d.get("color_accent_soft", "").startswith(
        "rgba(201, 100, 66"
    )
