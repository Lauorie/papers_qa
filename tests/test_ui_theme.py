"""Tests for papers_qa.ui.theme."""
from __future__ import annotations

import gradio as gr

from papers_qa.ui.theme import (
    ACCENT,
    ACCENT_HOVER,
    BG,
    CARD,
    CODE_BG,
    TEXT,
    TEXT_MUTED,
    build_theme,
)


def _tokens(theme: gr.themes.Base) -> dict:
    """Pull the token dict out of the Gradio 6.14 to_dict() shape."""
    raw = theme.to_dict()
    return raw.get("theme", raw)


def test_build_theme_returns_base_subclass():
    theme = build_theme()
    assert isinstance(theme, gr.themes.Base)


def test_build_theme_body_uses_claude_cream():
    tokens = _tokens(build_theme())
    assert tokens.get("body_background_fill") == BG
    assert tokens.get("body_text_color") == TEXT
    assert tokens.get("body_text_color_subdued") == TEXT_MUTED


def test_build_theme_buttons_use_accent_orange():
    tokens = _tokens(build_theme())
    assert tokens.get("button_primary_background_fill") == ACCENT
    assert tokens.get("button_primary_background_fill_hover") == ACCENT_HOVER


def test_build_theme_code_block_uses_warm_beige():
    tokens = _tokens(build_theme())
    assert tokens.get("code_background_fill") == CODE_BG
    assert tokens.get("input_background_fill") == CARD
