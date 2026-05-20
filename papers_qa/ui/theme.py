"""Claude-style theme tokens for the papers_qa Gradio app.

Colors are measured against the live claude.ai DOM as of 2026-05.
We target LIGHT mode (no dark-mode tokens) because Claude's UI is light.
"""
from __future__ import annotations

import gradio as gr

# Palette (single source of truth -- also referenced from css.py)
BG = "#FAF9F5"
PANEL = "#F5F4ED"
CARD = "#FFFCF5"
CODE_BG = "#EEEDE3"
TEXT = "#3D3D3A"
TEXT_MUTED = "#6B6B66"
ACCENT = "#C96442"
ACCENT_HOVER = "#B85734"
BORDER = "rgba(0, 0, 0, 0.06)"

# Accent rgba derivatives (extracted to avoid duplicated string literals).
ACCENT_SUBDUED = "rgba(201, 100, 66, 0.40)"  # used by border_color_accent_subdued
ACCENT_SOFT = "rgba(201, 100, 66, 0.10)"  # used by color_accent_soft
FOCUS_RING = "rgba(201, 100, 66, 0.35)"  # kept for css.py to import  # noqa: F401

# Neutral helpers reused across button/input tokens.
WHITE = "#FFFFFF"
TRANSPARENT = "transparent"
HOVER_OVERLAY = "rgba(0, 0, 0, 0.04)"
HOVER_BORDER = "rgba(0, 0, 0, 0.10)"
HOVER_BORDER_STRONG = "rgba(0, 0, 0, 0.12)"


def build_theme() -> gr.themes.Base:
    """Return a Gradio Base theme configured with the Claude palette.

    All tokens are set on the LIGHT variants. We intentionally do not set
    *_dark tokens: Gradio's auto dark-mode would only fire if a user's
    browser is in dark mode AND we left the dark variants unset. Our CSS
    forces the .light class to override that case (see css.py).
    """
    return gr.themes.Base(
        primary_hue="orange",
        secondary_hue="orange",
        neutral_hue="stone",
        radius_size="md",
    ).set(
        # Body
        body_background_fill=BG,
        body_text_color=TEXT,
        body_text_color_subdued=TEXT_MUTED,
        # Backgrounds
        background_fill_primary=PANEL,
        background_fill_secondary=BG,
        # Blocks
        block_background_fill=PANEL,
        block_border_color=BORDER,
        block_label_background_fill=BG,
        block_label_text_color=TEXT_MUTED,
        block_title_text_color=TEXT,
        # Borders + accent
        border_color_primary=BORDER,
        border_color_accent=ACCENT,
        border_color_accent_subdued=ACCENT_SUBDUED,
        color_accent_soft=ACCENT_SOFT,
        # Code & links
        code_background_fill=CODE_BG,
        link_text_color=ACCENT,
        link_text_color_hover=ACCENT_HOVER,
        link_text_color_active=ACCENT,
        link_text_color_visited=ACCENT,
        # Inputs
        input_background_fill=CARD,
        input_background_fill_focus=CARD,
        input_background_fill_hover=CARD,
        input_border_color=BORDER,
        input_border_color_focus=ACCENT,
        input_border_color_hover=HOVER_BORDER,
        # Buttons
        button_primary_background_fill=ACCENT,
        button_primary_background_fill_hover=ACCENT_HOVER,
        button_primary_text_color=WHITE,
        button_primary_border_color=TRANSPARENT,
        button_secondary_background_fill=TRANSPARENT,
        button_secondary_background_fill_hover=HOVER_OVERLAY,
        button_secondary_text_color=TEXT_MUTED,
        button_secondary_text_color_hover=TEXT,
        button_secondary_border_color=BORDER,
        button_secondary_border_color_hover=HOVER_BORDER_STRONG,
        # Panels (accordion etc.)
        panel_background_fill=PANEL,
        panel_border_color=BORDER,
    )
