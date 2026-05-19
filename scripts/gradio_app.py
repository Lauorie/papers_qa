"""Gradio web UI for papers_qa.

Run:
    python scripts/gradio_app.py                    # local
    python scripts/gradio_app.py --share            # public *.gradio.live link
    python scripts/gradio_app.py --share --port 7860 --host 0.0.0.0

Env vars (CLI flags override):
    PAPERS_QA_GRADIO_SHARE=true|false
    PAPERS_QA_GRADIO_PORT=7860
    PAPERS_QA_GRADIO_HOST=127.0.0.1
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections.abc import Iterator
from typing import Any

import gradio as gr

from papers_qa.config import PapersQAConfig
from papers_qa.runner import PapersQA
from papers_qa.streaming import build_history_text, stream_ask

log = logging.getLogger("gradio_app")


# =============================================================================
# Markdown / HTML rendering for the trace panel
# =============================================================================

_RESPONSE_TRUNCATE = 600
_STDOUT_TRUNCATE = 1500
_STDERR_TRUNCATE = 500


def _truncate(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[:n] + "\n… (truncated)"


def _escape_html(s: Any) -> str:
    text = "" if s is None else str(s)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


def _float_or_zero(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _render_trace_pre(content: str, extra_cls: str = "") -> str:
    cls = f"pq-pre {extra_cls}".strip()
    return f'<pre class="{cls}"><code>{_escape_html(content)}</code></pre>'


def render_iteration_md(n: int, evt: dict[str, Any]) -> str:
    """Render one iteration event as a cyber-HUD collapsible Markdown/HTML card."""
    iter_time = _float_or_zero(evt.get("iteration_time") or 0.0)
    response = str(evt.get("response") or "").strip()
    code_blocks = evt.get("code_blocks") or []
    try:
        block_count = len(code_blocks)
    except TypeError:
        code_blocks = []
        block_count = 0

    meta_chips = [f'<span class="pq-chip chip-time">T+{iter_time:.1f}s</span>']
    if response:
        meta_chips.append('<span class="pq-chip chip-model">MODEL</span>')
    if block_count:
        meta_chips.append(f'<span class="pq-chip chip-sub">SUB-CALL ×{block_count}</span>')
    else:
        meta_chips.append('<span class="pq-chip chip-idle">NO SUB-CALL</span>')

    parts: list[str] = [
        f"""
<section class="pq-iter-card">
    <div class="pq-iter-scan"></div>
    <header class="pq-iter-head">
        <div class="pq-iter-index"><span>ITER</span><strong>{n:02d}</strong></div>
        <div class="pq-iter-title">
            <span class="pq-kicker">REASONING CYCLE</span>
            <h3>迭代 {n}</h3>
        </div>
        <div class="pq-iter-meta">
            {"".join(meta_chips)}
        </div>
    </header>
"""
    ]

    if response:
        parts.append(
            f"""
    <article class="pq-trace-module pq-model-module">
        <div class="pq-module-head">
            <span class="pq-chip chip-model">MODEL</span>
            <strong>模型输出</strong>
            <em>response buffer</em>
        </div>
        {_render_trace_pre(_truncate(response, _RESPONSE_TRUNCATE), "pq-model-pre")}
    </article>
"""
        )

    for i, cb in enumerate(code_blocks, 1):
        code = str(cb.get("code") or "")
        stdout = str(cb.get("stdout") or "")
        stderr = str(cb.get("stderr") or "")
        final_answer = bool(cb.get("final_answer"))

        if stderr:
            state_cls = "has-error"
            state_chip = '<span class="pq-chip chip-stderr">STDERR</span>'
        elif final_answer:
            state_cls = "is-final"
            state_chip = '<span class="pq-chip chip-ready">ANSWER.READY</span>'
        elif stdout:
            state_cls = "is-clean"
            state_chip = '<span class="pq-chip chip-stdout">STDOUT</span>'
        else:
            state_cls = "is-clean"
            state_chip = '<span class="pq-chip chip-sub">SUB-CALL</span>'

        parts.append(
            f"""
    <details class="pq-code-block {state_cls}" open>
        <summary>
            <span class="pq-summary-left">
                <span class="pq-chip chip-repl">REPL</span>
                <strong>代码块 {i:02d}</strong>
            </span>
            <span class="pq-summary-right">{state_chip}</span>
        </summary>
        <div class="pq-code-body">
            <article class="pq-trace-module pq-repl-module">
                <div class="pq-module-head">
                    <span class="pq-chip chip-repl">REPL</span>
                    <strong>执行片段</strong>
                    <em>python sandbox</em>
                </div>
                {_render_trace_pre(code, "pq-code-pre")}
            </article>
"""
        )

        if stdout:
            parts.append(
                f"""
            <article class="pq-trace-module pq-stdout-module">
                <div class="pq-module-head">
                    <span class="pq-chip chip-stdout">STDOUT</span>
                    <strong>标准输出</strong>
                    <em>telemetry stream</em>
                </div>
                {_render_trace_pre(_truncate(stdout, _STDOUT_TRUNCATE), "pq-stdout-pre")}
            </article>
"""
            )

        if stderr:
            parts.append(
                f"""
            <article class="pq-trace-module pq-stderr-module">
                <div class="pq-module-head">
                    <span class="pq-chip chip-stderr">STDERR</span>
                    <strong>错误输出</strong>
                    <em>fault channel</em>
                </div>
                {_render_trace_pre(_truncate(stderr, _STDERR_TRUNCATE), "pq-stderr-pre")}
            </article>
"""
            )

        if final_answer:
            parts.append(
                """
            <div class="pq-ready-line">
                <span class="pq-ready-pulse"></span>
                <strong>answer.ready</strong>
                <code>= True</code>
            </div>
"""
            )

        parts.append(
            """
        </div>
    </details>
"""
        )

    if not response and not block_count:
        parts.append(
            """
    <div class="pq-null-payload">
        <span class="pq-chip chip-idle">EMPTY</span>
        <span>此轮事件没有可显示载荷。</span>
    </div>
"""
        )

    parts.append("</section>\n")
    return "".join(parts)


def render_error_md(msg: str) -> str:
    return f"""
<section class="pq-alert-card pq-alert-error">
    <header>
        <span class="pq-chip chip-error">ERROR</span>
        <strong>出错 / Execution Fault</strong>
    </header>
    {_render_trace_pre(str(msg), "pq-error-pre")}
</section>
"""


def render_timeout_md() -> str:
    return """
<section class="pq-alert-card pq-alert-timeout">
    <header>
        <span class="pq-chip chip-timeout">TIMEOUT</span>
        <strong>模型 600s 无响应</strong>
    </header>
    <p>请重试，或检查 API 端点状态。</p>
</section>
"""


# =============================================================================
# Chat handler (Gradio generator)
# =============================================================================


def _messages_to_pairs(history: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Convert OpenAI-style messages history to (user, bot) pairs for
    ``streaming.build_history_text``. Tolerates an unterminated trailing user
    turn (e.g., assistant slot still being filled in)."""
    pairs: list[tuple[str, str]] = []
    pending_user: str | None = None
    for m in history:
        role = m.get("role")
        content = m.get("content", "") or ""
        if role == "user":
            if pending_user is not None:
                pairs.append((pending_user, ""))
            pending_user = content
        elif role == "assistant":
            pairs.append((pending_user or "", content))
            pending_user = None
    if pending_user is not None:
        pairs.append((pending_user, ""))
    return pairs


def make_chat_handler(qa: PapersQA):
    """Return a Gradio generator handler closed over the shared PapersQA.

    Emits chat history in Gradio 5.x/6.x ``type="messages"`` format:
    ``list[{"role": "user"|"assistant", "content": str}]``.
    """

    def handler(
        message: str,
        history: list[dict[str, str]],
    ) -> Iterator[tuple[list[dict[str, str]], str, str]]:
        message = message or ""
        history = list(history or [])

        if not message.strip():
            yield history, "", "请先输入问题。"
            return

        prior_pairs = _messages_to_pairs(history)
        prior_history_text = build_history_text(prior_pairs)

        # Show user turn immediately with an empty assistant slot.
        history_pending: list[dict[str, str]] = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": ""},
        ]
        trace_md = ""
        t0 = time.perf_counter()
        status = "▸ INIT · t+0.0s"
        yield history_pending, trace_md, status

        iter_count = 0

        try:
            for evt in stream_ask(qa, message, history_text=prior_history_text):
                etype = evt["type"]
                if etype == "iteration":
                    iter_count += 1
                    trace_md += render_iteration_md(iter_count, evt)
                    elapsed = time.perf_counter() - t0
                    status = f"▸ THINKING · iter={iter_count} · {elapsed:.1f}s"
                    yield history_pending, trace_md, status
                elif etype == "final":
                    final_answer = evt["answer"]
                    elapsed = evt.get("duration_s", time.perf_counter() - t0)
                    cost = evt.get("cost_usd")
                    cost_str = f" · ${cost:.4f}" if cost else ""
                    status = f"▸ DONE · iter={iter_count} · {elapsed:.1f}s{cost_str}"
                    final_history: list[dict[str, str]] = history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": final_answer},
                    ]
                    yield final_history, trace_md, status
                    return
                elif etype == "error":
                    trace_md += render_error_md(evt["error"])
                    elapsed = time.perf_counter() - t0
                    status = f"▸ ERROR · {elapsed:.1f}s"
                    err_history: list[dict[str, str]] = history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": f"❌ 出错：{evt['error']}"},
                    ]
                    yield err_history, trace_md, status
                    return
                elif etype == "timeout":
                    trace_md += render_timeout_md()
                    elapsed = time.perf_counter() - t0
                    status = f"▸ TIMEOUT · {elapsed:.1f}s"
                    to_history: list[dict[str, str]] = history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": "⚠️ 模型 600s 无响应，请重试"},
                    ]
                    yield to_history, trace_md, status
                    return
        except Exception as e:  # noqa: BLE001
            log.exception("Unexpected error in chat handler")
            trace_md += render_error_md(f"{type(e).__name__}: {e}")
            elapsed = time.perf_counter() - t0
            status = f"▸ ERROR · {elapsed:.1f}s"
            crash_history: list[dict[str, str]] = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": f"❌ 出错：{type(e).__name__}: {e}"},
            ]
            yield crash_history, trace_md, status

    return handler


# =============================================================================
# UI construction
# =============================================================================

_WAITING_TRACE = """
<div class="pq-trace-empty">
    <div class="pq-reticle" aria-hidden="true"><i></i><i></i><i></i></div>
    <div class="pq-empty-kicker">TRACE BUFFER ARMED</div>
    <div class="pq-empty-title">等待提问</div>
    <p>每一轮迭代会在这里实时打印。</p>
</div>
"""

_CSS = r"""
/* =====================================================================
   papers_qa · CYBER HUD / 科技感 skin
   ===================================================================== */

:root, .dark {
    --pq-bg-0: #020617;
    --pq-bg-1: #06101f;
    --pq-bg-2: #0b1326;
    --pq-panel: rgba(8, 16, 32, 0.72);
    --pq-panel-2: rgba(15, 23, 42, 0.58);
    --pq-glass: rgba(10, 18, 36, 0.62);
    --pq-cyan: #22d3ee;
    --pq-cyan-hot: #67e8f9;
    --pq-cyan-soft: rgba(34, 211, 238, 0.16);
    --pq-cyan-glow: rgba(34, 211, 238, 0.42);
    --pq-purple: #a78bfa;
    --pq-purple-glow: rgba(167, 139, 250, 0.38);
    --pq-pink: #f472b6;
    --pq-green: #34d399;
    --pq-amber: #fbbf24;
    --pq-red: #fb7185;
    --pq-text: #e5f6ff;
    --pq-text-dim: #93a4bc;
    --pq-text-mute: #64748b;
    --pq-border: rgba(34, 211, 238, 0.28);
    --pq-border-soft: rgba(148, 163, 184, 0.14);
    --pq-shadow: 0 24px 80px rgba(0, 0, 0, 0.46);
    --pq-font-ui: "Rajdhani", "Noto Sans SC", "Inter", system-ui, sans-serif;
    --pq-font-display: "Orbitron", "Rajdhani", "Noto Sans SC", system-ui, sans-serif;
    --pq-font-mono: "JetBrains Mono", "SFMono-Regular", "SF Mono", Consolas, monospace;
}

html,
body {
    background:
        radial-gradient(circle at 12% 12%, rgba(34, 211, 238, 0.14), transparent 31%),
        radial-gradient(circle at 86% 8%, rgba(167, 139, 250, 0.15), transparent 34%),
        radial-gradient(circle at 52% 105%, rgba(244, 114, 182, 0.10), transparent 36%),
        linear-gradient(135deg, #020617 0%, #06101f 45%, #0b1020 100%) !important;
    color: var(--pq-text) !important;
    color-scheme: dark;
    overflow-x: hidden;
}

body::before {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 9999;
    pointer-events: none;
    background:
        repeating-linear-gradient(
            to bottom,
            rgba(255, 255, 255, 0.000) 0px,
            rgba(255, 255, 255, 0.000) 2px,
            rgba(34, 211, 238, 0.035) 3px,
            rgba(34, 211, 238, 0.010) 4px
        );
    mix-blend-mode: screen;
    opacity: 0.44;
    animation: pq-scanlines 8s linear infinite;
}

body::after {
    content: "";
    position: fixed;
    inset: -20%;
    z-index: 0;
    pointer-events: none;
    background:
        linear-gradient(115deg, transparent 0 42%, rgba(34, 211, 238, 0.075) 47%, transparent 52% 100%),
        radial-gradient(circle at 25% 25%, rgba(34, 211, 238, 0.12), transparent 25%),
        radial-gradient(circle at 82% 70%, rgba(167, 139, 250, 0.10), transparent 28%);
    filter: blur(18px);
    transform: translate3d(0, 0, 0);
    animation: pq-nebula 16s ease-in-out infinite alternate;
}

::selection {
    background: rgba(34, 211, 238, 0.35);
    color: #ecfeff;
}

* {
    scrollbar-width: thin;
    scrollbar-color: rgba(34, 211, 238, 0.55) rgba(2, 6, 23, 0.35);
}
*::-webkit-scrollbar {
    width: 10px;
    height: 10px;
}
*::-webkit-scrollbar-track {
    background: rgba(2, 6, 23, 0.28);
    border-radius: 999px;
}
*::-webkit-scrollbar-thumb {
    background:
        linear-gradient(180deg, rgba(34, 211, 238, 0.78), rgba(167, 139, 250, 0.66));
    border: 2px solid rgba(2, 6, 23, 0.65);
    border-radius: 999px;
}
*::-webkit-scrollbar-thumb:hover {
    background:
        linear-gradient(180deg, rgba(103, 232, 249, 0.95), rgba(244, 114, 182, 0.80));
}
*::-webkit-scrollbar-corner {
    background: transparent;
}

.gradio-container {
    max-width: 1880px !important;
    margin: 0 auto !important;
    padding: 18px 24px 22px !important;
    position: relative;
    z-index: 2;
    font-family: var(--pq-font-ui) !important;
    letter-spacing: 0.01em;
}

.gradio-container * {
    box-sizing: border-box;
}

.gradio-container::before {
    content: "";
    position: fixed;
    inset: 0;
    z-index: -1;
    pointer-events: none;
    background-image:
        linear-gradient(rgba(34, 211, 238, 0.060) 1px, transparent 1px),
        linear-gradient(90deg, rgba(34, 211, 238, 0.060) 1px, transparent 1px),
        radial-gradient(rgba(167, 139, 250, 0.32) 1px, transparent 1px);
    background-size: 54px 54px, 54px 54px, 18px 18px;
    background-position: center;
    opacity: 0.32;
    mask-image: radial-gradient(circle at center, black 0%, transparent 78%);
}

.gradio-container::after {
    content: "";
    position: fixed;
    left: -10%;
    top: -50%;
    width: 120%;
    height: 40%;
    z-index: 0;
    pointer-events: none;
    background: linear-gradient(180deg, transparent, rgba(34, 211, 238, 0.08), transparent);
    transform: rotate(-7deg);
    animation: pq-global-sweep 10s ease-in-out infinite;
}

.gradio-container > * {
    position: relative;
    z-index: 1;
}

/* ===== Banner ==================================================== */

.cyber-banner {
    position: relative;
    isolation: isolate;
    overflow: hidden;
    min-height: 184px;
    padding: 24px 26px 18px;
    margin-bottom: 18px;
    border-radius: 28px;
    border: 1px solid rgba(34, 211, 238, 0.26);
    background:
        radial-gradient(circle at 12% 16%, rgba(34, 211, 238, 0.20), transparent 34%),
        radial-gradient(circle at 82% 24%, rgba(167, 139, 250, 0.20), transparent 38%),
        linear-gradient(135deg, rgba(5, 12, 27, 0.86), rgba(10, 18, 36, 0.70) 58%, rgba(24, 16, 52, 0.74));
    box-shadow:
        0 0 0 1px rgba(34, 211, 238, 0.09),
        0 32px 100px rgba(0, 0, 0, 0.50),
        0 0 48px rgba(34, 211, 238, 0.12),
        inset 0 1px 0 rgba(255, 255, 255, 0.12),
        inset 0 -1px 0 rgba(34, 211, 238, 0.14);
    backdrop-filter: blur(18px) saturate(130%);
}

.cyber-banner::before {
    content: "";
    position: absolute;
    inset: -2px;
    z-index: -1;
    padding: 2px;
    border-radius: inherit;
    background:
        conic-gradient(
            from 0deg,
            rgba(34, 211, 238, 0.10),
            rgba(34, 211, 238, 0.95),
            rgba(167, 139, 250, 0.85),
            rgba(244, 114, 182, 0.60),
            rgba(34, 211, 238, 0.10)
        );
    -webkit-mask:
        linear-gradient(#000 0 0) content-box,
        linear-gradient(#000 0 0);
    -webkit-mask-composite: xor;
    mask-composite: exclude;
    animation: pq-border-rotate 9s linear infinite;
}

.cyber-banner::after {
    content: "";
    position: absolute;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    background:
        linear-gradient(110deg, transparent 0 40%, rgba(103, 232, 249, 0.17) 48%, transparent 56% 100%),
        repeating-linear-gradient(
            90deg,
            rgba(34, 211, 238, 0.000) 0px,
            rgba(34, 211, 238, 0.000) 18px,
            rgba(34, 211, 238, 0.035) 19px,
            rgba(34, 211, 238, 0.000) 21px
        );
    transform: translateX(-125%);
    animation: pq-banner-sweep 6.8s ease-in-out infinite;
}

.banner-noise {
    position: absolute;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    opacity: 0.22;
    background-image:
        radial-gradient(circle at 20% 80%, rgba(255, 255, 255, 0.28) 0 1px, transparent 1.5px),
        radial-gradient(circle at 70% 20%, rgba(34, 211, 238, 0.25) 0 1px, transparent 1.5px);
    background-size: 38px 38px, 29px 29px;
    mix-blend-mode: screen;
}

.hud-corner {
    position: absolute;
    z-index: 3;
    width: 42px;
    height: 42px;
    pointer-events: none;
    opacity: 0.92;
    filter: drop-shadow(0 0 9px rgba(34, 211, 238, 0.62));
}
.hud-corner.tl {
    top: 12px;
    left: 12px;
    border-top: 2px solid var(--pq-cyan);
    border-left: 2px solid var(--pq-cyan);
}
.hud-corner.tr {
    top: 12px;
    right: 12px;
    border-top: 2px solid var(--pq-purple);
    border-right: 2px solid var(--pq-purple);
}
.hud-corner.bl {
    bottom: 12px;
    left: 12px;
    border-bottom: 2px solid var(--pq-purple);
    border-left: 2px solid var(--pq-purple);
}
.hud-corner.br {
    right: 12px;
    bottom: 12px;
    border-right: 2px solid var(--pq-cyan);
    border-bottom: 2px solid var(--pq-cyan);
}

.banner-grid {
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: minmax(420px, 1.22fr) minmax(360px, 0.78fr);
    gap: 28px;
    align-items: stretch;
}

.banner-identity {
    min-width: 0;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.banner-eyebrow,
.panel-kicker,
.pq-kicker {
    font-family: var(--pq-font-mono) !important;
    font-size: 11px;
    line-height: 1;
    color: var(--pq-cyan-hot);
    text-transform: uppercase;
    letter-spacing: 0.18em;
    text-shadow: 0 0 12px rgba(34, 211, 238, 0.50);
}

.banner-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    margin-right: 8px;
    border-radius: 999px;
    background: var(--pq-green);
    box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.13), 0 0 15px rgba(52, 211, 153, 0.95);
    animation: pq-pulse-dot 1.8s ease-in-out infinite;
    vertical-align: middle;
}

.banner-title {
    position: relative;
    display: inline-block;
    margin-top: 12px;
    font-family: var(--pq-font-display) !important;
    font-size: clamp(34px, 4.8vw, 66px);
    font-weight: 900;
    line-height: 0.96;
    letter-spacing: 0.08em;
    color: #e6fcff;
    text-transform: uppercase;
    text-shadow:
        0 0 12px rgba(34, 211, 238, 0.75),
        0 0 36px rgba(34, 211, 238, 0.26),
        0 0 62px rgba(167, 139, 250, 0.25);
}

.banner-title::before,
.banner-title::after {
    content: attr(data-text);
    position: absolute;
    inset: 0;
    pointer-events: none;
    opacity: 0;
}

.banner-title::before {
    color: var(--pq-cyan-hot);
    text-shadow: -2px 0 rgba(34, 211, 238, 0.86);
    animation: pq-glitch-a 4.2s infinite;
}

.banner-title::after {
    color: var(--pq-pink);
    text-shadow: 2px 0 rgba(244, 114, 182, 0.80);
    animation: pq-glitch-b 5.2s infinite;
}

.banner-subtitle {
    max-width: 820px;
    margin: 12px 0 0;
    color: var(--pq-text-dim);
    font-family: var(--pq-font-mono) !important;
    font-size: 12.5px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.banner-ticker {
    position: relative;
    max-width: 940px;
    margin-top: 18px;
    overflow: hidden;
    border-top: 1px solid rgba(34, 211, 238, 0.16);
    border-bottom: 1px solid rgba(34, 211, 238, 0.16);
    background: linear-gradient(90deg, rgba(34, 211, 238, 0.065), transparent 26%, rgba(167, 139, 250, 0.045));
    mask-image: linear-gradient(90deg, transparent, black 9%, black 91%, transparent);
}

.banner-ticker span {
    display: inline-block;
    padding: 8px 0;
    white-space: nowrap;
    color: rgba(229, 246, 255, 0.80);
    font-family: var(--pq-font-mono) !important;
    font-size: 11px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    animation: pq-ticker 28s linear infinite;
}

.banner-metrics {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    align-content: center;
}

.metric {
    position: relative;
    min-width: 0;
    padding: 14px 14px 12px;
    overflow: hidden;
    border: 1px solid rgba(34, 211, 238, 0.22);
    border-radius: 18px;
    background:
        linear-gradient(135deg, rgba(15, 23, 42, 0.70), rgba(2, 6, 23, 0.35)),
        radial-gradient(circle at 100% 0%, rgba(34, 211, 238, 0.13), transparent 42%);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.09),
        0 0 20px rgba(34, 211, 238, 0.07);
    backdrop-filter: blur(14px);
}

.metric::before,
.metric::after {
    content: "";
    position: absolute;
    width: 18px;
    height: 18px;
    pointer-events: none;
}
.metric::before {
    top: 7px;
    left: 7px;
    border-top: 1px solid rgba(34, 211, 238, 0.78);
    border-left: 1px solid rgba(34, 211, 238, 0.78);
}
.metric::after {
    right: 7px;
    bottom: 7px;
    border-right: 1px solid rgba(167, 139, 250, 0.70);
    border-bottom: 1px solid rgba(167, 139, 250, 0.70);
}

.metric .k {
    display: block;
    color: var(--pq-text-mute);
    font-family: var(--pq-font-mono) !important;
    font-size: 10px;
    letter-spacing: 0.18em;
    text-transform: uppercase;
}

.metric strong {
    display: block;
    min-width: 0;
    margin-top: 6px;
    overflow: hidden;
    color: var(--pq-cyan-hot);
    font-family: var(--pq-font-display) !important;
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-overflow: ellipsis;
    text-shadow: 0 0 14px rgba(34, 211, 238, 0.48);
    white-space: nowrap;
}

.metric em {
    display: block;
    margin-top: 4px;
    color: rgba(147, 164, 188, 0.84);
    font-family: var(--pq-font-mono) !important;
    font-size: 10px;
    font-style: normal;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

.metric-bars {
    display: flex;
    gap: 4px;
    align-items: end;
    height: 20px;
    margin-top: 10px;
}
.metric-bars i {
    display: block;
    width: 7px;
    border-radius: 999px;
    background: linear-gradient(180deg, var(--pq-cyan-hot), rgba(34, 211, 238, 0.12));
    box-shadow: 0 0 12px rgba(34, 211, 238, 0.42);
    animation: pq-eq 1.4s ease-in-out infinite;
}
.metric-bars i:nth-child(1) { height: 8px; animation-delay: 0.0s; }
.metric-bars i:nth-child(2) { height: 14px; animation-delay: 0.15s; }
.metric-bars i:nth-child(3) { height: 19px; animation-delay: 0.30s; }
.metric-bars i:nth-child(4) { height: 12px; animation-delay: 0.45s; }

/* ===== Panels ==================================================== */

.main-stretch {
    gap: 18px !important;
    align-items: stretch !important;
}

.chat-deck,
.trace-deck {
    position: relative;
    min-width: 0;
    padding: 14px !important;
    overflow: hidden;
    border: 1px solid rgba(34, 211, 238, 0.20);
    border-radius: 24px;
    background:
        linear-gradient(145deg, rgba(8, 16, 32, 0.76), rgba(8, 13, 27, 0.54)),
        radial-gradient(circle at 20% 0%, rgba(34, 211, 238, 0.10), transparent 42%),
        radial-gradient(circle at 95% 12%, rgba(167, 139, 250, 0.10), transparent 34%);
    box-shadow:
        var(--pq-shadow),
        inset 0 1px 0 rgba(255, 255, 255, 0.085),
        inset 0 0 0 1px rgba(255, 255, 255, 0.025);
    backdrop-filter: blur(18px) saturate(132%);
}

.chat-deck::before,
.trace-deck::before,
.input-console::before {
    content: "";
    position: absolute;
    inset: -2px;
    z-index: 0;
    padding: 2px;
    border-radius: inherit;
    pointer-events: none;
    background:
        conic-gradient(
            from 90deg,
            rgba(34, 211, 238, 0.02),
            rgba(34, 211, 238, 0.62),
            rgba(167, 139, 250, 0.50),
            rgba(244, 114, 182, 0.34),
            rgba(34, 211, 238, 0.02)
        );
    -webkit-mask:
        linear-gradient(#000 0 0) content-box,
        linear-gradient(#000 0 0);
    -webkit-mask-composite: xor;
    mask-composite: exclude;
    opacity: 0.76;
    animation: pq-border-rotate 12s linear infinite;
}

.chat-deck::after,
.trace-deck::after {
    content: "";
    position: absolute;
    inset: 10px;
    z-index: 0;
    pointer-events: none;
    border-radius: 18px;
    background:
        linear-gradient(var(--pq-cyan), var(--pq-cyan)) left top / 42px 1px no-repeat,
        linear-gradient(var(--pq-cyan), var(--pq-cyan)) left top / 1px 42px no-repeat,
        linear-gradient(var(--pq-purple), var(--pq-purple)) right top / 42px 1px no-repeat,
        linear-gradient(var(--pq-purple), var(--pq-purple)) right top / 1px 42px no-repeat,
        linear-gradient(var(--pq-purple), var(--pq-purple)) left bottom / 42px 1px no-repeat,
        linear-gradient(var(--pq-purple), var(--pq-purple)) left bottom / 1px 42px no-repeat,
        linear-gradient(var(--pq-cyan), var(--pq-cyan)) right bottom / 42px 1px no-repeat,
        linear-gradient(var(--pq-cyan), var(--pq-cyan)) right bottom / 1px 42px no-repeat;
    opacity: 0.62;
    filter: drop-shadow(0 0 8px rgba(34, 211, 238, 0.38));
}

.chat-deck > *,
.trace-deck > *,
.input-console > * {
    position: relative;
    z-index: 1;
}

.panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    min-height: 48px;
    margin-bottom: 12px;
    padding: 6px 6px 12px;
    border-bottom: 1px solid rgba(34, 211, 238, 0.15);
}

.panel-header strong {
    display: block;
    margin-top: 6px;
    color: var(--pq-text);
    font-family: var(--pq-font-display) !important;
    font-size: 17px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    text-shadow: 0 0 16px rgba(34, 211, 238, 0.32);
}

.signal-bars {
    display: inline-flex;
    gap: 4px;
    align-items: end;
    height: 24px;
    padding: 3px 0;
}
.signal-bars i {
    display: block;
    width: 5px;
    border-radius: 999px;
    background: linear-gradient(180deg, var(--pq-cyan-hot), var(--pq-purple));
    box-shadow: 0 0 10px rgba(34, 211, 238, 0.58);
    animation: pq-eq 1.3s ease-in-out infinite;
}
.signal-bars i:nth-child(1) { height: 7px; animation-delay: 0.0s; }
.signal-bars i:nth-child(2) { height: 14px; animation-delay: 0.1s; }
.signal-bars i:nth-child(3) { height: 22px; animation-delay: 0.2s; }
.signal-bars i:nth-child(4) { height: 11px; animation-delay: 0.3s; }

/* ===== Chatbot =================================================== */

.pq-chatbot {
    position: relative !important;
    overflow: hidden !important;
    border: 1px solid rgba(34, 211, 238, 0.23) !important;
    border-radius: 20px !important;
    background:
        linear-gradient(180deg, rgba(2, 6, 23, 0.48), rgba(5, 12, 27, 0.74)),
        radial-gradient(circle at 20% 0%, rgba(34, 211, 238, 0.10), transparent 38%),
        radial-gradient(circle at 90% 92%, rgba(167, 139, 250, 0.10), transparent 42%) !important;
    box-shadow:
        inset 0 0 0 1px rgba(255, 255, 255, 0.035),
        inset 0 0 42px rgba(34, 211, 238, 0.035),
        0 0 26px rgba(34, 211, 238, 0.06) !important;
}

.pq-chatbot::before {
    content: "";
    position: absolute;
    inset: 0;
    z-index: 3;
    pointer-events: none;
    background:
        linear-gradient(180deg, rgba(34, 211, 238, 0.055), transparent 7%, transparent 93%, rgba(167, 139, 250, 0.045)),
        repeating-linear-gradient(
            to bottom,
            transparent 0px,
            transparent 8px,
            rgba(34, 211, 238, 0.025) 9px,
            transparent 10px
        );
    opacity: 0.55;
    mix-blend-mode: screen;
}

.pq-chatbot,
.pq-chatbot > div {
    min-height: 70vh !important;
}

.pq-chatbot .bubble-wrap,
.pq-chatbot .panel-wrap,
.pq-chatbot .wrap {
    height: 100% !important;
}

.pq-chatbot .message,
.pq-chatbot .bubble {
    border-radius: 16px !important;
    font-family: var(--pq-font-ui) !important;
    font-size: 15px !important;
    line-height: 1.58 !important;
    box-shadow: 0 16px 36px rgba(0, 0, 0, 0.18) !important;
}

.pq-chatbot .user .message,
.pq-chatbot .message.user,
.pq-chatbot [data-testid="user"] .message,
.pq-chatbot [data-testid="user"] .bubble {
    border: 1px solid rgba(34, 211, 238, 0.34) !important;
    background:
        linear-gradient(135deg, rgba(34, 211, 238, 0.19), rgba(14, 165, 181, 0.10)) !important;
    color: #ecfeff !important;
}

.pq-chatbot .bot .message,
.pq-chatbot .message.bot,
.pq-chatbot [data-testid="bot"] .message,
.pq-chatbot [data-testid="bot"] .bubble {
    border: 1px solid rgba(167, 139, 250, 0.28) !important;
    background:
        linear-gradient(135deg, rgba(15, 23, 42, 0.90), rgba(49, 46, 129, 0.20)) !important;
    color: var(--pq-text) !important;
}

/* ===== Input console ============================================ */

.input-console {
    position: relative;
    margin-top: 12px !important;
    padding: 10px !important;
    overflow: hidden;
    border: 1px solid rgba(34, 211, 238, 0.22);
    border-radius: 20px;
    background:
        linear-gradient(135deg, rgba(2, 6, 23, 0.62), rgba(15, 23, 42, 0.42)),
        radial-gradient(circle at 0% 0%, rgba(34, 211, 238, 0.12), transparent 42%);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.075),
        0 0 32px rgba(34, 211, 238, 0.065);
}

.pq-prompt textarea,
textarea.pq-prompt,
.dark textarea {
    border-radius: 16px !important;
    border: 1px solid rgba(34, 211, 238, 0.22) !important;
    background: rgba(2, 6, 23, 0.64) !important;
    color: var(--pq-text) !important;
    font-family: var(--pq-font-mono) !important;
    font-size: 13px !important;
    letter-spacing: 0.02em;
    box-shadow:
        inset 0 0 24px rgba(34, 211, 238, 0.035),
        inset 0 1px 0 rgba(255, 255, 255, 0.045) !important;
}

.pq-prompt textarea::placeholder,
textarea.pq-prompt::placeholder,
.dark textarea::placeholder {
    color: rgba(147, 164, 188, 0.72) !important;
}

.pq-prompt textarea:focus,
textarea.pq-prompt:focus,
.dark textarea:focus,
.dark input[type="text"]:focus,
.dark input[type="search"]:focus {
    border-color: rgba(103, 232, 249, 0.95) !important;
    box-shadow:
        0 0 0 1px rgba(103, 232, 249, 0.45),
        0 0 22px rgba(34, 211, 238, 0.42),
        inset 0 0 26px rgba(34, 211, 238, 0.08) !important;
    animation: pq-input-pulse 1.8s ease-in-out infinite;
}

.pq-submit button,
button.pq-submit,
.dark .primary {
    position: relative !important;
    overflow: hidden !important;
    border: 0 !important;
    border-radius: 14px !important;
    color: #021018 !important;
    font-family: var(--pq-font-display) !important;
    font-weight: 900 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    background:
        linear-gradient(135deg, #67e8f9 0%, #22d3ee 44%, #a78bfa 100%) !important;
    box-shadow:
        0 0 0 1px rgba(255, 255, 255, 0.18) inset,
        0 0 22px rgba(34, 211, 238, 0.36),
        0 12px 34px rgba(34, 211, 238, 0.16) !important;
    clip-path: polygon(9px 0, 100% 0, 100% calc(100% - 9px), calc(100% - 9px) 100%, 0 100%, 0 9px);
}

.pq-submit button::before,
button.pq-submit::before {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(110deg, transparent 0 34%, rgba(255, 255, 255, 0.55) 48%, transparent 62%);
    transform: translateX(-120%);
    animation: pq-button-sheen 2.9s ease-in-out infinite;
}

.pq-submit button:hover,
button.pq-submit:hover,
.dark .primary:hover {
    transform: translateY(-1px);
    box-shadow:
        0 0 0 1px rgba(255, 255, 255, 0.24) inset,
        0 0 34px rgba(103, 232, 249, 0.58),
        0 18px 42px rgba(34, 211, 238, 0.20) !important;
}

.pq-clear button,
button.pq-clear {
    border-radius: 14px !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    color: var(--pq-text-dim) !important;
    font-family: var(--pq-font-display) !important;
    font-weight: 800 !important;
    letter-spacing: 0.10em !important;
    background: rgba(2, 6, 23, 0.30) !important;
}

.pq-clear button:hover,
button.pq-clear:hover {
    border-color: rgba(251, 113, 133, 0.55) !important;
    color: #fecdd3 !important;
    box-shadow: 0 0 18px rgba(251, 113, 133, 0.16) !important;
}

.example-drawer {
    margin-top: 12px !important;
    border-radius: 18px !important;
    border: 1px solid rgba(34, 211, 238, 0.16) !important;
    background: rgba(2, 6, 23, 0.36) !important;
}

.example-chip button,
button.example-chip {
    justify-content: flex-start !important;
    text-align: left !important;
    border: 1px solid rgba(34, 211, 238, 0.16) !important;
    border-radius: 12px !important;
    color: rgba(229, 246, 255, 0.86) !important;
    font-family: var(--pq-font-mono) !important;
    font-size: 12px !important;
    background: linear-gradient(90deg, rgba(34, 211, 238, 0.070), rgba(167, 139, 250, 0.040)) !important;
}

.example-chip button:hover,
button.example-chip:hover {
    border-color: rgba(34, 211, 238, 0.50) !important;
    color: var(--pq-cyan-hot) !important;
    box-shadow: 0 0 18px rgba(34, 211, 238, 0.12) !important;
}

/* ===== Trace panel ============================================== */

.trace-panel {
    position: relative;
    height: 70vh;
    max-height: 70vh;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    padding: 14px 14px 18px !important;
    border: 1px solid rgba(34, 211, 238, 0.22);
    border-radius: 20px;
    background:
        linear-gradient(180deg, rgba(2, 6, 23, 0.58), rgba(8, 13, 27, 0.78)),
        radial-gradient(circle at 8% 8%, rgba(34, 211, 238, 0.12), transparent 34%),
        radial-gradient(circle at 90% 18%, rgba(167, 139, 250, 0.12), transparent 38%);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.055),
        inset 0 0 48px rgba(34, 211, 238, 0.035),
        0 0 26px rgba(34, 211, 238, 0.06);
    font-family: var(--pq-font-mono) !important;
    font-size: 12.5px;
}

.trace-panel::before {
    content: "";
    position: sticky;
    top: 0;
    display: block;
    height: 0;
    z-index: 4;
    pointer-events: none;
    box-shadow: 0 0 34px 2px rgba(34, 211, 238, 0.24);
}

.trace-panel::after {
    content: "";
    position: absolute;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    background:
        repeating-linear-gradient(
            to bottom,
            rgba(34, 211, 238, 0.000) 0px,
            rgba(34, 211, 238, 0.000) 10px,
            rgba(34, 211, 238, 0.030) 11px,
            rgba(34, 211, 238, 0.000) 12px
        );
    opacity: 0.42;
    mix-blend-mode: screen;
}

.trace-panel > *,
.trace-panel .prose {
    position: relative;
    z-index: 1;
    max-width: none !important;
}

.trace-panel p {
    color: var(--pq-text-dim) !important;
}

.trace-panel h3 {
    margin: 0 !important;
    color: var(--pq-cyan-hot) !important;
    font-family: var(--pq-font-display) !important;
    font-size: 16px !important;
    font-weight: 900 !important;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    text-shadow: 0 0 14px rgba(34, 211, 238, 0.48);
}

.trace-panel code,
.trace-panel pre,
.pq-pre {
    font-family: var(--pq-font-mono) !important;
}

.pq-trace-empty {
    min-height: 430px;
    display: grid;
    place-items: center;
    align-content: center;
    gap: 10px;
    color: var(--pq-text-dim);
    text-align: center;
}

.pq-reticle {
    position: relative;
    width: 116px;
    height: 116px;
    margin-bottom: 8px;
    border: 1px solid rgba(34, 211, 238, 0.52);
    border-radius: 999px;
    box-shadow:
        0 0 28px rgba(34, 211, 238, 0.24),
        inset 0 0 24px rgba(34, 211, 238, 0.12);
    animation: pq-spin 12s linear infinite;
}

.pq-reticle::before,
.pq-reticle::after {
    content: "";
    position: absolute;
    inset: 14px;
    border-radius: inherit;
    border: 1px dashed rgba(167, 139, 250, 0.58);
}

.pq-reticle::after {
    inset: 41px;
    border-style: solid;
    border-color: rgba(52, 211, 153, 0.68);
    box-shadow: 0 0 18px rgba(52, 211, 153, 0.35);
}

.pq-reticle i {
    position: absolute;
    left: 50%;
    top: 50%;
    display: block;
    width: 1px;
    height: 104px;
    background: linear-gradient(180deg, transparent, rgba(34, 211, 238, 0.85), transparent);
    transform-origin: 50% 50%;
}
.pq-reticle i:nth-child(1) { transform: translate(-50%, -50%) rotate(0deg); }
.pq-reticle i:nth-child(2) { transform: translate(-50%, -50%) rotate(60deg); }
.pq-reticle i:nth-child(3) { transform: translate(-50%, -50%) rotate(120deg); }

.pq-empty-kicker {
    color: var(--pq-cyan-hot);
    font-family: var(--pq-font-mono) !important;
    font-size: 11px;
    letter-spacing: 0.22em;
    text-transform: uppercase;
}

.pq-empty-title {
    color: var(--pq-text);
    font-family: var(--pq-font-display) !important;
    font-size: 24px;
    font-weight: 900;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}

.pq-iter-card,
.pq-alert-card {
    position: relative;
    overflow: hidden;
    margin: 0 0 14px;
    padding: 15px;
    border: 1px solid rgba(34, 211, 238, 0.22);
    border-radius: 18px;
    background:
        linear-gradient(145deg, rgba(8, 16, 32, 0.82), rgba(2, 6, 23, 0.58)),
        radial-gradient(circle at 0% 0%, rgba(34, 211, 238, 0.13), transparent 34%),
        radial-gradient(circle at 100% 0%, rgba(167, 139, 250, 0.11), transparent 34%);
    box-shadow:
        0 18px 44px rgba(0, 0, 0, 0.24),
        inset 0 1px 0 rgba(255, 255, 255, 0.075),
        inset 0 0 30px rgba(34, 211, 238, 0.035);
}

.pq-iter-card::before,
.pq-alert-card::before {
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    background:
        linear-gradient(var(--pq-cyan), var(--pq-cyan)) left top / 28px 1px no-repeat,
        linear-gradient(var(--pq-cyan), var(--pq-cyan)) left top / 1px 28px no-repeat,
        linear-gradient(var(--pq-purple), var(--pq-purple)) right top / 28px 1px no-repeat,
        linear-gradient(var(--pq-purple), var(--pq-purple)) right top / 1px 28px no-repeat,
        linear-gradient(var(--pq-purple), var(--pq-purple)) left bottom / 28px 1px no-repeat,
        linear-gradient(var(--pq-purple), var(--pq-purple)) left bottom / 1px 28px no-repeat,
        linear-gradient(var(--pq-cyan), var(--pq-cyan)) right bottom / 28px 1px no-repeat,
        linear-gradient(var(--pq-cyan), var(--pq-cyan)) right bottom / 1px 28px no-repeat;
    opacity: 0.65;
}

.pq-iter-card::after,
.pq-alert-card::after {
    content: "";
    position: absolute;
    left: -30%;
    top: 0;
    width: 30%;
    height: 100%;
    pointer-events: none;
    background: linear-gradient(90deg, transparent, rgba(34, 211, 238, 0.09), transparent);
    transform: skewX(-18deg);
    animation: pq-card-sweep 5.2s ease-in-out infinite;
}

.pq-iter-scan {
    position: absolute;
    inset: 0;
    pointer-events: none;
    opacity: 0.50;
    background:
        linear-gradient(180deg, transparent, rgba(34, 211, 238, 0.075), transparent);
    transform: translateY(-100%);
    animation: pq-vertical-scan 4.6s ease-in-out infinite;
}

.pq-iter-head {
    position: relative;
    z-index: 1;
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    gap: 12px;
    align-items: center;
    margin-bottom: 12px;
}

.pq-iter-index {
    width: 58px;
    height: 58px;
    display: grid;
    place-items: center;
    border: 1px solid rgba(34, 211, 238, 0.36);
    border-radius: 16px;
    background:
        radial-gradient(circle, rgba(34, 211, 238, 0.16), transparent 72%),
        rgba(2, 6, 23, 0.55);
    box-shadow:
        inset 0 0 18px rgba(34, 211, 238, 0.08),
        0 0 18px rgba(34, 211, 238, 0.13);
}

.pq-iter-index span {
    display: block;
    color: var(--pq-text-mute);
    font-family: var(--pq-font-mono) !important;
    font-size: 9px;
    letter-spacing: 0.18em;
}

.pq-iter-index strong {
    display: block;
    color: var(--pq-cyan-hot);
    font-family: var(--pq-font-display) !important;
    font-size: 22px;
    line-height: 1;
    text-shadow: 0 0 12px rgba(34, 211, 238, 0.55);
}

.pq-iter-title {
    min-width: 0;
}

.pq-iter-meta {
    display: flex;
    flex-wrap: wrap;
    justify-content: flex-end;
    gap: 6px;
}

.pq-chip {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-height: 22px;
    padding: 4px 8px 3px;
    border: 1px solid rgba(34, 211, 238, 0.25);
    border-radius: 999px;
    background: rgba(2, 6, 23, 0.48);
    color: var(--pq-cyan-hot);
    font-family: var(--pq-font-mono) !important;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.10em;
    line-height: 1;
    text-transform: uppercase;
    white-space: nowrap;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.055);
}

.chip-time { color: #bae6fd; border-color: rgba(125, 211, 252, 0.38); }
.chip-model { color: #cffafe; border-color: rgba(34, 211, 238, 0.46); background: rgba(34, 211, 238, 0.10); }
.chip-repl { color: #ddd6fe; border-color: rgba(167, 139, 250, 0.46); background: rgba(167, 139, 250, 0.10); }
.chip-stdout { color: #bbf7d0; border-color: rgba(52, 211, 153, 0.46); background: rgba(52, 211, 153, 0.10); }
.chip-stderr,
.chip-error { color: #fecdd3; border-color: rgba(251, 113, 133, 0.55); background: rgba(251, 113, 133, 0.11); }
.chip-sub { color: #fde68a; border-color: rgba(251, 191, 36, 0.44); background: rgba(251, 191, 36, 0.10); }
.chip-ready { color: #bbf7d0; border-color: rgba(52, 211, 153, 0.58); background: rgba(52, 211, 153, 0.12); }
.chip-timeout { color: #fde68a; border-color: rgba(251, 191, 36, 0.58); background: rgba(251, 191, 36, 0.12); }
.chip-idle { color: #cbd5e1; border-color: rgba(148, 163, 184, 0.28); background: rgba(148, 163, 184, 0.07); }

.pq-trace-module {
    position: relative;
    z-index: 1;
    margin-top: 10px;
    padding: 11px;
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 14px;
    background:
        linear-gradient(135deg, rgba(2, 6, 23, 0.62), rgba(15, 23, 42, 0.36));
}

.pq-model-module { border-left: 2px solid var(--pq-cyan); }
.pq-repl-module { border-left: 2px solid var(--pq-purple); }
.pq-stdout-module { border-left: 2px solid var(--pq-green); }
.pq-stderr-module { border-left: 2px solid var(--pq-red); }

.pq-module-head {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}

.pq-module-head strong {
    color: var(--pq-text) !important;
    font-family: var(--pq-font-ui) !important;
    font-size: 13px;
    letter-spacing: 0.06em;
}

.pq-module-head em {
    margin-left: auto;
    color: var(--pq-text-mute);
    font-family: var(--pq-font-mono) !important;
    font-size: 10px;
    font-style: normal;
    letter-spacing: 0.10em;
    text-transform: uppercase;
}

.pq-pre,
.trace-panel pre {
    position: relative;
    margin: 0 !important;
    padding: 12px 13px !important;
    overflow-x: auto !important;
    white-space: pre-wrap !important;
    word-break: break-word !important;
    border: 1px solid rgba(34, 211, 238, 0.15) !important;
    border-radius: 12px !important;
    background:
        linear-gradient(180deg, rgba(2, 6, 23, 0.88), rgba(3, 7, 18, 0.82)) !important;
    color: #dffcff !important;
    box-shadow:
        inset 0 0 24px rgba(34, 211, 238, 0.035),
        inset 0 1px 0 rgba(255, 255, 255, 0.035) !important;
}

.pq-pre code,
.trace-panel pre code {
    color: inherit !important;
    font-size: 11.5px !important;
    line-height: 1.62 !important;
}

.pq-model-pre { color: #cffafe !important; }
.pq-code-pre { color: #ddd6fe !important; }
.pq-stdout-pre { color: #bbf7d0 !important; }
.pq-stderr-pre,
.pq-error-pre { color: #fecdd3 !important; }

.pq-code-block {
    position: relative;
    z-index: 1;
    margin-top: 12px;
    overflow: hidden;
    border: 1px solid rgba(167, 139, 250, 0.24);
    border-radius: 16px;
    background:
        linear-gradient(135deg, rgba(15, 23, 42, 0.54), rgba(2, 6, 23, 0.42));
}

.pq-code-block.has-error {
    border-color: rgba(251, 113, 133, 0.36);
    box-shadow: 0 0 22px rgba(251, 113, 133, 0.08);
}

.pq-code-block.is-final {
    border-color: rgba(52, 211, 153, 0.34);
    box-shadow: 0 0 22px rgba(52, 211, 153, 0.08);
}

.pq-code-block summary {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    min-height: 42px;
    padding: 10px 12px;
    cursor: pointer;
    user-select: none;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    background:
        linear-gradient(90deg, rgba(167, 139, 250, 0.10), transparent 72%);
}

.pq-code-block summary::-webkit-details-marker {
    display: none;
}

.pq-code-block summary::after {
    content: "⌄";
    color: var(--pq-cyan-hot);
    font-family: var(--pq-font-display) !important;
    font-size: 16px;
    transition: transform 0.18s ease;
    text-shadow: 0 0 12px rgba(34, 211, 238, 0.55);
}

.pq-code-block[open] summary::after {
    transform: rotate(180deg);
}

.pq-summary-left,
.pq-summary-right {
    display: inline-flex;
    align-items: center;
    gap: 8px;
}

.pq-summary-left strong {
    color: var(--pq-text) !important;
    font-family: var(--pq-font-display) !important;
    font-size: 13px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.pq-code-body {
    padding: 11px;
}

.pq-ready-line {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 10px;
    padding: 10px 12px;
    border: 1px solid rgba(52, 211, 153, 0.28);
    border-radius: 13px;
    background:
        linear-gradient(90deg, rgba(52, 211, 153, 0.12), rgba(34, 211, 238, 0.04));
    color: #bbf7d0;
    font-family: var(--pq-font-mono) !important;
    font-size: 12px;
}

.pq-ready-line code {
    color: #dcfce7 !important;
}

.pq-ready-pulse {
    width: 9px;
    height: 9px;
    border-radius: 999px;
    background: var(--pq-green);
    box-shadow: 0 0 16px rgba(52, 211, 153, 0.80);
    animation: pq-pulse-dot 1.4s ease-in-out infinite;
}

.pq-null-payload {
    position: relative;
    z-index: 1;
    display: flex;
    gap: 10px;
    align-items: center;
    margin-top: 10px;
    color: var(--pq-text-dim);
}

.pq-alert-card header {
    position: relative;
    z-index: 1;
    display: flex;
    gap: 10px;
    align-items: center;
    margin-bottom: 10px;
}

.pq-alert-card header strong {
    color: var(--pq-text) !important;
    font-family: var(--pq-font-display) !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.pq-alert-error {
    border-color: rgba(251, 113, 133, 0.36);
    background:
        linear-gradient(145deg, rgba(69, 10, 10, 0.25), rgba(2, 6, 23, 0.70)),
        radial-gradient(circle at 0% 0%, rgba(251, 113, 133, 0.14), transparent 34%);
}

.pq-alert-timeout {
    border-color: rgba(251, 191, 36, 0.34);
    background:
        linear-gradient(145deg, rgba(69, 46, 10, 0.22), rgba(2, 6, 23, 0.70)),
        radial-gradient(circle at 0% 0%, rgba(251, 191, 36, 0.13), transparent 34%);
}

/* ===== Status bar =============================================== */

.status-bar {
    position: relative;
    overflow: hidden;
    margin-top: 16px;
    padding: 13px 18px 13px 42px;
    border: 1px solid rgba(34, 211, 238, 0.23);
    border-radius: 18px;
    background:
        linear-gradient(90deg, rgba(34, 211, 238, 0.12), rgba(167, 139, 250, 0.055), rgba(2, 6, 23, 0.30)),
        rgba(2, 6, 23, 0.54);
    box-shadow:
        0 0 28px rgba(34, 211, 238, 0.08),
        inset 0 1px 0 rgba(255, 255, 255, 0.07);
    backdrop-filter: blur(16px);
}

.status-bar::before {
    content: "";
    position: absolute;
    left: 18px;
    top: 50%;
    width: 10px;
    height: 10px;
    border-radius: 999px;
    background: var(--pq-cyan-hot);
    box-shadow:
        0 0 0 5px rgba(34, 211, 238, 0.10),
        0 0 18px rgba(34, 211, 238, 0.92);
    transform: translateY(-50%);
    animation: pq-pulse-dot 1.5s ease-in-out infinite;
}

.status-bar::after {
    content: "";
    position: absolute;
    top: 0;
    left: -45%;
    width: 42%;
    height: 100%;
    pointer-events: none;
    background: linear-gradient(90deg, transparent, rgba(103, 232, 249, 0.18), transparent);
    transform: skewX(-20deg);
    animation: pq-status-sweep 3.8s linear infinite;
}

.status-bar p {
    position: relative;
    z-index: 1;
    margin: 0 !important;
    color: var(--pq-cyan-hot) !important;
    font-family: var(--pq-font-mono) !important;
    font-size: 12.5px !important;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

/* ===== Gradio internals polish ================================= */

.dark .block,
.dark .panel,
.dark .form {
    border-color: rgba(34, 211, 238, 0.16) !important;
}

.dark label,
.dark .label-wrap {
    color: var(--pq-text-dim) !important;
    font-family: var(--pq-font-mono) !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.dark a {
    color: var(--pq-cyan-hot) !important;
}

.dark a:hover {
    color: #cffafe !important;
    text-shadow: 0 0 10px rgba(34, 211, 238, 0.55);
}

/* ===== Animations =============================================== */

@keyframes pq-scanlines {
    from { background-position: 0 0; }
    to { background-position: 0 32px; }
}

@keyframes pq-nebula {
    0% { transform: translate3d(-1.5%, -1%, 0) scale(1); opacity: 0.78; }
    100% { transform: translate3d(1.2%, 1.6%, 0) scale(1.04); opacity: 1; }
}

@keyframes pq-global-sweep {
    0%, 26% { transform: translateY(-160%) rotate(-7deg); opacity: 0; }
    42% { opacity: 1; }
    70%, 100% { transform: translateY(360%) rotate(-7deg); opacity: 0; }
}

@keyframes pq-border-rotate {
    to { transform: rotate(360deg); }
}

@keyframes pq-banner-sweep {
    0%, 42% { transform: translateX(-125%); opacity: 0; }
    55% { opacity: 1; }
    78%, 100% { transform: translateX(125%); opacity: 0; }
}

@keyframes pq-ticker {
    from { transform: translateX(0); }
    to { transform: translateX(-50%); }
}

@keyframes pq-pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.48; transform: scale(0.74); }
}

@keyframes pq-eq {
    0%, 100% { transform: scaleY(0.78); filter: brightness(0.9); }
    50% { transform: scaleY(1.18); filter: brightness(1.35); }
}

@keyframes pq-glitch-a {
    0%, 88%, 100% { opacity: 0; clip-path: inset(0 0 0 0); transform: translate(0); }
    90% { opacity: 0.82; clip-path: inset(16% 0 64% 0); transform: translate(-2px, -1px); }
    92% { opacity: 0.58; clip-path: inset(72% 0 10% 0); transform: translate(2px, 1px); }
    94% { opacity: 0; transform: translate(0); }
}

@keyframes pq-glitch-b {
    0%, 82%, 100% { opacity: 0; clip-path: inset(0 0 0 0); transform: translate(0); }
    84% { opacity: 0.70; clip-path: inset(42% 0 36% 0); transform: translate(2px, 1px); }
    86% { opacity: 0.42; clip-path: inset(4% 0 82% 0); transform: translate(-1px, -1px); }
    88% { opacity: 0; transform: translate(0); }
}

@keyframes pq-input-pulse {
    0%, 100% { box-shadow: 0 0 0 1px rgba(103, 232, 249, 0.34), 0 0 18px rgba(34, 211, 238, 0.28), inset 0 0 22px rgba(34, 211, 238, 0.06); }
    50% { box-shadow: 0 0 0 1px rgba(103, 232, 249, 0.72), 0 0 34px rgba(34, 211, 238, 0.55), inset 0 0 30px rgba(34, 211, 238, 0.12); }
}

@keyframes pq-button-sheen {
    0%, 42% { transform: translateX(-125%); }
    72%, 100% { transform: translateX(125%); }
}

@keyframes pq-spin {
    to { transform: rotate(360deg); }
}

@keyframes pq-card-sweep {
    0%, 45% { left: -35%; opacity: 0; }
    58% { opacity: 1; }
    82%, 100% { left: 120%; opacity: 0; }
}

@keyframes pq-vertical-scan {
    0%, 35% { transform: translateY(-100%); opacity: 0; }
    50% { opacity: 0.9; }
    75%, 100% { transform: translateY(100%); opacity: 0; }
}

@keyframes pq-status-sweep {
    from { left: -45%; }
    to { left: 120%; }
}

/* ===== Responsive =============================================== */

@media (max-width: 1160px) {
    .banner-grid {
        grid-template-columns: 1fr;
    }
    .banner-metrics {
        grid-template-columns: repeat(4, minmax(0, 1fr));
    }
}

@media (max-width: 820px) {
    .gradio-container {
        padding: 12px !important;
    }
    .cyber-banner {
        padding: 20px 18px 16px;
        border-radius: 22px;
    }
    .banner-metrics {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .banner-title {
        font-size: clamp(30px, 11vw, 48px);
    }
    .pq-chatbot,
    .trace-panel {
        height: 62vh !important;
        max-height: 62vh !important;
    }
    .pq-iter-head {
        grid-template-columns: auto minmax(0, 1fr);
    }
    .pq-iter-meta {
        grid-column: 1 / -1;
        justify-content: flex-start;
    }
}

@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        scroll-behavior: auto !important;
    }
}
"""

# JS forces dark mode so the theme tokens (background, text) take dark values
# even if the user's browser is in light mode. Fonts are loaded via <head>, not
# theme font tuples, avoiding Gradio Theme equality issues.
_HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Noto+Sans+SC:wght@400;500;700&family=Orbitron:wght@500;700;900&family=Rajdhani:wght@500;600;700&display=swap" rel="stylesheet">
<script>
(() => {
    const forceDark = () => {
        document.documentElement.classList.add("dark");
        document.documentElement.style.colorScheme = "dark";
        if (document.body) {
            document.body.classList.add("dark");
            document.body.style.colorScheme = "dark";
        }
    };
    forceDark();
    window.addEventListener("DOMContentLoaded", forceDark);
})();
</script>
"""

_EXAMPLES = [
    "Agarwal 2024 这篇论文里 GKD 与 SeqKD 在训练数据上的核心差异是什么？",
    "Hoffmann 2022 的 Chinchilla scaling law 主要结论是什么？用一段话概括。",
    "DeepSeek-R1 论文里用了什么 RL 算法？",
    "这批论文里讨论 MoE 路由的有哪些？列出前 3 个 paper_id。",
]


def build_demo(qa: PapersQA, banner_title: str = "papers_qa") -> gr.Blocks:
    handler = make_chat_handler(qa)
    n_papers = len(qa.papers)
    model_name = qa.config.model_name

    safe_title = _escape_html(str(banner_title))
    safe_title_upper = _escape_html(str(banner_title).upper())
    safe_model = _escape_html(str(model_name))

    # Gradio 6.0 moved `theme` and `css` from Blocks() to launch(); main()
    # forwards them to demo.launch(...). Do not pass theme/css/head here.
    with gr.Blocks(title=banner_title) as demo:
        gr.HTML(
            f"""
            <div class="cyber-banner">
                <span class="hud-corner tl"></span>
                <span class="hud-corner tr"></span>
                <span class="hud-corner bl"></span>
                <span class="hud-corner br"></span>
                <div class="banner-noise"></div>
                <div class="banner-grid">
                    <div class="banner-identity">
                        <div class="banner-eyebrow"><span class="banner-dot"></span>PAPERS_QA // RESEARCH RAG TERMINAL</div>
                        <div><span class="banner-title" data-text="{safe_title_upper}">{safe_title_upper}</span></div>
                        <p class="banner-subtitle">Recursive language models · 中文问答 · 英文论文语料 · live reasoning trace</p>
                        <div class="banner-ticker" aria-hidden="true">
                            <span>
                                VECTOR CACHE ONLINE /// SEMANTIC ROUTER ARMED /// CORPUS INDEX LOCKED /// PYTHON REPL SANDBOX READY /// TRACE TELEMETRY STREAMING /// VECTOR CACHE ONLINE /// SEMANTIC ROUTER ARMED /// CORPUS INDEX LOCKED /// PYTHON REPL SANDBOX READY /// TRACE TELEMETRY STREAMING ///
                            </span>
                        </div>
                    </div>
                    <div class="banner-metrics">
                        <div class="metric">
                            <span class="k">STATUS</span>
                            <strong><span class="banner-dot"></span>ONLINE</strong>
                            <em>secure channel</em>
                            <div class="metric-bars" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
                        </div>
                        <div class="metric">
                            <span class="k">CORPUS</span>
                            <strong>{n_papers} PAPERS</strong>
                            <em>indexed memory</em>
                        </div>
                        <div class="metric">
                            <span class="k">MODEL</span>
                            <strong title="{safe_model}">{safe_model}</strong>
                            <em>inference core</em>
                        </div>
                        <div class="metric">
                            <span class="k">CONSOLE</span>
                            <strong>{safe_title}</strong>
                            <em>hud interface</em>
                        </div>
                    </div>
                </div>
            </div>
            """
        )

        with gr.Row(elem_classes=["main-stretch"]):
            with gr.Column(scale=2, elem_classes=["chat-deck"]):
                gr.HTML(
                    """
                    <div class="panel-header">
                        <div>
                            <span class="panel-kicker">COMMS://CHAT</span>
                            <strong>Dialogue Console</strong>
                        </div>
                        <div class="signal-bars" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
                    </div>
                    """
                )
                # Gradio 6.x: Chatbot only accepts the messages format
                # (list[{"role", "content"}]); the legacy `type` kwarg was
                # removed. Don't pass it -- our handler already emits dicts.
                chatbot = gr.Chatbot(
                    label="对话",
                    show_label=False,
                    height="70vh",
                    elem_classes=["pq-chatbot"],
                )
                with gr.Row(elem_classes=["input-console"]):
                    msg = gr.Textbox(
                        placeholder="> 输入中文问题 / ENTER TO TRANSMIT QUERY VECTOR …",
                        show_label=False,
                        scale=8,
                        autofocus=True,
                        lines=2,
                        max_lines=8,
                        elem_classes=["pq-prompt"],
                    )
                    submit = gr.Button("⏵ EXEC", variant="primary", scale=1, elem_classes=["pq-submit"])
                    clear = gr.Button("✕ CLR", variant="secondary", scale=1, elem_classes=["pq-clear"])
                with gr.Accordion("◇ QUICKLOAD PROMPTS", open=False, elem_classes=["example-drawer"]):
                    for ex in _EXAMPLES:
                        ex_btn = gr.Button(f"↳ {ex}", size="sm", elem_classes=["example-chip"])
                        ex_btn.click(lambda e=ex: e, outputs=msg)

            with gr.Column(scale=1, elem_classes=["trace-deck"]):
                gr.HTML(
                    """
                    <div class="panel-header">
                        <div>
                            <span class="panel-kicker">TRACE://REASONING</span>
                            <strong>Iteration Telemetry</strong>
                        </div>
                        <div class="signal-bars" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
                    </div>
                    """
                )
                trace = gr.Markdown(
                    value=_WAITING_TRACE,
                    elem_classes=["trace-panel"],
                    sanitize_html=False,
                )

        status = gr.Markdown(
            value="▸ READY · SYSTEM NOMINAL",
            elem_classes=["status-bar"],
            sanitize_html=False,
        )

        submit_event = submit.click(
            handler,
            inputs=[msg, chatbot],
            outputs=[chatbot, trace, status],
            api_name="handler",
        )
        msg_submit_event = msg.submit(
            handler,
            inputs=[msg, chatbot],
            outputs=[chatbot, trace, status],
        )

        submit_event.then(lambda: "", outputs=msg)
        msg_submit_event.then(lambda: "", outputs=msg)

        def do_clear() -> tuple[list, str, str, str]:
            return [], _WAITING_TRACE, "▸ READY · SYSTEM NOMINAL", ""

        clear.click(do_clear, outputs=[chatbot, trace, status, msg])

    return demo


# =============================================================================
# CLI entry
# =============================================================================


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.environ.get(key, "").lower()
    if val in ("true", "1", "yes", "on"):
        return True
    if val in ("false", "0", "no", "off"):
        return False
    return default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradio web UI for papers_qa.")
    parser.add_argument("--share", action="store_true", help="Publish a public *.gradio.live link.")
    parser.add_argument("--no-share", action="store_true", help="Force-disable share (overrides env).")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--title", type=str, default="papers_qa")
    parser.add_argument("--env-file", type=str, default=None)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    cfg = PapersQAConfig.from_env(args.env_file)
    log.info("Booting Gradio app…")
    qa = PapersQA(cfg)
    demo = build_demo(qa, banner_title=args.title)
    demo.queue(default_concurrency_limit=2, max_size=20)

    if args.no_share:
        share = False
    elif args.share:
        share = True
    else:
        share = _env_bool("PAPERS_QA_GRADIO_SHARE", default=False)

    port = args.port or int(os.environ.get("PAPERS_QA_GRADIO_PORT", "7860"))
    host = args.host or os.environ.get("PAPERS_QA_GRADIO_HOST", "127.0.0.1")

    # Gradio's Theme equality check (used for "is this a builtin theme") will
    # crash on raw-string fonts: it calls Font.__eq__ which expects ``other``
    # to have ``.name``. CSS/head handle fonts, so theme fonts remain default.
    theme = gr.themes.Base(
        primary_hue="cyan",
        secondary_hue="purple",
        neutral_hue="slate",
    ).set(
        # Body
        body_background_fill_dark="#020617",
        body_text_color_dark="#e5f6ff",
        body_text_color_subdued_dark="#93a4bc",
        # Backgrounds
        background_fill_primary_dark="#07111f",
        background_fill_secondary_dark="#020617",
        # Blocks (panels including the Chatbot)
        block_background_fill_dark="#081020",
        block_border_color_dark="rgba(34, 211, 238, 0.26)",
        block_label_background_fill_dark="#020617",
        block_label_text_color_dark="#93a4bc",
        block_title_text_color_dark="#67e8f9",
        # Borders + accent
        border_color_primary_dark="rgba(148, 163, 184, 0.14)",
        border_color_accent_dark="#22d3ee",
        border_color_accent_subdued_dark="rgba(34, 211, 238, 0.42)",
        color_accent_soft_dark="rgba(34, 211, 238, 0.14)",
        # Code & links
        code_background_fill_dark="#020617",
        link_text_color_dark="#22d3ee",
        link_text_color_hover_dark="#67e8f9",
        link_text_color_active_dark="#22d3ee",
        link_text_color_visited_dark="#a78bfa",
        # Inputs
        input_background_fill_dark="#020617",
        input_background_fill_focus_dark="#020617",
        input_background_fill_hover_dark="#071426",
        input_border_color_dark="rgba(148, 163, 184, 0.18)",
        input_border_color_focus_dark="#22d3ee",
        input_border_color_hover_dark="rgba(34, 211, 238, 0.48)",
        # Buttons (primary = cyan filled, secondary = ghost)
        button_primary_background_fill_dark="linear-gradient(135deg, #67e8f9, #22d3ee 45%, #a78bfa)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #cffafe, #67e8f9 45%, #c4b5fd)",
        button_primary_text_color_dark="#021018",
        button_primary_border_color_dark="transparent",
        button_secondary_background_fill_dark="rgba(2, 6, 23, 0.35)",
        button_secondary_background_fill_hover_dark="rgba(34, 211, 238, 0.09)",
        button_secondary_text_color_dark="#93a4bc",
        button_secondary_text_color_hover_dark="#67e8f9",
        button_secondary_border_color_dark="rgba(148, 163, 184, 0.24)",
        button_secondary_border_color_hover_dark="rgba(34, 211, 238, 0.58)",
        # Panels (accordion etc.)
        panel_background_fill_dark="#081020",
        panel_border_color_dark="rgba(148, 163, 184, 0.14)",
        # Tables
        table_text_color_dark="#e5f6ff",
        table_border_color_dark="rgba(148, 163, 184, 0.18)",
        table_even_background_fill_dark="#020617",
        table_odd_background_fill_dark="#081020",
        # Stats
        stat_background_fill_dark="rgba(34, 211, 238, 0.07)",
    )

    log.info("Launching: share=%s host=%s port=%s", share, host, port)
    demo.launch(
        share=share,
        server_port=port,
        server_name=host,
        show_error=True,
        theme=theme,
        css=_CSS,
        head=_HEAD,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())