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


def _display_title(title: str) -> str:
    words = str(title or "papers_qa").replace("_", " ").split()
    converted = [w.upper() if w.lower() == "qa" else w[:1].upper() + w[1:] for w in words]
    return " ".join(converted) or "Papers QA"


def _render_trace_pre(content: str, extra_cls: str = "") -> str:
    cls = f"pq-pre {extra_cls}".strip()
    return f'<pre class="{cls}"><code>{_escape_html(content)}</code></pre>'


def render_iteration_md(n: int, evt: dict[str, Any]) -> str:
    """Render one reasoning iteration as a calm, nested detail card."""
    iter_time = _float_or_zero(evt.get("iteration_time") or 0.0)
    response = str(evt.get("response") or "").strip()
    code_blocks = evt.get("code_blocks") or []
    try:
        block_count = len(code_blocks)
    except TypeError:
        code_blocks = []
        block_count = 0

    meta_chips = [f'<span class="pq-chip">耗时 {iter_time:.1f}s</span>']
    if response:
        meta_chips.append('<span class="pq-chip">模型输出</span>')
    if block_count:
        meta_chips.append(f'<span class="pq-chip">调用 × {block_count}</span>')
    else:
        meta_chips.append('<span class="pq-chip pq-chip-muted">无调用</span>')

    parts: list[str] = [
        f"""
<section class="pq-iter-card">
    <header class="pq-iter-head">
        <div class="pq-iter-index">
            <span>迭代</span>
            <strong>{n}</strong>
        </div>
        <div class="pq-iter-title">
            <span class="pq-kicker">Reasoning</span>
            <h3>推理轮次 {n}</h3>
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
            <span class="pq-module-dot" aria-hidden="true"></span>
            <strong>模型输出</strong>
            <em>response</em>
        </div>
        {_render_trace_pre(_truncate(response, _RESPONSE_TRUNCATE), "pq-model-pre")}
    </article>
"""
        )

    for i, cb_raw in enumerate(code_blocks, 1):
        cb = cb_raw if isinstance(cb_raw, dict) else {}
        code = str(cb.get("code") or "")
        stdout = str(cb.get("stdout") or "")
        stderr = str(cb.get("stderr") or "")
        final_answer = bool(cb.get("final_answer"))

        if stderr:
            state_cls = "has-error"
            state_chip = '<span class="pq-chip pq-chip-error">stderr</span>'
        elif final_answer:
            state_cls = "is-final"
            state_chip = '<span class="pq-chip pq-chip-ready">final</span>'
        elif stdout:
            state_cls = "is-clean"
            state_chip = '<span class="pq-chip">stdout</span>'
        else:
            state_cls = "is-clean"
            state_chip = '<span class="pq-chip pq-chip-muted">代码</span>'

        parts.append(
            f"""
    <details class="pq-code-block {state_cls}" open>
        <summary>
            <span class="pq-summary-left">
                <strong>代码块 {i}</strong>
            </span>
            <span class="pq-summary-right">{state_chip}</span>
        </summary>
        <div class="pq-code-body">
            <article class="pq-trace-module pq-repl-module">
                <div class="pq-module-head">
                    <span class="pq-module-dot" aria-hidden="true"></span>
                    <strong>执行片段</strong>
                    <em>python</em>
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
                    <span class="pq-module-dot" aria-hidden="true"></span>
                    <strong>标准输出</strong>
                    <em>stdout</em>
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
                    <span class="pq-module-dot" aria-hidden="true"></span>
                    <strong>错误输出</strong>
                    <em>stderr</em>
                </div>
                {_render_trace_pre(_truncate(stderr, _STDERR_TRUNCATE), "pq-stderr-pre")}
            </article>
"""
            )

        if final_answer:
            parts.append(
                """
            <div class="pq-ready-line">
                <span aria-hidden="true">✓</span>
                <strong>已生成最终答案</strong>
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
        <span class="pq-chip pq-chip-muted">empty</span>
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
        <span class="pq-chip pq-chip-error">错误</span>
        <strong>出错</strong>
    </header>
    {_render_trace_pre(str(msg), "pq-error-pre")}
</section>
"""


def render_timeout_md() -> str:
    return """
<section class="pq-alert-card pq-alert-timeout">
    <header>
        <span class="pq-chip pq-chip-warning">超时</span>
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

    Emits chat history in Gradio 5.x/6.x messages format:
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

        history_pending: list[dict[str, str]] = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": ""},
        ]
        trace_md = ""
        t0 = time.perf_counter()
        status = "准备中 · 0.0s"
        yield history_pending, trace_md, status

        iter_count = 0

        try:
            for evt in stream_ask(qa, message, history_text=prior_history_text):
                etype = evt["type"]
                if etype == "iteration":
                    iter_count += 1
                    trace_md += render_iteration_md(iter_count, evt)
                    elapsed = time.perf_counter() - t0
                    status = f"正在推理 · 第 {iter_count} 轮 · {elapsed:.1f}s"
                    yield history_pending, trace_md, status
                elif etype == "final":
                    final_answer = evt["answer"]
                    elapsed = evt.get("duration_s", time.perf_counter() - t0)
                    cost = evt.get("cost_usd")
                    cost_str = f" · ${cost:.4f}" if cost else ""
                    status = f"完成 · {iter_count} 轮 · {elapsed:.1f}s{cost_str}"
                    final_history: list[dict[str, str]] = history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": final_answer},
                    ]
                    yield final_history, trace_md, status
                    return
                elif etype == "error":
                    trace_md += render_error_md(evt["error"])
                    elapsed = time.perf_counter() - t0
                    status = f"出错 · {elapsed:.1f}s"
                    err_history: list[dict[str, str]] = history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": f"❌ 出错：{evt['error']}"},
                    ]
                    yield err_history, trace_md, status
                    return
                elif etype == "timeout":
                    trace_md += render_timeout_md()
                    elapsed = time.perf_counter() - t0
                    status = f"超时 · {elapsed:.1f}s"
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
            status = f"出错 · {elapsed:.1f}s"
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
    <div class="pq-trace-empty-mark" aria-hidden="true">✳</div>
    <div class="pq-empty-title">等待提问</div>
    <p>每一轮检索、推理与代码执行详情会在这里出现。</p>
</div>
"""

_CSS = r"""
:root {
    --pq-bg: #F0EDE3;
    --pq-bg-2: #EBE6D7;
    --pq-card: #F8F4ED;
    --pq-card-soft: #FFFDF8;
    --pq-panel: #F6F0E6;
    --pq-code: #F2EDE0;
    --pq-border: #E5DDC8;
    --pq-border-soft: rgba(31, 30, 26, 0.07);
    --pq-text: #1F1E1A;
    --pq-text-2: #2A2823;
    --pq-muted: #756F63;
    --pq-faint: #9A9385;
    --pq-accent: #D97757;
    --pq-accent-2: #C66A4A;
    --pq-accent-soft: rgba(217, 119, 87, 0.11);
    --pq-error: #A14D3A;
    --pq-warning: #9C6A2F;
    --pq-shadow: 0 18px 48px rgba(75, 62, 38, 0.08);
    --pq-shadow-soft: 0 8px 28px rgba(75, 62, 38, 0.06);
    --pq-font-ui: -apple-system, "SF Pro Display", "Söhne", "Inter", ui-sans-serif, sans-serif;
    --pq-font-mono: "SFMono-Regular", "SF Mono", ui-monospace, "Cascadia Mono", Menlo, Consolas, monospace;
}

html,
body {
    min-height: 100%;
    background:
        radial-gradient(circle at 12% 0%, rgba(255, 253, 248, 0.55), transparent 32%),
        linear-gradient(180deg, var(--pq-bg) 0%, var(--pq-bg-2) 100%) !important;
    color: var(--pq-text) !important;
    color-scheme: light;
}

body {
    overflow-x: hidden;
}

::selection {
    background: rgba(217, 119, 87, 0.22);
    color: var(--pq-text);
}

* {
    scrollbar-width: thin;
    scrollbar-color: rgba(117, 111, 99, 0.32) rgba(248, 244, 237, 0.72);
}

*::-webkit-scrollbar {
    width: 10px;
    height: 10px;
}

*::-webkit-scrollbar-track {
    background: rgba(248, 244, 237, 0.76);
}

*::-webkit-scrollbar-thumb {
    background: rgba(117, 111, 99, 0.26);
    border: 3px solid rgba(248, 244, 237, 0.86);
    border-radius: 999px;
}

*::-webkit-scrollbar-thumb:hover {
    background: rgba(117, 111, 99, 0.42);
}

.gradio-container {
    max-width: 1680px !important;
    min-height: 100vh;
    margin: 0 auto !important;
    padding: 22px 28px 18px !important;
    background: transparent !important;
    color: var(--pq-text) !important;
    font-family: var(--pq-font-ui) !important;
    font-size: 15.5px;
    line-height: 1.55;
}

.gradio-container * {
    box-sizing: border-box;
}

.gradio-container .block,
.gradio-container .panel,
.gradio-container .form {
    border-color: var(--pq-border) !important;
    box-shadow: none !important;
}

.gradio-container label,
.gradio-container .label-wrap {
    color: var(--pq-muted) !important;
    font-family: var(--pq-font-ui) !important;
}

.pq-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    margin: 0 0 18px;
    padding: 2px 4px 18px;
    border-bottom: 1px solid rgba(229, 221, 200, 0.78);
}

.pq-brand {
    display: flex;
    align-items: center;
    min-width: 0;
    gap: 12px;
}

.pq-glyph {
    width: 32px;
    height: 32px;
    display: grid;
    flex: 0 0 auto;
    place-items: center;
    border: 1px solid var(--pq-border);
    border-radius: 999px;
    background: var(--pq-card);
    color: var(--pq-accent);
    font-size: 17px;
    line-height: 1;
}

.pq-brand-copy {
    min-width: 0;
}

.pq-brand h1 {
    margin: 0;
    color: var(--pq-text);
    font-family: var(--pq-font-ui) !important;
    font-size: clamp(20px, 2vw, 26px);
    font-weight: 650;
    letter-spacing: -0.025em;
    line-height: 1.1;
}

.pq-subtitle {
    margin: 4px 0 0;
    overflow: hidden;
    color: var(--pq-muted);
    font-size: 12.5px;
    line-height: 1.35;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.main-stretch {
    gap: 16px !important;
    align-items: stretch !important;
}

.chat-deck,
.trace-deck {
    min-width: 0;
    padding: 16px !important;
    border: 1px solid rgba(229, 221, 200, 0.92);
    border-radius: 22px;
    background: rgba(248, 244, 237, 0.74);
    box-shadow: var(--pq-shadow-soft);
}

.panel-header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 12px;
    padding: 0 2px 12px;
    border-bottom: 1px solid rgba(229, 221, 200, 0.72);
}

.panel-kicker,
.pq-kicker {
    display: block;
    color: var(--pq-faint);
    font-family: var(--pq-font-mono) !important;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.05em;
    line-height: 1.2;
    text-transform: uppercase;
}

.panel-header strong {
    display: block;
    margin-top: 4px;
    color: var(--pq-text);
    font-size: 17px;
    font-weight: 650;
    letter-spacing: -0.015em;
}

.panel-header p {
    margin: 4px 0 0;
    color: var(--pq-muted);
    font-size: 12.5px;
}

.pq-chatbot {
    overflow: hidden !important;
    border: 1px solid var(--pq-border) !important;
    border-radius: 18px !important;
    background: var(--pq-card-soft) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.38) !important;
}

.pq-chatbot,
.pq-chatbot > div {
    min-height: 66vh !important;
}

.pq-chatbot .label-wrap {
    display: none !important;
}

.pq-chatbot :is(.message-row, .bubble-wrap, .message-wrap):not(:last-child) {
    border-bottom: 1px solid rgba(229, 221, 200, 0.55);
}

.pq-chatbot :is(.user, .bot, [data-testid="user"], [data-testid="bot"]) {
    justify-content: flex-start !important;
    align-items: flex-start !important;
}

.pq-chatbot :is(.message, .bubble) {
    border-radius: 13px !important;
    color: var(--pq-text) !important;
    font-family: var(--pq-font-ui) !important;
    font-size: 15.5px !important;
    line-height: 1.58 !important;
    box-shadow: none !important;
}

.pq-chatbot :is(
    .user .message,
    .user .bubble,
    [data-testid="user"] .message,
    [data-testid="user"] .bubble,
    .message.user,
    .bubble.user,
    .bot .message,
    .bot .bubble,
    [data-testid="bot"] .message,
    [data-testid="bot"] .bubble,
    .message.bot,
    .bubble.bot
) {
    position: relative !important;
    align-self: flex-start !important;
    max-width: min(860px, calc(100% - 54px)) !important;
    margin-left: 42px !important;
    margin-right: auto !important;
    padding: 13px 15px !important;
    border: 1px solid rgba(229, 221, 200, 0.92) !important;
    background: var(--pq-card) !important;
}

.pq-chatbot :is(
    .user .message,
    .user .bubble,
    [data-testid="user"] .message,
    [data-testid="user"] .bubble,
    .message.user,
    .bubble.user
) {
    background: #FFFDF8 !important;
}

.pq-chatbot :is(
    .bot .message,
    .bot .bubble,
    [data-testid="bot"] .message,
    [data-testid="bot"] .bubble,
    .message.bot,
    .bubble.bot
) {
    background: #F8F4ED !important;
}

.pq-chatbot :is(
    .user .message,
    .user .bubble,
    [data-testid="user"] .message,
    [data-testid="user"] .bubble,
    .message.user,
    .bubble.user
)::before {
    content: "Q";
    position: absolute;
    top: 2px;
    left: -42px;
    width: 25px;
    height: 25px;
    display: grid;
    place-items: center;
    border-radius: 999px;
    background: #1F1E1A;
    color: #FFFDF8;
    font-size: 12px;
    font-weight: 650;
    line-height: 1;
}

.pq-chatbot :is(
    .bot .message,
    .bot .bubble,
    [data-testid="bot"] .message,
    [data-testid="bot"] .bubble,
    .message.bot,
    .bubble.bot
)::before {
    content: "✳";
    position: absolute;
    top: 2px;
    left: -42px;
    width: 25px;
    height: 25px;
    display: grid;
    place-items: center;
    border: 1px solid var(--pq-border);
    border-radius: 999px;
    background: var(--pq-card);
    color: var(--pq-accent);
    font-size: 12px;
    line-height: 1;
}

.pq-chatbot :is(
    .bot .message,
    .bot .bubble,
    [data-testid="bot"] .message,
    [data-testid="bot"] .bubble,
    .message.bot,
    .bubble.bot
)::after {
    content: "复制  |  重试  |  👍  |  👎";
    display: block;
    width: fit-content;
    margin-top: 12px;
    padding: 4px 8px;
    border: 1px solid rgba(229, 221, 200, 0.85);
    border-radius: 999px;
    background: rgba(255, 253, 248, 0.58);
    color: var(--pq-faint);
    font-family: var(--pq-font-mono) !important;
    font-size: 10.5px;
    letter-spacing: 0.01em;
    line-height: 1.2;
}

.pq-chatbot .message p,
.pq-chatbot .bubble p {
    margin: 0.45em 0;
}

.pq-chatbot .message p:first-child,
.pq-chatbot .bubble p:first-child {
    margin-top: 0;
}

.pq-chatbot .message p:last-child,
.pq-chatbot .bubble p:last-child {
    margin-bottom: 0;
}

.pq-chatbot a {
    color: var(--pq-text) !important;
    text-decoration: underline;
    text-decoration-color: rgba(217, 119, 87, 0.6);
    text-decoration-thickness: 1.5px;
    text-underline-offset: 3px;
}

.pq-chatbot pre {
    border: 1px solid rgba(229, 221, 200, 0.96) !important;
    border-radius: 12px !important;
    background: var(--pq-code) !important;
    color: var(--pq-text) !important;
}

.pq-chatbot code {
    font-family: var(--pq-font-mono) !important;
    font-size: 0.92em;
}

.input-console {
    position: sticky;
    bottom: 12px;
    z-index: 5;
    align-items: flex-end !important;
    gap: 8px !important;
    margin-top: 12px !important;
    padding: 8px !important;
    border: 1px solid var(--pq-border);
    border-radius: 24px;
    background: var(--pq-card);
    box-shadow: var(--pq-shadow-soft);
    transition: border-color 160ms ease, box-shadow 160ms ease, background 160ms ease;
}

.input-console:focus-within {
    border-color: rgba(217, 119, 87, 0.48);
    background: #FFFDF8;
    box-shadow: 0 14px 42px rgba(112, 89, 52, 0.11);
}

.input-console .form,
.pq-prompt,
.pq-prompt > div {
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}

.pq-prompt textarea {
    min-height: 44px !important;
    border: 0 !important;
    border-radius: 16px !important;
    background: transparent !important;
    color: var(--pq-text) !important;
    font-family: var(--pq-font-ui) !important;
    font-size: 16px !important;
    line-height: 1.55 !important;
    box-shadow: none !important;
    resize: vertical;
}

.pq-prompt textarea::placeholder {
    color: rgba(117, 111, 99, 0.72) !important;
}

.pq-prompt textarea:focus {
    outline: none !important;
    box-shadow: none !important;
}

.pq-submit,
.pq-clear {
    flex: 0 0 auto !important;
}

.pq-submit button,
button.pq-submit {
    width: 40px !important;
    min-width: 40px !important;
    height: 40px !important;
    padding: 0 !important;
    border: 0 !important;
    border-radius: 999px !important;
    background: var(--pq-accent) !important;
    color: #FFFDF8 !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    line-height: 1 !important;
    box-shadow: none !important;
    transition: background 160ms ease, transform 160ms ease;
}

.pq-submit button:hover,
button.pq-submit:hover {
    background: var(--pq-accent-2) !important;
    transform: translateY(-1px);
}

.pq-clear button,
button.pq-clear {
    height: 40px !important;
    min-width: 54px !important;
    padding: 0 10px !important;
    border: 0 !important;
    border-radius: 999px !important;
    background: transparent !important;
    color: var(--pq-muted) !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
}

.pq-clear button:hover,
button.pq-clear:hover {
    background: rgba(229, 221, 200, 0.34) !important;
    color: var(--pq-text) !important;
}

.example-drawer {
    margin-top: 10px !important;
    border: 1px solid rgba(229, 221, 200, 0.75) !important;
    border-radius: 16px !important;
    background: rgba(255, 253, 248, 0.36) !important;
}

.example-drawer .label-wrap {
    color: var(--pq-muted) !important;
    font-size: 13px !important;
}

.example-chip button,
button.example-chip {
    justify-content: flex-start !important;
    text-align: left !important;
    border: 1px solid rgba(229, 221, 200, 0.82) !important;
    border-radius: 999px !important;
    background: rgba(248, 244, 237, 0.78) !important;
    color: var(--pq-text-2) !important;
    font-family: var(--pq-font-ui) !important;
    font-size: 13px !important;
    font-weight: 450 !important;
    box-shadow: none !important;
}

.example-chip button:hover,
button.example-chip:hover {
    border-color: rgba(217, 119, 87, 0.36) !important;
    background: #FFFDF8 !important;
    color: var(--pq-text) !important;
}

.trace-panel {
    height: 66vh;
    max-height: 66vh;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    padding: 12px !important;
    border: 1px solid var(--pq-border) !important;
    border-radius: 18px !important;
    background: var(--pq-card-soft) !important;
    color: var(--pq-text) !important;
    font-family: var(--pq-font-ui) !important;
    font-size: 13.5px;
    line-height: 1.55;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.42) !important;
}

.trace-panel .prose {
    max-width: none !important;
}

.trace-panel p {
    color: var(--pq-muted) !important;
}

.trace-panel h3 {
    margin: 0 !important;
    color: var(--pq-text) !important;
    font-size: 16px !important;
    font-weight: 650 !important;
    letter-spacing: -0.01em;
}

.trace-panel code,
.trace-panel pre,
.pq-pre {
    font-family: var(--pq-font-mono) !important;
}

.pq-trace-empty {
    min-height: 420px;
    display: grid;
    place-items: center;
    align-content: center;
    gap: 8px;
    padding: 24px;
    color: var(--pq-muted);
    text-align: center;
}

.pq-trace-empty-mark {
    width: 42px;
    height: 42px;
    display: grid;
    place-items: center;
    margin-bottom: 4px;
    border: 1px solid var(--pq-border);
    border-radius: 999px;
    background: var(--pq-card);
    color: var(--pq-accent);
    font-size: 17px;
}

.pq-empty-title {
    color: var(--pq-text);
    font-size: 18px;
    font-weight: 650;
}

.pq-trace-empty p {
    max-width: 280px;
    margin: 0;
    color: var(--pq-muted) !important;
    font-size: 13px;
}

.pq-iter-card,
.pq-alert-card {
    margin: 0 0 12px;
    padding: 14px;
    border: 1px solid rgba(229, 221, 200, 0.96);
    border-radius: 15px;
    background: var(--pq-card);
    box-shadow: 0 5px 18px rgba(75, 62, 38, 0.045);
}

.pq-iter-head {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    gap: 12px;
    align-items: center;
    padding-bottom: 12px;
    border-bottom: 1px solid rgba(229, 221, 200, 0.74);
}

.pq-iter-index {
    width: 44px;
    height: 44px;
    display: grid;
    place-items: center;
    border: 1px solid var(--pq-border);
    border-radius: 12px;
    background: rgba(255, 253, 248, 0.62);
}

.pq-iter-index span {
    display: block;
    color: var(--pq-faint);
    font-family: var(--pq-font-mono) !important;
    font-size: 9px;
    line-height: 1;
}

.pq-iter-index strong {
    display: block;
    color: var(--pq-text);
    font-family: var(--pq-font-ui) !important;
    font-size: 17px;
    font-weight: 650;
    line-height: 1;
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
    padding: 4px 8px;
    border: 1px solid rgba(229, 221, 200, 0.92);
    border-radius: 999px;
    background: rgba(255, 253, 248, 0.52);
    color: var(--pq-muted);
    font-family: var(--pq-font-mono) !important;
    font-size: 10.5px;
    font-weight: 500;
    letter-spacing: 0.01em;
    line-height: 1;
    text-transform: lowercase;
    white-space: nowrap;
}

.pq-chip-muted {
    color: var(--pq-faint);
}

.pq-chip-error {
    border-color: rgba(161, 77, 58, 0.24);
    background: rgba(161, 77, 58, 0.08);
    color: var(--pq-error);
}

.pq-chip-warning {
    border-color: rgba(156, 106, 47, 0.24);
    background: rgba(156, 106, 47, 0.08);
    color: var(--pq-warning);
}

.pq-chip-ready {
    border-color: rgba(217, 119, 87, 0.28);
    background: var(--pq-accent-soft);
    color: var(--pq-accent-2);
}

.pq-trace-module {
    margin-top: 11px;
    padding: 11px;
    border: 1px solid rgba(229, 221, 200, 0.88);
    border-radius: 13px;
    background: rgba(255, 253, 248, 0.48);
}

.pq-model-module,
.pq-repl-module,
.pq-stdout-module,
.pq-stderr-module {
    border-left-width: 2px;
}

.pq-model-module {
    border-left-color: rgba(217, 119, 87, 0.46);
}

.pq-repl-module {
    border-left-color: rgba(117, 111, 99, 0.34);
}

.pq-stdout-module {
    border-left-color: rgba(117, 111, 99, 0.34);
}

.pq-stderr-module {
    border-left-color: rgba(161, 77, 58, 0.48);
}

.pq-module-head {
    display: flex;
    align-items: center;
    gap: 7px;
    margin-bottom: 8px;
}

.pq-module-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: var(--pq-accent);
}

.pq-module-head strong {
    color: var(--pq-text) !important;
    font-size: 13px;
    font-weight: 650;
}

.pq-module-head em {
    margin-left: auto;
    color: var(--pq-faint);
    font-family: var(--pq-font-mono) !important;
    font-size: 10px;
    font-style: normal;
}

.pq-pre,
.trace-panel pre {
    margin: 0 !important;
    padding: 12px 13px !important;
    overflow-x: auto !important;
    white-space: pre-wrap !important;
    word-break: break-word !important;
    border: 1px solid rgba(229, 221, 200, 0.96) !important;
    border-radius: 12px !important;
    background: var(--pq-code) !important;
    color: var(--pq-text) !important;
    box-shadow: none !important;
}

.pq-pre code,
.trace-panel pre code {
    color: inherit !important;
    font-size: 11.5px !important;
    line-height: 1.62 !important;
}

.pq-stderr-pre,
.pq-error-pre {
    color: #783B2D !important;
}

.pq-code-block {
    margin-top: 12px;
    overflow: hidden;
    border: 1px solid rgba(229, 221, 200, 0.92);
    border-radius: 14px;
    background: rgba(246, 240, 230, 0.76);
}

.pq-code-block.has-error {
    border-color: rgba(161, 77, 58, 0.24);
}

.pq-code-block.is-final {
    border-color: rgba(217, 119, 87, 0.28);
}

.pq-code-block summary {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    min-height: 40px;
    padding: 9px 11px;
    cursor: pointer;
    user-select: none;
    border-bottom: 1px solid rgba(229, 221, 200, 0.72);
    background: rgba(255, 253, 248, 0.36);
}

.pq-code-block summary::-webkit-details-marker {
    display: none;
}

.pq-code-block summary::after {
    content: "⌄";
    color: var(--pq-muted);
    font-size: 15px;
    transition: transform 160ms ease;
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
    font-size: 13px;
    font-weight: 650;
}

.pq-code-body {
    padding: 11px;
}

.pq-ready-line {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 10px;
    padding: 9px 11px;
    border: 1px solid rgba(217, 119, 87, 0.24);
    border-radius: 12px;
    background: var(--pq-accent-soft);
    color: var(--pq-accent-2);
    font-size: 12.5px;
}

.pq-null-payload {
    display: flex;
    gap: 10px;
    align-items: center;
    margin-top: 10px;
    color: var(--pq-muted);
}

.pq-alert-card header {
    display: flex;
    gap: 10px;
    align-items: center;
    margin-bottom: 10px;
}

.pq-alert-card header strong {
    color: var(--pq-text) !important;
    font-size: 14px;
    font-weight: 650;
}

.pq-alert-error {
    border-color: rgba(161, 77, 58, 0.24);
    background: #F8F0EA;
}

.pq-alert-timeout {
    border-color: rgba(156, 106, 47, 0.24);
    background: #F8F1E4;
}

.status-bar {
    margin-top: 14px;
    padding: 10px 14px;
    border: 1px solid rgba(229, 221, 200, 0.86);
    border-radius: 14px;
    background: rgba(248, 244, 237, 0.6);
    color: var(--pq-muted);
}

.status-bar p {
    margin: 0 !important;
    color: var(--pq-muted) !important;
    font-family: var(--pq-font-mono) !important;
    font-size: 12px !important;
    line-height: 1.35 !important;
}

.pq-footer-hint {
    margin: 12px 0 2px;
    color: var(--pq-faint);
    font-size: 12px;
    line-height: 1.4;
    text-align: center;
}

@media (max-width: 1160px) {
    .gradio-container {
        padding: 16px !important;
    }

    .pq-chatbot,
    .trace-panel {
        min-height: 58vh !important;
        height: 58vh !important;
        max-height: 58vh !important;
    }
}

@media (max-width: 820px) {
    .gradio-container {
        padding: 12px !important;
    }

    .pq-topbar {
        align-items: flex-start;
        padding-bottom: 14px;
    }

    .pq-subtitle {
        white-space: normal;
    }

    .chat-deck,
    .trace-deck {
        padding: 12px !important;
        border-radius: 18px;
    }

    .panel-header {
        display: block;
    }

    .pq-iter-head {
        grid-template-columns: auto minmax(0, 1fr);
    }

    .pq-iter-meta {
        grid-column: 1 / -1;
        justify-content: flex-start;
    }

    .input-console {
        bottom: 8px;
    }
}
"""

_HEAD = """
<script>
(() => {
    const keepLight = () => {
        document.documentElement.classList.remove("dark");
        document.documentElement.style.colorScheme = "light";
        if (document.body) {
            document.body.classList.remove("dark");
            document.body.style.colorScheme = "light";
        }
    };
    keepLight();
    window.addEventListener("DOMContentLoaded", () => {
        keepLight();
        const observer = new MutationObserver(keepLight);
        observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
        if (document.body) {
            observer.observe(document.body, { attributes: true, attributeFilter: ["class"] });
        }
    });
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

    display_title = _display_title(str(banner_title))
    safe_title = _escape_html(display_title)
    safe_model = _escape_html(str(model_name))

    with gr.Blocks(title=banner_title) as demo:
        gr.HTML(
            f"""
            <header class="pq-topbar">
                <div class="pq-brand">
                    <div class="pq-glyph" aria-hidden="true">✳</div>
                    <div class="pq-brand-copy">
                        <h1>{safe_title}</h1>
                        <p class="pq-subtitle">Recursive Language Models · {n_papers} NN papers · <span title="{safe_model}">{safe_model}</span></p>
                    </div>
                </div>
            </header>
            """
        )

        with gr.Row(elem_classes=["main-stretch"]):
            with gr.Column(scale=2, elem_classes=["chat-deck"]):
                gr.HTML(
                    """
                    <div class="panel-header">
                        <div>
                            <span class="panel-kicker">Chat</span>
                            <strong>对话</strong>
                            <p>用中文询问论文、方法和实验细节。</p>
                        </div>
                    </div>
                    """
                )
                chatbot = gr.Chatbot(
                    label="对话",
                    show_label=False,
                    height="66vh",
                    elem_classes=["pq-chatbot"],
                )
                with gr.Row(elem_classes=["input-console"]):
                    msg = gr.Textbox(
                        placeholder="回复 papers_qa…",
                        show_label=False,
                        scale=10,
                        autofocus=True,
                        lines=2,
                        max_lines=8,
                        elem_classes=["pq-prompt"],
                    )
                    submit = gr.Button("▲", variant="primary", scale=1, elem_classes=["pq-submit"])
                    clear = gr.Button("清空", variant="secondary", scale=1, elem_classes=["pq-clear"])
                with gr.Accordion("示例问题", open=False, elem_classes=["example-drawer"]):
                    for ex in _EXAMPLES:
                        ex_btn = gr.Button(ex, size="sm", elem_classes=["example-chip"])
                        ex_btn.click(lambda e=ex: e, outputs=msg)

            with gr.Column(scale=1, elem_classes=["trace-deck"]):
                gr.HTML(
                    """
                    <div class="panel-header">
                        <div>
                            <span class="panel-kicker">Reasoning</span>
                            <strong>推理详情</strong>
                            <p>检索、代码执行与中间推理会实时展开。</p>
                        </div>
                    </div>
                    """
                )
                trace = gr.Markdown(
                    value=_WAITING_TRACE,
                    elem_classes=["trace-panel"],
                    sanitize_html=False,
                )

        status = gr.Markdown(
            value="准备就绪",
            elem_classes=["status-bar"],
            sanitize_html=False,
        )
        gr.HTML('<div class="pq-footer-hint">papers_qa 可能会犯错，请核实关键数据</div>')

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
            return [], _WAITING_TRACE, "准备就绪", ""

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

    theme = gr.themes.Base(
        primary_hue="orange",
        secondary_hue="stone",
        neutral_hue="stone",
    ).set(
        body_background_fill="#F0EDE3",
        body_text_color="#1F1E1A",
        body_text_color_subdued="#756F63",
        background_fill_primary="#F0EDE3",
        background_fill_secondary="#EBE6D7",
        block_background_fill="#F8F4ED",
        block_border_color="#E5DDC8",
        block_label_background_fill="#F8F4ED",
        block_label_text_color="#756F63",
        block_title_text_color="#1F1E1A",
        border_color_primary="#E5DDC8",
        border_color_accent="#D97757",
        border_color_accent_subdued="rgba(217, 119, 87, 0.25)",
        color_accent_soft="rgba(217, 119, 87, 0.11)",
        code_background_fill="#F2EDE0",
        link_text_color="#9A553F",
        link_text_color_hover="#C66A4A",
        link_text_color_active="#C66A4A",
        link_text_color_visited="#8B5E4A",
        input_background_fill="#FFFDF8",
        input_background_fill_focus="#FFFDF8",
        input_background_fill_hover="#FFFDF8",
        input_border_color="#E5DDC8",
        input_border_color_focus="#D97757",
        input_border_color_hover="rgba(217, 119, 87, 0.42)",
        button_primary_background_fill="#D97757",
        button_primary_background_fill_hover="#C66A4A",
        button_primary_text_color="#FFFDF8",
        button_primary_border_color="transparent",
        button_secondary_background_fill="transparent",
        button_secondary_background_fill_hover="rgba(229, 221, 200, 0.34)",
        button_secondary_text_color="#756F63",
        button_secondary_text_color_hover="#1F1E1A",
        button_secondary_border_color="transparent",
        button_secondary_border_color_hover="transparent",
        panel_background_fill="#F8F4ED",
        panel_border_color="#E5DDC8",
        table_text_color="#1F1E1A",
        table_border_color="#E5DDC8",
        table_even_background_fill="#FFFDF8",
        table_odd_background_fill="#F8F4ED",
        stat_background_fill="rgba(217, 119, 87, 0.08)",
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