"""Pure HTML rendering functions for the Claude-style UI.

Every function in this module is a pure data-to-string mapping. No Gradio
imports, no I/O, no side effects. This keeps rendering testable in isolation
and lets us swap Gradio out later without rewriting the visual layer.

Public functions:
    render_user_msg(content) -> str
    render_assistant_msg(content, progress_rows=None, progress_summary=None,
                         progress_collapsed=False) -> str
    render_progress_card(rows, summary="", collapsed=False) -> str
    render_iter_card(n, evt, default_open=True) -> str
    render_error_card(msg) -> str
    render_timeout_card() -> str
    render_chat(messages) -> str
    render_trace(iteration_cards) -> str
    derive_progress_line(code_block) -> str | None
    typewriter_chunks(text, chunk=5, max_yields=600) -> Iterator[str]
"""
from __future__ import annotations

import html
import re
from collections.abc import Iterator
from typing import Any

from papers_qa.ui.highlight import highlight_python

# Lazy markdown renderer. We use markdown-it-py because:
# - It's already in the venv (transitive dep of gradio)
# - It supports tables (essential for our benchmark-numbers Q&A)
# - It's pure Python, fast, and produces clean HTML
_MD = None


def _get_md():
    global _MD
    if _MD is None:
        from markdown_it import MarkdownIt

        _MD = MarkdownIt("commonmark", {"breaks": True, "html": False}).enable("table")
    return _MD


_EMPTY_CHAT_PLACEHOLDER = (
    '<div class="pq-chat-empty">问点什么吧。模型会先检索 81 篇英文论文，'
    "然后用中文回答。</div>"
)

_EMPTY_TRACE_PLACEHOLDER = (
    '<div class="pq-trace-empty">每一轮检索、代码执行与推理详情会在这里展开。</div>'
)

_RESPONSE_PREVIEW_MAX = 600
_STDOUT_PREVIEW_MAX = 1500
_STDERR_PREVIEW_MAX = 500


# =============================================================================
# Chat messages
# =============================================================================


def render_user_msg(content: str) -> str:
    """Render a user turn as a Claude-style card. Content is escaped."""
    safe = html.escape(content).replace("\n", "<br>")
    return f'<div class="pq-msg pq-msg-user"><div class="pq-msg-body">{safe}</div></div>'


def render_assistant_msg(
    content: str = "",
    progress_rows: list[str] | None = None,
    progress_summary: str = "",
    progress_collapsed: bool = False,
) -> str:
    """Render an assistant turn."""
    parts = ['<div class="pq-msg pq-msg-assistant">']
    if progress_rows is not None or progress_summary or progress_collapsed:
        parts.append(
            render_progress_card(
                rows=progress_rows or [],
                summary=progress_summary,
                collapsed=progress_collapsed,
            )
        )
    if content:
        parts.append(f'<div class="pq-msg-body">{_render_markdown_basic(content)}</div>')
    parts.append("</div>")
    return "".join(parts)


def render_progress_card(
    rows: list[str], summary: str = "", collapsed: bool = False
) -> str:
    """Render the live progress card inside an assistant turn."""
    if collapsed:
        sym = html.escape(summary) if summary else "✓ 完成"
        return (
            f'<div class="pq-progress-collapsed">'
            f'<span class="pq-progress-collapsed-check">✓</span>'
            f"<span>{sym}</span>"
            f"</div>"
        )
    rendered_rows: list[str] = []
    last_index = len(rows) - 1
    for i, r in enumerate(rows):
        is_last = i == last_index
        elapsed_html = (
            '<span class="pq-progress-elapsed" data-pq-elapsed-start="0">已等待 0.0s</span>'
            if is_last
            else ""
        )
        rendered_rows.append(
            f'<div class="pq-progress-row">'
            f'<span class="pq-progress-bullet">✱</span>'
            f'<span class="pq-progress-text">{html.escape(r)}</span>'
            f"{elapsed_html}"
            f"</div>"
        )
    body = "\n".join(rendered_rows)
    return f'<div class="pq-progress">{body}</div>'


def render_chat(messages: list[dict[str, str]]) -> str:
    """Render the whole chat column.

    Each message's `content` is treated as pre-rendered HTML -- the handler
    calls `render_user_msg` / `render_assistant_msg` before placing strings
    into the message list.
    """
    if not messages:
        return f'<div class="pq-chat-scroll">{_EMPTY_CHAT_PLACEHOLDER}</div>'
    inner = "\n".join(m.get("content", "") for m in messages)
    return f'<div class="pq-chat-scroll">{inner}</div>'


# =============================================================================
# Trace / iteration cards
# =============================================================================


def render_iter_card(n: int, evt: dict[str, Any], default_open: bool = True) -> str:
    """Render one iteration event as a <details class="pq-iter"> card."""
    code_blocks = evt.get("code_blocks") or []
    iter_time = float(evt.get("iteration_time") or 0.0)
    response = (evt.get("response") or "").strip()

    state = "clean"
    for cb in code_blocks:
        if cb.get("stderr"):
            state = "error"
            break
        if cb.get("final_answer"):
            state = "final"
    if state == "clean" and not code_blocks and not response:
        state = "warn"

    open_attr = " open" if default_open else ""

    parts: list[str] = [
        f'<details class="pq-iter" data-state="{state}"{open_attr}>',
        "<summary>",
        f'<span class="pq-iter-n">迭代 {n}</span>',
        f'<span class="pq-iter-time">{iter_time:.1f}s</span>',
        f'<span class="pq-iter-blocks">{len(code_blocks)} 个代码块</span>',
        "</summary>",
        '<div class="pq-iter-body">',
    ]

    if response:
        parts.append(
            f'<div class="pq-iter-model">{html.escape(response[:_RESPONSE_PREVIEW_MAX])}</div>'
        )

    for cb in code_blocks:
        code = str(cb.get("code") or "")
        stdout = str(cb.get("stdout") or "")
        stderr = str(cb.get("stderr") or "")
        parts.append('<div class="pq-iter-pair">')
        parts.append(f'<pre class="pq-code"><code>{highlight_python(code)}</code></pre>')
        if stdout:
            parts.append(f'<pre class="pq-stdout">{html.escape(stdout[:_STDOUT_PREVIEW_MAX])}</pre>')
        if stderr:
            parts.append(f'<pre class="pq-stderr">{html.escape(stderr[:_STDERR_PREVIEW_MAX])}</pre>')
        parts.append("</div>")

    parts.append("</div></details>")
    return "".join(parts)


def render_error_card(msg: str) -> str:
    return f'<div class="pq-alert pq-alert-error">❌ {html.escape(msg)}</div>'


def render_timeout_card() -> str:
    return (
        '<div class="pq-alert pq-alert-timeout">⚠️ 模型 600s 无响应，请重试。</div>'
    )


def render_trace(iteration_cards: list[str]) -> str:
    """Wrap a list of iteration card HTML strings into the trace scroll shell."""
    if not iteration_cards:
        return f'<div class="pq-trace-scroll">{_EMPTY_TRACE_PLACEHOLDER}</div>'
    return f'<div class="pq-trace-scroll">{"".join(iteration_cards)}</div>'


# =============================================================================
# Progress derivation
# =============================================================================


_RE_SEARCH = re.compile(r"search_papers\s*\(\s*keywords\s*=\s*\[([^\]]+)\]")
_RE_PAPER_READ = re.compile(r"context\s*\[\s*(['\"])([^'\"]{1,80})\1\s*\]")
_RE_LLM_BATCHED = re.compile(r"llm_query_batched\s*\(\s*\[([^\]]*)\]")
_RE_LLM_QUERY = re.compile(r"\bllm_query\s*\(")
_RE_ANSWER_READY = re.compile(r"answer\s*\[\s*['\"]ready['\"]\s*\]\s*=\s*True")


def derive_progress_line(code_block: dict[str, Any]) -> str | None:
    """Map one code block to a one-line user-facing progress label.

    Returns None when no rule matches; the handler then substitutes a
    generic fallback like "推理第 N 轮".
    """
    code = str(code_block.get("code") or "")
    stdout = str(code_block.get("stdout") or "")
    if code_block.get("final_answer") or _RE_ANSWER_READY.search(code):
        return "整合答案中…"
    m = _RE_SEARCH.search(code)
    if m:
        keywords_blob = m.group(1)
        kws = re.findall(r"['\"]([^'\"]{1,40})['\"]", keywords_blob)
        head = ", ".join(kws[:3])
        hits = _count_found(stdout)
        suffix = f" → 命中 {hits} 篇" if hits is not None else ""
        return f"检索关键词 [{head}]{suffix}"
    m = _RE_PAPER_READ.search(code)
    if m:
        pid = m.group(2)
        return f"读取 {pid}"
    m = _RE_LLM_BATCHED.search(code)
    if m:
        inner = m.group(1)
        n = max(1, inner.count(",") + 1) if inner.strip() else 1
        return f"批量查询 sub-LLM ×{n}"
    if _RE_LLM_QUERY.search(code):
        return "查询 sub-LLM"
    return None


def _count_found(stdout: str) -> int | None:
    """Extract `Found N` or `n=N` hit count from the stdout, if present."""
    m = re.search(r"[Ff]ound\s+(\d+)", stdout)
    if m:
        return int(m.group(1))
    m = re.search(r"len\(\w+\)\s*=\s*(\d+)", stdout)
    if m:
        return int(m.group(1))
    return None


# =============================================================================
# Typewriter
# =============================================================================


def typewriter_chunks(
    text: str, chunk: int = 5, max_yields: int = 600
) -> Iterator[str]:
    """Yield progressively longer prefixes of `text`.

    With chunk=5 and text='12345678901234' yields:
        '12345', '1234567890', '12345678901234'

    If the number of yields would exceed `max_yields`, scales up the chunk
    size so the total yield count is bounded. The final yield always
    contains the full text.
    """
    n = len(text)
    if n == 0:
        return
    needed = (n + chunk - 1) // chunk
    if needed > max_yields:
        chunk = (n + max_yields - 1) // max_yields
    i = 0
    while i < n:
        i = min(n, i + chunk)
        yield text[:i]


# =============================================================================
# Internal helpers
# =============================================================================


def _render_markdown_basic(text: str) -> str:
    """Render an LLM answer as HTML.

    Uses markdown-it-py (commonmark + tables). html=False so any raw HTML in
    the model's output is rendered as text (not executed). Trailing
    whitespace is stripped to keep the chat bubble tight.
    """
    if not text:
        return ""
    try:
        return _get_md().render(text).strip()
    except Exception:
        # Fall back to escaped text if markdown-it throws on weird input.
        import html as _html
        return f"<p>{_html.escape(text).replace(chr(10), '<br>')}</p>"
