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
# Markdown rendering for the trace panel
# =============================================================================

_RESPONSE_TRUNCATE = 600
_STDOUT_TRUNCATE = 1500
_STDERR_TRUNCATE = 500


def _truncate(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[:n] + "\n… (truncated)"


def render_iteration_md(n: int, evt: dict[str, Any]) -> str:
    """Render one iteration event as a collapsible Markdown card."""
    parts: list[str] = []
    iter_time = evt.get("iteration_time") or 0.0
    parts.append(f"\n### 🔹 迭代 {n} · {iter_time:.1f}s\n")
    resp = (evt.get("response") or "").strip()
    if resp:
        parts.append(f"**模型输出：**\n\n```\n{_truncate(resp, _RESPONSE_TRUNCATE)}\n```\n")
    for i, cb in enumerate(evt.get("code_blocks") or [], 1):
        parts.append(f"<details open><summary>📦 代码块 {i}</summary>\n\n")
        parts.append(f"```python\n{cb['code']}\n```\n\n")
        if cb.get("stdout"):
            parts.append(f"**stdout：**\n\n```\n{_truncate(cb['stdout'], _STDOUT_TRUNCATE)}\n```\n\n")
        if cb.get("stderr"):
            parts.append(f"**stderr：**\n\n```\n{_truncate(cb['stderr'], _STDERR_TRUNCATE)}\n```\n\n")
        if cb.get("final_answer"):
            parts.append("✅ **此块已置 `answer.ready = True`**\n\n")
        parts.append("</details>\n\n")
    return "".join(parts)


def render_error_md(msg: str) -> str:
    return f"\n### ❌ 出错\n\n```\n{msg}\n```\n"


def render_timeout_md() -> str:
    return "\n### ⚠️ 模型 600s 无响应\n\n请重试，或检查 API 端点状态。\n"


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
        if not message.strip():
            yield history, "", "请先输入问题。"
            return

        prior_pairs = _messages_to_pairs(history)
        prior_history_text = build_history_text(prior_pairs)

        # Show user turn immediately with an empty assistant slot
        history_pending: list[dict[str, str]] = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": ""},
        ]
        trace_md = ""
        t0 = time.perf_counter()
        status = "▸ INIT 0.0s"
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


_CSS = """
/* =====  深太空 · 霔青 主题  ===================================== */
:root, .dark, body.dark, gradio-app, .gradio-container {
    --pq-bg: #0a0e1a;
    --pq-bg-soft: #0f1525;
    --pq-bg-card: rgba(34, 211, 238, 0.035);
    --pq-cyan: #22d3ee;
    --pq-cyan-soft: rgba(34, 211, 238, 0.18);
    --pq-cyan-glow: rgba(34, 211, 238, 0.35);
    --pq-purple: #a78bfa;
    --pq-text: #e2e8f0;
    --pq-text-dim: #94a3b8;
    --pq-text-mute: #64748b;
    --pq-border: rgba(34, 211, 238, 0.25);
    --pq-border-soft: rgba(148, 163, 184, 0.12);
    --pq-success: #34d399;
    --pq-warn: #fbbf24;
    --pq-error: #f87171;
}

/* Force dark background everywhere Gradio paints */
html, body, .gradio-container, gradio-app, .app {
    background: var(--pq-bg) !important;
    color: var(--pq-text) !important;
    font-family: 'Inter', 'PingFang SC', 'Microsoft YaHei', sans-serif;
}

/* Subtle dotted grid backdrop */
gradio-app::before, body::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image: radial-gradient(rgba(148, 163, 184, 0.18) 1px, transparent 1px);
    background-size: 22px 22px;
    opacity: 0.05;
    pointer-events: none;
    z-index: 0;
}

.gradio-container {
    max-width: 1800px !important;
    margin: 0 auto !important;
    padding: 16px 24px !important;
    position: relative;
    z-index: 1;
}

/* =====  Banner  ================================================ */
.banner {
    padding: 18px 24px;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 70%, #312e81 100%);
    color: var(--pq-text);
    border: 1px solid var(--pq-border);
    border-radius: 10px;
    margin-bottom: 14px;
    box-shadow:
        0 0 30px rgba(34, 211, 238, 0.08),
        inset 0 1px 0 rgba(34, 211, 238, 0.12);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
    flex-wrap: wrap;
}
.banner-left h2 {
    color: var(--pq-cyan);
    margin: 0;
    font-size: 22px;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-shadow: 0 0 12px var(--pq-cyan-glow);
}
.banner-left p {
    color: var(--pq-text-dim);
    margin: 4px 0 0 0;
    font-size: 12.5px;
    font-family: 'JetBrains Mono', 'SF Mono', monospace;
}
.banner-right {
    display: flex;
    gap: 18px;
    font-family: 'JetBrains Mono', 'SF Mono', monospace;
    font-size: 11.5px;
    color: var(--pq-text-dim);
    letter-spacing: 0.4px;
}
.banner-stat {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    line-height: 1.3;
}
.banner-stat .k { color: var(--pq-text-mute); font-size: 10px; text-transform: uppercase; }
.banner-stat .v { color: var(--pq-cyan); font-size: 13px; font-weight: 600; }
.banner-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--pq-success);
    box-shadow: 0 0 8px var(--pq-success);
    margin-right: 6px;
    animation: pq-pulse 2s ease-in-out infinite;
}
@keyframes pq-pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.45; }
}

/* =====  Main row fills viewport on big screens  ================= */
.main-stretch {
    min-height: calc(100vh - 230px);
    align-items: stretch !important;
}
.main-stretch > .gr-column,
.main-stretch > [class*="column"] {
    display: flex !important;
    flex-direction: column !important;
}

/* =====  Chatbot panel  ========================================= */
[data-testid="chatbot"], .chatbot, .bubble-wrap {
    background: var(--pq-bg-soft) !important;
    border: 1px solid var(--pq-border-soft) !important;
    border-radius: 10px !important;
    flex: 1 1 auto !important;
    min-height: 520px !important;
}
.message.user, .user-row, [data-testid="user"] {
    background: rgba(34, 211, 238, 0.10) !important;
    border-left: 2px solid var(--pq-cyan) !important;
    color: var(--pq-text) !important;
}
.message.bot, .bot-row, [data-testid="bot"] {
    background: rgba(167, 139, 250, 0.07) !important;
    border-left: 2px solid var(--pq-purple) !important;
    color: var(--pq-text) !important;
}
.message-content, .bubble {
    color: var(--pq-text) !important;
}
.bubble pre, .message pre {
    background: #050810 !important;
    border: 1px solid var(--pq-border-soft) !important;
    border-radius: 6px !important;
    padding: 10px !important;
    color: var(--pq-cyan) !important;
}
.bubble code, .message code {
    color: var(--pq-cyan) !important;
    background: rgba(34, 211, 238, 0.08) !important;
    padding: 1px 5px;
    border-radius: 3px;
}

/* =====  Input row  ============================================= */
textarea, input[type="text"] {
    background: var(--pq-bg-soft) !important;
    color: var(--pq-text) !important;
    border: 1px solid var(--pq-border-soft) !important;
    border-radius: 8px !important;
    font-family: 'Inter', 'PingFang SC', sans-serif !important;
}
textarea:focus, input[type="text"]:focus {
    border-color: var(--pq-cyan) !important;
    box-shadow: 0 0 0 2px var(--pq-cyan-soft), 0 0 14px var(--pq-cyan-glow) !important;
    outline: none !important;
}

/* =====  Buttons  =============================================== */
button.primary, button[variant="primary"], .primary {
    background: linear-gradient(135deg, var(--pq-cyan), #0ea5b5) !important;
    color: #06141a !important;
    border: none !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px;
    box-shadow: 0 0 16px var(--pq-cyan-glow) !important;
    transition: all 0.15s ease;
}
button.primary:hover { transform: translateY(-1px); box-shadow: 0 0 22px var(--pq-cyan-glow) !important; }
button.secondary, button[variant="secondary"], .secondary {
    background: transparent !important;
    color: var(--pq-text-dim) !important;
    border: 1px solid var(--pq-border-soft) !important;
}
button.secondary:hover { color: var(--pq-cyan) !important; border-color: var(--pq-cyan) !important; }

/* =====  Accordion / examples  ================================== */
.accordion, [class*="accordion"] {
    background: var(--pq-bg-soft) !important;
    border: 1px solid var(--pq-border-soft) !important;
    border-radius: 8px !important;
}
.accordion summary { color: var(--pq-text-dim) !important; font-family: 'JetBrains Mono', monospace; font-size: 12px; }

/* =====  Trace panel  =========================================== */
.trace-panel {
    flex: 1 1 auto;
    min-height: 520px;
    max-height: calc(100vh - 260px);
    overflow-y: auto;
    background: var(--pq-bg-soft);
    border: 1px solid var(--pq-border);
    border-radius: 10px;
    box-shadow: 0 0 24px rgba(34, 211, 238, 0.06), inset 0 1px 0 rgba(34, 211, 238, 0.08);
    padding: 14px 16px;
    font-family: 'JetBrains Mono', 'SF Mono', monospace;
    font-size: 12.5px;
    color: var(--pq-text) !important;
}
.trace-panel h3 {
    color: var(--pq-cyan) !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    margin: 16px 0 8px 0 !important;
    text-shadow: 0 0 8px var(--pq-cyan-glow);
    letter-spacing: 0.3px;
}
.trace-panel h3:first-child { margin-top: 0 !important; }
.trace-panel details {
    margin: 8px 0;
    padding: 10px 12px;
    background: var(--pq-bg-card);
    border-left: 2px solid var(--pq-cyan);
    border-radius: 4px;
}
.trace-panel summary {
    cursor: pointer;
    font-weight: 600;
    color: var(--pq-purple);
    letter-spacing: 0.3px;
}
.trace-panel pre {
    background: #050810 !important;
    border: 1px solid var(--pq-border-soft) !important;
    padding: 10px !important;
    border-radius: 4px;
    overflow-x: auto;
    font-size: 11.5px;
    color: var(--pq-cyan);
}
.trace-panel code {
    font-size: 12px;
    color: var(--pq-cyan);
}
.trace-panel strong {
    color: var(--pq-purple);
    font-weight: 600;
}
.trace-panel p { color: var(--pq-text) !important; margin: 6px 0; }

/* Scrollbar */
.trace-panel::-webkit-scrollbar { width: 8px; }
.trace-panel::-webkit-scrollbar-track { background: transparent; }
.trace-panel::-webkit-scrollbar-thumb {
    background: var(--pq-border);
    border-radius: 4px;
}
.trace-panel::-webkit-scrollbar-thumb:hover { background: var(--pq-cyan); }

/* Section header above trace */
.trace-header {
    color: var(--pq-cyan) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin: 0 0 8px 0 !important;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--pq-border-soft);
}
.trace-header * { color: var(--pq-cyan) !important; }

/* =====  Status bar  ============================================ */
.status-bar {
    padding: 10px 16px;
    margin-top: 12px;
    background: linear-gradient(90deg, rgba(34, 211, 238, 0.05), transparent 80%);
    border: 1px solid var(--pq-border-soft);
    border-left: 2px solid var(--pq-cyan);
    border-radius: 6px;
    font-family: 'JetBrains Mono', 'SF Mono', monospace;
    font-size: 12.5px;
    color: var(--pq-text) !important;
    letter-spacing: 0.3px;
}
.status-bar * { color: var(--pq-text) !important; }
.status-bar p { margin: 0 !important; }

/* =====  Labels / headers in the page  ========================== */
label, .label, .gr-block-label {
    color: var(--pq-text-dim) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Markdown text content overrides */
.markdown { color: var(--pq-text); }
"""

# JS that pulls forced dark mode so the theme tokens (background, text)
# actually take their dark values even if the user's browser is in light mode.
_HEAD = """
<script>
window.addEventListener('DOMContentLoaded', () => {
    document.documentElement.classList.add('dark');
    document.body && document.body.classList.add('dark');
});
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

    # Gradio 6.0 moved `theme` and `css` from Blocks() to launch(); we stash
    # them as attributes here so main() can pull them off and forward.
    with gr.Blocks(title=banner_title) as demo:
        gr.HTML(
            f"""
            <div class="banner">
                <div class="banner-left">
                    <h2>◢ {banner_title.upper()} ◣</h2>
                    <p>RECURSIVE LANGUAGE MODELS · 中文问答 · 英文论文语料</p>
                </div>
                <div class="banner-right">
                    <div class="banner-stat">
                        <span class="k">STATUS</span>
                        <span class="v"><span class="banner-dot"></span>ONLINE</span>
                    </div>
                    <div class="banner-stat">
                        <span class="k">CORPUS</span>
                        <span class="v">{n_papers} PAPERS</span>
                    </div>
                    <div class="banner-stat">
                        <span class="k">MODEL</span>
                        <span class="v">{model_name}</span>
                    </div>
                </div>
            </div>
            """
        )

        with gr.Row(elem_classes=["main-stretch"]):
            with gr.Column(scale=2):
                # Gradio 6.x: Chatbot only accepts the messages format
                # (list[{"role", "content"}]); the legacy `type` kwarg was
                # removed. Don't pass it -- our handler already emits dicts.
                chatbot = gr.Chatbot(
                    label="对话",
                    show_label=False,
                )
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="> 输入中文问题，回车提交 …",
                        show_label=False,
                        scale=8,
                        autofocus=True,
                    )
                    submit = gr.Button("⏵ 提交", variant="primary", scale=1)
                    clear = gr.Button("✕ 清空", variant="secondary", scale=1)
                with gr.Accordion("// 示例问题（点一下填入）", open=False):
                    for ex in _EXAMPLES:
                        ex_btn = gr.Button(ex, size="sm")
                        ex_btn.click(lambda e=ex: e, outputs=msg)
            with gr.Column(scale=1):
                gr.Markdown(
                    "▸ REASONING TRACE",
                    elem_classes=["trace-header"],
                )
                trace = gr.Markdown(
                    value="*等待提问…每一轮迭代会在这里实时打印。*",
                    elem_classes=["trace-panel"],
                )

        status = gr.Markdown(
            value="▸ READY",
            elem_classes=["status-bar"],
        )

        submit_event = submit.click(
            handler,
            inputs=[msg, chatbot],
            outputs=[chatbot, trace, status],
        )
        msg.submit(
            handler,
            inputs=[msg, chatbot],
            outputs=[chatbot, trace, status],
        )

        submit_event.then(lambda: "", outputs=msg)

        def do_clear() -> tuple[list, str, str, str]:
            return [], "*等待提问…每一轮迭代会在这里实时打印。*", "▸ READY", ""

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
    # to have ``.name``. Our CSS sets fonts everywhere with !important anyway,
    # so we just leave the theme fonts at their default.
    theme = gr.themes.Base(
        primary_hue="cyan",
        secondary_hue="purple",
        neutral_hue="slate",
        radius_size="md",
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
