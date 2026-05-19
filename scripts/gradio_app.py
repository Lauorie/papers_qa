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
        status = "⏱ 0.0s · 初始化…"
        yield history_pending, trace_md, status

        iter_count = 0

        try:
            for evt in stream_ask(qa, message, history_text=prior_history_text):
                etype = evt["type"]
                if etype == "iteration":
                    iter_count += 1
                    trace_md += render_iteration_md(iter_count, evt)
                    elapsed = time.perf_counter() - t0
                    status = f"⏱ {elapsed:.1f}s · 迭代 {iter_count} · 思考中…"
                    yield history_pending, trace_md, status
                elif etype == "final":
                    final_answer = evt["answer"]
                    elapsed = evt.get("duration_s", time.perf_counter() - t0)
                    cost = evt.get("cost_usd")
                    cost_str = f" · ${cost:.4f}" if cost else ""
                    status = f"✅ 完成 · {elapsed:.1f}s · 迭代 {iter_count}{cost_str}"
                    final_history: list[dict[str, str]] = history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": final_answer},
                    ]
                    yield final_history, trace_md, status
                    return
                elif etype == "error":
                    trace_md += render_error_md(evt["error"])
                    elapsed = time.perf_counter() - t0
                    status = f"❌ 失败 · {elapsed:.1f}s"
                    err_history: list[dict[str, str]] = history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": f"❌ 出错：{evt['error']}"},
                    ]
                    yield err_history, trace_md, status
                    return
                elif etype == "timeout":
                    trace_md += render_timeout_md()
                    elapsed = time.perf_counter() - t0
                    status = f"⏰ 超时 · {elapsed:.1f}s"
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
            status = f"❌ 失败 · {elapsed:.1f}s"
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
.trace-panel {
    max-height: 640px;
    overflow-y: auto;
    font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;
    font-size: 12.5px;
    padding: 12px;
    background: rgba(99, 102, 241, 0.02);
    border-radius: 8px;
}
.trace-panel details {
    margin: 8px 0;
    padding: 10px 12px;
    background: rgba(99, 102, 241, 0.04);
    border-left: 3px solid rgb(99, 102, 241);
    border-radius: 6px;
}
.trace-panel summary {
    cursor: pointer;
    font-weight: 600;
    color: rgb(67, 56, 202);
}
.trace-panel pre {
    background: #f8f9fb;
    padding: 8px;
    border-radius: 4px;
    overflow-x: auto;
    font-size: 12px;
}
.trace-panel code { font-size: 12px; }
.banner {
    padding: 14px 18px;
    background: linear-gradient(120deg, rgb(99, 102, 241), rgb(168, 85, 247));
    color: white;
    border-radius: 10px;
    margin-bottom: 12px;
}
.banner h2 { color: white; margin: 0; }
.banner p { color: rgba(255,255,255,0.85); margin: 4px 0 0 0; font-size: 13px; }
.status-bar {
    padding: 8px 12px;
    background: rgba(99, 102, 241, 0.06);
    border-radius: 6px;
    font-size: 13px;
    color: rgb(67, 56, 202);
}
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
                <h2>📚 {banner_title}</h2>
                <p>中文提问 · 英文论文 · 基于 Recursive Language Models · {n_papers} 篇语料 · 模型 {model_name}</p>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                # Gradio 6.x: Chatbot only accepts the messages format
                # (list[{"role", "content"}]); the legacy `type` kwarg was
                # removed. Don't pass it -- our handler already emits dicts.
                chatbot = gr.Chatbot(
                    label="对话",
                    height=520,
                    show_label=False,
                )
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="你的中文问题…按 Enter 或点提交",
                        show_label=False,
                        scale=8,
                        autofocus=True,
                    )
                    submit = gr.Button("提交", variant="primary", scale=1)
                    clear = gr.Button("清空", variant="secondary", scale=1)
                with gr.Accordion("📝 示例问题（点一下填入）", open=False):
                    for ex in _EXAMPLES:
                        ex_btn = gr.Button(ex, size="sm")
                        ex_btn.click(lambda e=ex: e, outputs=msg)
            with gr.Column(scale=1):
                gr.Markdown("### 🧠 推理轨迹")
                trace = gr.Markdown(
                    value="*提问后这里会实时显示每一轮迭代…*",
                    elem_classes=["trace-panel"],
                )

        status = gr.Markdown(
            value="就绪。",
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
            return [], "*提问后这里会实时显示每一轮迭代…*", "就绪。", ""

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

    theme = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", radius_size="md")

    log.info("Launching: share=%s host=%s port=%s", share, host, port)
    demo.launch(
        share=share,
        server_port=port,
        server_name=host,
        show_error=True,
        theme=theme,
        css=_CSS,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
