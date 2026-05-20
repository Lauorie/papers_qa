"""Gradio web UI for papers_qa.

Run:
    python scripts/gradio_app.py                    # local
    python scripts/gradio_app.py --share            # public *.gradio.live
    python scripts/gradio_app.py --share --port 7860 --host 0.0.0.0

Env vars (CLI flags override):
    PAPERS_QA_GRADIO_SHARE=true|false
    PAPERS_QA_GRADIO_PORT=7860
    PAPERS_QA_GRADIO_HOST=127.0.0.1
    PAPERS_QA_TYPEWRITER_DELAY_MS=80
    PAPERS_QA_TYPEWRITER_CHUNK=5
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

import gradio as gr

from papers_qa.config import PapersQAConfig
from papers_qa.runner import PapersQA
from papers_qa.ui.css import CSS, HEAD_JS
from papers_qa.ui.handler import make_chat_handler
from papers_qa.ui.render import render_chat, render_trace
from papers_qa.ui.theme import build_theme

log = logging.getLogger("gradio_app")

_EXAMPLES: list[str] = [
    "Agarwal 2024 这篇论文里 GKD 与 SeqKD 在训练数据上的核心差异是什么？",
    "Hoffmann 2022 的 Chinchilla scaling law 主要结论是什么？",
    "DeepSeek-R1 论文里用了什么 RL 算法？",
    "这批论文里讨论 MoE 路由的有哪些？列出前 3 个 paper_id。",
]


def build_demo(qa: PapersQA, banner_title: str = "papers_qa") -> gr.Blocks:
    """Compose the Claude-style Gradio Blocks UI."""
    handler = make_chat_handler(qa)
    n_papers = len(qa.papers)
    model_name = qa.config.model_name

    with gr.Blocks(title=banner_title, analytics_enabled=False) as demo:
        gr.HTML(
            f"""
            <div class="pq-header">
                <span class="pq-header-mark">✱</span>
                <h2>{banner_title}</h2>
                <span class="pq-sub">Recursive Language Models · {n_papers} papers · {model_name}</span>
            </div>
            """
        )

        with gr.Row(elem_classes=["pq-main"]):
            with gr.Column(scale=17, elem_classes=["pq-col"]):
                chat = gr.HTML(
                    value=render_chat([]),
                    elem_classes=["pq-chat-shell"],
                )
                with gr.Group(elem_classes=["pq-composer-wrap"]):
                    msg = gr.Textbox(
                        placeholder="回复 papers_qa…",
                        show_label=False,
                        autofocus=True,
                        lines=2,
                    )
                    with gr.Row(elem_classes=["pq-buttons"]):
                        clear = gr.Button("清空", variant="secondary")
                        submit = gr.Button("发送", variant="primary")
                    with gr.Accordion("示例问题", open=False):
                        for ex in _EXAMPLES:
                            ex_btn = gr.Button(ex, size="sm")
                            ex_btn.click(lambda e=ex: e, outputs=msg)
            with gr.Column(scale=10, elem_classes=["pq-col"]):
                gr.HTML(
                    '<div class="pq-trace-head">'
                    '<div class="pq-kicker">REASONING</div>'
                    "<h3>推理详情</h3>"
                    "</div>",
                )
                trace = gr.HTML(
                    value=render_trace([]),
                    elem_classes=["pq-trace-shell"],
                )

        # Gradio's State holds the structured chat list (list[dict]) across turns.
        # We expose it as the first output of the click event so the /handler API
        # (used by gradio_client tests) keeps returning the list-of-dicts that
        # existing tests rely on.
        chat_state = gr.State([])
        status = gr.Markdown(value="准备就绪", elem_classes=["pq-status"])

        def _handler_with_state_update(message, history_state):
            for chat_list, trace_html, status_str in handler(message, history_state):
                yield (
                    chat_list,                # state list (also exposed via api)
                    render_chat(chat_list),   # HTML for the chat display
                    trace_html,               # HTML for the trace
                    status_str,               # status markdown
                )

        submit_event = submit.click(
            _handler_with_state_update,
            inputs=[msg, chat_state],
            outputs=[chat_state, chat, trace, status],
            api_name="handler",
        )
        msg.submit(
            _handler_with_state_update,
            inputs=[msg, chat_state],
            outputs=[chat_state, chat, trace, status],
        )
        submit_event.then(lambda: "", outputs=msg)

        def do_clear() -> tuple[list, str, str, str, str]:
            return [], render_chat([]), render_trace([]), "准备就绪", ""

        clear.click(do_clear, outputs=[chat_state, chat, trace, status, msg])

    return demo


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.environ.get(key, "").lower()
    if val in ("true", "1", "yes", "on"):
        return True
    if val in ("false", "0", "no", "off"):
        return False
    return default


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gradio web UI for papers_qa.")
    p.add_argument("--share", action="store_true")
    p.add_argument("--no-share", action="store_true")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--host", type=str, default=None)
    p.add_argument("--title", type=str, default="papers_qa")
    p.add_argument("--env-file", type=str, default=None)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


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

    log.info("Launching: share=%s host=%s port=%s", share, host, port)
    demo.launch(
        share=share,
        server_port=port,
        server_name=host,
        show_error=True,
        theme=build_theme(),
        css=CSS,
        head=HEAD_JS,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
