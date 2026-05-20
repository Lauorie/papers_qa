"""Chat handler: bridges papers_qa.streaming events into Gradio yields.

Public:
    make_chat_handler(qa) -> Gradio generator handler

The returned handler takes (message, history) and yields
``(chat_list, trace_html, status_str)`` tuples on every UI tick. Chat list
shape stays ``list[{"role": str, "content": str, "_text": str}]`` for compat,
but content is now an HTML string produced by ``papers_qa.ui.render``. The
extra ``_text`` field carries plain text so the next turn can rebuild a
clean history_text for the sub-LLM.
"""
from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from typing import Any

from papers_qa.runner import PapersQA
from papers_qa.streaming import build_history_text, stream_ask
from papers_qa.ui.render import (
    derive_progress_line,
    render_assistant_msg,
    render_chat,
    render_error_card,
    render_iter_card,
    render_timeout_card,
    render_trace,
    render_user_msg,
    typewriter_chunks,
)

log = logging.getLogger(__name__)

_DELAY_MS = int(os.environ.get("PAPERS_QA_TYPEWRITER_DELAY_MS", "80"))
_CHUNK = int(os.environ.get("PAPERS_QA_TYPEWRITER_CHUNK", "5"))
_MAX_YIELDS = int(os.environ.get("PAPERS_QA_TYPEWRITER_MAX_YIELDS", "600"))


def _messages_to_pairs(history: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Extract plain (user, bot) text pairs from the HTML-wrapped history."""
    pairs: list[tuple[str, str]] = []
    pending_u: str | None = None
    for m in history:
        role = m.get("role")
        text = m.get("_text", "") or ""
        if role == "user":
            if pending_u is not None:
                pairs.append((pending_u, ""))
            pending_u = text
        elif role == "assistant":
            pairs.append((pending_u or "", text))
            pending_u = None
    if pending_u is not None:
        pairs.append((pending_u, ""))
    return pairs


def make_chat_handler(qa: PapersQA):
    """Return a Gradio generator handler closed over the shared PapersQA."""

    def handler(
        message: str,
        history: list[dict[str, Any]],
    ) -> Iterator[tuple[list[dict[str, Any]], str, str]]:
        # Re-read env vars on each call so monkeypatched values in tests take effect.
        delay_ms = int(os.environ.get("PAPERS_QA_TYPEWRITER_DELAY_MS", str(_DELAY_MS)))
        chunk = int(os.environ.get("PAPERS_QA_TYPEWRITER_CHUNK", str(_CHUNK)))
        max_yields = int(os.environ.get("PAPERS_QA_TYPEWRITER_MAX_YIELDS", str(_MAX_YIELDS)))

        # Empty input guard
        if not message.strip():
            yield [], render_trace([]), "请先输入问题。"
            return

        prior_pairs = _messages_to_pairs(history)
        prior_history_text = build_history_text(prior_pairs)

        progress_rows: list[str] = ["正在分析问题"]
        iter_cards: list[str] = []
        started_ms = int(time.time() * 1000)

        def _stamp_elapsed(html_blob: str, started_ms: int) -> str:
            # Replace ALL placeholder timestamps with the request-start timestamp so
            # the browser JS can compute live elapsed-seconds against its own clock.
            return html_blob.replace('data-pq-elapsed-start="0"', f'data-pq-elapsed-start="{started_ms}"')

        def _snapshot(
            assistant_html: str,
            assistant_text: str = "",
            chat_status: str = "",
        ) -> tuple[list[dict[str, Any]], str, str]:
            assistant_html = _stamp_elapsed(assistant_html, started_ms)
            new_history: list[dict[str, Any]] = list(history) + [
                {"role": "user", "content": render_user_msg(message), "_text": message},
                {"role": "assistant", "content": assistant_html, "_text": assistant_text},
            ]
            return new_history, render_trace(iter_cards), chat_status

        t0 = time.perf_counter()
        # Initial yield - user msg + just "正在分析问题" progress
        yield _snapshot(
            assistant_html=render_assistant_msg(progress_rows=progress_rows),
            chat_status=f"⏱ {time.perf_counter() - t0:.1f}s · 初始化",
        )

        iter_count = 0
        try:
            for evt in stream_ask(qa, message, history_text=prior_history_text):
                etype = evt["type"]
                elapsed = time.perf_counter() - t0
                if etype == "iteration":
                    iter_count += 1
                    iter_cards.append(
                        render_iter_card(
                            iter_count, evt, default_open=iter_count <= 3
                        )
                    )
                    new_lines: list[str] = []
                    for cb in evt.get("code_blocks") or []:
                        line = derive_progress_line(cb)
                        new_lines.append(line or f"推理第 {iter_count} 轮")
                    if new_lines:
                        progress_rows.extend(new_lines)
                    else:
                        progress_rows.append(f"推理第 {iter_count} 轮")
                    yield _snapshot(
                        assistant_html=render_assistant_msg(progress_rows=progress_rows),
                        chat_status=f"⏱ {elapsed:.1f}s · 迭代 {iter_count} · 思考中",
                    )
                elif etype == "final":
                    answer = str(evt.get("answer") or "")
                    duration = float(evt.get("duration_s") or elapsed)
                    cost = evt.get("cost_usd")
                    cost_str = f" · ${cost:.4f}" if cost else ""
                    summary = f"✓ {iter_count} 轮 · {duration:.1f}s{cost_str}"
                    for partial in typewriter_chunks(
                        answer, chunk=chunk, max_yields=max_yields
                    ):
                        yield _snapshot(
                            assistant_html=render_assistant_msg(
                                content=partial,
                                progress_summary=summary,
                                progress_collapsed=True,
                            ),
                            assistant_text=partial,
                            chat_status=f"⏱ {time.perf_counter() - t0:.1f}s · 输出中",
                        )
                        if delay_ms > 0:
                            time.sleep(delay_ms / 1000.0)
                    yield _snapshot(
                        assistant_html=render_assistant_msg(
                            content=answer,
                            progress_summary=summary,
                            progress_collapsed=True,
                        ),
                        assistant_text=answer,
                        chat_status=f"✓ 完成 · {duration:.1f}s · {iter_count} 轮{cost_str}",
                    )
                    return
                elif etype == "error":
                    err = str(evt.get("error") or "未知错误")
                    iter_cards.append(render_error_card(err))
                    yield _snapshot(
                        assistant_html=render_assistant_msg(
                            content=f"❌ 出错：{err}",
                            progress_summary=f"× 失败 · {elapsed:.1f}s",
                            progress_collapsed=True,
                        ),
                        assistant_text=f"出错：{err}",
                        chat_status=f"❌ 失败 · {elapsed:.1f}s",
                    )
                    return
                elif etype == "timeout":
                    iter_cards.append(render_timeout_card())
                    yield _snapshot(
                        assistant_html=render_assistant_msg(
                            content="⚠️ 模型 600s 无响应，请重试。",
                            progress_summary=f"⏰ 超时 · {elapsed:.1f}s",
                            progress_collapsed=True,
                        ),
                        assistant_text="模型 600s 无响应",
                        chat_status=f"⏰ 超时 · {elapsed:.1f}s",
                    )
                    return
        except Exception as e:  # noqa: BLE001
            log.exception("Unexpected error in chat handler")
            elapsed = time.perf_counter() - t0
            err_msg = f"{type(e).__name__}: {e}"
            iter_cards.append(render_error_card(err_msg))
            yield _snapshot(
                assistant_html=render_assistant_msg(
                    content=f"❌ 出错：{err_msg}",
                    progress_summary=f"× 失败 · {elapsed:.1f}s",
                    progress_collapsed=True,
                ),
                assistant_text=f"出错：{err_msg}",
                chat_status=f"❌ 失败 · {elapsed:.1f}s",
            )

    return handler
