"""Live event stream from RLM iterations, for the Gradio UI.

We subclass ``rlm.logger.RLMLogger`` so that every completed ``RLMIteration``
is pushed onto a ``queue.Queue`` in addition to being written to JSONL on
disk. ``stream_ask`` runs ``rlm.completion`` on a daemon thread and yields
events from the queue, so the caller (Gradio's generator-streaming) can
update the UI in real time.

Public API:
- ``stream_ask(qa, question, history_text="") -> Iterator[dict]``
- ``build_history_text(history) -> str``
"""
from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Iterator
from typing import Any

from rlm.core.types import RLMIteration
from rlm.logger import RLMLogger

from papers_qa.runner import PapersQA

logger = logging.getLogger(__name__)

# Sentinel used internally to signal "background thread finished."
_DONE_SENTINEL: dict[str, Any] = {}

# How long to wait between events before giving up. Tuned for the worst-case
# single-iteration latency on aiberm.com plus margin for hiccups.
_EVENT_TIMEOUT_S = 600.0

# Truncate prior assistant turns when stitching history into the new
# root_prompt -- keeps the root LLM's context bounded.
_HISTORY_TURN_TRUNCATE = 800

# Serializes ``stream_ask`` calls: ``rlm.completion`` mutates ``qa.rlm.logger``
# state, so concurrent streams on the same PapersQA would interleave loggers.
# Effective single-stream-at-a-time; Gradio's queue surfaces concurrent
# requests as a wait state to other users.
_STREAM_LOCK = threading.Lock()


class _QueueLogger(RLMLogger):
    """RLMLogger that also pushes structured iteration events onto a Queue."""

    def __init__(self, log_dir: str | None, events: "queue.Queue[dict[str, Any]]") -> None:
        super().__init__(log_dir=log_dir)
        self._events = events

    def log(self, iteration: RLMIteration) -> None:  # type: ignore[override]
        super().log(iteration)
        try:
            self._events.put(_iteration_to_event(iteration))
        except Exception:
            logger.exception("Failed to push iteration event")


def _iteration_to_event(it: RLMIteration) -> dict[str, Any]:
    """Convert an RLMIteration into a JSON-serializable event dict."""
    code_blocks: list[dict[str, Any]] = []
    for cb in it.code_blocks:
        result = cb.result
        code_blocks.append(
            {
                "code": cb.code,
                "stdout": result.stdout if result else "",
                "stderr": result.stderr if result else "",
                "final_answer": result.final_answer if result else None,
            }
        )
    return {
        "type": "iteration",
        "response": it.response or "",
        "code_blocks": code_blocks,
        "final_answer": it.final_answer,
        "iteration_time": it.iteration_time,
    }


def _build_root_prompt(question: str, history_text: str) -> str:
    """Prepend a textual chat history block to the user's question."""
    if not history_text.strip():
        return question
    return (
        "对话历史（参考用，不要重复回答已答过的部分）：\n"
        f"{history_text}\n\n新问题：{question}"
    )


def stream_ask(
    qa: PapersQA,
    question: str,
    history_text: str = "",
) -> Iterator[dict[str, Any]]:
    """Yield iteration events as RLM thinks, then a final or error event.

    Streams are serialized: concurrent ``stream_ask`` calls on the same PapersQA
    block on a module-level lock until the prior stream finishes. This is a
    deliberate constraint because ``rlm.completion`` mutates ``qa.rlm.logger``
    during execution.

    Early-exit caveat: if the caller stops consuming this generator before a
    terminal event, the background ``rlm.completion`` thread continues running
    to completion (writes JSONL, may consume API budget). Python cannot safely
    interrupt a blocking LLM call.

    Args:
        qa: A live PapersQA instance.
        question: The user's question (typically Chinese).
        history_text: Optional textual chat history to prepend.

    Yields:
        ``{"type": "iteration", "response": str, "code_blocks": list[dict],
           "final_answer": str | None, "iteration_time": float | None}``
        ``{"type": "final", "answer": str, "duration_s": float,
           "cost_usd": float | None}`` on success
        ``{"type": "error", "error": "TypeName: msg"}`` on exception
        ``{"type": "timeout"}`` if no event for ``_EVENT_TIMEOUT_S`` seconds
    """
    with _STREAM_LOCK:
        events: "queue.Queue[dict[str, Any]]" = queue.Queue()

        original_logger = qa.rlm.logger
        streaming_logger = _QueueLogger(
            log_dir=str(qa.config.log_dir),
            events=events,
        )
        qa.rlm.logger = streaming_logger

        root_prompt = _build_root_prompt(question, history_text)
        result_holder: dict[str, Any] = {"result": None, "error": None}

        def run() -> None:
            try:
                result_holder["result"] = qa.rlm.completion(
                    prompt=qa.papers,
                    root_prompt=root_prompt,
                )
            except Exception as e:  # noqa: BLE001
                result_holder["error"] = e
            finally:
                events.put(_DONE_SENTINEL)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        try:
            while True:
                try:
                    evt = events.get(timeout=_EVENT_TIMEOUT_S)
                except queue.Empty:
                    yield {"type": "timeout"}
                    return
                if evt is _DONE_SENTINEL:
                    if result_holder["error"] is not None:
                        err = result_holder["error"]
                        yield {"type": "error", "error": f"{type(err).__name__}: {err}"}
                        return
                    r = result_holder["result"]
                    cost = (
                        r.usage_summary.total_cost
                        if r.usage_summary is not None
                        else None
                    )
                    yield {
                        "type": "final",
                        "answer": r.response,
                        "duration_s": r.execution_time,
                        "cost_usd": cost,
                    }
                    return
                yield evt
        finally:
            qa.rlm.logger = original_logger


def build_history_text(history: list[tuple[str, str]]) -> str:
    """Format ``(user, bot)`` turn pairs into a single history block.

    Truncates each assistant message to ``_HISTORY_TURN_TRUNCATE`` chars to
    keep the root prompt bounded across long conversations.
    """
    if not history:
        return ""
    lines: list[str] = []
    for q, a in history:
        if not q and not a:
            continue
        if q:
            lines.append(f"Q: {q}")
        if a:
            snippet = a if len(a) <= _HISTORY_TURN_TRUNCATE else a[:_HISTORY_TURN_TRUNCATE] + "…"
            lines.append(f"A: {snippet}")
    return "\n".join(lines)
