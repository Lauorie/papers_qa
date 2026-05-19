"""Tests for the Gradio chat handler — specifically the message format it emits.

Gradio 6.x's gr.Chatbot defaults to type="messages" which validates input as
list[{"role": "user"|"assistant", "content": str}]. If the handler emits the
legacy tuples format, postprocess raises at runtime in the browser flow.
These tests pin down the messages-format contract without spinning up Gradio.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

# Make the scripts/ directory importable
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from papers_qa.config import PapersQAConfig
from papers_qa.runner import PapersQA


@pytest.fixture
def tiny_qa(tmp_path: Path, monkeypatch) -> PapersQA:
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "Tiny_2025_0000.0001.md").write_text("Distillation paper.")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("PAPERS_QA_MODEL", "google/gemini-3.1-flash-lite")
    monkeypatch.setenv("PAPERS_QA_PAPERS_DIR", str(papers))
    cfg = PapersQAConfig.from_env(env_file=str(tmp_path / "no.env"))
    return PapersQA(cfg)


def _is_message_dict(m: Any) -> bool:
    return (
        isinstance(m, dict)
        and m.get("role") in {"user", "assistant"}
        and isinstance(m.get("content"), str)
    )


def test_handler_initial_yield_uses_messages_format(tiny_qa: PapersQA):
    """First yield (before any RLM iteration) must already be in messages format."""
    import gradio_app

    fake_completion = MagicMock()
    fake_completion.response = "答案"
    fake_completion.usage_summary.total_cost = None
    fake_completion.execution_time = 0.1
    fake_completion.metadata = None
    tiny_qa.rlm.completion = MagicMock(return_value=fake_completion)  # type: ignore[method-assign]

    handler = gradio_app.make_chat_handler(tiny_qa)
    gen = handler("你好", [])
    first_chat, _trace, _status = next(gen)
    assert isinstance(first_chat, list)
    assert all(_is_message_dict(m) for m in first_chat), f"got {first_chat!r}"
    # Should contain the user message at minimum
    assert any(m["role"] == "user" and m["content"] == "你好" for m in first_chat)
    # Drain the generator so the daemon thread shuts down cleanly
    for _ in gen:
        pass


def test_handler_final_yield_uses_messages_format(tiny_qa: PapersQA):
    """Last yield (after the 'final' event) must be in messages format."""
    import gradio_app

    fake_completion = MagicMock()
    fake_completion.response = "最终答案"
    fake_completion.usage_summary.total_cost = None
    fake_completion.execution_time = 0.1
    fake_completion.metadata = None
    tiny_qa.rlm.completion = MagicMock(return_value=fake_completion)  # type: ignore[method-assign]

    handler = gradio_app.make_chat_handler(tiny_qa)
    last_chat: Any = None
    for chat, _trace, _status in handler("你好", []):
        last_chat = chat
    assert isinstance(last_chat, list)
    assert all(_is_message_dict(m) for m in last_chat), f"got {last_chat!r}"
    assert any(
        m["role"] == "assistant" and m["content"] == "最终答案"
        for m in last_chat
    )


def test_handler_error_yield_uses_messages_format(tiny_qa: PapersQA):
    """An error event must also yield messages-format history."""
    import gradio_app

    def boom(prompt, root_prompt=None):
        raise RuntimeError("oops")

    tiny_qa.rlm.completion = boom  # type: ignore[method-assign]

    handler = gradio_app.make_chat_handler(tiny_qa)
    last_chat: Any = None
    for chat, _trace, _status in handler("你好", []):
        last_chat = chat
    assert all(_is_message_dict(m) for m in last_chat), f"got {last_chat!r}"
    assert any(
        m["role"] == "assistant" and "RuntimeError" in m["content"]
        for m in last_chat
    )


def test_handler_accepts_prior_messages_history(tiny_qa: PapersQA):
    """A prior history in messages format must be threaded through correctly."""
    import gradio_app

    captured_root_prompt: dict[str, Any] = {}

    def capture(prompt, root_prompt=None):
        captured_root_prompt["value"] = root_prompt
        fake = MagicMock()
        fake.response = "新回复"
        fake.usage_summary.total_cost = None
        fake.execution_time = 0.0
        fake.metadata = None
        return fake

    tiny_qa.rlm.completion = capture  # type: ignore[method-assign]

    history = [
        {"role": "user", "content": "之前的问"},
        {"role": "assistant", "content": "之前的答"},
    ]
    handler = gradio_app.make_chat_handler(tiny_qa)
    last_chat: Any = None
    for chat, _trace, _status in handler("新的问", history):
        last_chat = chat
    # Prior turn preserved + new pair appended
    assert last_chat[0] == {"role": "user", "content": "之前的问"}
    assert last_chat[1] == {"role": "assistant", "content": "之前的答"}
    assert last_chat[-2] == {"role": "user", "content": "新的问"}
    assert last_chat[-1] == {"role": "assistant", "content": "新回复"}
    # The prior history block was woven into the root prompt
    assert "之前的问" in captured_root_prompt["value"]
    assert "之前的答" in captured_root_prompt["value"]


def test_handler_empty_message_returns_messages_format(tiny_qa: PapersQA):
    """Empty input must still yield a list of dicts (never tuples)."""
    import gradio_app

    handler = gradio_app.make_chat_handler(tiny_qa)
    chat, _trace, status = next(handler("   ", []))
    assert isinstance(chat, list)
    # Empty history with empty input → no messages
    assert chat == []
    assert "请先输入问题" in status
