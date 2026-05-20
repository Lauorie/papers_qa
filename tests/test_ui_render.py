"""Tests for papers_qa.ui.render."""
from __future__ import annotations

from papers_qa.ui.render import (
    derive_progress_line,
    render_assistant_msg,
    render_chat,
    render_iter_card,
    render_progress_card,
    render_user_msg,
    typewriter_chunks,
)


# -----------------------------------------------------------------------------
# derive_progress_line
# -----------------------------------------------------------------------------


def test_derive_progress_line_search_papers_with_keywords():
    cb = {
        "code": 'search_results = search_papers(keywords=["GSM8K", "Qwen3"], top_k=10)',
        "stdout": "Found 5 papers\n[{'paper_id': 'X', ...}]",
        "stderr": "",
    }
    line = derive_progress_line(cb)
    assert line is not None
    assert "检索" in line
    assert "GSM8K" in line or "Qwen3" in line


def test_derive_progress_line_paper_read():
    cb = {
        "code": "text = context['Qwen3 Technical Report'][:50000]",
        "stdout": "",
        "stderr": "",
    }
    line = derive_progress_line(cb)
    assert line is not None
    assert "读取" in line
    assert "Qwen3" in line


def test_derive_progress_line_llm_query():
    cb = {
        "code": "answer = llm_query(f'Question: {q}\\n{paper}')",
        "stdout": "...",
        "stderr": "",
    }
    line = derive_progress_line(cb)
    assert line is not None
    assert "sub-LLM" in line or "查询" in line


def test_derive_progress_line_llm_query_batched():
    cb = {
        "code": "answers = llm_query_batched([p1, p2, p3])",
        "stdout": "",
        "stderr": "",
    }
    line = derive_progress_line(cb)
    assert line is not None
    assert "3" in line or "并发" in line or "批量" in line


def test_derive_progress_line_answer_ready():
    cb = {
        "code": 'answer["content"] = result\nanswer["ready"] = True',
        "stdout": "",
        "stderr": "",
        "final_answer": True,
    }
    line = derive_progress_line(cb)
    assert line is not None
    assert "整合" in line or "完成" in line


def test_derive_progress_line_fallback_returns_none():
    cb = {"code": "x = 1 + 1", "stdout": "", "stderr": ""}
    assert derive_progress_line(cb) is None


# -----------------------------------------------------------------------------
# typewriter_chunks
# -----------------------------------------------------------------------------


def test_typewriter_chunks_basic():
    out = list(typewriter_chunks("12345678901234", chunk=5))
    assert out == ["12345", "1234567890", "12345678901234"]


def test_typewriter_chunks_exact_multiple():
    out = list(typewriter_chunks("1234567890", chunk=5))
    assert out == ["12345", "1234567890"]


def test_typewriter_chunks_empty_string():
    assert list(typewriter_chunks("", chunk=5)) == []


def test_typewriter_chunks_smaller_than_chunk():
    assert list(typewriter_chunks("hi", chunk=5)) == ["hi"]


def test_typewriter_chunks_max_yields_cap():
    text = "x" * 10000
    out = list(typewriter_chunks(text, chunk=5, max_yields=10))
    assert len(out) <= 10
    assert out[-1] == text


# -----------------------------------------------------------------------------
# render_user_msg / render_assistant_msg
# -----------------------------------------------------------------------------


def test_render_user_msg_basic():
    out = render_user_msg("你好")
    assert "pq-msg" in out
    assert "pq-msg-user" in out
    assert "你好" in out


def test_render_user_msg_escapes_html():
    out = render_user_msg("<script>alert(1)</script>")
    assert "<script>" not in out
    assert "&lt;script&gt;" in out or "&amp;lt;" in out


def test_render_assistant_msg_renders_markdown_basics():
    out = render_assistant_msg("**bold** and `code`")
    assert "bold" in out
    assert "code" in out
    assert "pq-msg-assistant" in out


def test_render_assistant_msg_with_progress_card():
    out = render_assistant_msg(content="", progress_rows=["正在分析", "检索关键词"])
    assert "pq-progress" in out
    assert "正在分析" in out
    assert "检索关键词" in out


def test_render_assistant_msg_collapsed_progress():
    out = render_assistant_msg(
        content="最终答案",
        progress_summary="✓ 5 轮 · 23s",
        progress_collapsed=True,
    )
    assert "5 轮" in out
    assert "23s" in out
    assert "最终答案" in out


# -----------------------------------------------------------------------------
# render_progress_card
# -----------------------------------------------------------------------------


def test_render_progress_card_active_rows():
    out = render_progress_card(rows=["a", "b", "c"])
    assert "pq-progress" in out
    assert "pq-progress-row" in out
    assert out.count("pq-progress-row") == 3


def test_render_progress_card_collapsed():
    out = render_progress_card(rows=[], summary="✓ 3 轮 · 12s", collapsed=True)
    assert "pq-progress-collapsed" in out
    assert "3 轮" in out


# -----------------------------------------------------------------------------
# render_iter_card
# -----------------------------------------------------------------------------


def test_render_iter_card_default_open():
    evt = {
        "type": "iteration",
        "response": "thinking…",
        "code_blocks": [{"code": "x=1", "stdout": "", "stderr": "", "final_answer": None}],
        "iteration_time": 1.0,
    }
    out = render_iter_card(1, evt, default_open=True)
    assert '<details class="pq-iter"' in out
    assert " open" in out
    assert "迭代" in out
    assert "1" in out


def test_render_iter_card_state_clean():
    evt = {
        "response": "",
        "code_blocks": [{"code": "x=1", "stdout": "1", "stderr": "", "final_answer": None}],
        "iteration_time": 0.5,
    }
    out = render_iter_card(2, evt, default_open=False)
    assert 'data-state="clean"' in out


def test_render_iter_card_state_error():
    evt = {
        "code_blocks": [{"code": "1/0", "stdout": "", "stderr": "ZeroDivisionError", "final_answer": None}],
        "iteration_time": 0.1,
    }
    out = render_iter_card(3, evt, default_open=False)
    assert 'data-state="error"' in out
    assert "ZeroDivisionError" in out


def test_render_iter_card_state_final():
    evt = {
        "code_blocks": [
            {"code": 'answer["ready"]=True', "stdout": "", "stderr": "", "final_answer": "Hi"}
        ],
        "iteration_time": 0.05,
    }
    out = render_iter_card(4, evt, default_open=False)
    assert 'data-state="final"' in out


def test_render_iter_card_collapsed_when_default_open_false():
    evt = {"code_blocks": [], "iteration_time": 0.1}
    out = render_iter_card(5, evt, default_open=False)
    assert " open" not in out


# -----------------------------------------------------------------------------
# render_chat
# -----------------------------------------------------------------------------


def test_render_chat_wraps_messages_in_scroll_shell():
    msgs = [{"role": "user", "content": render_user_msg("你好")}]
    out = render_chat(msgs)
    assert "pq-chat-scroll" in out
    assert "你好" in out


def test_render_chat_empty_shows_placeholder():
    out = render_chat([])
    assert "pq-chat-empty" in out


def test_render_chat_handles_already_html_content():
    msgs = [
        {"role": "user", "content": '<div class="pq-msg pq-msg-user">你好</div>'},
        {"role": "assistant", "content": '<div class="pq-msg pq-msg-assistant">回答</div>'},
    ]
    out = render_chat(msgs)
    assert out.count('class="pq-msg ') == 2
    assert "你好" in out and "回答" in out


# =============================================================================
# Handler integration tests
# =============================================================================
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from papers_qa.config import PapersQAConfig
from papers_qa.runner import PapersQA


@pytest.fixture
def tiny_qa(tmp_path: Path, monkeypatch) -> PapersQA:
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "Tiny_2025.md").write_text("hello")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("PAPERS_QA_MODEL", "deepseek/deepseek-v4-flash")
    monkeypatch.setenv("PAPERS_QA_PAPERS_DIR", str(papers))
    cfg = PapersQAConfig.from_env(env_file=str(tmp_path / "no.env"))
    return PapersQA(cfg)


def test_handler_yields_user_msg_immediately(tiny_qa: PapersQA, monkeypatch):
    from papers_qa.ui.handler import make_chat_handler

    fake = MagicMock()
    fake.response = "答案"
    fake.usage_summary.total_cost = None
    fake.execution_time = 0.1
    fake.metadata = None
    tiny_qa.rlm.completion = MagicMock(return_value=fake)  # type: ignore[method-assign]

    monkeypatch.setenv("PAPERS_QA_TYPEWRITER_DELAY_MS", "0")

    handler = make_chat_handler(tiny_qa)
    gen = handler("你好", [])
    first_chat, _trace, _status = next(gen)
    assert isinstance(first_chat, list)
    assert len(first_chat) >= 1
    user_msg = next(m for m in first_chat if m.get("role") == "user")
    assert "你好" in user_msg["content"]
    for _ in gen:
        pass


def test_handler_final_yield_contains_answer_text(tiny_qa: PapersQA, monkeypatch):
    from papers_qa.ui.handler import make_chat_handler

    fake = MagicMock()
    fake.response = "最终答案"
    fake.usage_summary.total_cost = None
    fake.execution_time = 0.1
    fake.metadata = None
    tiny_qa.rlm.completion = MagicMock(return_value=fake)  # type: ignore[method-assign]

    monkeypatch.setenv("PAPERS_QA_TYPEWRITER_DELAY_MS", "0")

    handler = make_chat_handler(tiny_qa)
    last_chat = None
    for chat, _, _ in handler("你好", []):
        last_chat = chat
    bot = next(m for m in last_chat if m.get("role") == "assistant")
    assert "最终答案" in bot["content"]


def test_handler_error_path(tiny_qa: PapersQA, monkeypatch):
    from papers_qa.ui.handler import make_chat_handler

    def boom(prompt, root_prompt=None):
        raise RuntimeError("boom")

    tiny_qa.rlm.completion = boom  # type: ignore[method-assign]
    monkeypatch.setenv("PAPERS_QA_TYPEWRITER_DELAY_MS", "0")

    handler = make_chat_handler(tiny_qa)
    last_chat = None
    last_status = None
    for chat, _, status in handler("你好", []):
        last_chat = chat
        last_status = status
    bot = next(m for m in last_chat if m.get("role") == "assistant")
    assert "RuntimeError" in bot["content"] or "出错" in bot["content"]
    assert "失败" in last_status or "ERROR" in last_status


def test_handler_empty_message_no_thinking(tiny_qa: PapersQA, monkeypatch):
    from papers_qa.ui.handler import make_chat_handler

    handler = make_chat_handler(tiny_qa)
    chat, _, status = next(handler("   ", []))
    assert chat == []
    assert "请先输入" in status


# =============================================================================
# Markdown rendering (full library, not the old minimal subset)
# =============================================================================


def test_render_assistant_msg_renders_table():
    md = """| Model | Score |
| --- | --- |
| A | 1.0 |
| B | 2.0 |
"""
    out = render_assistant_msg(md)
    assert "<table>" in out or "<table " in out
    assert "<th>" in out and "Model" in out
    assert "<td>" in out and "1.0" in out


def test_render_assistant_msg_renders_bullets():
    out = render_assistant_msg("- one\n- two\n- three")
    assert "<ul>" in out
    assert "<li>one</li>" in out or "<li>one" in out


def test_render_assistant_msg_renders_numbered():
    out = render_assistant_msg("1. first\n2. second")
    assert "<ol>" in out
    assert "first" in out and "second" in out


def test_render_assistant_msg_renders_heading():
    out = render_assistant_msg("### Chinchilla\n\nbody text")
    assert "<h3>" in out
    assert "Chinchilla" in out


def test_render_assistant_msg_renders_fenced_code():
    out = render_assistant_msg("```python\nx = 1\n```")
    assert "<code" in out
    assert "x = 1" in out or "x" in out


def test_render_assistant_msg_html_in_markdown_is_escaped():
    out = render_assistant_msg("Hello <script>alert(1)</script>")
    assert "<script>" not in out
    assert "&lt;script&gt;" in out or "alert(1)" in out
