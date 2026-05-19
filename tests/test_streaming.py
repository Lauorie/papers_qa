"""Unit tests for papers_qa.streaming. All real LLM calls are mocked."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from papers_qa.config import PapersQAConfig
from papers_qa.runner import PapersQA


@pytest.fixture
def tiny_qa(tmp_path: Path, monkeypatch) -> PapersQA:
    """A PapersQA whose underlying RLM.completion is unset (caller must mock)."""
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "Tiny_2025_0000.0001.md").write_text("GKD is great. SeqKD is fixed.")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("PAPERS_QA_MODEL", "google/gemini-3.1-flash-lite")
    monkeypatch.setenv("PAPERS_QA_PAPERS_DIR", str(papers))
    cfg = PapersQAConfig.from_env(env_file=str(tmp_path / "no.env"))
    return PapersQA(cfg)


def _make_fake_iteration(response: str, code: str, stdout: str) -> Any:
    """Build a minimal object that walks like rlm.core.types.RLMIteration."""
    from rlm.core.types import RLMIteration, CodeBlock, REPLResult
    result = REPLResult(
        stdout=stdout, stderr="", locals={}, execution_time=0.001, final_answer=None
    )
    cb = CodeBlock(code=code, result=result)
    return RLMIteration(
        prompt=[{"role": "user", "content": "x"}],
        response=response,
        code_blocks=[cb],
        iteration_time=0.5,
        final_answer=None,
    )


def test_stream_ask_yields_iterations_then_final(tiny_qa: PapersQA):
    """Two log() calls produce two iteration events; completion result produces one final."""
    from papers_qa.streaming import stream_ask

    iter_a = _make_fake_iteration("根模型回复 A", "print('a')", "a\n")
    iter_b = _make_fake_iteration("根模型回复 B", "print('b')", "b\n")

    fake_completion = MagicMock()
    fake_completion.response = "最终答案"
    fake_completion.usage_summary.total_cost = 0.01
    fake_completion.execution_time = 3.21
    fake_completion.metadata = None

    def fake_call(prompt, root_prompt=None):
        tiny_qa.rlm.logger.log(iter_a)
        tiny_qa.rlm.logger.log(iter_b)
        return fake_completion

    tiny_qa.rlm.completion = fake_call  # type: ignore[method-assign]

    events = list(stream_ask(tiny_qa, "测试问题"))
    types = [e["type"] for e in events]
    assert types == ["iteration", "iteration", "final"]
    assert events[0]["response"] == "根模型回复 A"
    assert events[0]["code_blocks"][0]["code"] == "print('a')"
    assert events[0]["code_blocks"][0]["stdout"] == "a\n"
    assert events[2]["answer"] == "最终答案"
    assert events[2]["cost_usd"] == 0.01
    assert events[2]["duration_s"] == 3.21


def test_stream_ask_handles_exception(tiny_qa: PapersQA):
    """Background-thread exception surfaces as a single error event."""
    from papers_qa.streaming import stream_ask

    def boom(prompt, root_prompt=None):
        raise RuntimeError("boom")

    tiny_qa.rlm.completion = boom  # type: ignore[method-assign]

    events = list(stream_ask(tiny_qa, "测试问题"))
    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert "RuntimeError" in events[0]["error"]
    assert "boom" in events[0]["error"]


def test_logger_swap_is_restored(tiny_qa: PapersQA):
    """After stream_ask returns, qa.rlm.logger is the original instance."""
    from papers_qa.streaming import stream_ask

    original_logger = tiny_qa.rlm.logger

    fake_completion = MagicMock()
    fake_completion.response = "ok"
    fake_completion.usage_summary.total_cost = None
    fake_completion.execution_time = 0.1
    fake_completion.metadata = None

    tiny_qa.rlm.completion = MagicMock(return_value=fake_completion)  # type: ignore[method-assign]

    list(stream_ask(tiny_qa, "q"))

    assert tiny_qa.rlm.logger is original_logger


def test_history_text_is_prepended(tiny_qa: PapersQA):
    """When history_text is non-empty, root_prompt sent to rlm.completion includes it."""
    from papers_qa.streaming import stream_ask

    captured: dict[str, Any] = {}

    def capture(prompt, root_prompt=None):
        captured["root_prompt"] = root_prompt
        fake = MagicMock()
        fake.response = "ok"
        fake.usage_summary.total_cost = None
        fake.execution_time = 0.0
        fake.metadata = None
        return fake

    tiny_qa.rlm.completion = capture  # type: ignore[method-assign]

    list(stream_ask(tiny_qa, "新问题", history_text="Q: 先前问\nA: 先前答"))

    assert "Q: 先前问" in captured["root_prompt"]
    assert "A: 先前答" in captured["root_prompt"]
    assert "新问题" in captured["root_prompt"]


def test_build_history_text_truncates_long_answers():
    """Long bot messages get truncated to 800 chars with ellipsis."""
    from papers_qa.streaming import build_history_text

    long_answer = "x" * 1500
    out = build_history_text([("q1", long_answer)])
    # 800 chars + the … marker → length is bounded
    assert "Q: q1" in out
    assert "A: " in out
    # After "A: " prefix there should NOT be 1500 x's
    assert out.count("x") <= 900  # 800 + some leeway


def test_build_history_text_empty():
    """Empty history → empty string."""
    from papers_qa.streaming import build_history_text
    assert build_history_text([]) == ""


def test_build_history_text_skips_blank_pairs():
    """Pairs where both sides are blank are skipped."""
    from papers_qa.streaming import build_history_text
    out = build_history_text([("q1", "a1"), ("", ""), ("q2", "a2")])
    assert "q1" in out and "q2" in out


def test_concurrent_stream_ask_serializes(tiny_qa: PapersQA):
    """Two stream_ask generators sharing a PapersQA must serialize via the lock."""
    import threading
    from unittest.mock import MagicMock
    from papers_qa.streaming import stream_ask

    inside_first = threading.Event()
    can_finish = threading.Event()

    def first_call(prompt, root_prompt=None):
        inside_first.set()
        # Block until released
        can_finish.wait(timeout=5)
        fake = MagicMock()
        fake.response = "first"
        fake.usage_summary.total_cost = None
        fake.execution_time = 0.0
        fake.metadata = None
        return fake

    tiny_qa.rlm.completion = first_call  # type: ignore[method-assign]

    # Start first stream in a thread
    first_events: list = []
    def drain_first():
        first_events.extend(stream_ask(tiny_qa, "q1"))
    t1 = threading.Thread(target=drain_first, daemon=True)
    t1.start()

    # Wait until first is inside rlm.completion
    assert inside_first.wait(timeout=2), "first call did not start"

    # Now start a second stream; it should block on the lock.
    # We test by attempting to enter the generator and confirming it waits.
    second_events: list = []
    def drain_second():
        # Swap completion to a fast one for the second call
        def second_call(prompt, root_prompt=None):
            fake = MagicMock()
            fake.response = "second"
            fake.usage_summary.total_cost = None
            fake.execution_time = 0.0
            fake.metadata = None
            return fake
        tiny_qa.rlm.completion = second_call  # type: ignore[method-assign]
        second_events.extend(stream_ask(tiny_qa, "q2"))

    t2 = threading.Thread(target=drain_second, daemon=True)
    t2.start()

    # Give t2 a moment; it should NOT have produced events because t1 holds the lock.
    import time
    time.sleep(0.1)
    assert second_events == [], "second stream should have blocked on the lock"

    # Release the first
    can_finish.set()
    t1.join(timeout=3)
    t2.join(timeout=3)

    # Both must have produced one final event each
    assert any(e["type"] == "final" and e["answer"] == "first" for e in first_events)
    assert any(e["type"] == "final" and e["answer"] == "second" for e in second_events)
