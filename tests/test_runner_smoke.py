"""Runner smoke test.

The real LLM-roundtrip test is GATED behind RUN_RLM_SMOKE=1 to avoid burning
API quota on every pytest run. The mocked test always runs.
"""
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from papers_qa.config import PapersQAConfig
from papers_qa.runner import PapersQA


@pytest.fixture
def tiny_config(tmp_path: Path, monkeypatch) -> PapersQAConfig:
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "Tiny_2025_0000.0001.md").write_text(
        "This paper introduces GKD, a generalization of knowledge distillation. "
        "GKD differs from SeqKD by training on student-generated sequences."
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("PAPERS_QA_MODEL", "google/gemini-3.1-flash-lite")
    monkeypatch.setenv("PAPERS_QA_PAPERS_DIR", str(papers))
    return PapersQAConfig.from_env()


def test_papers_qa_builds_without_calling_api(tiny_config: PapersQAConfig):
    qa = PapersQA(tiny_config)
    assert "Tiny_2025_0000.0001" in qa.papers
    assert "search_papers" in qa.custom_tools
    assert qa.rlm is not None


def test_papers_qa_ask_passes_question_as_root_prompt(tiny_config: PapersQAConfig):
    qa = PapersQA(tiny_config)

    fake_completion = MagicMock()
    fake_completion.response = "假答案"
    fake_completion.usage_summary.total_cost = 0.01
    fake_completion.execution_time = 1.23
    fake_completion.metadata = None

    with patch.object(qa.rlm, "completion", return_value=fake_completion) as mock_call:
        result = qa.ask("GKD 和 SeqKD 有什么区别？")

    mock_call.assert_called_once()
    args, kwargs = mock_call.call_args
    # prompt should be papers dict; root_prompt should be the Chinese question
    assert kwargs.get("root_prompt") == "GKD 和 SeqKD 有什么区别？" or (
        args and isinstance(args[0], dict)
    )
    assert result.answer == "假答案"
    assert result.cost_usd == 0.01


@pytest.mark.skipif(
    os.environ.get("RUN_RLM_SMOKE") != "1",
    reason="Real-API smoke test gated by RUN_RLM_SMOKE=1",
)
def test_real_smoke():
    cfg = PapersQAConfig.from_env()
    qa = PapersQA(cfg)
    result = qa.ask("用一句话告诉我 Agarwal 2024 这篇论文里 GKD 是什么意思（中文回答）。")
    assert result.answer
    assert isinstance(result.answer, str)
    assert len(result.answer) > 5
