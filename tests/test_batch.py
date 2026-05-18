import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def tiny_corpus(tmp_path: Path, monkeypatch) -> Path:
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "Tiny_2025_0000.0001.md").write_text("Distillation paper.")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("PAPERS_QA_MODEL", "google/gemini-3.1-flash-lite")
    monkeypatch.setenv("PAPERS_QA_PAPERS_DIR", str(papers))
    return papers


def test_batch_handles_failures(tiny_corpus, tmp_path, monkeypatch):
    """Bad lines logged & skipped; failures recorded with error field."""
    from papers_qa.runner import AskResult, PapersQA

    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "out.jsonl"
    in_path.write_text(
        '{"id": "q1", "question": "Q one"}\n'
        "not-a-json\n"
        '{"id": "q2", "question": "Q two"}\n'
    )

    def fake_ask(self, question: str) -> AskResult:
        if "two" in question:
            raise RuntimeError("boom")
        return AskResult(
            question=question, answer="A", cost_usd=0.0, duration_s=0.0, trajectory=None
        )

    monkeypatch.setattr(PapersQA, "ask", fake_ask)

    monkeypatch.setattr(sys, "argv", ["ask_batch.py", str(in_path), "--out", str(out_path)])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import importlib
    import ask_batch
    importlib.reload(ask_batch)
    ask_batch.main()

    rows = [json.loads(line) for line in out_path.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["id"] == "q1"
    assert rows[0]["answer"] == "A"
    assert rows[0]["error"] is None
    assert rows[1]["id"] == "q2"
    assert rows[1]["answer"] is None
    assert "RuntimeError" in rows[1]["error"]
