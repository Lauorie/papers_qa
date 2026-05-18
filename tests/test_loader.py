from pathlib import Path

import pytest

from papers_qa.loader import load_papers


def test_load_papers_returns_dict(tmp_path: Path) -> None:
    (tmp_path / "Foo_2024_1234.5678.md").write_text("Hello world about distillation.")
    (tmp_path / "Bar_2025_9999.0001.md").write_text("Some other content.")
    (tmp_path / "notes.txt").write_text("ignored")

    papers = load_papers(tmp_path)

    assert set(papers.keys()) == {"Foo_2024_1234.5678", "Bar_2025_9999.0001"}
    assert papers["Foo_2024_1234.5678"].startswith("Hello world")


def test_load_papers_real_corpus() -> None:
    corpus = Path("/home/juli/OPD/papers-mds")
    if not corpus.exists():
        pytest.skip("Real corpus not present")
    papers = load_papers(corpus)
    assert len(papers) >= 70
    assert all(isinstance(v, str) and len(v) > 0 for v in papers.values())
    assert any(pid.startswith("Agarwal_2024") for pid in papers)


def test_load_papers_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No .md files"):
        load_papers(tmp_path)


def test_load_papers_missing_dir() -> None:
    with pytest.raises(FileNotFoundError):
        load_papers(Path("/does/not/exist"))
