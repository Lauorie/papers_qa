"""Load English markdown papers from a directory into a dict keyed by filename stem."""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_papers(papers_dir: Path) -> dict[str, str]:
    """Read every *.md file under ``papers_dir`` into a {filename_stem: full_text} dict.

    Args:
        papers_dir: Directory containing flat list of .md files.

    Returns:
        Dict mapping paper_id (filename without .md) to full text.

    Raises:
        FileNotFoundError: if directory does not exist or contains no .md files.
    """
    papers_dir = Path(papers_dir)
    if not papers_dir.exists():
        raise FileNotFoundError(f"Papers directory not found: {papers_dir}")

    md_files = sorted(papers_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files in {papers_dir}")

    papers: dict[str, str] = {}
    for path in md_files:
        papers[path.stem] = path.read_text(encoding="utf-8")
    logger.info("Loaded %d papers from %s", len(papers), papers_dir)
    return papers
