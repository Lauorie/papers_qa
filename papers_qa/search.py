"""Custom search tool injected into the RLM REPL.

The in-REPL LLM is bilingual: it receives a Chinese question, expands it into
English keyword variants (synonyms, abbreviations, expansions), and calls
`search_papers(keywords=[...])` to find candidate papers/snippets fast.
"""
from __future__ import annotations

import re
from typing import Any

SEARCH_DESCRIPTION = (
    "search_papers(keywords: list[str], top_k=30, snippet_chars=400, "
    "paper_ids=None) -> list[dict]. Case-insensitive substring search across "
    "all loaded English papers. Returns the top_k papers by total keyword hit "
    "count (OR over keywords), each as {paper_id, score, snippet, hits}. "
    "Use this for fast keyword lookup BEFORE running expensive llm_query calls "
    "over full paper text. Pass multiple English synonyms / acronyms / expanded "
    "forms (the user's question is likely Chinese — translate first)."
)


def build_search_tool(papers: dict[str, str]) -> dict[str, Any]:
    """Return a custom_tools dict registering ``search_papers`` against ``papers``.

    The closure captures ``papers`` by reference; do not mutate it after build.
    """
    lowered: dict[str, str] = {pid: text.lower() for pid, text in papers.items()}

    def search_papers(
        keywords: list[str],
        top_k: int = 30,
        snippet_chars: int = 400,
        paper_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not keywords:
            return []
        kws_lower = [k.lower() for k in keywords if k]
        if not kws_lower:
            return []

        candidate_ids = paper_ids if paper_ids is not None else list(papers.keys())

        scored: list[dict[str, Any]] = []
        for pid in candidate_ids:
            text_lower = lowered.get(pid)
            if text_lower is None:
                continue
            hits: dict[str, int] = {}
            first_pos: int | None = None
            for kw in kws_lower:
                count = text_lower.count(kw)
                if count > 0:
                    hits[kw] = count
                    pos = text_lower.find(kw)
                    if first_pos is None or pos < first_pos:
                        first_pos = pos
            if not hits:
                continue
            snippet = _extract_snippet(papers[pid], first_pos or 0, snippet_chars)
            scored.append(
                {
                    "paper_id": pid,
                    "score": sum(hits.values()),
                    "hits": hits,
                    "snippet": snippet,
                }
            )

        scored.sort(key=lambda r: (-r["score"], r["paper_id"]))
        return scored[:top_k]

    return {
        "search_papers": {
            "tool": search_papers,
            "description": SEARCH_DESCRIPTION,
        }
    }


def _extract_snippet(text: str, center: int, total_chars: int) -> str:
    """Slice ``total_chars`` of context centered around ``center``."""
    half = total_chars // 2
    start = max(0, center - half)
    end = min(len(text), center + half)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    snippet = re.sub(r"\s+", " ", text[start:end]).strip()
    return f"{prefix}{snippet}{suffix}"
