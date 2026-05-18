"""Bilingual system prompt: Chinese question over English paper corpus."""
from __future__ import annotations

from rlm.utils.prompts import RLM_SYSTEM_PROMPT

BILINGUAL_ADDENDUM = """

===================== Bilingual Q&A Guide =====================

You are answering questions about a corpus of {num_papers} English machine-learning research papers.

**Context shape:** The `context` variable is a Python dict:
    context: dict[str, str]   # {paper_id: full_paper_markdown_text}

Paper IDs look like `Agarwal_2024_2306.13649`, `DeepSeekAI_2025_2501.12948`, etc.
List all paper IDs with `list(context.keys())`. Each value is the full English
markdown of one paper (typically 30k-300k chars).

**Critical bilingual rule:** The user's question is almost always in CHINESE,
but the papers are in ENGLISH. Before searching, you MUST translate the user's
Chinese terms into multiple English variants. Generate 5-15 keyword candidates
covering:
  - direct translations (知识蒸馏 → "knowledge distillation")
  - common abbreviations (KD, GKD, RLHF, SFT, MoE, CoT, ...)
  - synonyms / related terms (蒸馏 → distill, distillation, distilling)
  - sub-concepts the question implies (on-policy, off-policy, teacher, student)
  - author / paper IDs if mentioned

Do NOT search English papers with Chinese keywords — they will not match.

**Recommended workflow:**

1. Translate the Chinese question; brainstorm an English-keyword list.
2. Call `search_papers(keywords=[...], top_k=10)` to find candidate papers.
3. For each high-scoring paper, either:
   (a) call `llm_query(f"Question: {q}\\nPaper text:\\n{context[pid]}")`
       (single-paper Q&A; the sub-LLM handles ~500k chars), or
   (b) call `llm_query_batched([...])` over multiple candidate papers at once
       for parallel extraction.
4. If a single paper is huge, chunk `context[pid]` first.
5. Aggregate findings; produce the final answer **in Chinese** unless the
   question explicitly requests English.

**Examples of good keyword expansion:**
  Chinese question: "GKD 跟 SeqKD 在损失函数上的区别"
  → keywords=["GKD", "Generalized Knowledge Distillation", "SeqKD",
              "Sequence-Level KD", "loss function", "JSD", "KL divergence",
              "forward KL", "reverse KL"]

  Chinese question: "MoE 模型在 long context 上的表现怎么样？"
  → keywords=["MoE", "Mixture of Experts", "long context",
              "long-context", "sparse", "routing", "experts"]

**Final answer language:** Respond in Chinese unless the user's question is
already in English. Cite paper IDs you used (e.g., "据 Agarwal_2024_2306.13649
所述...").

================================================================
"""


def build_bilingual_system_prompt(num_papers: int) -> str:
    """Return RLM_SYSTEM_PROMPT extended with bilingual + corpus-specific guidance.

    Implementation notes:
    - Uses `str.replace("{num_papers}", ...)` for our one substitution; we can't use
      `.format()` here because the addendum contains many literal braces (paper_id
      examples, f-string snippets) that `.format()` would crash on.
    - After our substitution, we DOUBLE remaining `{` and `}` in the addendum so
      that when the RLM library later runs
      `system_prompt.format(custom_tools_section=...)` on the concatenation, those
      literal braces survive (e.g., `{{paper_id}}` becomes `{paper_id}` in the
      output). The base `RLM_SYSTEM_PROMPT` is already correctly escaped upstream;
      we only need to escape OUR addendum, never the base.
    """
    addendum = BILINGUAL_ADDENDUM.replace("{num_papers}", str(num_papers))
    addendum = addendum.replace("{", "{{").replace("}", "}}")
    return RLM_SYSTEM_PROMPT + addendum
