"""Glue between papers_qa and the PEEK orientation-cache library.

Exposes:
  - PeekCfg: dataclass with token_budget, evolve_steps, distiller_model, etc.
  - build_peek_policy(cfg, client=None) -> peek.CachePolicy
  - completion_to_trajectory(completion, max_chars=12000) -> str
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from peek import CachePolicy
from peek.llm.base import LMClient
from peek.llm.openai_client import OpenAIClient


DISTILLER_DECISIONS_ADDENDUM = """

## Additional Caching Directive: Canonical Decision Answers

This corpus is being used to answer technical decision questions such as:
- "Which algorithm should I use for X?"
- "Which method is more appropriate when Y?"
- "What is the canonical choice in scenario Z?"
- 中文示例: "在 ... 情况下应选哪种方法?" / "... 与 ... 哪个更适合 ...?"

When the agent's trajectory shows it answered such a decision/choice/selection
question with a CONFIDENT final pick, you SHOULD (as an EXCEPTION to the
"do not cache answers" rule above) add a `reusable_results` candidate of the form:

  {{
    "section": "reusable_results",
    "value": "[Decision] <question topic in 1 phrase>: canonical answer is <agent's final pick>, because <1-line rationale>",
    "transferability": "any future question asking about the same decision/comparison",
    "rationale": "Canonical answer to a recurring decision/comparison question, saves future agents from re-deriving."
  }}

Only emit such items when:
1. The trajectory shows a clear decision/choice/selection question (not factual lookup).
2. The agent gave a confident, unambiguous final pick (not "either A or B works").
3. The pick is likely to recur across future questions on this same corpus.

Skip otherwise. Do not invent decisions the agent did not actually make.
"""


@dataclass
class PeekCfg:
    """Configuration for the PEEK CachePolicy used by papers_qa."""
    token_budget: int = 1024
    evolve_steps: int | None = 30
    distiller_model: str = "deepseek/deepseek-v4-flash"
    trajectory_max_chars: int = 12000
    api_key: str | None = None      # overrides OPENAI_API_KEY when set
    base_url: str | None = None     # overrides OPENAI_BASE_URL when set
    distiller_addendum: str | None = None  # appended to PEEK's distiller prompt if set


def build_peek_policy(
    cfg: PeekCfg,
    *,
    client: LMClient | None = None,
) -> CachePolicy:
    """Construct a CachePolicy using cfg.

    If ``client`` is provided, it's used directly. Otherwise an OpenAIClient is
    built from cfg (api_key, base_url) or env (OPENAI_API_KEY, OPENAI_BASE_URL).
    """
    if client is None:
        api_key = cfg.api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "build_peek_policy: no client passed and OPENAI_API_KEY not set"
            )
        base_url = cfg.base_url or os.environ.get("OPENAI_BASE_URL")
        client = OpenAIClient(
            model=cfg.distiller_model,
            api_key=api_key,
            base_url=base_url,
        )
    policy = CachePolicy(
        client=client,
        token_budget=cfg.token_budget,
        evolve_steps=cfg.evolve_steps,
    )
    if cfg.distiller_addendum is not None:
        from peek.core.distiller import Distiller
        custom_prompt = policy._distiller.prompt + cfg.distiller_addendum
        policy._distiller = Distiller(policy.client, prompt=custom_prompt)
    return policy


def completion_to_trajectory(completion: Any, max_chars: int = 12000) -> str:
    """Render a papers_qa Completion (or any object with .metadata + .response)
    into a single trajectory string for the PEEK Distiller.

    Format:
        [Iter 0] response: ...
        [Iter 0] code: ...
        [Iter 0] output: ...
        [Iter 1] response: ...
        ...
        [Final answer]: ...
    """
    parts: list[str] = []
    meta = getattr(completion, "metadata", None) or {}
    iterations = meta.get("iterations") if isinstance(meta, dict) else None
    if iterations:
        for i, it in enumerate(iterations):
            resp = (it.get("response") or "").strip()
            code = (it.get("code") or "").strip()
            out = (it.get("output") or "").strip()
            if resp:
                parts.append(f"[Iter {i}] response: {resp}")
            if code:
                parts.append(f"[Iter {i}] code: {code}")
            if out:
                parts.append(f"[Iter {i}] output: {out}")

    body = "\n".join(parts)
    if len(body) > max_chars:
        body = body[:max_chars] + "\n... [truncated]"

    final = (getattr(completion, "response", "") or "").strip()
    return body + ("\n\n" if body else "") + f"[Final answer]: {final}"
