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


@dataclass
class PeekCfg:
    """Configuration for the PEEK CachePolicy used by papers_qa."""
    token_budget: int = 1024
    evolve_steps: int | None = 30
    distiller_model: str = "deepseek/deepseek-v4-flash"
    trajectory_max_chars: int = 12000
    api_key: str | None = None      # overrides OPENAI_API_KEY when set
    base_url: str | None = None     # overrides OPENAI_BASE_URL when set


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
    return CachePolicy(
        client=client,
        token_budget=cfg.token_budget,
        evolve_steps=cfg.evolve_steps,
    )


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
