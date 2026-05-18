"""Frozen configuration for papers_qa, sourced from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class PapersQAConfig:
    """All runtime knobs in one immutable bundle."""

    api_key: str
    base_url: str
    model_name: str
    papers_dir: Path
    max_iterations: int
    max_depth: int
    max_budget_usd: float | None
    max_timeout_s: float | None
    log_dir: Path

    @classmethod
    def from_env(cls, env_file: str | None = None) -> "PapersQAConfig":
        """Build config from environment. Loads .env if present."""
        load_dotenv(env_file)

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is required. Set it in .env or your shell."
            )

        papers_dir_str = os.environ.get("PAPERS_QA_PAPERS_DIR")
        if not papers_dir_str:
            raise ValueError("PAPERS_QA_PAPERS_DIR is required.")
        papers_dir = Path(papers_dir_str).expanduser().resolve()

        log_dir = Path(
            os.environ.get("PAPERS_QA_LOG_DIR", "outputs/logs")
        ).expanduser().resolve()

        return cls(
            api_key=api_key,
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model_name=os.environ.get("PAPERS_QA_MODEL", "google/gemini-3.1-flash-lite"),
            papers_dir=papers_dir,
            max_iterations=int(os.environ.get("PAPERS_QA_MAX_ITERATIONS", "30")),
            max_depth=int(os.environ.get("PAPERS_QA_MAX_DEPTH", "2")),
            max_budget_usd=_optional_float("PAPERS_QA_MAX_BUDGET_USD"),
            max_timeout_s=_optional_float("PAPERS_QA_MAX_TIMEOUT_S"),
            log_dir=log_dir,
        )


def _optional_float(key: str) -> float | None:
    raw = os.environ.get(key)
    if raw is None or raw == "":
        return None
    return float(raw)
