"""High-level driver: load papers, build tool, build prompt, run RLM."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from rlm import RLM
from rlm.logger import RLMLogger

from papers_qa.config import PapersQAConfig
from papers_qa.loader import load_papers
from papers_qa.prompts import build_bilingual_system_prompt
from papers_qa.search import build_search_tool

logger = logging.getLogger(__name__)


@dataclass
class AskResult:
    question: str
    answer: str
    cost_usd: float | None
    duration_s: float
    trajectory: dict[str, Any] | None


class PapersQA:
    """Chinese-question / English-paper QA driver wrapping RLM."""

    def __init__(self, config: PapersQAConfig) -> None:
        self.config = config
        self.papers: dict[str, str] = load_papers(config.papers_dir)
        self.custom_tools: dict[str, Any] = build_search_tool(self.papers)
        self.system_prompt: str = build_bilingual_system_prompt(num_papers=len(self.papers))
        config.log_dir.mkdir(parents=True, exist_ok=True)
        self.logger: RLMLogger = RLMLogger(log_dir=str(config.log_dir))
        self.rlm: RLM = RLM(
            backend="openai",
            backend_kwargs={
                "model_name": config.model_name,
                "api_key": config.api_key,
                "base_url": config.base_url,
            },
            environment="local",
            max_iterations=config.max_iterations,
            max_depth=config.max_depth,
            max_budget=config.max_budget_usd,
            max_timeout=config.max_timeout_s,
            custom_system_prompt=self.system_prompt,
            custom_tools=self.custom_tools,
            logger=self.logger,
            verbose=True,
        )
        logger.info(
            "PapersQA ready: %d papers, model=%s, base_url=%s",
            len(self.papers),
            config.model_name,
            config.base_url,
        )

    def ask(self, question: str) -> AskResult:
        """Ask a (Chinese) question against the corpus, return the answer + trajectory."""
        completion = self.rlm.completion(prompt=self.papers, root_prompt=question)
        cost = (
            completion.usage_summary.total_cost
            if completion.usage_summary
            else None
        )
        return AskResult(
            question=question,
            answer=completion.response,
            cost_usd=cost,
            duration_s=completion.execution_time,
            trajectory=completion.metadata,
        )
