"""High-level driver: load papers, build tool, build prompt, run RLM."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from rlm import RLM
from rlm.logger import RLMLogger

from papers_qa.config import PapersQAConfig
from papers_qa.loader import load_papers
from papers_qa.openai_patch import apply_temperature_patch
from papers_qa.prompts import build_bilingual_system_prompt
from papers_qa.search import build_search_tool

# Per-request LLM parameters.
# - PAPERS_QA_TEMPERATURE: sampling temperature. Strictly 0 deadlocks the
#   iterative RLM loop; 0.2 is the safe floor.
# - PAPERS_QA_THINKING_MODE: DeepSeek reasoning toggle. "disabled" skips the
#   slow reasoning phase (only honored by DeepSeek-native API; aiberm proxy
#   currently no-ops it but the flag is still forwarded for future support).
apply_temperature_patch(
    temperature=float(os.environ.get("PAPERS_QA_TEMPERATURE", "0.2")),
    thinking_mode=os.environ.get("PAPERS_QA_THINKING_MODE", "disabled"),
)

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

    def __init__(self, config: PapersQAConfig, *, peek_policy: Any | None = None) -> None:
        self.config = config
        self.papers: dict[str, str] = load_papers(config.papers_dir)
        self.custom_tools: dict[str, Any] = build_search_tool(self.papers)
        self.system_prompt: str = build_bilingual_system_prompt(num_papers=len(self.papers))
        if config.system_prompt_addendum:
            self.system_prompt = self.system_prompt + "\n\n" + config.system_prompt_addendum
        self.peek_policy = peek_policy
        self._base_system_prompt = self.system_prompt  # snapshot — pre-PEEK
        if os.environ.get("PAPERS_QA_DISABLE_DISK_LOGGER"):
            self.logger: RLMLogger = RLMLogger(log_dir=None)
        else:
            config.log_dir.mkdir(parents=True, exist_ok=True)
            self.logger = RLMLogger(log_dir=str(config.log_dir))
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
        if self.peek_policy is not None:
            map_text = self.peek_policy.current_map_text
            # Escape braces so RLM's downstream str.format(custom_tools_section=...)
            # doesn't interpret PEEK item-IDs or content like `{-1}` as placeholders.
            escaped = map_text.replace("{", "{{").replace("}", "}}")
            self.rlm.system_prompt = (
                self._base_system_prompt
                + "\n\n================ Context Map (PEEK) ================\n"
                + escaped
                + "================ End of Context Map ================\n"
            )

        completion = self.rlm.completion(prompt=self.papers, root_prompt=question)

        if self.peek_policy is not None:
            from papers_qa.peek_integration import completion_to_trajectory
            traj = completion_to_trajectory(completion)
            try:
                self.peek_policy.update(trajectory=traj, question=question)
            except Exception as e:
                logger.warning("PEEK policy.update failed (continuing): %s", e)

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
