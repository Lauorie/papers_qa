"""Monkey-patch RLM's ``OpenAIClient`` to use temperature=0 by default.

Why: RLM's ``OpenAIClient.completion`` calls ``chat.completions.create`` with
only ``model`` and ``messages``. The OpenAI client library uses provider
defaults (typically temperature=1) which makes the answer non-deterministic.
For a Q&A system over papers, deterministic answers are strongly preferred —
we observed Gemini Flash Lite hallucinating numbers on ~1/3 of runs when
temperature is left at default.

This module patches ``OpenAIClient.completion`` and ``acompletion`` to inject
``temperature=0`` into the API call. The patch is idempotent (applies once).
"""
from __future__ import annotations

import logging
from typing import Any

from rlm.clients.openai import OpenAIClient

logger = logging.getLogger(__name__)

_PATCH_FLAG = "_papers_qa_temperature_patched"
_DEFAULT_TEMPERATURE = 0.0


def apply_temperature_patch(temperature: float = _DEFAULT_TEMPERATURE) -> None:
    """Force ``temperature`` on every ``OpenAIClient.completion`` call.

    Safe to call multiple times — only patches once.
    """
    if getattr(OpenAIClient, _PATCH_FLAG, False):
        return

    _orig_completion = OpenAIClient.completion
    _orig_acompletion = OpenAIClient.acompletion

    def completion(  # type: ignore[no-redef]
        self: OpenAIClient,
        prompt: str | list[dict[str, Any]],
        model: str | None = None,
    ) -> str:
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = prompt

        model = model or self.model_name
        if not model:
            raise ValueError("Model name is required for OpenAI client.")

        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )
        self._track_cost(response, model)
        return response.choices[0].message.content

    async def acompletion(  # type: ignore[no-redef]
        self: OpenAIClient,
        prompt: str | list[dict[str, Any]],
        model: str | None = None,
    ) -> str:
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = prompt

        model = model or self.model_name
        if not model:
            raise ValueError("Model name is required for OpenAI client.")

        response = await self.async_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )
        self._track_cost(response, model)
        return response.choices[0].message.content

    OpenAIClient.completion = completion  # type: ignore[method-assign]
    OpenAIClient.acompletion = acompletion  # type: ignore[method-assign]
    setattr(OpenAIClient, _PATCH_FLAG, True)
    logger.info("OpenAIClient patched: temperature=%s", temperature)
