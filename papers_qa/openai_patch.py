"""Monkey-patch RLM's ``OpenAIClient`` to set request parameters per-call.

Why: RLM's ``OpenAIClient.completion`` only passes ``model`` and ``messages``
to the SDK. We need control over a few extra parameters for sane behavior:

- ``temperature``: default provider temperatures (often 1.0) hallucinate
  numbers in our Q&A use case. We default to a low value (0.2).
- ``thinking`` (DeepSeek): DeepSeek v4 reasoning models think before
  responding, which is slow inside an iterative agent loop. The
  DeepSeek-native API accepts ``extra_body={"thinking": {"type": "disabled"}}``
  to skip the thinking phase. We pass it through. The aiberm.com proxy
  currently ignores it (silent passthrough no-op), but it works on the
  native ``https://api.deepseek.com`` endpoint.

This module patches ``OpenAIClient.completion`` and ``acompletion`` (idempotent).
"""
from __future__ import annotations

import logging
from typing import Any

from rlm.clients.openai import OpenAIClient

logger = logging.getLogger(__name__)

_PATCH_FLAG = "_papers_qa_temperature_patched"
_DEFAULT_TEMPERATURE = 0.2
# "disabled" | "enabled" | "" (empty disables the param entirely so non-DeepSeek
# providers don't receive an unknown extra_body field).
_DEFAULT_THINKING = "disabled"


def apply_temperature_patch(
    temperature: float = _DEFAULT_TEMPERATURE,
    thinking_mode: str = _DEFAULT_THINKING,
) -> None:
    """Force ``temperature`` (and DeepSeek ``thinking`` mode) on every
    ``OpenAIClient.completion`` call.

    Args:
        temperature: Sampling temperature. 0.0 deadlocks RLM's iterative
            loop; 0.2 is the recommended floor.
        thinking_mode: Passed to DeepSeek as
            ``extra_body={"thinking": {"type": <mode>}}``. Use ``"disabled"``
            to skip the slow reasoning phase, ``"enabled"`` to force it,
            empty string to omit the parameter (for non-DeepSeek providers).

    Safe to call multiple times — only patches once.
    """
    if getattr(OpenAIClient, _PATCH_FLAG, False):
        return

    extra_body: dict[str, Any] = {}
    if thinking_mode:
        extra_body["thinking"] = {"type": thinking_mode}

    def _create_kwargs(model: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if extra_body:
            kw["extra_body"] = extra_body
        return kw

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

        response = self.client.chat.completions.create(**_create_kwargs(model, messages))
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
            **_create_kwargs(model, messages)
        )
        self._track_cost(response, model)
        return response.choices[0].message.content

    OpenAIClient.completion = completion  # type: ignore[method-assign]
    OpenAIClient.acompletion = acompletion  # type: ignore[method-assign]
    setattr(OpenAIClient, _PATCH_FLAG, True)
    logger.info(
        "OpenAIClient patched: temperature=%s, thinking_mode=%s",
        temperature,
        thinking_mode or "(unset)",
    )
