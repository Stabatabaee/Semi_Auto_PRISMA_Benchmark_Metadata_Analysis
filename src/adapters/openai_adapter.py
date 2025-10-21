# src/adapters/openai_adapter.py
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

try:
    from openai import OpenAI  # >=1.0
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore

from .base import LLMAdapter, LLMConfig, LLMResponse


class OpenAIAdapter(LLMAdapter):
    """
    Adapter for OpenAI Chat Completions (e.g., gpt-4o, gpt-4.1, o4-mini).
    Requires env var: OPENAI_API_KEY
    """

    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        if OpenAI is None:
            raise ImportError(
                "openai SDK not installed. Add `openai>=1.0.0` to requirements.txt."
            )
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set.")
        self.client = OpenAI(api_key=api_key)

    def chat(self, messages: List[Dict[str, str]]) -> LLMResponse:
        """
        messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
        """
        # Map config
        params: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature or 0.0,
            "top_p": self.cfg.top_p or 1.0,
            "max_tokens": self.cfg.max_tokens or 512,
        }
        if self.cfg.stop:
            params["stop"] = self.cfg.stop

        # Call API
        resp = self.client.chat.completions.create(**params)

        # Extract text
        text: Optional[str] = None
        if resp and resp.choices and resp.choices[0].message:
            text = resp.choices[0].message.content
        if text is None:
            text = ""

        return LLMResponse(
            text=text,
            raw={
                "request": {k: v for k, v in params.items() if k != "messages"},
                "response": resp.model_dump() if hasattr(resp, "model_dump") else str(resp),
            },
            model=self.cfg.model,
        )

    def run(self, prompt: str) -> LLMResponse:
        """
        Minimal unified entrypoint used by the benchmark harness.
        Sends a 2-message chat (system + user).
        """
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        return self.chat(messages)
