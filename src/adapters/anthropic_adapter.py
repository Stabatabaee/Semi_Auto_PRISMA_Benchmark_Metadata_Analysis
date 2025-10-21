# src/adapters/anthropic_adapter.py
from __future__ import annotations

import os
from typing import Any, Dict, List

try:
    import anthropic  # anthropic>=0.30.0
except Exception:  # pragma: no cover
    anthropic = None  # type: ignore

from .base import LLMAdapter, LLMConfig, LLMResponse


class AnthropicAdapter(LLMAdapter):
    """
    Adapter for Anthropic Messages API (e.g., Claude 3 family).
    Requires env var: ANTHROPIC_API_KEY
    """

    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        if anthropic is None:
            raise ImportError(
                "anthropic SDK not installed. Add `anthropic>=0.30.0` to requirements.txt."
            )
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY not set.")
        self.client = anthropic.Anthropic(api_key=api_key)

    def chat(self, messages: List[Dict[str, str]]) -> LLMResponse:
        """
        messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
        Claude expects a system string and a list of user/assistant turns.
        We convert the incoming messages into (system, content) per API.
        """
        system_text = ""
        content: List[Dict[str, str]] = []
        for m in messages:
            role = m.get("role", "user")
            if role == "system":
                system_text = m.get("content", "") or ""
            elif role == "user":
                content.append({"role": "user", "content": m.get("content", "") or ""})
            elif role == "assistant":
                content.append({"role": "assistant", "content": m.get("content", "") or ""})

        params: Dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens or 512,
            "temperature": self.cfg.temperature or 0.0,
            "system": system_text,
            "messages": content if content else [{"role": "user", "content": ""}],
        }

        resp = self.client.messages.create(**params)

        # Extract text (concatenate text parts)
        out_text = ""
        if getattr(resp, "content", None):
            parts = []
            for p in resp.content:
                # Claude returns items with type:text and attr .text
                t = getattr(p, "text", None)
                if t:
                    parts.append(t)
            out_text = "".join(parts)

        return LLMResponse(
            text=out_text,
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
