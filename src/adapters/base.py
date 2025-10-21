# src/adapters/base.py
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------
# Configuration & Data Holders
# -----------------------------

@dataclass
class LLMConfig:
    """
    Canonical configuration passed to every adapter.

    Required:
        provider: "openai" | "anthropic" | "hf"
        model: provider-specific model name (e.g., "gpt-4o", "claude-3-haiku-20240307",
               "Qwen/Qwen2.5-1.5B-Instruct")

    Optional generation controls:
        system_prompt: Optional system instruction for chat-style models
        temperature:   float in [0, 1] (adapters may clamp/ignore)
        top_p:         nucleus sampling (adapters may clamp/ignore)
        top_k:         optional (some local/HF models use it)
        max_tokens:    upper bound on generated tokens
        stop:          list of stop strings
        json_response: if True, downstream will try to coerce output to valid JSON
        device:        hint for local/HF models: "cuda", "cpu", "mps", or None (auto)
        timeout:       optional request timeout (seconds)
    """
    # REQUIRED
    provider: str
    model: str

    # OPTIONAL
    system_prompt: Optional[str] = None
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: Optional[int] = None
    max_tokens: int = 256
    stop: Optional[List[str]] = None
    json_response: bool = True

    # HF/local convenience
    device: Optional[str] = None
    timeout: Optional[int] = None


@dataclass
class LLMResponse:
    """
    Normalized response wrapper returned by all adapters.
    - text:   primary content (may be None on error)
    - error:  optional error string (None on success)
    - raw:    provider-specific raw payload for debugging/auditing
    - model:  model id/name reported by the adapter (optional)
    """
    text: Optional[str]
    error: Optional[str] = None
    raw: Dict[str, Any] = None
    model: Optional[str] = None

    def ok(self) -> bool:
        return self.error is None and self.text is not None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LLMAdapter:
    """
    Abstract base adapter.

    Subclasses must implement `chat(messages)`.
    The `run(prompt)` convenience builds minimal messages and calls `chat`.
    """
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    # --- to be implemented by subclasses ---
    def chat(self, messages: List[Dict[str, str]]) -> LLMResponse:
        raise NotImplementedError

    # --- optional convenience for one-shot prompts ---
    def run(self, prompt: str) -> LLMResponse:
        messages = ensure_messages(
            user_prompt=prompt,
            system_prompt=self.cfg.system_prompt or "You are a helpful assistant.",
        )
        return self.chat(messages)

    # Back-compat: some older code may call `generate`
    def generate(self, prompt: str) -> LLMResponse:
        return self.run(prompt)


# -----------------------------
# Small Shared Utilities
# -----------------------------

def ensure_messages(user_prompt: str, system_prompt: Optional[str] = None) -> List[Dict[str, str]]:
    """
    Build a minimal, provider-agnostic chat message array.

    Returns e.g.:
        [
          {"role": "system", "content": "..."} (if provided),
          {"role": "user", "content": user_prompt}
        ]
    """
    msgs: List[Dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    return msgs


def extract_first_json_object(text: str) -> Optional[str]:
    """
    Extract the first top-level JSON object from `text` by brace scanning.
    Returns a substring like '{"key": "value"}' or None if not found.
    """
    if not text:
        return None

    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            json.loads(s)
            return s
        except Exception:
            pass

    depth = 0
    start_idx = -1
    for i, ch in enumerate(s):
        if ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx != -1:
                    candidate = s[start_idx : i + 1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except Exception:
                        start_idx = -1
                        continue
    return None


def coerce_json_text(text: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Attempt to coerce `text` into a parsed JSON object.
    Returns (obj, error_str). If obj is not None, it's valid JSON.
    If error_str is not None, it contains a short reason.
    """
    if not text:
        return None, "empty_text"

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, None
        return None, "json_not_object"
    except Exception:
        pass

    frag = extract_first_json_object(text)
    if frag is None:
        return None, "no_json_fragment_found"

    try:
        obj = json.loads(frag)
        if isinstance(obj, dict):
            return obj, None
        return None, "json_fragment_not_object"
    except Exception as e:
        return None, f"json_fragment_parse_error: {e}"


__all__ = [
    "LLMConfig",
    "LLMResponse",
    "LLMAdapter",
    "ensure_messages",
    "extract_first_json_object",
    "coerce_json_text",
]
