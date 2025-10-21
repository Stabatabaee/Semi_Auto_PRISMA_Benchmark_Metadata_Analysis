#!/usr/bin/env python3
# scripts/test_adapters.py
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional

# Make sure we can import from src/
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.adapters import (  # noqa: E402
    LLMConfig,
    OpenAIAdapter,
    AnthropicAdapter,
    HFAdapter,
)
from src.adapters.base import coerce_json_text  # noqa: E402


PROMPT_JSON = (
    "Return ONLY a strict JSON object with a single key 'model' and your short "
    "model name as the value (no extra text, no code block). Example: "
    '{"model":"gpt-4o"}'
)


def try_parse_json(text: Optional[str]) -> Dict[str, Any]:
    """Attempt strict JSON parse with helper; fallback to simple echo on failure."""
    obj, err = coerce_json_text(text)
    if obj is not None:
        return obj
    # If not JSON, surface raw (shortened) to help debug small/local models
    raw_short = (text or "")[:240].replace("\n", " ")
    raise ValueError(f"No JSON object found. Raw: {raw_short}...")


def run_openai(model: str) -> Dict[str, Any]:
    cfg = LLMConfig(
        provider="openai",
        model=model,
        system_prompt="You are a helpful assistant.",
        temperature=0.0,
        max_tokens=64,
        json_response=True,
    )
    client = OpenAIAdapter(cfg)
    resp = client.generate(PROMPT_JSON)
    if not resp.ok():
        # Still return a JSON payload (useful for CI/logs)
        return {
            "_debug_openai_error": resp.error or "unknown_error",
            "_debug_openai_raw": resp.raw,
        }
    return try_parse_json(resp.text)


def run_anthropic(model: str) -> Dict[str, Any]:
    cfg = LLMConfig(
        provider="anthropic",
        model=model,
        system_prompt="You are a helpful assistant.",
        temperature=0.0,
        max_tokens=64,
        json_response=True,
    )
    client = AnthropicAdapter(cfg)
    resp = client.generate(PROMPT_JSON)
    if not resp.ok():
        return {
            "_debug_claude_error": resp.error or "unknown_error",
            "_debug_claude_raw": resp.raw,
        }
    return try_parse_json(resp.text)


def run_hf(model: str) -> Dict[str, Any]:
    # Keep settings conservative for tiny models; they can be a bit noisy.
    cfg = LLMConfig(
        provider="hf",
        model=model,
        system_prompt="You are a helpful assistant.",
        temperature=0.0,      # adapters may ignore
        top_p=None,           # adapters may ignore
        max_tokens=64,
        json_response=True,
        device=None,          # let adapter auto-pick cuda/cpu
    )
    client = HFAdapter(cfg)
    resp = client.generate(PROMPT_JSON)
    if not resp.ok():
        raise RuntimeError(resp.error or "HFAdapter returned unknown error")
    return try_parse_json(resp.text)


def main():
    ap = argparse.ArgumentParser(description="Smoke-test LLM adapters.")
    ap.add_argument("--openai-model", default="gpt-4o", help="OpenAI model id")
    ap.add_argument("--anthropic-model", default="claude-3-haiku-20240307", help="Anthropic model id")
    ap.add_argument("--hf-model", default="Qwen/Qwen2.5-1.5B-Instruct", help="Hugging Face model id")
    args = ap.parse_args()

    # 1) OpenAI
    print(f"\n=== Testing OpenAI ({args.openai_model}) ===")
    try:
        out = run_openai(args.openai_model)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    except Exception as e:
        print(f"❌ OpenAI ({args.openai_model}) raised: {e}")

    # 2) Anthropic
    print(f"\n=== Testing Anthropic ({args.anthropic_model}) ===")
    try:
        out = run_anthropic(args.anthropic_model)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    except Exception as e:
        print(f"❌ Anthropic ({args.anthropic_model}) raised: {e}")

    # 3) HuggingFace
    print(f"\n=== Testing HuggingFace ({args.hf_model}) ===")
    try:
        out = run_hf(args.hf_model)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    except Exception as e:
        print(f"❌ HuggingFace ({args.hf_model}) raised: {e}")


if __name__ == "__main__":
    main()
