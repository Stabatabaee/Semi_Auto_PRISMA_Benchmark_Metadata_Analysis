# src/adapters/hf_adapter.py
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import LLMAdapter, LLMConfig, LLMResponse


def _getattr(obj, name: str, default=None):
    """Safe getattr that never raises if the attribute is missing."""
    return getattr(obj, name, default)


class HFAdapter(LLMAdapter):
    """
    Adapter for local / HF Hub chatty causal LMs via transformers.

    - Uses fp16 on CUDA if available; otherwise falls back to CPU.
    - Uses tokenizer chat template if present; otherwise builds a simple prompt.
    - Tolerates missing sampling params (temperature/top_p/etc).
    - Only passes supported generation kwargs (avoids 'no attribute top_p' errors).

    Env:
      - HF_TOKEN (optional) if you need private model access
    """

    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)

        # ---- Read config with safe defaults ----
        self.model_id: str = _getattr(cfg, "model", None)
        if not self.model_id:
            raise ValueError("HFAdapter: cfg.model must be provided (e.g., 'Qwen/Qwen2.5-1.5B-Instruct').")

        # Device selection
        user_device = _getattr(cfg, "device", None)
        if user_device in ("cpu", "cuda"):
            self.device = user_device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Generation params (safe)
        self.max_new_tokens     = int(_getattr(cfg, "max_tokens", 256) or 256)
        self.temperature        = float(_getattr(cfg, "temperature", 0.0) or 0.0)
        self.top_p              = _getattr(cfg, "top_p", None)
        self.top_k              = _getattr(cfg, "top_k", None)
        self.repetition_penalty = float(_getattr(cfg, "repetition_penalty", 1.0) or 1.0)
        self.stop               = _getattr(cfg, "stop", None)  # list[str] or None

        # Token and loading
        token = os.getenv("HF_TOKEN", None)

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)

        # Model: fp16 on CUDA, fp32 on CPU
        torch_dtype = torch.float16 if (self.device == "cuda") else torch.float32
        device_map = "auto" if (self.device == "cuda") else None

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            token=token,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )

        if self.device == "cpu":
            self.model = self.model.to("cpu")

        # EOS handling (helps some models stop cleanly)
        self.eos_token_id = getattr(self.tokenizer, "eos_token_id", None)

    def _build_gen_kwargs(self) -> Dict[str, Any]:
        """Build generation kwargs, including only those we actually set."""
        do_sample = self.temperature > 0.0
        kw: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "temperature": self.temperature if do_sample else 0.0,
            "repetition_penalty": self.repetition_penalty,
        }
        if self.top_p is not None:
            kw["top_p"] = float(self.top_p)
        if self.top_k is not None:
            kw["top_k"] = int(self.top_k)
        # If tokenizer exposes eos_token_id, pass it (some chat models respect it)
        if isinstance(self.eos_token_id, int):
            kw["eos_token_id"] = self.eos_token_id
        return kw

    def chat(self, messages: List[Dict[str, str]]) -> LLMResponse:
        """
        messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
        Build a single prompt using chat template (if available) or fallback.
        """
        # Prefer chat template if available
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            # Fallback: concat system + last user
            sys = ""
            usr = ""
            for m in messages:
                if m.get("role") == "system":
                    sys = m.get("content", "") or ""
                elif m.get("role") == "user":
                    usr = m.get("content", "") or ""
            prompt_text = (sys + "\n\n" + usr).strip()

        # Tokenize prompt and remember its length
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        prompt_len = inputs["input_ids"].shape[1]
        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        gen_kwargs = self._build_gen_kwargs()

        # Generate
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        # ---- CRITICAL FIX: decode ONLY the newly generated tokens ----
        gen_only_ids = output_ids[0][prompt_len:]
        full_text = self.tokenizer.decode(gen_only_ids, skip_special_tokens=True).strip()

        # Heuristic: trim after any explicit stop strings
        out_text = full_text
        if self.stop:
            for s in self.stop:
                if s and s in out_text:
                    out_text = out_text.split(s, 1)[0].strip()

        return LLMResponse(
            text=out_text,
            raw={
                "prompt": prompt_text,
                "generated_text": full_text,
                "gen_kwargs": gen_kwargs,
            },
            model=self.model_id,
        )

    def run(self, prompt: str) -> LLMResponse:
        """Minimal unified entrypoint used by the benchmark harness."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        return self.chat(messages)
