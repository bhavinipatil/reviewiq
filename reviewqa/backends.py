"""Chat-model backends used for LABELING (not for answering; answering lives in llm.py).

Free path: run an open model on your own machine and talk to it over the OpenAI-compatible API that
Ollama and vLLM both expose:
    ollama:  base url http://localhost:11434/v1   (e.g. model "qwen2.5:7b-instruct")
    vllm:    base url http://localhost:8000/v1
Paid path: anthropic (ANTHROPIC_API_KEY) or openai (OPENAI_API_KEY).
Model names change often; pass whatever your server or provider currently lists.
"""
from __future__ import annotations

import os
from typing import List, Optional

import httpx


class Backend:
    name = "backend"
    batched = False          # True: complete_many() runs many prompts in one go (local GPU models)
    batch_size = 1

    def complete(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 150) -> str:
        raise NotImplementedError

    def complete_many(self, system: str, users: List[str], temperature: float = 0.0, max_tokens: int = 150) -> List[str]:
        return [self.complete(system, u, temperature, max_tokens) for u in users]


class OpenAICompatBackend(Backend):
    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None, timeout: float = 120.0,
                 client: Optional[httpx.Client] = None, label: str = "openai_compat"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.name = f"{label}:{model}"
        self.client = client or httpx.Client(timeout=timeout)

    def complete(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 150) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        r = self.client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""


class AnthropicBackend(Backend):
    def __init__(self, model: str, api_key: Optional[str] = None):
        import anthropic                                   # pip install anthropic
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        self.name = f"anthropic:{model}"

    def complete(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 150) -> str:
        msg = self.client.messages.create(model=self.model, system=system, max_tokens=max_tokens,
                                          temperature=temperature, messages=[{"role": "user", "content": user}])
        return "".join(getattr(b, "text", "") for b in msg.content)


class HFLocalBackend(Backend):
    """Run a Hugging Face chat model inside this process, many sentences per GPU call.

    No Ollama or server needed: it only needs torch + transformers in your venv. Set HF_HOME to a folder you
    own (see env_server.sh) so the model download stays inside your project folder. A 7B model in 16-bit needs
    roughly 15 GB of GPU memory; use a smaller model (for example a 3B one) if the GPU is shared.
    """
    batched = True

    def __init__(self, model: str, batch_size: int = 32, device: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"                       # generation needs left padding
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model, dtype="auto")
        except TypeError:                                    # older transformers call it torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto")
        self.model.to(self.device).eval()
        self.batch_size = batch_size
        self.name = f"hf-local:{model}"

    def complete(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 150) -> str:
        return self.complete_many(system, [user], temperature, max_tokens)[0]

    def complete_many(self, system: str, users: List[str], temperature: float = 0.0, max_tokens: int = 150) -> List[str]:
        out: List[str] = []
        for b in range(0, len(users), self.batch_size):
            chunk = users[b:b + self.batch_size]
            prompts = [self.tok.apply_chat_template([{"role": "system", "content": system},
                                                     {"role": "user", "content": u}],
                                                    tokenize=False, add_generation_prompt=True) for u in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            kw = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_tokens, pad_token_id=self.tok.pad_token_id, **kw)
            new = gen[:, enc["input_ids"].shape[1]:]
            out.extend(self.tok.batch_decode(new, skip_special_tokens=True))
        return out


def get_backend(kind: str, model: str, base_url: Optional[str] = None, batch_size: int = 32) -> Backend:
    base_url = base_url or os.environ.get("REVIEWQA_LLM_BASE_URL")
    if kind == "ollama":
        return OpenAICompatBackend(base_url or "http://localhost:11434/v1", model, label="ollama")
    if kind == "vllm":
        return OpenAICompatBackend(base_url or "http://localhost:8000/v1", model, label="vllm")
    if kind == "openai":
        return OpenAICompatBackend(base_url or "https://api.openai.com/v1", model,
                                   api_key=os.environ.get("OPENAI_API_KEY"), label="openai")
    if kind == "anthropic":
        return AnthropicBackend(model)
    if kind == "hf":
        return HFLocalBackend(model, batch_size=batch_size)
    raise ValueError(f"unknown backend '{kind}' (ollama, vllm, openai, anthropic, hf)")
