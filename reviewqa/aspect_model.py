"""The trainable tagger: any Hugging Face encoder + mean pooling + one 4-way head per topic.

Output for one sentence is a [n_aspects, 4] table of probabilities (none / negative / neutral / positive),
so a single forward pass tags every topic, including sentences that mix opinions
("great screen but tinny speakers"). Imports torch, so it is only loaded when a model is used.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

N_CLASSES = 4


class AspectModel(nn.Module):
    def __init__(self, config, n_aspects: int, n_classes: int = N_CLASSES, dropout: float = 0.1,
                 pretrained_name: Optional[str] = None):
        super().__init__()
        self.encoder = (AutoModel.from_pretrained(pretrained_name, config=config) if pretrained_name
                        else AutoModel.from_config(config))
        # Newer transformers versions may load a checkpoint in fp16/bf16. Training in half precision gives
        # NaN loss and a dtype clash with the float32 head, so always train and run the encoder in float32.
        self.encoder.float()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(config.hidden_size, n_aspects * n_classes)
        self.n_aspects, self.n_classes = n_aspects, n_classes

    def forward(self, input_ids, attention_mask):
        hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(hs.dtype)
        pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(self.drop(pooled)).view(-1, self.n_aspects, self.n_classes)


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def new_model(base: str, n_aspects: int, device: str) -> Tuple[AspectModel, "AutoTokenizer"]:
    config = AutoConfig.from_pretrained(base)
    tok = AutoTokenizer.from_pretrained(base)
    model = AspectModel(config, n_aspects, pretrained_name=base).to(device)
    return model, tok


def save_model(model: AspectModel, tokenizer, out_dir: str, meta: Dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    model.encoder.config.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(sd, os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "tagger_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_model(model_dir: str, device: str = "auto"):
    device = pick_device(device)
    with open(os.path.join(model_dir, "tagger_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    config = AutoConfig.from_pretrained(model_dir)
    model = AspectModel(config, len(meta["aspects"]), N_CLASSES)
    model.load_state_dict(torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu"))
    model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(model_dir)
    return model, tok, meta, device


@torch.no_grad()
def predict_probs(model: AspectModel, tokenizer, sentences: Sequence[str], device: str, batch_size: int = 64,
                  max_len: int = 128, progress: bool = False) -> np.ndarray:
    """-> float32 array [n_sentences, n_aspects, 4]. Sorted by length internally so padding stays small."""
    model.eval()
    n = len(sentences)
    out = np.zeros((n, model.n_aspects, model.n_classes), dtype=np.float32)
    order = sorted(range(n), key=lambda i: len(sentences[i]))
    done_at = max(1, (n // batch_size) // 10)
    for bi, b in enumerate(range(0, n, batch_size)):
        idx = order[b:b + batch_size]
        enc = tokenizer([sentences[i] for i in idx], padding=True, truncation=True, max_length=max_len,
                        return_tensors="pt").to(device)
        probs = torch.softmax(model(enc["input_ids"], enc["attention_mask"]).float(), dim=-1)
        out[idx] = probs.cpu().numpy()
        if progress and bi % done_at == 0:
            print(f"  tagged {min(b + batch_size, n)}/{n} sentences", file=sys.stderr, flush=True)
    return out
