"""Step 3: fine-tune a small encoder on the LLM-labelled sentences (distillation).

Needs torch + transformers. Runs on CPU (slow: expect 30 to 90 minutes for a few thousand sentences with a
small base model) or on a GPU (minutes). Progress lines are flushed so `tail -f` works.

    nohup python -m reviewqa finetune --labels data/labels.jsonl --out models/tagger > finetune.log 2>&1 &
    tail -f finetune.log
"""
from __future__ import annotations

import copy
import random
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from . import aspect_model as am
from .labeling import read_jsonl
from .tagger import ASPECT_IDS, CLASS_NAMES, NAME_STANCE
from .tagger_eval import prf

Example = Tuple[str, List[int]]       # sentence, class id (0..3) per topic


def labels_to_vector(labels: Dict[str, str]) -> List[int]:
    v = [0] * len(ASPECT_IDS)
    for a, name in labels.items():
        if a in ASPECT_IDS and name in NAME_STANCE:
            st = NAME_STANCE[name]
            v[ASPECT_IDS.index(a)] = {-1: 1, 0: 2, 1: 3}[st]
    return v


def load_examples(path: str, min_agreement: float = 0.0) -> List[Example]:
    out: List[Example] = []
    for r in read_jsonl(path):
        if r.get("labels") is None:
            continue
        if r.get("unstable", 0) > 0 or r.get("agreement", 1.0) < min_agreement:
            continue                                         # the labeler was not sure: do not teach from it
        out.append((r["sentence"], labels_to_vector(r["labels"])))
    return out


def class_weights(examples: List[Example], device: str) -> torch.Tensor:
    counts = np.ones(am.N_CLASSES)
    for _, v in examples:
        for c in v:
            counts[c] += 1
    w = (counts.sum() / (am.N_CLASSES * counts)) ** 0.5       # softened inverse frequency
    return torch.tensor(w / w.mean(), dtype=torch.float32, device=device)


def joint_f1(pred: np.ndarray, gold: np.ndarray) -> Dict[str, float]:
    """pred, gold: [n, n_aspects] class ids."""
    pm, gm = pred > 0, gold > 0
    tp = float(((pred == gold) & pm & gm).sum())
    fp = float(pm.sum()) - tp
    fn = float(gm.sum()) - tp
    p, r, f = prf(tp, fp, fn)
    d_tp = float((pm & gm).sum())
    _, _, df = prf(d_tp, float(pm.sum()) - d_tp, float(gm.sum()) - d_tp)
    return {"joint_f1": f, "joint_p": p, "joint_r": r, "detect_f1": df}


def finetune(labels_path: str, out_dir: str, base: str = "distilbert-base-uncased", epochs: int = 4,
             batch_size: int = 32, lr: float = 5e-5, val_frac: float = 0.1, max_len: int = 96,
             min_agreement: float = 0.0, device: str = "auto", seed: int = 13, val_path: Optional[str] = None,
             log: Callable[[str], None] = lambda s: print(s, flush=True)) -> Dict:
    from transformers import get_linear_schedule_with_warmup
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = am.pick_device(device)
    examples = load_examples(labels_path, min_agreement)
    if val_path:
        val = load_examples(val_path)
        train = examples
    else:
        random.Random(seed).shuffle(examples)
        n_val = max(1, int(len(examples) * val_frac))
        val, train = examples[:n_val], examples[n_val:]
    if len(train) < 8:
        raise ValueError(f"only {len(train)} usable training sentences in {labels_path}; label more first")
    log(f"device={device} base={base} train={len(train)} val={len(val)} epochs={epochs} batch={batch_size}")

    model, tok = am.new_model(base, len(ASPECT_IDS), device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train, device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train) + batch_size - 1) // batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()

    best, best_state, history = -1.0, None, []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        random.Random(seed + ep).shuffle(train)
        run_loss, nb = 0.0, 0
        for b in range(0, len(train), batch_size):
            batch = train[b:b + batch_size]
            enc = tok([s for s, _ in batch], padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt").to(device)
            y = torch.tensor([v for _, v in batch], device=device)          # [B, A]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(enc["input_ids"], enc["attention_mask"])      # [B, A, C]
            loss = loss_fn(logits.float().reshape(-1, am.N_CLASSES), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            nb += 1
            if nb % 20 == 0:
                log(f"  epoch {ep} step {nb} loss {run_loss / nb:.4f}")
        probs = am.predict_probs(model, tok, [s for s, _ in val], device, batch_size * 2, max_len)
        m = joint_f1(probs.argmax(-1), np.array([v for _, v in val]))
        m.update({"epoch": ep, "train_loss": run_loss / max(nb, 1), "secs": time.perf_counter() - t0})
        history.append(m)
        log(f"epoch {ep}/{epochs} loss {m['train_loss']:.4f} val joint-F1 {m['joint_f1']:.3f} "
            f"detect-F1 {m['detect_f1']:.3f} ({m['secs']:.0f}s)")
        if m["joint_f1"] > best:
            best, best_state = m["joint_f1"], copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    meta = {"aspects": ASPECT_IDS, "classes": CLASS_NAMES, "base": base, "max_len": max_len, "epochs": epochs,
            "train_sentences": len(train), "val_sentences": len(val), "best_val_joint_f1": best, "history": history,
            "note": "val_joint_f1 is measured on a slice of the LLM labels, NOT on the gold set; "
                    "use `compare` with the gold set for the final test number."}
    am.save_model(model, tok, out_dir, meta)
    log(f"saved best model (val joint-F1 {best:.3f}) to {out_dir}")
    return meta
