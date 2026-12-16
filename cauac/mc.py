"""MC-dropout inference: raw (unscaled) outputs, cached to disk by scripts/predict.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from cauac.data import Split
from cauac.model import IntentModel, enable_mc_dropout
from cauac.train import encode
from cauac.utils import get_device


def load_model_from_checkpoint(path) -> tuple[IntentModel, dict]:
    """Rebuild an IntentModel from best.pt (meta + state_dict); returned in eval mode, on CPU.

    best.pt stores fp16 weights (storage policy); floating tensors are cast to float32 first.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model = IntentModel(meta["encoder"], meta["num_intents"], meta["dropout"], meta["with_ood_head"])
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}
    model.load_state_dict(sd)
    model.eval()
    return model, meta


def _heads(model: IntentModel, features: torch.Tensor):
    h = model.dropout(features)
    logits = model.intent_head(h)
    ood = model.ood_head(h).squeeze(-1) if model.ood_head is not None else None
    return logits, ood


@torch.no_grad()
def predict_split(model: IntentModel, split: Split, cfg: dict, mc_passes: int,
                  fast: bool = False) -> dict[str, np.ndarray]:
    """Deterministic + T MC-dropout passes over `split`. Batch size = cfg["batch_size"] (default 64).

    fast=False: T full forward passes with every dropout layer active (per batch).
    fast=True: encoder runs once in eval mode per batch; only head dropout is sampled T times.
    Logits are raw (temperature is applied later). No OOD head -> det_ood/mc_ood are NaN.
    """
    device = get_device()
    model = model.to(device)
    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    ids, mask, labels = encode(tok, split, cfg["max_length"])
    bs = int(cfg.get("batch_size", 64))
    n, T = len(labels), mc_passes
    has_ood = model.ood_head is not None

    det_l, det_o, mc_l, mc_o, feats = [], [], [], [], []
    for i in range(0, n, bs):
        x, m = ids[i:i + bs].to(device), mask[i:i + bs].to(device)
        model.eval()
        if fast:
            f = model.encoder(input_ids=x, attention_mask=m).last_hidden_state[:, 0]
            dl, do = _heads(model, f)
            model.dropout.train()
            samples = [_heads(model, f) for _ in range(T)]
            model.dropout.eval()
        else:
            out = model(x, m)
            f, dl, do = out["features"], out["logits"], out["ood_logit"]
            enable_mc_dropout(model)
            samples = []
            for _ in range(T):
                o = model(x, m)
                samples.append((o["logits"], o["ood_logit"]))
            model.eval()
        b = len(x)
        det_l.append(dl.float().cpu())
        feats.append(f.float().cpu())
        k = dl.shape[-1]
        mc_l.append(torch.stack([s[0] for s in samples], dim=1).float().cpu() if T
                    else torch.zeros(b, 0, k))
        if has_ood:
            det_o.append(do.float().cpu())
            mc_o.append(torch.stack([s[1] for s in samples], dim=1).float().cpu() if T
                        else torch.zeros(b, 0))
        else:
            det_o.append(torch.full((b,), float("nan")))
            mc_o.append(torch.full((b, T), float("nan")))

    cat = lambda xs: torch.cat(xs).numpy().astype(np.float32)  # noqa: E731
    return {"labels": np.asarray(labels.numpy(), dtype=np.int64),
            "det_logits": cat(det_l), "det_ood": cat(det_o),
            "mc_logits": cat(mc_l), "mc_ood": cat(mc_o), "features": cat(feats)}


@torch.no_grad()
def deterministic_features(model: IntentModel, split: Split, cfg: dict) -> np.ndarray:
    """Deterministic (eval-mode) encoder features, [N, d] float32."""
    return predict_split(model, split, cfg, 0)["features"]
