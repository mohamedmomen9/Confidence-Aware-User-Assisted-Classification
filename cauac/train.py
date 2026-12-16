"""Training loop with per-epoch checkpoint/resume.

Storage policy: `best.pt` holds fp16 weights + meta (cast back to float32 by
`cauac.mc.load_model_from_checkpoint`); `last.pt` (full fp32 resume state) is
written after every epoch except the last and deleted once the final epoch is
done. All checkpoint writes are atomic (temp file + os.replace).
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from cauac.data import DatasetBundle, Split
from cauac.model import IntentModel, baseline_loss, cauac_loss
from cauac.utils import atomic_write, get_device, run_dir, save_json, set_seed

VARIANTS = ("baseline", "cauac", "cauac_no_oe")


def encode(tok, split: Split, max_length: int):
    enc = tok(split.texts, padding="max_length", truncation=True,
              max_length=max_length, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"], torch.as_tensor(split.labels, dtype=torch.long)


@torch.no_grad()
def _val_accuracy(model, data, device, bs: int) -> float:
    ids, mask, labels = data
    ind = (labels != -1).nonzero(as_tuple=True)[0]
    if len(ind) == 0:
        return 0.0
    model.eval()
    correct = 0
    for i in range(0, len(ind), bs):
        sel = ind[i:i + bs]
        out = model(ids[sel].to(device), mask[sel].to(device))
        correct += (out["logits"].argmax(-1).cpu() == labels[sel]).sum().item()
    return correct / len(ind)


def _rng_state() -> dict:
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "python": random.getstate()}


def _set_rng_state(s: dict) -> None:
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])


def _save(obj, path: Path) -> None:
    with atomic_write(path) as f:
        torch.save(obj, f)


def half_state_dict(sd: dict) -> dict:
    """Floating-point tensors -> fp16 (CPU copies); everything else unchanged."""
    return {k: (v.detach().to("cpu", torch.float16) if v.is_floating_point() else v.detach().cpu())
            for k, v in sd.items()}


def compute_pos_weight(n_ind: int, n_oos: int, cap=None) -> float:
    """BCE weight for the OOS (positive) class: n_ind / n_oos, optionally capped.

    cap=None keeps the raw ratio; cap="sqrt" uses sqrt(ratio); a number is an upper bound.
    """
    if n_oos == 0:
        return 1.0
    ratio = n_ind / n_oos
    if cap is None:
        return ratio
    if cap == "sqrt":
        return ratio ** 0.5
    return min(ratio, float(cap))


def train_model(cfg: dict, bundle: DatasetBundle, variant: str, seed: int, resume: bool,
                max_epochs_this_call: int | None = None, root: str = "runs") -> Path:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    out_dir = run_dir(cfg, variant, seed, root=root)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    use_amp = device.type == "cuda"
    set_seed(seed)

    train = bundle.train
    if variant == "baseline" or not bundle.has_oos:
        keep = np.where(train.labels != -1)[0]
        train = Split([train.texts[i] for i in keep], train.labels[keep])
    n_oos = int((train.labels == -1).sum())
    with_ood = variant != "baseline" and bundle.has_oos
    oe_lambda = float(cfg.get("oe_lambda", 0.5)) if variant == "cauac" and bundle.has_oos else 0.0
    n_ind = int((train.labels != -1).sum())
    pos_weight = compute_pos_weight(n_ind, n_oos, cfg.get("pos_weight_cap"))

    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    max_len = cfg["max_length"]
    tr = encode(tok, train, max_len)
    va = encode(tok, bundle.val, max_len)

    num_intents = len(bundle.intent_names)
    model = IntentModel(cfg["model_name_or_path"], num_intents, cfg["dropout"], with_ood).to(device)
    optim = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs, epochs = cfg["batch_size"], cfg["epochs"]
    steps_per_epoch = (len(tr[2]) + bs - 1) // bs
    total_steps = steps_per_epoch * epochs
    sched = get_linear_schedule_with_warmup(optim, int(cfg["warmup_ratio"] * total_steps), total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    meta = {"variant": variant, "num_intents": num_intents, "with_ood_head": with_ood,
            "encoder": cfg["model_name_or_path"], "dropout": cfg["dropout"],
            "intent_names": list(bundle.intent_names)}
    start_epoch, best_acc, log = 0, -1.0, []
    last_path = out_dir / "last.pt"
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        _set_rng_state(ck["rng"])
        start_epoch, best_acc, log = ck["epoch"], ck["best_val_acc"], ck["log"]
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "variant": variant, "seed": seed}, f)

    done_this_call = 0
    for epoch in range(start_epoch, epochs):
        if max_epochs_this_call is not None and done_this_call >= max_epochs_this_call:
            break
        model.train()
        g = torch.Generator().manual_seed(seed + epoch)
        perm = torch.randperm(len(tr[2]), generator=g)
        losses = []
        for i in range(0, len(perm), bs):
            sel = perm[i:i + bs]
            ids, mask, labels = (t[sel].to(device) for t in tr)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(ids, mask)
                if variant == "baseline":
                    loss = baseline_loss(out, labels)
                else:
                    loss, _ = cauac_loss(out, labels, pos_weight, oe_lambda)
            if loss.requires_grad:
                optim.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            sched.step()
            losses.append(float(loss.detach()))
        val_acc = _val_accuracy(model, va, device, bs)
        log.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_acc": val_acc})
        if val_acc > best_acc:
            best_acc = val_acc
            _save({"model": half_state_dict(model.state_dict()), "meta": meta, "epoch": epoch + 1,
                   "val_acc": val_acc, "dtype": "float16"}, out_dir / "best.pt")
        final = epoch + 1 >= epochs
        if not final:
            _save({"model": model.state_dict(), "optimizer": optim.state_dict(),
                   "scheduler": sched.state_dict(),
                   "scaler": scaler.state_dict() if use_amp else None,
                   "epoch": epoch + 1, "best_val_acc": best_acc, "log": log,
                   "rng": _rng_state(), "meta": meta}, last_path)
        save_json(log, out_dir / "train_log.json")
        if final:
            last_path.unlink(missing_ok=True)  # training complete: resume state no longer needed
        done_this_call += 1
    return out_dir
