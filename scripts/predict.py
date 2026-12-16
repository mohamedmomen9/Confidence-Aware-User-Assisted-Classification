"""CLI: python scripts/predict.py --config configs/clinc_plus.yaml --variant cauac --seed 42 [--debug] [--fast]

Writes outputs_{val,test,<extra>}.npz (+ features_train.npz unless --fast) into the run dir.
With --fast, only the *_fast.npz variants of val/test/extra splits are written.
Every file is written atomically (temp file + os.replace). Write order: extra splits, val, test,
then features_train (non-fast), so the last file of a mode existing implies the whole mode is done.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cauac.config import load_config  # noqa: E402
from cauac.data import Split, load_dataset_bundle  # noqa: E402
from cauac.mc import deterministic_features, load_model_from_checkpoint, predict_split  # noqa: E402
from cauac.train import VARIANTS  # noqa: E402
from cauac.utils import atomic_write, get_device, run_dir, set_seed  # noqa: E402


def save_npz(path, **arrays) -> None:
    with atomic_write(path) as f:
        np.savez_compressed(f, **arrays)


def predict_all(cfg, bundle, variant, seed, fast=False, root="runs") -> Path:
    out_dir = run_dir(cfg, variant, seed, root=root)
    model, _ = load_model_from_checkpoint(out_dir / "best.pt")
    model.to(get_device())
    splits = {**bundle.extra_test, "val": bundle.val, "test": bundle.test}
    suffix = "_fast" if fast else ""
    for name, split in splits.items():
        set_seed(seed)  # reproducible MC sampling per split
        res = predict_split(model, split, cfg, cfg["mc_passes"], fast=fast)
        save_npz(out_dir / f"outputs_{name}{suffix}.npz", **res)
    if not fast:
        keep = np.where(bundle.train.labels != -1)[0]
        ind = Split([bundle.train.texts[i] for i in keep], bundle.train.labels[keep])
        feats = deterministic_features(model, ind, cfg)
        save_npz(out_dir / "features_train.npz", features=feats, labels=ind.labels)
    return out_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--fast", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, {"debug": True} if a.debug else None)
    print(predict_all(cfg, load_dataset_bundle(cfg), a.variant, a.seed, fast=a.fast,
                      root=cfg["runs_root"]))


if __name__ == "__main__":
    main()
