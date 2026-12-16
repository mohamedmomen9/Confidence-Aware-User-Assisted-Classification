"""CLI: python scripts/train.py --config configs/clinc_plus.yaml --variant cauac --seed 42 [--debug] [--resume]

Imports the package by inserting the repo root into sys.path (no install needed).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cauac.config import load_config  # noqa: E402
from cauac.data import load_dataset_bundle  # noqa: E402
from cauac.train import VARIANTS, train_model  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, {"debug": True} if a.debug else None)
    bundle = load_dataset_bundle(cfg)
    print(train_model(cfg, bundle, a.variant, a.seed, a.resume, root=cfg["runs_root"]))


if __name__ == "__main__":
    main()
