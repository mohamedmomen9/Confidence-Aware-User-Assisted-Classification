"""CLI: python scripts/evaluate.py --config configs/clinc_plus.yaml --seed 42 [--debug]
       python scripts/evaluate.py --config configs/clinc_plus.yaml --ensemble [--debug]

Reads cached outputs under runs/<dataset>/ and writes runs/<dataset>/results/<seed>.json
(+ <seed>_arrays.npz) or runs/<dataset>/results/ensemble.json.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cauac.config import load_config  # noqa: E402
from cauac.evaluate import SYSTEMS, evaluate_ensemble, evaluate_run  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--seed", type=int)
    g.add_argument("--ensemble", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--root", default="runs")
    a = p.parse_args()
    cfg = load_config(a.config, {"debug": True} if a.debug else None)
    if a.ensemble:
        print(evaluate_ensemble(cfg, cfg["dataset"], root=a.root))
        return
    res = evaluate_run(cfg, cfg["dataset"], a.seed, root=a.root)
    for name in SYSTEMS:
        r = res[name]
        if "skipped" in r:
            print(f"{name:18s} skipped: {r['skipped']}")
            continue
        print(f"{name:18s} acc={r['accuracy']} ece={r['ece']} auroc={r['auroc']} "
              f"cov={r['coverage']} success={r['simulated_user']['success_rate']}")


if __name__ == "__main__":
    main()
