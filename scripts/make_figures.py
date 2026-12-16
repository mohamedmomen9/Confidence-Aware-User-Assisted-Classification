"""CLI: python scripts/make_figures.py --config configs/clinc_plus.yaml [--debug]

Writes <reports_root>/figures/<dataset>_*.{pdf,png} (seed 42).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cauac.config import load_config  # noqa: E402
from cauac.reporting import build_figures  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, {"debug": True} if a.debug else None)
    for path in build_figures(cfg, cfg["runs_root"], cfg["reports_root"]):
        print(path)


if __name__ == "__main__":
    main()
