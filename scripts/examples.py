"""CLI: python scripts/examples.py --config configs/clinc_plus.yaml [--debug]

5 random test queries per decision type (answer / clarify / defer) for cauac seed 42,
written to <reports_root>/<dataset>_examples.md.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cauac.config import load_config  # noqa: E402
from cauac.data import load_dataset_bundle  # noqa: E402
from cauac.reporting import build_examples_md, test_view_texts  # noqa: E402
from cauac.utils import load_json  # noqa: E402

import numpy as np  # noqa: E402

SEED = 42


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, {"debug": True} if a.debug else None)
    res_dir = Path(cfg["runs_root"]) / cfg["dataset"] / "results"
    arr = np.load(res_dir / f"{SEED}_arrays.npz")
    extras = load_json(res_dir / f"{SEED}.json")["meta"]["extras"]
    bundle = load_dataset_bundle(cfg)
    texts = test_view_texts(bundle, extras)
    n = len(arr["cauac__labels"])
    if len(texts) != n:
        raise SystemExit(f"text/array mismatch: {len(texts)} texts vs {n} rows "
                         "(was the bundle built with the same --debug setting as evaluation?)")
    md = build_examples_md(texts, bundle.intent_names, arr["cauac__decisions"],
                           arr["cauac__probs"], arr["cauac__labels"])
    out = Path(cfg["reports_root"]) / f"{cfg['dataset']}_examples.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(out)


if __name__ == "__main__":
    main()
