"""CLI: python scripts/latency.py --config configs/clinc_plus.yaml [--debug]

Median ms/query at batch 1 (200 test queries after 20 warm-up; 20 / 2 in debug) for
deterministic, full MC (cfg mc_passes) and fast MC, using the cauac seed-42 best.pt.
Writes <reports_root>/<dataset>_latency_<cuda|cpu|mps>.json (one file per device type, so
Colab GPU and Mac CPU measurements live side by side; make_tables.py reads all of them).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cauac.config import load_config  # noqa: E402
from cauac.data import load_dataset_bundle  # noqa: E402
from cauac.mc import load_model_from_checkpoint  # noqa: E402
from cauac.reporting import latency_filename, measure_latency  # noqa: E402
from cauac.utils import get_device, run_dir, save_json  # noqa: E402

SEED = 42


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, {"debug": True} if a.debug else None)
    from transformers import AutoTokenizer

    model, _ = load_model_from_checkpoint(run_dir(cfg, "cauac", SEED, cfg["runs_root"]) / "best.pt")
    bundle = load_dataset_bundle(cfg)
    n, warm = (20, 2) if cfg["debug"] else (200, 20)
    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    device = get_device()
    res = measure_latency(model, tok, bundle.test.texts, cfg, n_queries=n, warmup=warm, device=device)
    out = Path(cfg["reports_root"]) / latency_filename(cfg["dataset"], device)
    save_json(res, out)
    print(out, res)


if __name__ == "__main__":
    main()
