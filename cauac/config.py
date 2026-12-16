"""YAML config loading with optional debug merge."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str, overrides: dict | None = None) -> dict:
    """Load a dataset config. If overrides has debug=True, deep-merge
    debug.yaml (next to `path`) over it; then apply remaining overrides."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    overrides = dict(overrides or {})
    debug = bool(overrides.pop("debug", False))
    if debug:
        with open(path.parent / "debug.yaml") as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    cfg = _deep_merge(cfg, overrides)
    cfg["debug"] = debug
    # Debug runs never touch real results: separate roots (set here, not in the YAMLs).
    # A config may name its own roots (e.g. a local sanity-check config), but debug always wins.
    cfg["runs_root"] = "runs_debug" if debug else cfg.get("runs_root", "runs")
    cfg["reports_root"] = "reports_debug" if debug else cfg.get("reports_root", "reports")
    return cfg
