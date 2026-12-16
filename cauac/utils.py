"""Small shared utilities: seeding, device, JSON I/O, run directories."""
from __future__ import annotations

import json
import os
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """CUDA -> MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serializable: {type(o)}")


@contextmanager
def atomic_write(path, mode: str = "wb"):
    """Open a temp file next to `path`; on success os.replace() it onto `path`.

    On any exception the temp file is removed and `path` is left untouched (an
    existing file keeps its old content, a new one is never created half-written).
    The temp name ends in '.tmp', so globs like 'outputs_*.npz' never see it.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, mode) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_json(obj, path) -> None:
    with atomic_write(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def run_dir(cfg: dict, model_name: str, seed: int, root="runs") -> Path:
    """runs/<dataset>/<model_name>/<seed>/ (not created)."""
    return Path(root) / cfg["dataset"] / model_name / str(seed)
