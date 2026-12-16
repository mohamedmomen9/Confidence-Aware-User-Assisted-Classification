"""Dataset loaders. Label convention: OOS = -1, IND = 0..K-1."""
from __future__ import annotations

import logging
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw/banking77_oos")
_BANKING_URL = (
    "https://raw.githubusercontent.com/jianguoz/Few-Shot-Intent-Detection/"
    "master/Datasets/BANKING77-OOS"
)
_BANKING_DIRS = ["train", "valid", "test", "id-oos/valid", "id-oos/test",
                 "ood-oos/valid", "ood-oos/test"]


@dataclass
class Split:
    texts: list[str]
    labels: np.ndarray  # int64, -1 = OOS


@dataclass
class DatasetBundle:
    name: str
    intent_names: list[str]
    train: Split
    val: Split
    test: Split
    extra_test: dict[str, Split] = field(default_factory=dict)
    has_oos: bool = True


# Datasets with OOS examples (train/val/test). Unknown names are assumed to have OOS data.
DATASET_HAS_OOS = {"clinc_plus": True, "banking77_oos": True, "sst2": False}


def config_has_oos(cfg: dict) -> bool:
    """True if this config's runs use OOS data: the dataset has OOS examples and an OOS-recall
    target is set (same rule as evaluation's deferral switch). Cheap: no data is loaded."""
    return DATASET_HAS_OOS.get(cfg["dataset"], True) and cfg.get("target_oos_recall") is not None


def _take(split: Split, idx) -> Split:
    idx = np.asarray(idx, dtype=np.int64)
    return Split([split.texts[i] for i in idx], split.labels[idx].astype(np.int64))


def subset(split: Split, n: int, seed: int) -> Split:
    """Random subset of size n; stratified-ish (proportional by label), keeps >=1 OOS if any."""
    N = len(split.texts)
    if n >= N:
        return split
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    chosen = list(perm[:n])
    oos_idx = np.where(split.labels == -1)[0]
    if len(oos_idx) and not (split.labels[chosen] == -1).any():
        chosen[-1] = rng.choice(oos_idx)
    return _take(split, sorted(chosen))


def _clinc_raw(config: str = "plus"):
    from datasets import load_dataset

    ds = load_dataset("clinc_oos", config)
    names = list(ds["train"].features["intent"].names)
    oos_id = names.index("oos")
    kept = [n for n in names if n != "oos"]
    remap = {i: -1 if n == "oos" else kept.index(n) for i, n in enumerate(names)}

    def conv(s):
        return Split(list(s["text"]), np.array([remap[i] for i in s["intent"]], dtype=np.int64))

    return kept, conv(ds["train"]), conv(ds["validation"]), conv(ds["test"])


def _load_clinc():
    names, tr, va, te = _clinc_raw("plus")
    return DatasetBundle("clinc_plus", names, tr, va, te, {}, True)


def _load_sst2():
    from datasets import load_dataset

    ds = load_dataset("glue", "sst2")
    texts = list(ds["train"]["sentence"])
    labels = np.array(ds["train"]["label"], dtype=np.int64)
    rng = np.random.default_rng(42)  # fixed, independent of run seed
    val_idx = []
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])
        val_idx.extend(idx[: int(round(0.1 * len(idx)))])
    val_mask = np.zeros(len(texts), dtype=bool)
    val_mask[val_idx] = True
    full = Split(texts, labels)
    train = _take(full, np.where(~val_mask)[0])
    val = _take(full, np.where(val_mask)[0])
    test = Split(list(ds["validation"]["sentence"]), np.array(ds["validation"]["label"], dtype=np.int64))
    return DatasetBundle("sst2", ["negative", "positive"], train, val, test, {}, False)


def download_banking77_oos(root: Path | str = RAW_DIR) -> Path:
    """Download the needed BANKING77-OOS files into `root` (skips existing files)."""
    root = Path(root)
    for d in _BANKING_DIRS:
        for f in ("seq.in", "label"):
            dest = root / d / f
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"{_BANKING_URL}/{d}/{f}", dest)
    return root


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _read_banking(root: Path, d: str, label_to_id: dict[str, int] | None) -> Split:
    texts = _read_lines(root / d / "seq.in")
    raw = _read_lines(root / d / "label")
    assert len(texts) == len(raw), d
    if label_to_id is None:  # all OOS
        labels = np.full(len(texts), -1, dtype=np.int64)
    else:
        labels = np.array([label_to_id[l] for l in raw], dtype=np.int64)  # strict: unknown label raises
    return Split(texts, labels)


def normalize_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower().strip())


def drop_overlap(split: Split, reference_texts) -> tuple[Split, int]:
    """Drop rows whose normalized text appears in reference_texts. Returns (split, n_dropped)."""
    ref = {normalize_text(t) for t in reference_texts}
    keep = [i for i, t in enumerate(split.texts) if normalize_text(t) not in ref]
    return _take(split, keep), len(split.texts) - len(keep)


def _concat(*splits: Split) -> Split:
    return Split(sum((s.texts for s in splits), []), np.concatenate([s.labels for s in splits]))


def _load_banking():
    root = download_banking77_oos()
    names = sorted(set(_read_lines(root / "train" / "label")))
    ids = {n: i for i, n in enumerate(names)}
    # Train OOS = CLINC150-plus OOS training utterances (author decision, spec §14).
    _, clinc_tr, _, _ = _clinc_raw("plus")
    clinc_oos = _take(clinc_tr, np.where(clinc_tr.labels == -1)[0])
    train = _concat(_read_banking(root, "train", ids), clinc_oos)
    val = _concat(_read_banking(root, "valid", ids),
                  _read_banking(root, "id-oos/valid", None),
                  _read_banking(root, "ood-oos/valid", None))
    val, n_dropped = drop_overlap(val, train.texts)
    logger.info("BANKING77-OOS: dropped %d val rows overlapping train texts", n_dropped)
    test = _read_banking(root, "test", ids)
    extra = {"id_oos": _read_banking(root, "id-oos/test", None),
             "ood_oos": _read_banking(root, "ood-oos/test", None)}
    return DatasetBundle("banking77_oos", names, train, val, test, extra, True)


def load_dataset_bundle(cfg: dict) -> DatasetBundle:
    name = cfg["dataset"]
    loaders = {"clinc_plus": _load_clinc, "banking77_oos": _load_banking, "sst2": _load_sst2}
    if name not in loaders:
        raise ValueError(f"unknown dataset {name!r}")
    b = loaders[name]()
    if cfg.get("debug"):
        n_tr, n_ev = cfg["train_subset"], cfg["eval_subset"]
        b.train = subset(b.train, n_tr, seed=0)
        b.val = subset(b.val, n_ev, seed=0)
        b.test = subset(b.test, n_ev, seed=0)
        b.extra_test = {k: subset(v, n_ev, seed=0) for k, v in b.extra_test.items()}
    return b
