import numpy as np
import pytest
import torch

from cauac.data import DatasetBundle, Split
from cauac.train import train_model
from cauac.utils import load_json

TINY = "hf-internal-testing/tiny-random-bert"
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()


def _split(n, seed, oos_frac=0.25):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, n)
    labels[rng.random(n) < oos_frac] = -1
    texts = [" ".join(rng.choice(WORDS, 5)) + f" {l}" for l in labels]
    return Split(texts, labels.astype(np.int64))


@pytest.fixture
def bundle():
    return DatasetBundle("synthetic", [f"intent_{i}" for i in range(4)],
                         _split(48, 0), _split(24, 1), _split(24, 2), {}, True)


def _cfg(epochs=2):
    return {"dataset": "synthetic", "model_name_or_path": TINY, "max_length": 16,
            "epochs": epochs, "lr": 1e-3, "weight_decay": 0.01, "batch_size": 16,
            "warmup_ratio": 0.1, "dropout": 0.1, "oe_lambda": 0.5}


def test_train_writes_artifacts(bundle, tmp_path):
    d = train_model(_cfg(1), bundle, "cauac", 0, resume=False, root=str(tmp_path))
    for f in ["best.pt", "last.pt", "config.yaml", "train_log.json"]:
        assert (d / f).exists()
    best = torch.load(d / "best.pt", map_location="cpu")
    assert best["meta"]["with_ood_head"] and best["meta"]["num_intents"] == 4
    assert best["meta"]["intent_names"] == bundle.intent_names


def test_baseline_has_no_ood_head(bundle, tmp_path):
    d = train_model(_cfg(1), bundle, "baseline", 0, resume=False, root=str(tmp_path))
    assert not torch.load(d / "best.pt", map_location="cpu")["meta"]["with_ood_head"]


def test_no_oos_dataset(bundle, tmp_path):
    bundle.has_oos = False
    for s in (bundle.train, bundle.val, bundle.test):
        s.labels[s.labels == -1] = 0
    d = train_model(_cfg(1), bundle, "cauac", 0, resume=False, root=str(tmp_path))
    assert not torch.load(d / "best.pt", map_location="cpu")["meta"]["with_ood_head"]


def test_resume_continues(bundle, tmp_path):
    full = train_model(_cfg(2), bundle, "cauac", 0, resume=False, root=str(tmp_path / "full"))
    part = train_model(_cfg(2), bundle, "cauac", 0, resume=False,
                       max_epochs_this_call=1, root=str(tmp_path / "res"))
    assert len(load_json(part / "train_log.json")) == 1
    res = train_model(_cfg(2), bundle, "cauac", 0, resume=True, root=str(tmp_path / "res"))
    assert len(load_json(res / "train_log.json")) == 2
    a = torch.load(full / "last.pt", map_location="cpu")["model"]
    b = torch.load(res / "last.pt", map_location="cpu")["model"]
    for k in a:
        assert torch.allclose(a[k].float(), b[k].float(), atol=1e-6), k
