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
    for f in ["best.pt", "config.yaml", "train_log.json"]:
        assert (d / f).exists()
    assert not (d / "last.pt").exists()  # deleted once the final epoch is done
    assert not list(d.glob("*.tmp"))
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
    assert (part / "last.pt").exists()  # unfinished run keeps its resume checkpoint
    res = train_model(_cfg(2), bundle, "cauac", 0, resume=True, root=str(tmp_path / "res"))
    assert len(load_json(res / "train_log.json")) == 2
    assert not (res / "last.pt").exists() and not (full / "last.pt").exists()
    assert load_json(full / "train_log.json") == load_json(res / "train_log.json")
    a = torch.load(full / "best.pt", map_location="cpu")["model"]
    b = torch.load(res / "best.pt", map_location="cpu")["model"]
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_best_pt_fp16_roundtrip(bundle, tmp_path):
    from cauac.mc import load_model_from_checkpoint
    d = train_model(_cfg(1), bundle, "cauac", 0, resume=False, root=str(tmp_path))
    sd = torch.load(d / "best.pt", map_location="cpu")["model"]
    floats = [v for v in sd.values() if v.is_floating_point()]
    assert floats and all(v.dtype == torch.float16 for v in floats)
    model, meta = load_model_from_checkpoint(d / "best.pt")
    assert meta["num_intents"] == 4
    loaded = model.state_dict()
    for k, v in sd.items():
        if v.is_floating_point():
            assert loaded[k].dtype == torch.float32, k
            assert torch.equal(loaded[k], v.float()), k
        else:
            assert torch.equal(loaded[k], v), k


def test_failed_checkpoint_write_leaves_no_partial_file(bundle, tmp_path, monkeypatch):
    import cauac.train as tr

    def bad_save(obj, f, *a, **k):
        f.write(b"partial bytes")
        raise OSError("disk full")
    monkeypatch.setattr(tr.torch, "save", bad_save)
    with pytest.raises(OSError):
        train_model(_cfg(1), bundle, "cauac", 0, resume=False, root=str(tmp_path))
    d = tmp_path / "synthetic" / "cauac" / "0"
    assert not (d / "best.pt").exists() and not (d / "last.pt").exists()
    assert not list(d.glob("*.tmp"))


def test_compute_pos_weight_uncapped_and_capped():
    from cauac.train import compute_pos_weight
    assert compute_pos_weight(15000, 250) == pytest.approx(60.0)
    assert compute_pos_weight(15000, 250, cap=None) == pytest.approx(60.0)
    assert compute_pos_weight(15000, 250, cap="sqrt") == pytest.approx(60.0 ** 0.5)
    assert compute_pos_weight(15000, 250, cap=8.0) == pytest.approx(8.0)
    assert compute_pos_weight(100, 50, cap=8.0) == pytest.approx(2.0)  # cap only lowers
    assert compute_pos_weight(100, 0, cap="sqrt") == 1.0
