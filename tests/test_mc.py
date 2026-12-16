import numpy as np
import torch

from cauac.data import Split
from cauac.mc import load_model_from_checkpoint, predict_split
from cauac.model import IntentModel
from cauac.utils import set_seed

TINY = "hf-internal-testing/tiny-random-bert"
CFG = {"model_name_or_path": TINY, "max_length": 16, "batch_size": 4, "dropout": 0.1}
N, T, K = 7, 3, 5


def _split():
    rng = np.random.default_rng(0)
    words = "alpha beta gamma delta epsilon zeta".split()
    return Split([" ".join(rng.choice(words, 5)) for _ in range(N)],
                 np.array([0, 1, -1, 2, 3, 4, -1], dtype=np.int64))


def _model(head=True):
    torch.manual_seed(0)
    return IntentModel(TINY, K, 0.1, head)


def test_cache_shapes():
    out = predict_split(_model(), _split(), CFG, T)
    d = out["features"].shape[1]
    assert out["labels"].shape == (N,)
    assert out["det_logits"].shape == (N, K) and out["det_ood"].shape == (N,)
    assert out["mc_logits"].shape == (N, T, K) and out["mc_ood"].shape == (N, T)
    assert out["features"].shape == (N, d)
    assert all(v.dtype == np.float32 for k, v in out.items() if k != "labels")
    assert not np.isnan(out["mc_ood"]).any()


def test_no_ood_head_nan():
    out = predict_split(_model(False), _split(), CFG, T)
    assert np.isnan(out["det_ood"]).all() and out["det_ood"].shape == (N,)
    assert np.isnan(out["mc_ood"]).all() and out["mc_ood"].shape == (N, T)


def test_mc_passes_differ():
    out = predict_split(_model(), _split(), CFG, T)
    assert (out["mc_logits"][:, 0] != out["mc_logits"][:, 1]).any()


def test_reproducible_with_seed():
    m, s = _model(), _split()
    set_seed(1)
    a = predict_split(m, s, CFG, T)
    set_seed(1)
    b = predict_split(m, s, CFG, T)
    np.testing.assert_array_equal(a["mc_logits"], b["mc_logits"])


def test_det_matches_eval():
    from transformers import AutoTokenizer
    from cauac.train import encode
    m, s = _model(), _split()
    out = predict_split(m, s, CFG, T)
    ids, mask, _ = encode(AutoTokenizer.from_pretrained(TINY), s, 16)
    m.eval()
    with torch.no_grad():
        ref = m(ids, mask)
    np.testing.assert_allclose(out["det_logits"], ref["logits"].numpy(), atol=1e-5)
    np.testing.assert_allclose(out["det_ood"], ref["ood_logit"].numpy(), atol=1e-5)
    np.testing.assert_allclose(out["features"], ref["features"].numpy(), atol=1e-5)


def test_fast_mode_single_encoder_call():
    m, s = _model(), _split()
    calls = []
    orig = m.encoder.forward

    def counting(*a, **k):
        calls.append(1)
        return orig(*a, **k)
    m.encoder.forward = counting
    out = predict_split(m, s, CFG, T, fast=True)
    assert len(calls) == (N + 3) // 4  # once per batch, not T+1 times
    assert out["mc_logits"].shape == (N, T, K)
    assert (out["mc_logits"][:, 0] != out["mc_logits"][:, 1]).any()


def test_load_model_from_checkpoint(tmp_path):
    m = _model()
    meta = {"variant": "cauac", "num_intents": K, "with_ood_head": True,
            "encoder": TINY, "dropout": 0.1, "intent_names": [str(i) for i in range(K)]}
    torch.save({"model": m.state_dict(), "meta": meta}, tmp_path / "best.pt")
    m2, meta2 = load_model_from_checkpoint(tmp_path / "best.pt")
    assert meta2["num_intents"] == K and m2.ood_head is not None and not m2.training
    for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)


def test_predict_script_writes_caches(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from predict import predict_all
    from cauac.data import DatasetBundle
    from cauac.train import train_model
    sp = _split()
    bundle = DatasetBundle("synthetic", [f"i{k}" for k in range(K)], sp, sp, sp, {"extra": sp}, True)
    cfg = {**CFG, "dataset": "synthetic", "epochs": 1, "lr": 1e-3, "weight_decay": 0.01,
           "warmup_ratio": 0.1, "oe_lambda": 0.5, "mc_passes": T}
    train_model(cfg, bundle, "cauac", 0, resume=False, root=str(tmp_path))
    d = predict_all(cfg, bundle, "cauac", 0, root=str(tmp_path))
    for f in ["outputs_val", "outputs_test", "outputs_extra", "features_train"]:
        assert (d / f"{f}.npz").exists()
    ft = np.load(d / "features_train.npz")
    assert ft["features"].shape[0] == 5 == len(ft["labels"]) and (ft["labels"] >= 0).all()
    assert np.load(d / "outputs_test.npz")["mc_logits"].shape == (N, T, K)
    d = predict_all(cfg, bundle, "cauac", 0, fast=True, root=str(tmp_path))
    assert (d / "outputs_val_fast.npz").exists() and (d / "outputs_extra_fast.npz").exists()


def test_predict_failed_write_leaves_no_partial_npz(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    import pytest
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import predict
    from cauac.data import DatasetBundle
    from cauac.train import train_model
    sp = _split()
    bundle = DatasetBundle("synthetic", [f"i{k}" for k in range(K)], sp, sp, sp, {}, True)
    cfg = {**CFG, "dataset": "synthetic", "epochs": 1, "lr": 1e-3, "weight_decay": 0.01,
           "warmup_ratio": 0.1, "oe_lambda": 0.5, "mc_passes": T}
    d = train_model(cfg, bundle, "cauac", 0, resume=False, root=str(tmp_path))
    real = np.savez_compressed

    def bad(f, **kw):
        f.write(b"partial")
        raise OSError("disk full")
    monkeypatch.setattr(predict.np, "savez_compressed", bad)
    with pytest.raises(OSError):
        predict.predict_all(cfg, bundle, "cauac", 0, root=str(tmp_path))
    assert not list(d.glob("*.npz")) and not list(d.glob("*.tmp"))
    monkeypatch.setattr(predict.np, "savez_compressed", real)
    predict.predict_all(cfg, bundle, "cauac", 0, root=str(tmp_path))
    assert (d / "outputs_test.npz").exists() and not list(d.glob("*.tmp"))
