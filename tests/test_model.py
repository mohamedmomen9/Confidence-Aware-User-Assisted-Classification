import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cauac.model import IntentModel, baseline_loss, cauac_loss, enable_mc_dropout

TINY = "hf-internal-testing/tiny-random-bert"
K = 5


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return IntentModel(TINY, num_intents=K, dropout=0.1, with_ood_head=True)


def _batch(b=3, n=7):
    g = torch.Generator().manual_seed(1)
    return torch.randint(1, 50, (b, n), generator=g), torch.ones(b, n, dtype=torch.long)


def test_forward_shapes(model):
    ids, mask = _batch()
    out = model(ids, mask)
    assert out["logits"].shape == (3, K)
    assert out["ood_logit"].shape == (3,)
    assert out["features"].shape[0] == 3 and out["features"].ndim == 2


def test_no_ood_head():
    m = IntentModel(TINY, num_intents=K, dropout=0.1, with_ood_head=False)
    ids, mask = _batch()
    assert m(ids, mask)["ood_logit"] is None


def test_oe_minimal_for_uniform_logits():
    labels = torch.tensor([-1])
    out = {"logits": torch.zeros(1, K), "ood_logit": torch.zeros(1)}
    _, parts = cauac_loss(out, labels, pos_weight=1.0, oe_lambda=0.5)
    assert parts["oe"] == pytest.approx(math.log(K))
    out["logits"] = torch.randn(1, K) * 3
    _, parts2 = cauac_loss(out, labels, pos_weight=1.0, oe_lambda=0.5)
    assert parts2["oe"] > parts["oe"]


def test_loss_no_oos_in_batch():
    labels = torch.tensor([0, 1, 2])
    out = {"logits": torch.randn(3, K), "ood_logit": torch.randn(3)}
    total, parts = cauac_loss(out, labels, pos_weight=60.0, oe_lambda=0.5)
    assert parts["oe"] == 0.0
    assert torch.isfinite(total)


def test_loss_all_oos_in_batch():
    labels = torch.tensor([-1, -1])
    out = {"logits": torch.randn(2, K), "ood_logit": torch.randn(2)}
    total, parts = cauac_loss(out, labels, pos_weight=60.0, oe_lambda=0.5)
    assert parts["ce"] == 0.0
    assert torch.isfinite(total)


def test_bce_pos_weight():
    labels = torch.tensor([0, -1, 2, -1])
    ood = torch.randn(4)
    out = {"logits": torch.randn(4, K), "ood_logit": ood}
    _, parts = cauac_loss(out, labels, pos_weight=60.0, oe_lambda=0.5)
    expected = F.binary_cross_entropy_with_logits(
        ood, (labels == -1).float(), pos_weight=torch.tensor(60.0)
    )
    assert parts["bce"] == pytest.approx(expected.item())


def test_total_and_no_ood_head():
    labels = torch.tensor([0, -1, 2])
    out = {"logits": torch.randn(3, K), "ood_logit": None}
    total, parts = cauac_loss(out, labels, pos_weight=60.0, oe_lambda=0.5)
    assert parts["bce"] == 0.0
    assert total.item() == pytest.approx(parts["ce"] + 0.5 * parts["oe"], rel=1e-5)
    assert all(isinstance(v, float) for v in parts.values())


def test_baseline_loss():
    labels = torch.tensor([0, -1, 2])
    logits = torch.randn(3, K)
    loss = baseline_loss({"logits": logits, "ood_logit": None}, labels)
    exp = F.cross_entropy(logits[[0, 2]], labels[[0, 2]])
    assert loss.item() == pytest.approx(exp.item())
    assert baseline_loss({"logits": logits, "ood_logit": None}, torch.tensor([-1] * 3)).item() == 0.0


def test_enable_mc_dropout(model):
    ids, mask = _batch()
    enable_mc_dropout(model)
    with torch.no_grad():
        a = model(ids, mask)["logits"]
        b = model(ids, mask)["logits"]
    assert not torch.equal(a, b)
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            assert mod.training
        else:
            assert not mod.training
    model.eval()
    with torch.no_grad():
        c = model(ids, mask)["logits"]
        d = model(ids, mask)["logits"]
    assert torch.equal(c, d)
