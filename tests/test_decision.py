import json
import time

import numpy as np
import pytest

from cauac.decision import _candidates, ANSWER, CLARIFY, DEFER, decide, render, search_thresholds


def _separable(n_ind=300, n_oos=100, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.concatenate([rng.integers(0, 5, n_ind), -np.ones(n_oos, int)])
    preds = labels.copy()
    preds[labels < 0] = 0
    conf = np.concatenate([rng.uniform(0.8, 1.0, n_ind), rng.uniform(0.3, 0.6, n_oos)])
    mi = np.concatenate([rng.uniform(0, 0.1, n_ind), rng.uniform(0.5, 1.0, n_oos)])
    head = np.concatenate([rng.uniform(0, 0.2, n_ind), rng.uniform(0.8, 1.0, n_oos)])
    return conf, {"mi": mi, "head": head}, preds, labels


def test_decide_order():
    conf = np.array([0.2, 0.2, 0.9])
    ds = {"mi": np.array([0.9, 0.0, 0.0]), "head": np.array([0.0, 0.0, 0.0])}
    thr = {"mi": 0.5, "head": 0.5, "conf": 0.5}
    out = decide(conf, ds, thr)
    assert list(out) == [DEFER, CLARIFY, ANSWER]


def test_decide_ignores_nan_and_missing_key_raises():
    conf = np.array([0.9])
    ds = {"mi": np.array([0.0]), "head": np.full(1, np.nan)}
    assert decide(conf, ds, {"mi": 0.5, "conf": 0.5})[0] == ANSWER
    try:
        decide(conf, ds, {"conf": 0.5})
        assert False
    except KeyError:
        pass


def test_search_meets_constraints():
    conf, ds, preds, labels = _separable()
    r = search_thresholds(conf, ds, preds, labels, 0.97, 0.90)
    assert r["feasible"] is True
    assert r["answered_acc"] >= 0.97 and r["oos_recall"] >= 0.90
    assert r["coverage"] > 0.9
    assert set(r["thresholds"]) == {"mi", "head", "conf"}
    json.dumps(r)


def test_search_infeasible_returns_flag():
    conf, ds, preds, labels = _separable()
    r = search_thresholds(conf, ds, preds, labels, 1.01, 0.90)
    assert r["feasible"] is False
    assert set(r["thresholds"]) == {"mi", "head", "conf"}


def test_search_no_oos():
    conf, ds, preds, labels = _separable()
    keep = labels >= 0
    r = search_thresholds(conf[keep], {k: v[keep] for k, v in ds.items()},
                          preds[keep], labels[keep], 0.97, 0.90)
    assert r["oos_recall"] is None
    assert r["feasible"] is True


def test_search_nan_signal_dropped_and_no_conf():
    conf, ds, preds, labels = _separable()
    ds["head"] = np.full_like(conf, np.nan)
    r = search_thresholds(conf, ds, preds, labels, 0.97, 0.90, search_conf=False)
    assert set(r["thresholds"]) == {"mi", "conf"}
    assert r["thresholds"]["conf"] == 0.0


def test_search_target_none_skips_oos():
    conf, ds, preds, labels = _separable()
    r = search_thresholds(conf, ds, preds, labels, 0.5, None)
    assert r["oos_recall"] is None


def test_search_speed_full_size():
    rng = np.random.default_rng(1)
    n = 5500
    labels = np.where(rng.random(n) < 0.8, rng.integers(0, 150, n), -1)
    preds = np.where(rng.random(n) < 0.9, labels, 3)
    conf = rng.random(n)
    ds = {"mi": rng.random(n), "head": rng.random(n)}
    t = time.time()
    r = search_thresholds(conf, ds, preds, labels, 0.5, 0.5, n_quantiles=50)
    el = time.time() - t
    assert el < 60
    assert "coverage" in r


def test_render_templates():
    top2 = ("rewards_balance", "card_lost")
    assert render(CLARIFY, top2, "x") == "Did you mean 'rewards balance' or 'card lost'?"
    assert render(DEFER, top2, "x") == "I'm not sure I understand. Could you rephrase?"
    assert render(ANSWER, top2, "rewards_balance") == "rewards balance"


def _metrics(conf, ds, preds, labels, thr):
    d = decide(conf, ds, thr)
    ans = d == ANSWER
    ind = labels >= 0
    cov = (ans & ind).sum() / ind.sum()
    acc = (ans & ind & (preds == labels)).sum() / ans.sum() if ans.any() else 0.0
    oos = ~ind
    rec = ((d == DEFER) & oos).sum() / oos.sum() if oos.any() else None
    return cov, acc, rec


def test_boundary_accuracy_equal_to_target_is_feasible():
    labels = np.arange(10) % 3
    preds = labels.copy()
    preds[0] = (preds[0] + 1) % 3
    r = search_thresholds(np.full(10, 0.9), {"mi": np.zeros(10)}, preds, labels, 0.9, None)
    assert r["feasible"] is True
    assert r["answered_acc"] == 0.9
    assert r["coverage"] == 1.0


def test_search_agrees_with_decide():
    conf, ds, preds, labels = _separable(seed=3)
    for tgt in (0.97, 1.01):
        r = search_thresholds(conf, ds, preds, labels, tgt, 0.90)
        cov, acc, rec = _metrics(conf, ds, preds, labels, r["thresholds"])
        assert (r["coverage"], r["answered_acc"], r["oos_recall"]) == (cov, acc, rec)


def test_infeasible_minimal_violation_bruteforce():
    rng = np.random.default_rng(7)
    n = 40
    labels = np.where(rng.random(n) < 0.7, rng.integers(0, 3, n), -1)
    preds = rng.integers(0, 3, n)
    conf = rng.random(n)
    ds = {"mi": rng.random(n), "head": rng.random(n)}
    nq = 6
    r = search_thresholds(conf, ds, preds, labels, 1.01, 0.99, n_quantiles=nq)
    assert r["feasible"] is False

    def viol(thr):
        cov, acc, rec = _metrics(conf, ds, preds, labels, thr)
        return max(0, 1.01 - acc) + max(0, 0.99 - rec), -cov

    best = min(
        viol({"mi": a, "head": b, "conf": c})
        for a in _candidates(ds["mi"], nq)
        for b in _candidates(ds["head"], nq)
        for c in np.unique(np.append(_candidates(conf, nq), 0.0))
    )
    got = viol(r["thresholds"])
    assert got[0] == best[0] and got[1] == best[1]


def _success(conf, scores, thr, preds, labels, top2ok):
    d = decide(conf, scores, thr)
    ind = labels >= 0
    ok = ((d == ANSWER) & ind & (preds == labels)) | ((d == CLARIFY) & ind & top2ok) | ((d == DEFER) & ~ind)
    return ok.mean()


def test_search_success_objective():
    rng = np.random.default_rng(3)
    conf, scores, preds, labels = _separable()
    # make a third of in-scope wrong at low confidence, but with the truth in the top 2
    wrong = (labels >= 0) & (rng.random(len(labels)) < 0.3)
    preds = preds.copy(); preds[wrong] = (labels[wrong] + 1) % 5
    conf = conf.copy(); conf[wrong] = rng.uniform(0.6, 0.75, wrong.sum())
    top2ok = labels >= 0
    cov = search_thresholds(conf, scores, preds, labels, 0.9, 0.9, n_quantiles=20,
                            top2_correct=top2ok)
    suc = search_thresholds(conf, scores, preds, labels, 0.9, 0.9, n_quantiles=20,
                            objective="success", top2_correct=top2ok)
    assert cov["objective"] == "coverage" and suc["objective"] == "success"
    assert suc["feasible"] and suc["answered_acc"] >= 0.9 and suc["oos_recall"] >= 0.9
    s_cov = _success(conf, scores, cov["thresholds"], preds, labels, top2ok)
    s_suc = _success(conf, scores, suc["thresholds"], preds, labels, top2ok)
    assert suc["val_success"] == pytest.approx(s_suc)
    assert cov["val_success"] == pytest.approx(s_cov)
    assert s_suc >= s_cov
    with pytest.raises(ValueError):
        search_thresholds(conf, scores, preds, labels, 0.9, 0.9, objective="success")
