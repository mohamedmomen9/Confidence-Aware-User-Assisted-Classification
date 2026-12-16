import json

import numpy as np
import pytest

from cauac.decision import ANSWER, CLARIFY, DEFER
from cauac.metrics import (accuracy, accuracy_after_clarification, aurc, auroc, brier,
                           clarification_stats, ece,
                           fpr_at_95tpr, nll, paired_bootstrap, risk_coverage)


def test_ece_perfect_calibration_zero():
    # conf 0.8 with 4/5 correct in one bin
    probs = np.tile([0.8, 0.2], (5, 1))
    labels = np.array([0, 0, 0, 0, 1])
    assert ece(probs, labels) < 1e-9


def test_ece_known_value():
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.6, 0.4]])
    labels = np.array([0, 1, 0, 0])
    # bin(0.9): acc .5 -> .4 * 2/4 ; bin(0.6): acc 1 -> .4 * 2/4
    assert abs(ece(probs, labels) - 0.4) < 1e-9


def test_ece_ignores_oos_and_none():
    probs = np.array([[0.9, 0.1]])
    assert ece(probs, np.array([-1])) is None
    assert accuracy(probs, np.array([-1])) is None
    assert brier(probs, np.array([-1])) is None
    assert nll(probs, np.array([-1])) is None


def test_brier_onehot_correct_zero():
    probs = np.eye(3)
    assert brier(probs, np.array([0, 1, 2])) == 0.0


def test_nll_finite_for_zero_prob():
    assert np.isfinite(nll(np.array([[1.0, 0.0]]), np.array([1])))


def test_auroc_perfect():
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0


def test_fpr95_known():
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    is_oos = np.array([0, 0, 0, 1, 1, 1])
    assert fpr_at_95tpr(score, is_oos) == 0.0
    score2 = np.array([0.1, 0.5, 0.3, 0.4, 0.2, 0.6])  # one OOS (0.2) below 2 IND
    # TPR 1.0 needs threshold 0.2 -> IND scores >=0.2 are .5,.3 -> FPR 2/3
    assert abs(fpr_at_95tpr(score2, np.array([0, 0, 0, 1, 1, 1])) - 2 / 3) < 1e-9


def test_oos_metrics_none_without_oos():
    s = np.array([0.1, 0.2])
    assert auroc(s, np.array([0, 0])) is None
    assert fpr_at_95tpr(s, np.array([0, 0])) is None
    assert auroc(s, np.array([1, 1])) is None


def test_oos_metrics_none_with_nan():
    assert auroc(np.array([0.1, np.nan, 0.9]), np.array([0, 1, 1])) is None
    assert fpr_at_95tpr(np.array([0.1, np.nan, 0.9]), np.array([0, 1, 1])) is None


def test_aurc_oracle_lower_than_random():
    rng = np.random.default_rng(0)
    correct = rng.random(200) < 0.7
    oracle = aurc(correct.astype(float), correct)
    rand = aurc(rng.random(200), correct)
    assert oracle < rand
    cov, risk = risk_coverage(rng.random(200), correct)
    assert len(cov) == len(risk) == 200 and cov[-1] == 1.0


def test_clarification_stats():
    decisions = np.array([CLARIFY, CLARIFY, CLARIFY, ANSWER])
    probs = np.array([[0.5, 0.4, 0.1], [0.5, 0.4, 0.1], [0.5, 0.1, 0.4], [1, 0, 0]])
    labels = np.array([1, 2, -1, 0])
    s = clarification_stats(decisions, probs, labels)
    assert s["clarified_rate"] == 0.75
    assert s["top2_recall"] == 0.5
    assert abs(s["mean_conf"] - 0.5) < 1e-9
    s = clarification_stats(np.array([ANSWER]), np.array([[1.0, 0.0]]), np.array([0]))
    assert s["top2_recall"] is None and s["mean_conf"] is None
    json.dumps(s)


def test_bootstrap_identical_systems_ci_contains_zero():
    rng = np.random.default_rng(1)
    probs = rng.dirichlet(np.ones(3), 100)
    labels = rng.integers(0, 3, 100)
    r = paired_bootstrap(accuracy, (probs, labels), (probs, labels), n=100)
    assert r["diff"] == 0.0 and r["ci_low"] <= 0 <= r["ci_high"]
    assert "skipped" not in r
    json.dumps(r)


def test_bootstrap_skips_none():
    labels = np.array([-1] * 19 + [0])
    probs = np.tile([0.9, 0.1], (20, 1))
    r = paired_bootstrap(accuracy, (probs, labels), (probs, labels), n=200)
    assert r["skipped"] > 20


def test_accuracy_after_clarification():
    from cauac.decision import DEFER
    # in-scope: answered right, answered wrong, clarified with truth in top-2, clarified without, deferred
    # plus one OOS row that must be ignored
    decisions = np.array([ANSWER, ANSWER, CLARIFY, CLARIFY, DEFER, ANSWER])
    probs = np.array([[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.5, 0.4, 0.1],
                      [0.5, 0.4, 0.1], [0.9, 0.05, 0.05], [0.9, 0.05, 0.05]])
    labels = np.array([0, 1, 1, 2, 0, -1])
    s = accuracy_after_clarification(decisions, probs, labels)
    assert s["acc_all"] == pytest.approx(2 / 5)       # deferred in-scope counts as wrong
    assert s["acc_handled"] == pytest.approx(2 / 4)   # deferred excluded
    assert s["handled_rate"] == pytest.approx(4 / 5)
    json.dumps(s)
    # always answering: both versions equal top-1 accuracy
    s = accuracy_after_clarification(np.full(4, ANSWER), probs[:4], labels[:4])
    assert s["acc_all"] == s["acc_handled"] == pytest.approx(accuracy(probs[:4], labels[:4]))
    # everything deferred / no in-scope rows
    s = accuracy_after_clarification(np.full(2, DEFER), probs[:2], labels[:2])
    assert s["acc_all"] == 0.0 and s["acc_handled"] is None and s["handled_rate"] == 0.0
    s = accuracy_after_clarification(np.array([ANSWER]), probs[:1], np.array([-1]))
    assert s == {"acc_all": None, "acc_handled": None, "handled_rate": None}
