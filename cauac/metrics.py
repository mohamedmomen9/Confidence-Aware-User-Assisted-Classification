"""Pure-NumPy evaluation metrics.

Label convention: OOS = -1, IND = 0..K-1. Calibration / accuracy metrics use
IND rows only and return None if there are none. OOS-detection metrics treat
OOS as the positive class (higher score = more OOS) and return None if one
class is absent or any score is NaN.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

EPS = 1e-12


def _ind(probs, labels):
    probs, labels = np.asarray(probs, float), np.asarray(labels)
    m = labels >= 0
    if not m.any():
        return None, None
    return probs[m], labels[m].astype(int)


def accuracy(probs, labels):
    p, y = _ind(probs, labels)
    if p is None:
        return None
    return float(np.mean(p.argmax(1) == y))


def ece(probs, labels, n_bins: int = 15):
    p, y = _ind(probs, labels)
    if p is None:
        return None
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi)
        if i == 0:
            m |= conf == 0.0
        if m.any():
            total += m.sum() / len(conf) * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def brier(probs, labels):
    p, y = _ind(probs, labels)
    if p is None:
        return None
    onehot = np.eye(p.shape[1])[y]
    return float(np.mean(((p - onehot) ** 2).sum(1)))


def nll(probs, labels):
    p, y = _ind(probs, labels)
    if p is None:
        return None
    py = np.clip(p[np.arange(len(y)), y], EPS, 1.0)
    return float(-np.mean(np.log(py)))


def _oos_inputs(score, is_oos):
    score, is_oos = np.asarray(score, float), np.asarray(is_oos).astype(int)
    if np.isnan(score).any() or is_oos.min() == is_oos.max():
        return None, None
    return score, is_oos


def auroc(score, is_oos):
    s, y = _oos_inputs(score, is_oos)
    if s is None:
        return None
    return float(roc_auc_score(y, s))


def fpr_at_95tpr(score, is_oos):
    s, y = _oos_inputs(score, is_oos)
    if s is None:
        return None
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    return float(fpr[tpr >= 0.95].min())


def clarification_stats(decisions, probs, labels):
    from cauac.decision import CLARIFY

    decisions, probs, labels = np.asarray(decisions), np.asarray(probs, float), np.asarray(labels)
    c = decisions == CLARIFY
    out = {"clarified_rate": float(c.mean()) if len(c) else 0.0,
           "top2_recall": None, "mean_conf": None}
    if c.any():
        out["mean_conf"] = float(probs[c].max(1).mean())
        ci = c & (labels >= 0)
        if ci.any():
            top2 = np.argsort(-probs[ci], axis=1)[:, :2]
            out["top2_recall"] = float(np.mean((top2 == labels[ci][:, None]).any(1)))
    return out


def accuracy_after_clarification(decisions, probs, labels):
    """In-scope accuracy once the simulated user has answered the clarifying question.

    An answered query is correct if the top-1 intent is right; a clarified one if the true intent
    is among the two offered (the user picks it). OOS rows are ignored.
    acc_all: over all in-scope queries, a deferred in-scope query counts as wrong.
    acc_handled: over in-scope queries that were answered or clarified (deferrals excluded);
    handled_rate: the share of in-scope queries that were answered or clarified.
    """
    from cauac.decision import ANSWER, CLARIFY, DEFER

    decisions, probs, labels = np.asarray(decisions), np.asarray(probs, float), np.asarray(labels)
    ind = labels >= 0
    if not ind.any():
        return {"acc_all": None, "acc_handled": None, "handled_rate": None}
    d, p, y = decisions[ind], probs[ind], labels[ind]
    top1 = p.argmax(1) == y
    top2 = (np.argsort(-p, axis=1)[:, :2] == y[:, None]).any(1)
    ok = ((d == ANSWER) & top1) | ((d == CLARIFY) & top2)
    handled = d != DEFER
    return {"acc_all": float(ok.mean()),
            "acc_handled": float(ok[handled].mean()) if handled.any() else None,
            "handled_rate": float(handled.mean())}


def risk_coverage(conf, correct):
    """Sort by confidence desc; coverage_i = i/N, risk_i = 1 - acc of top-i."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    order = np.argsort(-conf, kind="stable")
    n = len(conf)
    cum = np.cumsum(correct[order])
    i = np.arange(1, n + 1)
    return i / n, 1.0 - cum / i


def aurc(conf, correct) -> float:
    """Area under risk-coverage: mean of risk over all N coverage points."""
    _, risk = risk_coverage(conf, correct)
    return float(risk.mean())


def paired_bootstrap(metric_fn, a_inputs, b_inputs, n: int = 1000, seed: int = 0):
    a_inputs = tuple(np.asarray(x) for x in a_inputs)
    b_inputs = tuple(np.asarray(x) for x in b_inputs)
    N = len(a_inputs[0])
    fa, fb = metric_fn(*a_inputs), metric_fn(*b_inputs)
    point = None if fa is None or fb is None else float(fa - fb)
    rng = np.random.default_rng(seed)
    diffs, skipped = [], 0
    for _ in range(n):
        idx = rng.integers(0, N, N)
        va = metric_fn(*(x[idx] for x in a_inputs))
        vb = metric_fn(*(x[idx] for x in b_inputs))
        if va is None or vb is None:
            skipped += 1
            continue
        diffs.append(va - vb)
    if diffs:
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        lo, hi = float(lo), float(hi)
    else:
        lo = hi = None
    out = {"diff": point, "ci_low": lo, "ci_high": hi}
    if skipped > 0.1 * n:
        out["skipped"] = skipped
    return out
