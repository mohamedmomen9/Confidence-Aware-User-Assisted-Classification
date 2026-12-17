"""Decision rule (answer / clarify / defer) and constrained threshold search."""
from __future__ import annotations

import itertools

import numpy as np

ANSWER, CLARIFY, DEFER = 0, 1, 2

CLARIFY_TEMPLATE = "Did you mean '{a}' or '{b}'?"
DEFER_TEMPLATE = "I'm not sure I understand. Could you rephrase?"


def _usable(defer_scores):
    """Defer score arrays that are not entirely NaN."""
    return {k: np.asarray(v, dtype=float) for k, v in defer_scores.items()
            if v is not None and not np.all(np.isnan(np.asarray(v, dtype=float)))}


def decide(conf, defer_scores, thresholds):
    """Defer if any score > its threshold; else clarify if conf < thr['conf']; else answer.

    All-NaN / None score arrays are ignored. A usable score without a threshold
    raises KeyError.
    """
    conf = np.asarray(conf, dtype=float)
    deferred = np.zeros(conf.shape, dtype=bool)
    for k, v in _usable(defer_scores).items():
        deferred |= v > thresholds[k]
    clarify = ~deferred & (conf < thresholds["conf"])
    out = np.full(conf.shape, ANSWER, dtype=int)
    out[clarify] = CLARIFY
    out[deferred] = DEFER
    return out


def _candidates(score, n):
    c = np.unique(np.quantile(score, np.linspace(0, 1, n)))
    top = np.nextafter(c.max(), np.inf)
    return np.append(c, top)


def search_thresholds(conf, defer_scores, preds, labels, target_acc,
                      target_oos_recall, n_quantiles=50, search_conf=True,
                      objective="coverage", top2_correct=None):
    """Grid-search deferral thresholds and τ_conf on validation under the accuracy / OOS-recall
    constraints. objective="coverage" (default) maximizes the share of in-scope queries answered;
    objective="success" maximizes simulated-user success (answered correctly, clarified with the
    truth in the top 2, or OOS deferred) and needs top2_correct (bool per row).
    val_success is reported whenever top2_correct is given."""
    if objective not in ("coverage", "success"):
        raise ValueError(f"unknown objective {objective!r}")
    if objective == "success" and top2_correct is None:
        raise ValueError("objective='success' needs top2_correct")
    conf = np.asarray(conf, dtype=float)
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    scores = _usable(defer_scores)
    names = list(scores)
    k = len(names)

    is_ind = labels >= 0
    is_oos = ~is_ind
    n_ind, n_oos = int(is_ind.sum()), int(is_oos.sum())
    use_oos = target_oos_recall is not None and n_oos > 0

    n_def = n_quantiles if k <= 2 else max(5, int(2500 ** (1 / k)))
    cands = [_candidates(scores[nm], n_def) for nm in names]
    masks = [scores[nm][None, :] > c[:, None] for nm, c in zip(names, cands)]

    if search_conf:
        conf_c = np.unique(np.append(_candidates(conf, n_quantiles), 0.0))
    else:
        conf_c = np.array([0.0])
    ge = (conf[None, :] >= conf_c[:, None]).astype(np.float32)  # answered if not deferred

    correct = (is_ind & (preds == labels)).astype(np.float32)
    W = np.stack([is_ind.astype(np.float32), correct, np.ones_like(correct)], axis=1)
    has_top2 = top2_correct is not None
    if has_top2:
        top2_ind = (is_ind & np.asarray(top2_correct, dtype=bool)).astype(np.float32)
        lt = 1.0 - ge  # clarified if not deferred and conf < τ_conf
    n_all = len(labels)

    rows_idx, cov_l, acc_l, rec_l, suc_l = [], [], [], [], []
    for combo in itertools.product(*[range(len(c)) for c in cands]):
        deferred = np.zeros(conf.shape, dtype=bool)
        for m, i in zip(masks, combo):
            deferred |= m[i]
        M = (ge @ (W * (~deferred)[:, None].astype(np.float32))).astype(np.float64)  # exact counts
        ans_ind, ans_cor, ans_all = M[:, 0], M[:, 1], M[:, 2]
        cov = ans_ind / n_ind if n_ind else np.zeros_like(ans_ind)
        acc = np.where(ans_all > 0, ans_cor / np.maximum(ans_all, 1), 0.0)
        n_oos_def = (deferred & is_oos).sum()
        rec = n_oos_def / n_oos if n_oos else 0.0
        if has_top2:
            clar_ok = (lt @ (top2_ind * ~deferred)).astype(np.float64)
            suc_l.append((ans_cor + clar_ok + n_oos_def) / max(n_all, 1))
        rows_idx.append(combo)
        cov_l.append(cov)
        acc_l.append(acc)
        rec_l.append(np.full_like(cov, rec, dtype=float))

    cov = np.concatenate(cov_l).astype(float)
    acc = np.concatenate(acc_l).astype(float)
    rec = np.concatenate(rec_l).astype(float)
    suc = np.concatenate(suc_l).astype(float) if has_top2 else None
    n_conf = len(conf_c)

    ok = acc >= target_acc
    viol = np.maximum(0.0, target_acc - acc)
    if use_oos:
        ok &= rec >= target_oos_recall
        viol = viol + np.maximum(0.0, target_oos_recall - rec)
    feasible = bool(ok.any())
    if feasible:
        idx = np.flatnonzero(ok)
        if objective == "success":
            order = np.lexsort((-acc[idx], -cov[idx], -suc[idx]))
        else:
            order = np.lexsort((-rec[idx], -acc[idx], -cov[idx]))
        best = idx[order[0]]
    else:
        order = np.lexsort((-cov, viol))
        best = order[0]

    combo = rows_idx[best // n_conf]
    thr = {nm: float(cands[j][i]) for j, (nm, i) in enumerate(zip(names, combo))}
    thr["conf"] = float(conf_c[best % n_conf])
    return {
        "thresholds": thr,
        "coverage": float(cov[best]),
        "answered_acc": float(acc[best]),
        "oos_recall": float(rec[best]) if use_oos else None,
        "feasible": feasible,
        "objective": objective,
        "val_success": float(suc[best]) if has_top2 else None,
    }


def render(decision, top2, answer):
    if decision == CLARIFY:
        a, b = (s.replace("_", " ") for s in top2)
        return CLARIFY_TEMPLATE.format(a=a, b=b)
    if decision == DEFER:
        return DEFER_TEMPLATE
    return answer.replace("_", " ")
