"""Uncertainty scores, Mahalanobis OOD score and temperature fitting (pure NumPy/SciPy)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp

EPS = 1e-12
_CHUNK_BYTES = 200 * 1024 * 1024


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def mc_probs(mc_logits: np.ndarray, temperature: float) -> np.ndarray:
    """Per-pass softmax(z_t / T). [N,T,K] -> [N,T,K]."""
    return _softmax(np.asarray(mc_logits, dtype=np.float64) / float(temperature))


def mean_probs(p: np.ndarray) -> np.ndarray:
    return p.mean(axis=1)


def _entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, EPS, 1.0)
    return -(p * np.log(pc)).sum(axis=-1)


def total_entropy(pbar: np.ndarray) -> np.ndarray:
    return _entropy(pbar)


def expected_entropy(p: np.ndarray) -> np.ndarray:
    return _entropy(p).mean(axis=1)


def mutual_information(p: np.ndarray) -> np.ndarray:
    return np.clip(total_entropy(mean_probs(p)) - expected_entropy(p), 0.0, None)


def msp(probs: np.ndarray) -> np.ndarray:
    return probs.max(axis=-1)


def energy(logits: np.ndarray) -> np.ndarray:
    """-logsumexp(logits); higher = more OOS."""
    return -logsumexp(np.asarray(logits, dtype=np.float64), axis=-1)


def ood_prob(mc_ood: np.ndarray) -> np.ndarray:
    """Mean over passes of sigmoid(ood logit). All-NaN input -> NaN [N]."""
    a = np.asarray(mc_ood, dtype=np.float64)
    if np.isnan(a).all():
        return np.full(a.shape[0], np.nan)
    return expit(a).mean(axis=1)


def fit_mahalanobis(features: np.ndarray, labels: np.ndarray, K: int) -> dict:
    """Class means + shared precision (pinv) from IND features. Absent classes -> NaN mean."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    d = x.shape[1]
    means = np.full((K, d), np.nan)
    centered = []
    for k in range(K):
        xk = x[y == k]
        if len(xk) == 0:
            continue
        means[k] = xk.mean(axis=0)
        centered.append(xk - means[k])
    if centered:
        c = np.concatenate(centered)
        cov = c.T @ c / max(len(c), 1)
    else:
        cov = np.eye(d)
    return {"means": means, "precision": np.linalg.pinv(cov)}


def mahalanobis_score(stats: dict, features: np.ndarray) -> np.ndarray:
    """Min over present classes of squared Mahalanobis distance. [N,d] -> [N]."""
    x = np.asarray(features, dtype=np.float64)
    means, prec = stats["means"], stats["precision"]
    valid = ~np.isnan(means).any(axis=1)
    mu = means[valid]
    if len(mu) == 0:
        return np.full(len(x), np.nan)
    n, d = x.shape
    step = max(1, int(_CHUNK_BYTES // (8 * len(mu) * d)))
    out = np.empty(n)
    for s in range(0, n, step):
        diff = x[s:s + step, None, :] - mu[None, :, :]
        dist = np.einsum("nkd,de,nke->nk", diff, prec, diff, optimize=True)
        out[s:s + step] = dist.min(axis=1)
    return np.maximum(out, 0.0)


def _nll(pbar: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(pbar[np.arange(len(y)), y], EPS, 1.0)).mean())


def fit_temperature_mc(mc_logits_val, labels_val, t_range=(0.5, 5.0)) -> float:
    """Option A: T minimizing NLL of mean_t softmax(z_t/T) on IND rows."""
    y = np.asarray(labels_val)
    keep = y >= 0
    z, y = np.asarray(mc_logits_val)[keep], y[keep]
    res = minimize_scalar(lambda t: _nll(mean_probs(mc_probs(z, t)), y),
                          bounds=t_range, method="bounded")
    return float(res.x)


def fit_temperature_det(det_logits_val, labels_val, t_range=(0.5, 5.0)) -> float:
    """Option B: T minimizing NLL of softmax(det_logits/T) on IND rows."""
    y = np.asarray(labels_val)
    keep = y >= 0
    z, y = np.asarray(det_logits_val, dtype=np.float64)[keep], y[keep]
    res = minimize_scalar(lambda t: _nll(_softmax(z / t), y),
                          bounds=t_range, method="bounded")
    return float(res.x)
