import warnings

import numpy as np

from cauac import scores as S


def test_entropy_uniform():
    p = np.full((3, 4), 0.25)
    np.testing.assert_allclose(S.total_entropy(p), np.log(4))


def test_mi_zero_when_passes_agree():
    rng = np.random.default_rng(0)
    p = S.mc_probs(rng.normal(size=(5, 1, 4)), 1.0)
    p = np.repeat(p, 6, axis=1)
    np.testing.assert_allclose(S.mutual_information(p), 0.0, atol=1e-9)


def test_mi_positive_when_passes_disagree():
    p = np.zeros((1, 2, 3))
    p[0, 0, 0] = 1.0
    p[0, 1, 1] = 1.0
    np.testing.assert_allclose(S.mutual_information(p), np.log(2), atol=1e-9)


def _calibrated(seed=0, n=20000, k=5, scale=2.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, k)) * scale
    pr = np.exp(z - z.max(1, keepdims=True))
    pr /= pr.sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=r) for r in pr])
    return z, y


def test_temperature_recovers_known_T():
    # logits z/2 from calibrated z -> true T = 0.5 (t_range widened: 0.5 is a boundary)
    z, y = _calibrated()
    t_det = S.fit_temperature_det(z / 2.0, y, t_range=(0.1, 5.0))
    t_mc = S.fit_temperature_mc((z / 2.0)[:, None, :], y, t_range=(0.1, 5.0))
    assert isinstance(t_det, float) and isinstance(t_mc, float)
    assert abs(t_det - 0.5) < 0.1
    assert abs(t_mc - 0.5) < 0.1


def test_temperature_ignores_oos_rows():
    z, y = _calibrated(n=4000)
    z2 = np.vstack([z / 2.0, np.random.default_rng(1).normal(size=(500, 5)) * 5])
    y2 = np.concatenate([y, -np.ones(500, dtype=int)])
    t = S.fit_temperature_det(z2, y2, t_range=(0.1, 5.0))
    t0 = S.fit_temperature_det(z / 2.0, y, t_range=(0.1, 5.0))
    assert abs(t - t0) < 1e-6


def test_mahalanobis_far_point_scores_higher():
    rng = np.random.default_rng(0)
    K, d = 3, 8
    centers = rng.normal(size=(K, d)) * 5
    y = np.repeat(np.arange(K), 50)
    x = centers[y] + rng.normal(size=(150, d))
    st = S.fit_mahalanobis(x, y, K)
    near = S.mahalanobis_score(st, centers[:1] + 0.1)
    far = S.mahalanobis_score(st, centers[:1] + 50.0)
    assert far[0] > near[0]


def test_scores_finite_on_one_hot():
    p = np.zeros((2, 3, 4))
    p[:, :, 0] = 1.0
    assert np.isfinite(S.total_entropy(S.mean_probs(p))).all()
    assert np.isfinite(S.expected_entropy(p)).all()
    assert np.isfinite(S.mutual_information(p)).all()
    assert np.isfinite(S.energy(np.array([[1e3, -1e3, 0.0, 0.0]]))).all()
    huge = np.array([[[1e4, -1e4, 0.0]]])
    pr = S.mc_probs(huge, 1.0)
    assert np.isfinite(pr).all() and np.isclose(pr.sum(), 1.0)
    assert S.msp(np.array([[1.0, 0.0]]))[0] == 1.0


def test_mahalanobis_few_samples_finite():
    rng = np.random.default_rng(0)
    K, d = 4, 768
    y = np.repeat(np.arange(K), 2)
    x = rng.normal(size=(8, d))
    st = S.fit_mahalanobis(x, y, K)
    s = S.mahalanobis_score(st, rng.normal(size=(5, d)))
    assert s.shape == (5,) and np.isfinite(s).all()


def test_mahalanobis_missing_class_skipped():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 4))
    y = np.array([0, 0, 0, 2, 2, 2])
    st = S.fit_mahalanobis(x, y, 3)
    assert np.isfinite(S.mahalanobis_score(st, x)).all()


def test_ood_prob():
    out = S.ood_prob(np.zeros((3, 4)))
    np.testing.assert_allclose(out, 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nan = S.ood_prob(np.full((3, 4), np.nan))
    assert nan.shape == (3,) and np.isnan(nan).all()


def test_mahalanobis_expanded_form_matches_naive():
    rng = np.random.default_rng(3)
    K, d = 5, 8
    x_tr = rng.normal(size=(60, d)) + 3.0
    y_tr = rng.integers(0, K, 60)
    st = S.fit_mahalanobis(x_tr, y_tr, K)
    x = rng.normal(size=(40, d)) * 2.0 + 3.0
    naive = np.array([min((r - m) @ st["precision"] @ (r - m) for m in st["means"]) for r in x])
    np.testing.assert_allclose(S.mahalanobis_score(st, x), naive, atol=1e-6)
