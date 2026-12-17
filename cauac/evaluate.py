"""Evaluation pipeline on cached model outputs (spec sections 9-10).

Everything here is pure NumPy on the caches written by `scripts/predict.py`:
temperatures and thresholds are fit on `outputs_val*.npz` only, then applied
to the test view. The test view is `outputs_test.npz` plus the OOS rows of
every extra split (`outputs_<extra>.npz`, e.g. BANKING's id_oos / ood_oos);
`source` marks each row's origin (0 = test, i = i-th extra split).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from cauac import metrics as M
from cauac.decision import ANSWER, DEFER, decide, search_thresholds
from cauac.scores import (_softmax, fit_mahalanobis, fit_temperature_det, fit_temperature_mc,
                          mahalanobis_score, mc_probs, mean_probs, msp, mutual_information,
                          ood_prob, energy, total_entropy)
from cauac.simulate import simulate_user
from cauac.utils import atomic_write, run_dir, save_json

log = logging.getLogger(__name__)

_CORE = ("val", "test")

# CAUAC deferral rules evaluated on the cauac run with T_A.
CAUAC_RULES = {
    "cauac": ("mi", "head"),
    "cauac_paper_rule": ("entropy", "head"),
    "cauac_head_only": ("head",),
    "cauac_mi_only": ("mi",),
    "cauac_maha": ("mi", "head", "maha"),
    "cauac_entropy_only": ("entropy",),
    "cauac_maha_entropy": ("entropy", "maha"),
}
# Same deferral signals as in CAUAC_RULES, but thresholds chosen to maximize simulated-user
# success on validation (same accuracy / OOS-recall constraints) instead of coverage.
SUCCESS_RULES = {
    "cauac_success": ("mi", "head"),
    "cauac_entropy_success": ("entropy",),
    "cauac_maha_entropy_success": ("entropy", "maha"),
}


# ----------------------------------------------------------------------------- loading

def _load(path: Path):
    return dict(np.load(path)) if path.exists() else None


def _extra_names(d: Path, suffix: str) -> list[str]:
    names = []
    for p in sorted(d.glob(f"outputs_*{suffix}.npz")):
        name = p.stem[len("outputs_"):]
        if suffix:
            name = name[: -len(suffix)]
        elif name.endswith("_fast"):
            continue
        if name not in _CORE:
            names.append(name)
    return names


def load_run(cfg, variant, seed, root="runs", fast=False):
    """{'val', 'test', 'extras', 'dir'} or None if the run or its val/test cache is missing.

    'test' is the main test view: test rows + OOS rows of each extra split, with
    an int 'source' array (0 = test, i = extras[i-1]).
    """
    d = run_dir(cfg, variant, seed, root=root)
    suf = "_fast" if fast else ""
    val, test = _load(d / f"outputs_val{suf}.npz"), _load(d / f"outputs_test{suf}.npz")
    if val is None or test is None:
        return None
    extras = _extra_names(d, suf)
    parts, sources = [test], [np.zeros(len(test["labels"]), dtype=int)]
    for i, name in enumerate(extras, start=1):
        z = _load(d / f"outputs_{name}{suf}.npz")
        oos = z["labels"] == -1
        parts.append({k: v[oos] for k, v in z.items()})
        sources.append(np.full(int(oos.sum()), i))
    keys = set.intersection(*(set(p) for p in parts))
    view = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    view["source"] = np.concatenate(sources)
    return {"val": val, "test": view, "extras": extras, "dir": d}


def _maha_stats(run, K):
    tr = _load(run["dir"] / "features_train.npz")
    if tr is None:
        return None
    return fit_mahalanobis(tr["features"], tr["labels"], K)


# ----------------------------------------------------------------------------- scores

def _signals(z, p, pbar, names, maha=None):
    out = {}
    for s in names:
        if s == "mi":
            out[s] = mutual_information(p)
        elif s == "entropy":
            out[s] = total_entropy(pbar)
        elif s == "head":
            out[s] = ood_prob(z["mc_ood"])
        elif s == "maha":
            out[s] = mahalanobis_score(maha, z["features"])
        else:
            raise ValueError(f"unknown signal {s!r}")
    return out


def _mc_view(z, T, names=(), maha=None):
    p = mc_probs(z["mc_logits"], T)
    pbar = mean_probs(p)
    return pbar, _signals(z, p, pbar, names, maha)


def percentile_score(val_signals: dict, test_signals: dict) -> np.ndarray:
    """Max over signals of each test value's percentile under that signal's val distribution."""
    pct = []
    for k, t in test_signals.items():
        v = np.sort(val_signals[k][~np.isnan(val_signals[k])])
        q = np.searchsorted(v, t, side="right") / len(v)
        pct.append(np.where(np.isnan(t), np.nan, q))
    return np.max(np.stack(pct), axis=0)


def _usable(sig):
    return {k: v for k, v in sig.items() if not np.all(np.isnan(v))}


# ----------------------------------------------------------------------------- metrics

def _oos_block(oos_score, decisions, probs, labels):
    is_oos = labels == -1
    return {"auroc": M.auroc(oos_score, is_oos), "fpr95": M.fpr_at_95tpr(oos_score, is_oos),
            "simulated_user": simulate_user(decisions, probs, labels)}


def _metrics(cfg, probs, labels, decisions, oos_score, source, extras):
    ind, is_oos = labels >= 0, labels == -1
    conf, preds = probs.max(1), probs.argmax(1)
    correct = ind & (preds == labels)
    answered = decisions == ANSWER
    out = {
        "accuracy": M.accuracy(probs, labels),
        "ece": M.ece(probs, labels, cfg.get("ece_bins", 15)),
        "brier": M.brier(probs, labels),
        "nll": M.nll(probs, labels),
        **_oos_block(oos_score, decisions, probs, labels),
        "clarification": M.clarification_stats(decisions, probs, labels),
        "after_clarification": M.accuracy_after_clarification(decisions, probs, labels),
        "aurc": M.aurc(conf[ind], correct[ind]) if ind.any() else None,
        "coverage": float(answered[ind].mean()) if ind.any() else None,
        "answered_acc": float(correct[answered].mean()) if answered.any() else None,
        "oos_recall": float((decisions[is_oos] == DEFER).mean()) if is_oos.any() else None,
    }
    if extras:
        out["per_extra"] = {}
        for i, name in enumerate(extras, start=1):
            m = ((source == 0) & ind) | ((source == i) & is_oos)
            out["per_extra"][name] = _oos_block(oos_score[m], decisions[m], probs[m], labels[m])
    return out


def _system(cfg, run, T, probs_v, sig_v, probs_t, sig_t, *, search=True, search_conf=True,
            oos_score=None, no_defer=False, objective="coverage"):
    """One system entry + its test arrays. search=False -> all ANSWER, oos_score required.

    no_defer=True (dataset without OOS data): the search runs with no deferral signal at
    all (thresholds = {"conf"}), so the system only answers or clarifies.
    """
    yv, yt = run["val"]["labels"], run["test"]["labels"]
    res = None
    if search:
        sig_v = {} if no_defer else _usable(sig_v)
        if not sig_v and not no_defer:
            return {"skipped": "no usable deferral signal (all NaN)"}, None
        sig_t = {k: sig_t[k] for k in sig_v}
        top2_v = (np.argsort(-probs_v, axis=1)[:, :2] == yv[:, None]).any(1)
        res = search_thresholds(probs_v.max(1), sig_v, probs_v.argmax(1), yv,
                                cfg["target_answered_acc"], cfg.get("target_oos_recall"),
                                n_quantiles=cfg.get("grid_quantiles", 50), search_conf=search_conf,
                                objective=objective, top2_correct=top2_v)
        decisions = decide(probs_t.max(1), sig_t, res["thresholds"])
        oos_score = percentile_score(sig_v, sig_t) if sig_v else 1.0 - msp(probs_t)
    else:
        decisions = np.full(len(yt), ANSWER, dtype=int)
    entry = _metrics(cfg, probs_t, yt, decisions, oos_score, run["test"]["source"], run["extras"])
    # "search": the full threshold-search result (thresholds, val coverage / answered acc /
    # OOS recall at the chosen point, and whether the constraints were feasible)
    entry.update(thresholds=res["thresholds"] if res else None, search=res,
                 temperature=float(T) if T is not None else None)
    arrays = {"probs": probs_t.astype(np.float32), "labels": yt,
              "decisions": decisions.astype(np.int8), "oos_score": oos_score}
    return entry, arrays


# ----------------------------------------------------------------------------- systems

def _baseline_systems(cfg, run):
    out = {}
    yv = run["val"]["labels"]
    bins = cfg.get("ece_bins", 15)
    pv, pt = _softmax(run["val"]["det_logits"]), _softmax(run["test"]["det_logits"])
    out["bert_baseline"] = _system(cfg, run, None, pv, {}, pt, {}, search=False,
                                   oos_score=1.0 - msp(pt))
    pbar_v, _ = _mc_view(run["val"], 1.0)
    pbar_t, _ = _mc_view(run["test"], 1.0)
    out["mc_bert"] = _system(cfg, run, 1.0, pbar_v, {}, pbar_t, {}, search=False,
                             oos_score=total_entropy(pbar_t))
    # validation ECE: used by the bootstrap to pick the ECE comparator without looking at test
    for name, p in (("bert_baseline", pv), ("mc_bert", pbar_v)):
        v = M.ece(p, yv, bins)
        out[name][1]["val_ece"] = np.float64(np.nan if v is None else v)
    return out


def _ood_scores(run, z, K):
    pt = _softmax(z["det_logits"])
    scores = {"msp": 1.0 - msp(pt), "energy": energy(z["det_logits"]),
              "mc_entropy": total_entropy(_mc_view(z, 1.0)[0])}
    stats = _maha_stats(run, K)
    scores["maha"] = mahalanobis_score(stats, z["features"]) if stats else None
    return scores


def _ood_baselines(cfg, run):
    """(results entry, arrays): test metrics per baseline score; arrays hold the test and
    validation scores (oodb_<name>__oos_score / __val_oos_score, shared oodb__labels /
    oodb__val_labels) so the bootstrap can pick its comparator on validation."""
    z = run["test"]
    K = z["det_logits"].shape[1]
    scores = _ood_scores(run, z, K)
    val_scores = _ood_scores(run, run["val"], K)
    is_oos = z["labels"] == -1
    out = {}
    arrays = {"oodb__labels": z["labels"], "oodb__val_labels": run["val"]["labels"]}
    for name, s in scores.items():
        if s is None:
            out[name] = {"skipped": "features_train.npz missing"}
            continue
        arrays[f"oodb_{name}__oos_score"] = np.asarray(s, dtype=np.float64)
        arrays[f"oodb_{name}__val_oos_score"] = np.asarray(val_scores[name], dtype=np.float64)
        e = {"auroc": M.auroc(s, is_oos), "fpr95": M.fpr_at_95tpr(s, is_oos)}
        if run["extras"]:
            e["per_extra"] = {}
            for i, ex in enumerate(run["extras"], start=1):
                m = ((z["source"] == 0) & ~is_oos) | ((z["source"] == i) & is_oos)
                e["per_extra"][ex] = {"auroc": M.auroc(s[m], is_oos[m]),
                                      "fpr95": M.fpr_at_95tpr(s[m], is_oos[m])}
        out[name] = e
    return out, arrays


def _t_range(cfg):
    return tuple(float(x) for x in cfg.get("temperature_range", (0.5, 5.0)))


def _fit_TA(cfg, run):
    return fit_temperature_mc(run["val"]["mc_logits"], run["val"]["labels"], t_range=_t_range(cfg))


def _fit_TB(cfg, run):
    return fit_temperature_det(run["val"]["det_logits"], run["val"]["labels"], t_range=_t_range(cfg))


def temperature_at_bound(cfg, T, rel=0.01) -> bool:
    """True if T lies within `rel` (1%) of either end of cfg temperature_range."""
    lo, hi = _t_range(cfg)
    return bool(abs(T - lo) <= rel * lo or abs(T - hi) <= rel * hi)


def _rule_system(cfg, run, T, names, maha=None, search_conf=True, no_defer=False,
                 objective="coverage"):
    if no_defer:
        names, maha = (), None
    pv, sv = _mc_view(run["val"], T, names, maha)
    pt, st = _mc_view(run["test"], T, names, maha)
    return _system(cfg, run, T, pv, sv, pt, st, search_conf=search_conf, no_defer=no_defer,
                   objective=objective)


# Systems that only differ from CAUAC in how they defer: meaningless without OOS data.
DEFER_ONLY = ("cauac_paper_rule", "cauac_head_only", "cauac_mi_only", "cauac_maha",
              "cauac_entropy_only", "cauac_maha_entropy", "answer_or_defer",
              # without OOS data the success objective just clarifies everything
              *SUCCESS_RULES)
NO_OOS = {"skipped": "no OOS data"}


def deferral_enabled(cfg, run) -> bool:
    """Deferral needs OOS rows in val and an OOS-recall target (spec §5: SST-2 never defers)."""
    return cfg.get("target_oos_recall") is not None and bool((run["val"]["labels"] == -1).any())


def _cauac_systems(cfg, run, temps, no_defer=False):
    out = {}
    T_A = temps["T_A"] = _fit_TA(cfg, run)
    T_B = temps["T_B"] = _fit_TB(cfg, run)
    K = run["val"]["mc_logits"].shape[2]
    for name, names in CAUAC_RULES.items():
        if no_defer and name in DEFER_ONLY:
            out[name] = (dict(NO_OOS), None)
            continue
        maha = None
        if "maha" in names:
            maha = _maha_stats(run, K)
            if maha is None:
                out[name] = ({"skipped": "features_train.npz missing"}, None)
                continue
        out[name] = _rule_system(cfg, run, T_A, names, maha, no_defer=no_defer)
    for name, names in SUCCESS_RULES.items():
        if no_defer:
            out[name] = (dict(NO_OOS), None)
            continue
        maha = None
        if "maha" in names:
            maha = _maha_stats(run, K)
            if maha is None:
                out[name] = ({"skipped": "features_train.npz missing"}, None)
                continue
        out[name] = _rule_system(cfg, run, T_A, names, maha, objective="success")
    main = CAUAC_RULES["cauac"]
    out["cauac_no_temp"] = _rule_system(cfg, run, 1.0, main, no_defer=no_defer)
    out["cauac_temp_B"] = _rule_system(cfg, run, T_B, main, no_defer=no_defer)
    out["answer_or_defer"] = (dict(NO_OOS), None) if no_defer else \
        _rule_system(cfg, run, T_A, main, search_conf=False)
    pv, _ = _mc_view(run["val"], T_A)
    pt, _ = _mc_view(run["test"], T_A)
    out["never_ask"] = _system(cfg, run, T_A, pv, {}, pt, {}, search=False,
                               oos_score=1.0 - msp(pt))
    return out


SYSTEMS = ["bert_baseline", "mc_bert", *CAUAC_RULES, *SUCCESS_RULES, "cauac_no_oe", "cauac_no_temp",
           "cauac_temp_B", "cauac_fast_mc", "answer_or_defer", "never_ask"]


def evaluate_run(cfg, dataset, seed, root="runs") -> dict:
    """Evaluate every system for one seed; writes results/<seed>.json and <seed>_arrays.npz."""
    cfg = {**cfg, "dataset": dataset}
    systems, temps, ood = {}, {}, None
    missing = lambda v: ({"skipped": f"run '{v}' or its val/test cache missing"}, None)  # noqa: E731

    base = load_run(cfg, "baseline", seed, root)
    cauac = load_run(cfg, "cauac", seed, root)
    no_oe = load_run(cfg, "cauac_no_oe", seed, root)
    fast = load_run(cfg, "cauac", seed, root, fast=True)
    ref = next((r for r in (cauac, base, no_oe, fast) if r is not None), None)
    has_oos = bool(ref is not None and (ref["val"]["labels"] == -1).any())
    no_defer = ref is not None and not deferral_enabled(cfg, ref)

    if base is None:
        systems.update({s: missing("baseline") for s in ("bert_baseline", "mc_bert")})
        ood = {"skipped": "run 'baseline' or its val/test cache missing"}
        ood_arrays = {}
    else:
        systems.update(_baseline_systems(cfg, base))
        ood, ood_arrays = _ood_baselines(cfg, base)

    if cauac is None:
        for s in [*CAUAC_RULES, *SUCCESS_RULES, "cauac_no_temp", "cauac_temp_B", "answer_or_defer", "never_ask"]:
            systems[s] = (dict(NO_OOS), None) if no_defer and s in DEFER_ONLY else missing("cauac")
    else:
        systems.update(_cauac_systems(cfg, cauac, temps, no_defer))

    if no_oe is None and no_defer:  # run_all.sh does not train it: identical to cauac without OOS
        systems["cauac_no_oe"] = ({"skipped": "no OOS data (cauac_no_oe would equal cauac)"}, None)
    elif no_oe is None:
        systems["cauac_no_oe"] = missing("cauac_no_oe")
    else:
        temps["T_A_no_oe"] = _fit_TA(cfg, no_oe)
        systems["cauac_no_oe"] = _rule_system(cfg, no_oe, temps["T_A_no_oe"], CAUAC_RULES["cauac"],
                                              no_defer=no_defer)

    if fast is None:
        systems["cauac_fast_mc"] = ({"skipped": "fast MC caches missing"}, None)
    else:
        temps["T_A_fast"] = _fit_TA(cfg, fast)
        systems["cauac_fast_mc"] = _rule_system(cfg, fast, temps["T_A_fast"], CAUAC_RULES["cauac"],
                                                no_defer=no_defer)

    results = {name: systems[name][0] for name in SYSTEMS}
    results["ood_baselines"] = ood
    results["temperature"] = temps
    results["temperature_at_bound"] = {k: temperature_at_bound(cfg, t) for k, t in temps.items()}
    for k, flag in results["temperature_at_bound"].items():
        if flag:
            log.warning("%s seed %s: %s = %.4f is within 1%% of a bound of temperature_range %s",
                        dataset, seed, k, temps[k], list(_t_range(cfg)))
    results["meta"] = {"dataset": dataset, "seed": seed,
                       "extras": (cauac or base or {}).get("extras", []),
                       "has_oos": has_oos, "deferral": not no_defer,
                       "target_answered_acc": cfg["target_answered_acc"],
                       "target_oos_recall": cfg.get("target_oos_recall"),
                       "grid_quantiles": cfg.get("grid_quantiles", 50)}

    out_dir = Path(root) / dataset / "results"
    save_json(results, out_dir / f"{seed}.json")
    arrays = {}
    for name in SYSTEMS:
        arr = systems[name][1]
        for k, v in (arr or {}).items():
            arrays[f"{name}__{k}"] = v
    arrays.update(ood_arrays)
    for run in (cauac, base):
        if run is not None:
            arrays["meta__source"] = run["test"]["source"]
            break
    with atomic_write(out_dir / f"{seed}_arrays.npz") as f:
        np.savez_compressed(f, **arrays)
    return results


def evaluate_ensemble(cfg, dataset, root="runs") -> dict:
    """Deep ensemble: mean of softmax(det_logits) over baseline seeds. Writes results/ensemble.json."""
    cfg = {**cfg, "dataset": dataset}
    runs = {s: load_run(cfg, "baseline", s, root) for s in cfg["seeds"]}
    runs = {s: r for s, r in runs.items() if r is not None}
    out_path = Path(root) / dataset / "results" / "ensemble.json"
    if len(runs) < 2:
        res = {"skipped": f"need >=2 baseline seeds with caches, found {sorted(runs)}"}
        save_json(res, out_path)
        return res
    first = next(iter(runs.values()))
    labels, source, extras = first["test"]["labels"], first["test"]["source"], first["extras"]
    for s, r in runs.items():
        if not np.array_equal(r["test"]["labels"], labels):
            raise ValueError(f"seed {s}: test labels differ from other seeds")
    probs = np.mean([_softmax(r["test"]["det_logits"]) for r in runs.values()], axis=0)
    is_oos = labels == -1
    scores = {"msp": 1.0 - msp(probs), "entropy": total_entropy(probs)}
    res = {"seeds_used": sorted(runs),
           "accuracy": M.accuracy(probs, labels),
           "ece": M.ece(probs, labels, cfg.get("ece_bins", 15)),
           "brier": M.brier(probs, labels), "nll": M.nll(probs, labels)}
    for n, s in scores.items():
        res[f"auroc_{n}"] = M.auroc(s, is_oos)
        res[f"fpr95_{n}"] = M.fpr_at_95tpr(s, is_oos)
    if extras:
        res["per_extra"] = {}
        for i, ex in enumerate(extras, start=1):
            m = ((source == 0) & ~is_oos) | ((source == i) & is_oos)
            res["per_extra"][ex] = {f"{k}_{n}": f(s[m], is_oos[m]) for n, s in scores.items()
                                    for k, f in (("auroc", M.auroc), ("fpr95", M.fpr_at_95tpr))}
    save_json(res, out_path)
    return res
