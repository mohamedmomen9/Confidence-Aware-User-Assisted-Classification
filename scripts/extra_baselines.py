"""Rejection-only baselines, test-set OOS recall and conformal (CICC-style) clarification, computed from
the saved per-seed test arrays (no model needed).

Usage:
  .venv/bin/python scripts/extra_baselines.py <arrays runs root> <results-json runs root> <out.json>
  e.g. colab_results/runs colab_results_v3/runs reports_extra.json

Arrays come from the 5-seed bert-base run (`<seed>_arrays.npz`): test probabilities of the baseline and
CAUAC models, and the baseline model's OOS scores on validation and test. The JSON root supplies the
final CAUAC's test metrics (stored there as "cauac_maha_entropy_success").

Rejection-only: the BERT baseline answers unless an OOS score reaches a threshold set on validation so
that 90% of validation OOS queries are deferred (no clarification).

Conformal clarification: split conformal prediction with the LAC score 1 - p(y|x) on CAUAC's calibrated
probabilities. The CAUAC model's validation outputs were not kept, so each test set is split in half
(stratified by in-scope / OOS); the in-scope half A calibrates, half B is evaluated; 20 random splits
per seed. Prediction-set size k decides: k = 1 answer, 2 <= k <= k_max clarify with the set, k = 0 or
k > k_max defer.
"""
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = [42, 43, 44, 45, 46]
SCORES = {"msp": "MSP", "energy": "Energy", "maha": "Mahalanobis", "mc_entropy": "MC entropy"}
ALPHAS = [0.03, 0.05, 0.10]
KMAX = [2, 5]
N_SPLITS = 20


def outcome(decision, offered_hit, pred, labels, source=None):
    """decision: 0 answer, 1 clarify, 2 defer. offered_hit: true intent among the clarification options."""
    ind, oos = labels >= 0, labels < 0
    ans, cla, dfr = decision == 0, decision == 1, decision == 2
    correct = ans & ind & (pred == labels)
    success = correct | (cla & ind & offered_hit) | (oos & dfr)
    out = {
        "success": success.mean(),
        "turns": (cla | (ind & dfr)).mean(),
        "oos_recall": dfr[oos].mean(),
        "coverage": ans[ind].mean(),
        "answered_acc": correct.sum() / max(ans.sum(), 1),
        "clarified": cla.mean(),
        "acc_all": (correct | (cla & ind & offered_hit))[ind].mean(),
    }
    if source is not None and (source > 0).any():
        for s, name in [(1, "id_oos_recall"), (2, "ood_oos_recall")]:
            out[name] = dfr[source == s].mean()
    return out


def reject_only(a, b):
    val_oos = a[f"oodb_{b}__val_oos_score"][a["oodb__val_labels"] < 0]
    tau = np.quantile(val_oos, 0.10, method="lower")
    s = a[f"oodb_{b}__oos_score"]
    labels = a["oodb__labels"]
    dec = np.where(s >= tau, 2, 0)
    pred = a["bert_baseline__probs"].argmax(1)
    return outcome(dec, np.zeros(len(labels), bool), pred, labels, a["meta__source"])


def conformal(a, alpha, kmax, rng):
    p, labels, source = a["cauac__probs"].astype(np.float64), a["cauac__labels"], a["meta__source"]
    ind_idx, oos_idx = np.flatnonzero(labels >= 0), np.flatnonzero(labels < 0)
    res = []
    for _ in range(N_SPLITS):
        i_perm, o_perm = rng.permutation(ind_idx), rng.permutation(oos_idx)
        cal = i_perm[: len(i_perm) // 2]
        ev = np.concatenate([i_perm[len(i_perm) // 2:], o_perm[len(o_perm) // 2:]])
        sc = 1.0 - p[cal, labels[cal]]
        n = len(sc)
        q = np.quantile(sc, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
        pe, ye = p[ev], labels[ev]
        in_set = pe >= 1.0 - q
        k = in_set.sum(1)
        dec = np.where(k == 1, 0, np.where((k >= 2) & (k <= kmax), 1, 2))
        hit = np.zeros(len(ye), bool)
        m = ye >= 0
        hit[m] = in_set[np.flatnonzero(m), ye[m]]
        r = outcome(dec, hit, pe.argmax(1), ye, source[ev])
        r["set_size_clarified"] = k[dec == 1].mean() if (dec == 1).any() else np.nan
        r["coverage_ind"] = hit[m].mean()  # conformal coverage of in-scope queries
        res.append(r)
    return {key: float(np.nanmean([r[key] for r in res])) for key in res[0]}


def ms(vals):
    v = np.array(vals, dtype=float)
    return {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v, ddof=1))}


def main():
    arr_root, json_root, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out = {}
    for ds in ["clinc_plus", "banking77_oos"]:
        per = {}
        for seed in SEEDS:
            a = np.load(arr_root / ds / "results" / f"{seed}_arrays.npz")
            js = json.loads((json_root / ds / "results" / f"{seed}.json").read_text())
            rng = np.random.default_rng(seed)
            rows = {f"reject_{b}": reject_only(a, b) for b in SCORES}
            for alpha in ALPHAS:
                for kmax in KMAX:
                    rows[f"conformal_a{alpha}_k{kmax}"] = conformal(a, alpha, kmax, rng)
            for key, name in [("cauac_maha_entropy_success", "cauac"), ("cauac", "initial_design"),
                              ("answer_or_defer", "answer_or_defer_initial"), ("never_ask", "never_ask"),
                              ("bert_baseline", "bert_baseline")]:
                rows[name] = {"oos_recall": js[key]["oos_recall"],
                              "success": js[key]["simulated_user"]["success_rate"],
                              "turns": js[key]["simulated_user"]["mean_extra_turns"],
                              "coverage": js[key]["coverage"], "answered_acc": js[key]["answered_acc"]}
            for name, r in rows.items():
                for k, v in r.items():
                    per.setdefault(name, {}).setdefault(k, []).append(v)
        out[ds] = {name: {k: ms(v) for k, v in d.items()} for name, d in per.items()}
    out_path.write_text(json.dumps(out, indent=1))
    for ds, d in out.items():
        print(f"\n== {ds}")
        print(f"{'system':28s} success   turns  OOSrec  cover  ans.acc  clar")
        for name, r in d.items():
            g = lambda k: r.get(k, {"mean": np.nan})["mean"]  # noqa: E731
            print(f"{name:28s} {100*g('success'):6.2f}  {g('turns'):5.2f}  {100*g('oos_recall'):6.1f}  "
                  f"{100*g('coverage'):5.1f}  {100*g('answered_acc'):6.2f}  {100*g('clarified'):5.1f}")


if __name__ == "__main__":
    main()
