"""Paper numbers (mean ± std over seeds) and seed-paired t-tests, from per-seed results JSONs.

Usage: .venv/bin/python scripts/paper_numbers.py <runs root, e.g. colab_results_v3/runs>

The paper's numbers come from the 5-seed bert-base run evaluated before the main rule was renamed:
there the final CAUAC (entropy + Mahalanobis, success objective) is stored as
"cauac_maha_entropy_success" and the initial design (MI + OOD head, coverage) as "cauac".
Results produced by the current code store them as "cauac" and "cauac_mi_head" instead.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(sys.argv[1])
SEEDS = [42, 43, 44, 45, 46]
MAIN = "cauac_maha_entropy_success"   # = main CAUAC in the current code
INIT = "cauac"                        # initial design: MI + OOD head, coverage objective


def load(ds):
    return [json.loads((ROOT / ds / "results" / f"{s}.json").read_text()) for s in SEEDS]


def get(r, path):
    for k in path:
        if r is None or k not in r:
            return np.nan
        r = r[k]
    return np.nan if r is None else float(r)


def vals(rs, path):
    return np.array([get(r, path) for r in rs])


def ms(v, scale=1.0, d=2):
    v = v * scale
    return f"{np.nanmean(v):.{d}f} ± {np.nanstd(v, ddof=1):.{d}f}"


def paired(a, b):
    diff = a - b
    t = stats.ttest_rel(a, b)
    return {"diff_mean": float(diff.mean()), "diff_std": float(diff.std(ddof=1)),
            "p": float(t.pvalue), "wins": int((diff > 0).sum())}


out = {}
for ds in ["clinc_plus", "banking77_oos", "sst2"]:
    rs = load(ds)
    D = out[ds] = {}
    systems = {"bert_baseline": "bert_baseline", "mc_bert": "mc_bert", "never_ask": "never_ask",
               "main": MAIN, "initial": INIT, "no_temp": "cauac_no_temp", "temp_B": "cauac_temp_B",
               "no_oe": "cauac_no_oe", "minus_maha": "cauac_entropy_success",
               "minus_success": "cauac_maha_entropy", "mi_head_success": "cauac_success",
               "paper_rule": "cauac_paper_rule", "head_only": "cauac_head_only",
               "mi_only": "cauac_mi_only", "entropy_only_cov": "cauac_entropy_only",
               "answer_or_defer_init": "answer_or_defer"}
    if ds == "sst2":
        systems["main"] = "cauac"  # no OOS: all rules reduce to answer/clarify with coverage objective
    for name, key in systems.items():
        e = {}
        for m, path, sc, d in [("acc", ("accuracy",), 100, 2), ("ece", ("ece",), 1, 3),
                               ("brier", ("brier",), 1, 3), ("nll", ("nll",), 1, 3),
                               ("auroc", ("auroc",), 1, 3), ("fpr95", ("fpr95",), 1, 3),
                               ("clar", ("clarification", "clarified_rate"), 100, 1),
                               ("top2", ("clarification", "top2_recall"), 100, 1),
                               ("succ", ("simulated_user", "success_rate"), 100, 2),
                               ("turns", ("simulated_user", "mean_extra_turns"), 1, 2),
                               ("acc_all", ("after_clarification", "acc_all"), 100, 2),
                               ("acc_handled", ("after_clarification", "acc_handled"), 100, 2),
                               ("handled", ("after_clarification", "handled_rate"), 100, 1),
                               ("coverage", ("coverage",), 100, 1),
                               ("ans_acc", ("answered_acc",), 100, 2),
                               ("val_succ", ("search", "val_success"), 100, 2),
                               ("id_auroc", ("per_extra", "id_oos", "auroc"), 1, 3),
                               ("ood_auroc", ("per_extra", "ood_oos", "auroc"), 1, 3)]:
            v = vals([r.get(key) for r in rs], path)
            if not np.all(np.isnan(v)):
                e[m] = ms(v, sc, d)
        D[name] = e
    for b in ["msp", "energy", "maha", "mc_entropy"]:
        e = {}
        for m, path in [("auroc", ("auroc",)), ("fpr95", ("fpr95",)),
                        ("id_auroc", ("per_extra", "id_oos", "auroc")),
                        ("ood_auroc", ("per_extra", "ood_oos", "auroc"))]:
            v = vals([r.get("ood_baselines", {}).get(b) for r in rs], path)
            if not np.all(np.isnan(v)):
                e[m] = ms(v, 1, 3)
        D["oodb_" + b] = e
    D["T_A"] = ms(np.array([r["temperature"]["T_A"] for r in rs]), 1, 3)
    # seed-paired tests
    T = D["tests"] = {}
    main = systems["main"]
    if ds != "sst2":
        su = lambda k: vals([r.get(k) for r in rs], ("simulated_user", "success_rate"))  # noqa
        for other in ["never_ask", INIT, "cauac_maha_entropy", "cauac_entropy_success"]:
            T[f"success vs {other}"] = paired(su(main), su(other))
        au = vals([r.get(main) for r in rs], ("auroc",))
        for b in ["maha", "energy", "msp"]:
            T[f"auroc vs {b}"] = paired(au, vals([r["ood_baselines"].get(b) for r in rs], ("auroc",)))
        T["auroc vs initial"] = paired(au, vals([r.get(INIT) for r in rs], ("auroc",)))
    ec = lambda k: vals([r.get(k) for r in rs], ("ece",))  # noqa
    T["ece: baseline - main"] = paired(ec("bert_baseline"), ec(main))
    T["ece: mc_bert - main"] = paired(ec("mc_bert"), ec(main))
    acc = lambda k: vals([r.get(k) for r in rs], ("accuracy",))  # noqa
    T["acc: main - baseline"] = paired(acc(main), acc("bert_baseline"))

print(json.dumps(out, indent=1))
