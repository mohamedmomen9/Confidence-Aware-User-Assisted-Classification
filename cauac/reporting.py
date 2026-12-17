"""Reporting: tables, bootstrap CIs, figures, qualitative examples, latency.

Reads only what `cauac.evaluate` wrote (results/*.json, *_arrays.npz, ensemble.json)
plus, for the histogram figures and latency, the cauac run's cache / checkpoint.
The scripts in `scripts/` are thin CLIs around these functions.
"""
from __future__ import annotations

import csv
import time
from functools import partial
from pathlib import Path

import numpy as np

from cauac import metrics as M
from cauac.decision import ANSWER, CLARIFY, DEFER, render
from cauac.simulate import simulate_user
from cauac.utils import load_json, save_json

DASH = "—"
DECISION_NAMES = {ANSWER: "answer", CLARIFY: "clarify", DEFER: "defer"}


# ----------------------------------------------------------------------------- formatting

def fmt_cell(values, percent: bool) -> str:
    """'mean ± std' (sample std, ddof=1) over seeds; one value -> no '±'; none -> '—'.

    percent=True: value*100 with 2 decimals; else raw with 3 decimals.
    """
    vals = [float(v) for v in (values or []) if v is not None and not np.isnan(float(v))]
    if not vals:
        return DASH
    scale, nd = (100.0, 2) if percent else (1.0, 3)
    mean = np.mean(vals) * scale
    if len(vals) == 1:
        return f"{mean:.{nd}f}"
    return f"{mean:.{nd}f} ± {np.std(vals, ddof=1) * scale:.{nd}f}"


def _get(d, path):
    """Nested lookup; None for a missing key, a skipped system or a null value."""
    for k in path:
        if not isinstance(d, dict) or "skipped" in d and k != "skipped" or k not in d:
            return None
        d = d[k]
    return d


# ----------------------------------------------------------------------------- loading

def load_results(cfg, root) -> dict[int, dict]:
    """{seed: results json} for every seed in cfg['seeds'] that has a results file."""
    d = Path(root) / cfg["dataset"] / "results"
    out = {}
    for s in cfg["seeds"]:
        p = d / f"{s}.json"
        if p.exists():
            out[s] = load_json(p)
    return out


def load_ensemble(cfg, root) -> dict:
    p = Path(root) / cfg["dataset"] / "results" / "ensemble.json"
    return load_json(p) if p.exists() else {}


# ----------------------------------------------------------------------------- tables

def _write_table(out_dir: Path, dataset: str, name: str, header: list[str], rows: list[list[str]],
                 notes: list[str] | None = None):
    """<dataset>_<name>.md (table + note lines below it) and .csv (table only)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{dataset}_{name}"
    md = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    if notes:
        md += [""] + notes
    base.with_suffix(".md").write_text("\n".join(md) + "\n")
    with open(base.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return base


def _present(v) -> bool:
    return v is not None and not (isinstance(v, float) and np.isnan(v))


class _Src:
    """Cell values for one table: per-seed results, the ensemble json, the latency json.

    A per-seed cell built from fewer seeds than there are results files gets an '(n=k)' suffix.
    """

    def __init__(self, results, ensemble, latency):
        self.results, self.ensemble, self.latency = results, ensemble or {}, latency or {}

    def seeds(self, path):
        return [_get(r, path) for r in self.results.values()]

    def cell(self, spec):
        kind, path, percent = spec
        if kind == "lit":
            return path
        if kind == "seeds":
            vals = self.seeds(path)
            out = fmt_cell(vals, percent)
            k = sum(_present(v) for v in vals)
            return f"{out} (n={k})" if 0 < k < len(self.results) else out
        if kind == "ensemble":
            return fmt_cell([_get(self.ensemble, path)], percent)
        return fmt_cell([_get(self.latency, path)], percent)

    def feasible(self, system):
        """(feasible seeds, seeds with a threshold search) for `system`."""
        flags = [f for f in self.seeds((system, "search", "feasible")) if f is not None]
        return sum(bool(f) for f in flags), len(flags)


def _S(*path, pct=False):
    return ("seeds", path, pct)


def _E(*path, pct=False):
    return ("ensemble", path, pct)


def _L(text):
    return ("lit", text, False)


CALIB_ROWS = [("BERT baseline", "bert_baseline"), ("MC-BERT", "mc_bert"),
              ("CAUAC, no temperature", "cauac_no_temp"), ("CAUAC (T_A)", "cauac"),
              ("CAUAC (T_B)", "cauac_temp_B")]
OOD_CAUAC = [("CAUAC", "cauac"), ("CAUAC, paper rule", "cauac_paper_rule"),
             ("CAUAC, head only", "cauac_head_only"), ("CAUAC, MI only", "cauac_mi_only"),
             ("CAUAC + Mahalanobis", "cauac_maha"), ("CAUAC, no OE", "cauac_no_oe"),
             ("CAUAC, entropy only", "cauac_entropy_only"),
             ("CAUAC, Mahalanobis + entropy", "cauac_maha_entropy"),
             ("CAUAC, Mahalanobis + entropy + success objective", "cauac_maha_entropy_success")]
ABLATION_ROWS = [("CAUAC", "cauac"), ("paper rule (entropy)", "cauac_paper_rule"),
                 ("head only", "cauac_head_only"), ("MI only", "cauac_mi_only"),
                 ("+ Mahalanobis", "cauac_maha"), ("no OE", "cauac_no_oe"),
                 ("no temperature", "cauac_no_temp"), ("temperature B", "cauac_temp_B"),
                 ("fast MC", "cauac_fast_mc"), ("entropy only", "cauac_entropy_only"),
                 ("Mahalanobis + entropy", "cauac_maha_entropy"),
                 ("success objective", "cauac_success"),
                 ("entropy + success objective", "cauac_entropy_success"),
                 ("Mahalanobis + entropy + success objective", "cauac_maha_entropy_success")]
SIMUSER_ROWS = [("Never ask", "never_ask"), ("Answer or defer", "answer_or_defer"),
                ("CAUAC (answer / clarify / defer)", "cauac"),
                ("CAUAC, Mahalanobis + entropy", "cauac_maha_entropy"),
                ("CAUAC, success objective", "cauac_success"),
                ("CAUAC, entropy + success objective", "cauac_entropy_success"),
                ("CAUAC, Mahalanobis + entropy + success objective", "cauac_maha_entropy_success")]
AFTER_CLAR_ROWS = [("BERT baseline", "bert_baseline"), ("MC-BERT", "mc_bert"),
                   ("Never ask", "never_ask"), ("Answer or defer", "answer_or_defer"),
                   ("CAUAC (answer / clarify / defer)", "cauac"),
                   ("CAUAC + Mahalanobis", "cauac_maha"), ("CAUAC, no temperature", "cauac_no_temp"),
                   ("CAUAC, entropy only", "cauac_entropy_only"),
                   ("CAUAC, Mahalanobis + entropy", "cauac_maha_entropy"),
                   ("CAUAC, success objective", "cauac_success"),
                   ("CAUAC, entropy + success objective", "cauac_entropy_success"),
                   ("CAUAC, Mahalanobis + entropy + success objective",
                    "cauac_maha_entropy_success")]
THRESH_ROWS = ABLATION_ROWS + [("Answer or defer", "answer_or_defer")]
TAUS = [("τ_conf", "conf"), ("τ_MI", "mi"), ("τ_entropy", "entropy"), ("τ_head", "head"),
        ("τ_maha", "maha")]
TEMPS = [("T_A", "T_A"), ("T_B", "T_B"), ("T_A (no-OE run)", "T_A_no_oe"),
         ("T_A (fast MC caches)", "T_A_fast")]
DAGGER = "†"


def latency_filename(dataset: str, device) -> str:
    """<dataset>_latency_<cuda|cpu|mps>.json (device: torch.device or its type string)."""
    return f"{dataset}_latency_{getattr(device, 'type', device)}.json"


def load_latencies(dataset, reports_root) -> list[dict]:
    """Every <reports_root>/<dataset>_latency_<device>.json, sorted by file name."""
    return [load_json(p) for p in sorted(Path(reports_root).glob(f"{dataset}_latency_*.json"))]


def build_tables(cfg, runs_root, reports_root) -> list[Path]:
    """Write <reports_root>/tables/<dataset>_<table>.{md,csv}; returns the base paths written."""
    results = load_results(cfg, runs_root)
    if not results:
        raise FileNotFoundError(f"no results/<seed>.json under {runs_root}/{cfg['dataset']}")
    ds = cfg["dataset"]
    latencies = load_latencies(ds, reports_root)
    src = _Src(results, load_ensemble(cfg, runs_root), None)
    out_dir = Path(reports_root) / "tables"
    written = []
    seeds_note = (f"Mean ± std over {len(results)} seeds ({', '.join(map(str, results))}); "
                  "'(n=k)' marks a cell computed from only k of them.")

    def emit(name, header, rows, notes=()):
        # rows: [label, spec, spec, ...]
        body = [[r[0]] + [src.cell(s) for s in r[1:]] for r in rows]
        written.append(_write_table(out_dir, ds, name, header, body, [seeds_note, *notes]))
        return body

    def flagged(rows):
        """Add DAGGER to labels of systems whose threshold search was infeasible on any seed."""
        out, bad = [], []
        for lab, k in rows:
            ok, n = src.feasible(k)
            if ok < n:
                bad.append(f"{lab} ({n - ok}/{n})")
                lab = f"{lab} {DAGGER}"
            out.append((lab, k))
        note = ([f"{DAGGER} threshold search infeasible (smallest-violation point reported) on "
                 f"k/n seeds: {', '.join(bad)}."] if bad else [])
        return out, note

    emit("accuracy", ["System", "Accuracy (%)"],
         [[lab, _S(k, "accuracy", pct=True)] for lab, k in
          [("BERT baseline", "bert_baseline"), ("MC-BERT", "mc_bert"), ("CAUAC", "cauac")]]
         + [["Ensemble", _E("accuracy", pct=True)]])

    emit("calibration", ["System", "ECE", "Brier", "NLL"],
         [[lab, _S(k, "ece"), _S(k, "brier"), _S(k, "nll")] for lab, k in CALIB_ROWS]
         + [["Ensemble", _E("ece"), _E("brier"), _E("nll")]])

    extras = next(iter(results.values())).get("meta", {}).get("extras", [])
    has_oos = any(v is not None for v in src.seeds(("cauac", "auroc"))
                  + src.seeds(("mc_bert", "auroc")) + src.seeds(("ood_baselines", "msp", "auroc")))
    if has_oos:
        header = ["Method", "AUROC", "FPR@95"] + [f"{e} {m}" for e in extras
                                                   for m in ("AUROC", "FPR@95")]

        def ood_row(label, base, ens_suffix=None):
            if ens_suffix:
                row = [label, _E(f"auroc_{ens_suffix}"), _E(f"fpr95_{ens_suffix}")]
                for e in extras:
                    row += [_E("per_extra", e, f"auroc_{ens_suffix}"),
                            _E("per_extra", e, f"fpr95_{ens_suffix}")]
                return row
            row = [label, _S(*base, "auroc"), _S(*base, "fpr95")]
            for e in extras:
                row += [_S(*base, "per_extra", e, "auroc"), _S(*base, "per_extra", e, "fpr95")]
            return row

        rows = [ood_row(lab, ("ood_baselines", k)) for lab, k in
                [("MSP (baseline)", "msp"), ("Energy (baseline)", "energy"),
                 ("Mahalanobis (baseline)", "maha"), ("MC entropy (baseline)", "mc_entropy")]]
        rows += [ood_row("Ensemble (MSP)", None, "msp"), ood_row("Ensemble (entropy)", None, "entropy"),
                 ood_row("MC-BERT", ("mc_bert",))]
        rows += [ood_row(lab, (k,)) for lab, k in OOD_CAUAC]
        emit("ood", header, rows)

    emit("clarification", ["System", "Clarified (%)", "Top-2 recall (%)", "Mean conf."],
         [[lab, _S(k, "clarification", "clarified_rate", pct=True),
           _S(k, "clarification", "top2_recall", pct=True), _S(k, "clarification", "mean_conf")]
          for lab, k in [("CAUAC", "cauac"), ("CAUAC, no temperature", "cauac_no_temp"),
                         ("CAUAC (T_B)", "cauac_temp_B"), ("CAUAC + Mahalanobis", "cauac_maha"),
                         ("CAUAC, success objective", "cauac_success"),
                         ("CAUAC, entropy + success objective", "cauac_entropy_success"),
                         ("CAUAC, Mahalanobis + entropy + success objective",
                          "cauac_maha_entropy_success")]])

    emit("after_clarification",
         ["System", "Top-1 acc. (%)", "Acc. after clarification, all in-scope (%)",
          "Acc. after clarification, handled (%)", "Handled (%)"],
         [[lab, _S(k, "accuracy", pct=True), _S(k, "after_clarification", "acc_all", pct=True),
           _S(k, "after_clarification", "acc_handled", pct=True),
           _S(k, "after_clarification", "handled_rate", pct=True)] for lab, k in AFTER_CLAR_ROWS],
         ["In-scope test queries only. A clarified query counts as correct when the true intent is "
          "one of the two offered (the simulated user picks it). 'All in-scope': a deferred in-scope "
          "query counts as wrong. 'Handled': over answered or clarified queries only; 'Handled (%)' "
          "is their share of in-scope queries. OOS queries are not included (see simulated_user)."])

    rows, note = flagged(SIMUSER_ROWS)
    emit("simulated_user", ["System", "Success (%)", "Extra turns"],
         [[lab, _S(k, "simulated_user", "success_rate", pct=True),
           _S(k, "simulated_user", "mean_extra_turns")] for lab, k in rows], note)

    rows, note = flagged(ABLATION_ROWS)
    emit("ablation", ["Variant", "ECE", "AUROC", "AURC", "Coverage (%)", "Answered acc. (%)",
                      "Val. success (%)", "Success (%)"],
         [[lab, _S(k, "ece"), _S(k, "auroc"), _S(k, "aurc"), _S(k, "coverage", pct=True),
           _S(k, "answered_acc", pct=True), _S(k, "search", "val_success", pct=True),
           _S(k, "simulated_user", "success_rate", pct=True)]
          for lab, k in rows],
         list(note) + ["'Val. success' is simulated-user success on the validation set at the "
                       "chosen thresholds; use it, not the test columns, to pick a variant."])

    def feas_cell(k):
        ok, n = src.feasible(k)
        return _L(f"{ok}/{n}" if n else DASH)

    dash = [_L(DASH)] * len(TAUS)
    t_rows = [[lab, *[_S(k, "thresholds", t) for _, t in TAUS], _S(k, "temperature"), feas_cell(k)]
              for lab, k in THRESH_ROWS]
    t_rows += [[lab, *dash, _S("temperature", key), _L(DASH)] for lab, key in TEMPS]
    at_bound = [f"{key} on seed {s}" for s, r in results.items()
                for key, flag in (r.get("temperature_at_bound") or {}).items() if flag]
    t_notes = ["Thresholds and temperatures are fit on validation only; T is the temperature the "
               "system uses. 'Feasible (seeds)': seeds whose search met every target / seeds searched."]
    if at_bound:
        t_notes.append("Warning: temperature within 1% of a bound of temperature_range: "
                       + ", ".join(at_bound) + ".")
    emit("thresholds", ["System", *[h for h, _ in TAUS], "T", "Feasible (seeds)"], t_rows, t_notes)

    if latencies:
        passes = sorted({str(x.get("mc_passes", "?")) for x in latencies})
        header = ["Device", "Deterministic (ms)", f"Full MC, {'/'.join(passes)} passes (ms)",
                  "Fast MC, head-only dropout (ms)"]
        body = [[str(x.get("device", x.get("device_type", "?")))]
                + [fmt_cell([x.get(k)], False) for k in ("deterministic_ms", "full_mc_ms", "fast_mc_ms")]
                for x in latencies]
        written.append(_write_table(out_dir, ds, "latency", header, body,
                                    ["Median ms / query at batch size 1, one row per device "
                                     "(cauac seed 42 checkpoint)."]))
    return written


# ----------------------------------------------------------------------------- bootstrap

def _arrays(cfg, root, seed):
    p = Path(root) / cfg["dataset"] / "results" / f"{seed}_arrays.npz"
    return dict(np.load(p)) if p.exists() else None


def _succ(decisions, probs, labels):
    return simulate_user(decisions, probs, labels)["success_rate"]


OODB = ("msp", "energy", "maha", "mc_entropy")


def _auroc_fn(score, labels):
    return M.auroc(score, np.asarray(labels) == -1)


def build_bootstrap(cfg, runs_root, reports_root, seed=42) -> Path:
    """Paired bootstrap on seed `seed` arrays -> <reports_root>/tables/<dataset>_bootstrap.md."""
    arr = _arrays(cfg, runs_root, seed)
    n = int(cfg.get("bootstrap_resamples", 1000))
    bins = int(cfg.get("ece_bins", 15))
    ece_fn = partial(M.ece, n_bins=bins)
    out_dir = Path(reports_root) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{cfg['dataset']}_bootstrap.md"
    if arr is None:
        path.write_text(f"No arrays for seed {seed}; run scripts/evaluate.py first.\n")
        return path

    def has(s):
        return f"{s}__probs" in arr

    def g(s, k):
        return arr[f"{s}__{k}"]

    rows = []

    def compare(metric, a, b, fn, a_in, b_in, higher_better):
        res = M.paired_bootstrap(fn, a_in, b_in, n=n, seed=0)
        if res["diff"] is None:
            return
        lo, hi = res["ci_low"], res["ci_high"]
        sig = "yes" if lo is not None and (lo > 0 or hi < 0) else "no"
        better = (res["diff"] > 0) == higher_better
        rows.append([metric, a, b, f"{res['diff']:+.4f}",
                     f"[{lo:+.4f}, {hi:+.4f}]" if lo is not None else DASH,
                     sig, "CAUAC" if better else b])

    notes = []
    if has("cauac"):
        au_in = lambda s: (g(s, "oos_score"), g(s, "labels"))  # noqa: E731
        ec_in = lambda s: (g(s, "probs"), g(s, "labels"))  # noqa: E731
        # AUROC comparator: the OOS-detection baseline (baseline-model scores) with the best
        # VALIDATION AUROC; its test scores are then compared with CAUAC's on the test set.
        cands = {}
        for b in OODB:
            kv, kt = f"oodb_{b}__val_oos_score", f"oodb_{b}__oos_score"
            if kv in arr and kt in arr and np.array_equal(arr["oodb__labels"], g("cauac", "labels")):
                v = _auroc_fn(arr[kv], arr["oodb__val_labels"])
                if v is not None:
                    cands[b] = v
        if cands:
            best = max(cands, key=cands.get)
            compare("AUROC", "cauac", best, _auroc_fn, au_in("cauac"),
                    (arr[f"oodb_{best}__oos_score"], arr["oodb__labels"]), True)
            notes.append("AUROC comparator: the OOS-detection baseline (" + ", ".join(cands)
                         + f") with the highest validation AUROC, chosen on the validation set "
                         f"({best}: {cands[best]:.4f}).")
        # ECE comparator: bert_baseline / mc_bert with the lower VALIDATION ECE.
        eces = {b: float(arr[f"{b}__val_ece"]) for b in ("bert_baseline", "mc_bert")
                if has(b) and f"{b}__val_ece" in arr and not np.isnan(arr[f"{b}__val_ece"])}
        if eces:
            best = min(eces, key=eces.get)
            compare("ECE", "cauac", best, ece_fn, ec_in("cauac"), ec_in(best), False)
            notes.append("ECE comparator: BERT baseline or MC-BERT, whichever has the lower "
                         f"ECE, chosen on the validation set ({best}: {eces[best]:.4f}).")
        su_in = lambda s: (g(s, "decisions"), g(s, "probs"), g(s, "labels"))  # noqa: E731
        desc = {"never_ask": "never_ask (always answer)",
                "answer_or_defer": "answer_or_defer (no clarification)"}
        present = [o for o in desc if has(o)]
        for other in present:
            compare("Simulated-user success", "cauac", other, _succ, su_in("cauac"),
                    su_in(other), True)
        if present:
            notes.append("Simulated-user comparators (fixed by the spec): "
                         + ", ".join(desc[o] for o in present) + ".")

    md = [f"Paired bootstrap, {n} resamples, seed {seed} test set. diff = CAUAC minus comparator; "
          "significant if the 95% CI excludes 0.", "",
          "| Metric | System | Comparator | Diff | 95% CI | Significant | Better |",
          "|---|---|---|---|---|---|---|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += [""] + [f"- {x}" for x in notes]
    path.write_text("\n".join(md) + "\n")
    return path


# ----------------------------------------------------------------------------- figures

def _save_fig(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = base.with_suffix(f".{ext}")
        fig.savefig(p, bbox_inches="tight", dpi=200 if ext == "png" else None)
        paths.append(p)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return paths


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def reliability_bins(probs, labels, n_bins=15):
    """(bin_conf, bin_acc, bin_count) over IND rows, equal-width bins; empty bins are NaN."""
    probs, labels = np.asarray(probs, float), np.asarray(labels)
    m = labels >= 0
    conf, correct = probs[m].max(1), (probs[m].argmax(1) == labels[m]).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    bc, ba, cnt = np.full(n_bins, np.nan), np.full(n_bins, np.nan), np.zeros(n_bins, int)
    for i in range(n_bins):
        s = (conf > edges[i]) & (conf <= edges[i + 1])
        if i == 0:
            s |= conf == 0.0
        cnt[i] = s.sum()
        if s.any():
            bc[i], ba[i] = conf[s].mean(), correct[s].mean()
    return bc, ba, cnt


def build_figures(cfg, runs_root, reports_root, seed=42) -> list[Path]:
    """Reliability, MI / entropy histograms, risk-coverage -> <reports_root>/figures/."""
    from cauac.evaluate import load_run
    from cauac.scores import mc_probs, mean_probs, mutual_information, total_entropy

    plt = _plt()
    ds = cfg["dataset"]
    fig_dir = Path(reports_root) / "figures"
    arr = _arrays(cfg, runs_root, seed)
    if arr is None:
        raise FileNotFoundError(f"no {seed}_arrays.npz under {runs_root}/{ds}/results")
    has = lambda s: f"{s}__probs" in arr  # noqa: E731
    written = []
    bins = int(cfg.get("ece_bins", 15))
    names = {"bert_baseline": "BERT baseline", "mc_bert": "MC-BERT", "cauac": "CAUAC"}

    # reliability: baseline vs CAUAC
    sel = [k for k in ("bert_baseline", "cauac") if has(k)]
    if sel:
        fig, axes = plt.subplots(1, len(sel), figsize=(4.2 * len(sel), 4), squeeze=False)
        for ax, k in zip(axes[0], sel):
            bc, ba, cnt = reliability_bins(arr[f"{k}__probs"], arr[f"{k}__labels"], bins)
            w = 1.0 / bins
            centers = (np.arange(bins) + 0.5) * w
            ax.bar(centers, np.nan_to_num(ba), width=w, edgecolor="k", alpha=0.7, label="accuracy")
            ax.plot([0, 1], [0, 1], "k--", label="perfect")
            e = M.ece(arr[f"{k}__probs"], arr[f"{k}__labels"], bins)
            ax.set(title=f"{names[k]} (ECE {e:.3f})", xlabel="confidence", ylabel="accuracy",
                   xlim=(0, 1), ylim=(0, 1))
            ax.legend(loc="upper left")
        written += _save_fig(fig, fig_dir / f"{ds}_reliability")

    # MI / total entropy histograms, IND vs OOS, from the cauac test cache with T_A
    res = load_results({**cfg, "seeds": [seed]}, runs_root)
    T = _get(res.get(seed, {}), ("temperature", "T_A"))
    run = load_run(cfg, "cauac", seed, runs_root)
    if run is not None and T is not None:
        z = run["test"]
        is_oos = z["labels"] == -1
        if is_oos.any() and (~is_oos).any():
            p = mc_probs(z["mc_logits"], T)
            sigs = {"mutual_information": ("Mutual information (MI)", mutual_information(p)),
                    "total_entropy": ("Total predictive entropy", total_entropy(mean_probs(p)))}
            for key, (title, v) in sigs.items():
                fig, ax = plt.subplots(figsize=(5, 3.6))
                edges = np.histogram_bin_edges(v, bins=30)
                ax.hist(v[~is_oos], bins=edges, alpha=0.6, density=True, label="IND")
                ax.hist(v[is_oos], bins=edges, alpha=0.6, density=True, label="OOS")
                ax.set(xlabel=title, ylabel="density")
                ax.legend()
                written += _save_fig(fig, fig_dir / f"{ds}_hist_{key}")

    # risk-coverage
    sel = [k for k in names if has(k)]
    if sel:
        fig, ax = plt.subplots(figsize=(5, 3.8))
        for k in sel:
            pr, y = arr[f"{k}__probs"], arr[f"{k}__labels"]
            ind = y >= 0
            if not ind.any():
                continue
            cov, risk = M.risk_coverage(pr[ind].max(1), pr[ind].argmax(1) == y[ind])
            ax.plot(cov, risk, label=f"{names[k]} (AURC {risk.mean():.3f})")
        ax.set(xlabel="coverage", ylabel="risk (error rate)")
        ax.legend()
        written += _save_fig(fig, fig_dir / f"{ds}_risk_coverage")
    return written


# ----------------------------------------------------------------------------- examples

def build_examples_md(texts, intent_names, decisions, probs, labels, n_per_type=5, seed=0) -> str:
    """Markdown with n_per_type randomly chosen (fixed seed, not cherry-picked) rows per decision."""
    decisions, probs, labels = np.asarray(decisions), np.asarray(probs, float), np.asarray(labels)
    rng = np.random.default_rng(seed)
    out = []
    for dec in (ANSWER, CLARIFY, DEFER):
        idx = np.flatnonzero(decisions == dec)
        out.append(f"## {DECISION_NAMES[dec].capitalize()} ({len(idx)} test queries)\n")
        if not len(idx):
            out += ["_No queries received this decision._\n"]
            continue
        pick = np.sort(rng.choice(idx, size=min(n_per_type, len(idx)), replace=False))
        for i in pick:
            top2 = np.argsort(-probs[i])[:2]
            names = [intent_names[j] for j in top2]
            true = "OOS" if labels[i] == -1 else intent_names[labels[i]]
            resp = render(dec, names, names[0])
            out.append(f"- **Query:** {texts[i]}\n  - True intent: {true}\n"
                       f"  - Top-2: {names[0]} ({probs[i][top2[0]]:.2f}), "
                       f"{names[1]} ({probs[i][top2[1]]:.2f})\n  - Response: {resp}\n")
    return "# Qualitative examples (CAUAC, seed 42)\n\n" + "\n".join(out)


def test_view_texts(bundle, extras) -> list[str]:
    """Texts aligned with the evaluation test view: test rows, then OOS rows of each extra split."""
    texts = list(bundle.test.texts)
    for e in extras:
        sp = bundle.extra_test[e]
        texts += [t for t, y in zip(sp.texts, sp.labels) if y == -1]
    return texts


# ----------------------------------------------------------------------------- latency

def measure_latency(model, tok, texts, cfg, n_queries=200, warmup=20, device=None) -> dict:
    """Median ms/query at batch 1 for deterministic, full MC (cfg mc_passes) and fast MC."""
    import torch

    from cauac.mc import _heads
    from cauac.model import enable_mc_dropout
    from cauac.utils import get_device

    device = device or get_device()
    model = model.to(device)
    T = int(cfg["mc_passes"])
    total = n_queries + warmup
    qs = [texts[i % len(texts)] for i in range(total)]
    enc = [tok(q, padding="max_length", truncation=True, max_length=cfg["max_length"],
               return_tensors="pt") for q in qs]
    enc = [(e["input_ids"].to(device), e["attention_mask"].to(device)) for e in enc]

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    def det(x, m):
        model.eval()
        model(x, m)

    def full(x, m):
        enable_mc_dropout(model)
        for _ in range(T):
            model(x, m)
        model.eval()

    def fast(x, m):
        model.eval()
        f = model.encoder(input_ids=x, attention_mask=m).last_hidden_state[:, 0]
        model.dropout.train()
        for _ in range(T):
            _heads(model, f)
        model.dropout.eval()

    out = {}
    with torch.no_grad():
        for key, fn in (("deterministic_ms", det), ("full_mc_ms", full), ("fast_mc_ms", fast)):
            times = []
            for i, (x, m) in enumerate(enc):
                sync()
                t0 = time.perf_counter()
                fn(x, m)
                sync()
                if i >= warmup:
                    times.append((time.perf_counter() - t0) * 1000.0)
            out[key] = float(np.median(times))
    model.eval()
    out.update(n_queries=n_queries, warmup=warmup, mc_passes=T, batch_size=1,
               device=_device_name(device), device_type=device.type)
    return out


def _device_name(device) -> str:
    import platform

    import torch
    if device.type == "cuda":
        return f"cuda: {torch.cuda.get_device_name(0)}"
    if device.type == "mps":
        return f"mps ({platform.processor() or platform.machine()})"
    return f"cpu ({platform.processor() or platform.machine()})"
