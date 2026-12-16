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

def _write_table(out_dir: Path, dataset: str, name: str, header: list[str], rows: list[list[str]]):
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{dataset}_{name}"
    md = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    base.with_suffix(".md").write_text("\n".join(md) + "\n")
    with open(base.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return base


class _Src:
    """Cell values for one table: per-seed results, the ensemble json, the latency json."""

    def __init__(self, results, ensemble, latency):
        self.results, self.ensemble, self.latency = results, ensemble or {}, latency or {}

    def seeds(self, path):
        return [_get(r, path) for r in self.results.values()]

    def cell(self, spec):
        kind, path, percent = spec
        if kind == "seeds":
            return fmt_cell(self.seeds(path), percent)
        if kind == "ensemble":
            return fmt_cell([_get(self.ensemble, path)], percent)
        return fmt_cell([_get(self.latency, path)], percent)


def _S(*path, pct=False):
    return ("seeds", path, pct)


def _E(*path, pct=False):
    return ("ensemble", path, pct)


CALIB_ROWS = [("BERT baseline", "bert_baseline"), ("MC-BERT", "mc_bert"),
              ("CAUAC, no temperature", "cauac_no_temp"), ("CAUAC (T_A)", "cauac"),
              ("CAUAC (T_B)", "cauac_temp_B")]
OOD_CAUAC = [("CAUAC", "cauac"), ("CAUAC, paper rule", "cauac_paper_rule"),
             ("CAUAC, head only", "cauac_head_only"), ("CAUAC, MI only", "cauac_mi_only"),
             ("CAUAC + Mahalanobis", "cauac_maha"), ("CAUAC, no OE", "cauac_no_oe")]
ABLATION_ROWS = [("CAUAC", "cauac"), ("paper rule (entropy)", "cauac_paper_rule"),
                 ("head only", "cauac_head_only"), ("MI only", "cauac_mi_only"),
                 ("+ Mahalanobis", "cauac_maha"), ("no OE", "cauac_no_oe"),
                 ("no temperature", "cauac_no_temp"), ("temperature B", "cauac_temp_B"),
                 ("fast MC", "cauac_fast_mc")]


def build_tables(cfg, runs_root, reports_root, latency_path=None) -> list[Path]:
    """Write <reports_root>/tables/<dataset>_<table>.{md,csv}; returns the base paths written."""
    results = load_results(cfg, runs_root)
    if not results:
        raise FileNotFoundError(f"no results/<seed>.json under {runs_root}/{cfg['dataset']}")
    ds = cfg["dataset"]
    if latency_path is None:
        latency_path = Path(reports_root) / f"{ds}_latency.json"
    latency = load_json(latency_path) if Path(latency_path).exists() else None
    src = _Src(results, load_ensemble(cfg, runs_root), latency)
    out_dir = Path(reports_root) / "tables"
    written = []

    def emit(name, header, rows):
        # rows: [label, spec, spec, ...]
        body = [[r[0]] + [src.cell(s) for s in r[1:]] for r in rows]
        written.append(_write_table(out_dir, ds, name, header, body))
        return body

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
                         ("CAUAC (T_B)", "cauac_temp_B"), ("CAUAC + Mahalanobis", "cauac_maha")]])

    emit("simulated_user", ["System", "Success (%)", "Extra turns"],
         [[lab, _S(k, "simulated_user", "success_rate", pct=True),
           _S(k, "simulated_user", "mean_extra_turns")]
          for lab, k in [("Never ask", "never_ask"), ("Answer or defer", "answer_or_defer"),
                         ("CAUAC (answer / clarify / defer)", "cauac")]])

    emit("ablation", ["Variant", "ECE", "AUROC", "Coverage (%)", "Answered acc. (%)", "Success (%)"],
         [[lab, _S(k, "ece"), _S(k, "auroc"), _S(k, "coverage", pct=True),
           _S(k, "answered_acc", pct=True), _S(k, "simulated_user", "success_rate", pct=True)]
          for lab, k in ABLATION_ROWS])

    if latency:
        lat = lambda spec: ("latency", (spec,), False)  # noqa: E731
        emit("latency", ["Mode", "ms / query (batch 1)"],
             [["Deterministic", lat("deterministic_ms")],
              [f"Full MC ({latency.get('mc_passes', '?')} passes)", lat("full_mc_ms")],
              ["Fast MC (head-only dropout)", lat("fast_mc_ms")]])
    return written


# ----------------------------------------------------------------------------- bootstrap

def _arrays(cfg, root, seed):
    p = Path(root) / cfg["dataset"] / "results" / f"{seed}_arrays.npz"
    return dict(np.load(p)) if p.exists() else None


def _succ(decisions, probs, labels):
    return simulate_user(decisions, probs, labels)["success_rate"]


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

    if has("cauac"):
        bases = [b for b in ("mc_bert", "bert_baseline") if has(b)]
        if bases:
            def point(b, fn, ins):
                v = fn(*ins(b))
                return v

            au_in = lambda s: (g(s, "oos_score"), g(s, "labels"))  # noqa: E731
            ec_in = lambda s: (g(s, "probs"), g(s, "labels"))  # noqa: E731
            aus = {b: point(b, _auroc_fn, au_in) for b in bases}
            if all(v is not None for v in aus.values()) and aus:
                best = max(aus, key=aus.get)
                compare("AUROC", "cauac", best, _auroc_fn, au_in("cauac"), au_in(best), True)
            ecs = {b: point(b, ece_fn, ec_in) for b in bases}
            if all(v is not None for v in ecs.values()):
                best = min(ecs, key=ecs.get)
                compare("ECE", "cauac", best, ece_fn, ec_in("cauac"), ec_in(best), False)
        if has("never_ask"):
            su_in = lambda s: (g(s, "decisions"), g(s, "probs"), g(s, "labels"))  # noqa: E731
            compare("Simulated-user success", "cauac", "never_ask", _succ, su_in("cauac"),
                    su_in("never_ask"), True)

    md = [f"Paired bootstrap, {n} resamples, seed {seed} test set. diff = CAUAC minus comparator; "
          "significant if the 95% CI excludes 0.", "",
          "| Metric | System | Comparator | Diff | 95% CI | Significant | Better |",
          "|---|---|---|---|---|---|---|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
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
               device=_device_name(device))
    return out


def _device_name(device) -> str:
    import platform

    import torch
    if device.type == "cuda":
        return f"cuda: {torch.cuda.get_device_name(0)}"
    if device.type == "mps":
        return f"mps ({platform.processor() or platform.machine()})"
    return f"cpu ({platform.processor() or platform.machine()})"
