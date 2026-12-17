import csv
import json

import numpy as np
import pytest
import torch

from cauac import evaluate as E
from cauac import reporting as R
from cauac.data import DatasetBundle, Split
from cauac.decision import ANSWER, CLARIFY, DEFER
from cauac.model import IntentModel
from test_evaluate import SEED, make_all, make_cfg

TINY = "hf-internal-testing/tiny-random-bert"


def _results(tmp_path, dataset="fake_clinc", oos=True, extras=(), seeds=(SEED, 43), head=True):
    cfg = make_cfg(dataset, oos=oos, seeds=seeds)
    cfg["bootstrap_resamples"] = 30
    for s in seeds:
        make_all(tmp_path, cfg, oos=oos, head=head, extras=extras, seed=s)
        E.evaluate_run(cfg, cfg["dataset"], s, root=tmp_path)
    return cfg


def test_fmt_cell():
    assert R.fmt_cell([0.90, 0.92], percent=True) == "91.00 ± 1.41"
    assert R.fmt_cell([0.030, 0.034], percent=False) == "0.032 ± 0.003"
    assert R.fmt_cell([0.91], percent=True) == "91.00"
    assert R.fmt_cell([None, 0.5], percent=False) == "0.500"
    assert R.fmt_cell([None, None], percent=True) == "—"
    assert R.fmt_cell([], percent=True) == "—"


def test_tables_mean_std_format(tmp_path):
    """Two fake seed JSONs with accuracy 0.90 / 0.92 -> '91.00 ± 1.41'."""
    cfg = {"dataset": "fake", "seeds": [42, 43]}
    d = tmp_path / "runs" / "fake" / "results"
    d.mkdir(parents=True)
    for s, acc in ((42, 0.90), (43, 0.92)):
        res = {k: {"accuracy": acc, "ece": 0.03, "brier": 0.1, "nll": 0.2, "auroc": None,
                   "clarification": {}, "simulated_user": {}}
               for k in ("bert_baseline", "mc_bert", "cauac")}
        res["meta"] = {"extras": []}
        (d / f"{s}.json").write_text(json.dumps(res))
    R.build_tables(cfg, tmp_path / "runs", tmp_path / "reports")
    md = (tmp_path / "reports" / "tables" / "fake_accuracy.md").read_text()
    assert "91.00 ± 1.41" in md
    rows = list(csv.reader(open(tmp_path / "reports" / "tables" / "fake_accuracy.csv")))
    assert rows[1] == ["BERT baseline", "91.00 ± 1.41"]
    assert rows[-1] == ["Ensemble", "—"]  # no ensemble.json
    assert not (tmp_path / "reports" / "tables" / "fake_ood.md").exists()  # no OOS at all


def test_all_tables_written_with_extras(tmp_path):
    cfg = _results(tmp_path, extras=("id_oos", "ood_oos"))
    E.evaluate_ensemble({**cfg, "seeds": [SEED, 43]}, cfg["dataset"], root=tmp_path)
    R.save_json({"deterministic_ms": 1.5, "full_mc_ms": 30.0, "fast_mc_ms": 2.5, "mc_passes": 20,
                 "device": "cpu (i386)", "device_type": "cpu"},
                tmp_path / "reports" / "fake_clinc_latency_cpu.json")
    R.save_json({"deterministic_ms": 0.25, "full_mc_ms": 4.0, "fast_mc_ms": 0.5, "mc_passes": 20,
                 "device": "cuda: Tesla T4", "device_type": "cuda"},
                tmp_path / "reports" / "fake_clinc_latency_cuda.json")
    R.build_tables(cfg, tmp_path, tmp_path / "reports")
    t = tmp_path / "reports" / "tables"
    for name in ["accuracy", "calibration", "ood", "clarification", "after_clarification", "simulated_user",
                 "ablation", "latency"]:
        assert (t / f"fake_clinc_{name}.md").exists() and (t / f"fake_clinc_{name}.csv").exists()
    ood = list(csv.reader(open(t / "fake_clinc_ood.csv")))
    assert "id_oos AUROC" in ood[0] and "ood_oos FPR@95" in ood[0]
    labels = [r[0] for r in ood]
    assert "MSP (baseline)" in labels and "Ensemble (MSP)" in labels and "CAUAC (ours)" in labels
    assert "CAUAC, MI + OOD head (initial design)" in labels
    abl = {r[0]: r for r in csv.reader(open(t / "fake_clinc_ablation.csv"))}
    assert abl["Variant"][-2:] == ["Val. success (%)", "Success (%)"]
    for lab in ["CAUAC (ours)", "- Mahalanobis (entropy only)", "- entropy (Mahalanobis only)",
                "- success objective (coverage)", "MI + OOD head, coverage (initial design)"]:
        assert lab in abl and abl[lab][-1] != "—" and abl[lab][-2] != "—", lab
    sim = [r[0] for r in csv.reader(open(t / "fake_clinc_simulated_user.csv"))]
    assert sim[-1] == "CAUAC (ours)"
    ens = next(r for r in ood if r[0] == "Ensemble (MSP)")
    assert "—" not in ens and "±" not in ens[1]
    calib = list(csv.reader(open(t / "fake_clinc_calibration.csv")))
    assert [r[0] for r in calib[1:]][-1] == "Ensemble" and "±" in calib[1][1]
    assert "±" in (t / "fake_clinc_accuracy.md").read_text()
    lat = list(csv.reader(open(t / "fake_clinc_latency.csv")))
    assert lat[0][0] == "Device" and len(lat) == 3  # one row per device
    by = {r[0]: r for r in lat[1:]}
    assert by["cpu (i386)"][1] == "1.500" and by["cuda: Tesla T4"][1] == "0.250"
    assert by["cuda: Tesla T4"][2] == "4.000" and "20" in lat[0][2]


def test_sst2_like_skips_ood_table(tmp_path):
    cfg = _results(tmp_path, "fake_sst2", oos=False, head=False, seeds=(SEED,))
    R.build_tables(cfg, tmp_path, tmp_path / "reports")
    t = tmp_path / "reports" / "tables"
    assert (t / "fake_sst2_ablation.md").exists()
    assert not (t / "fake_sst2_ood.md").exists()
    assert "—" in (t / "fake_sst2_ablation.md").read_text()  # head-only skipped -> dash


def test_bootstrap_written(tmp_path):
    cfg = _results(tmp_path, seeds=(SEED,))
    p = R.build_bootstrap(cfg, tmp_path, tmp_path / "reports")
    text = p.read_text()
    assert p.name == "fake_clinc_bootstrap.md"
    for m in ("AUROC", "ECE", "Simulated-user success"):
        assert m in text
    assert "never_ask" in text and "answer_or_defer" in text and "95% CI" in text
    assert "chosen on the validation set" in text
    auroc_row = next(l for l in text.splitlines() if l.startswith("| AUROC"))
    assert any(f"| {b} |" in auroc_row for b in ("msp", "energy", "maha", "mc_entropy"))


def _bootstrap_rows(text):
    return {tuple(c.strip() for c in l.strip("|").split("|"))[0]: [c.strip() for c in l.strip("|").split("|")]
            for l in text.splitlines() if l.startswith("| ") and not l.startswith("| Metric")}


def test_bootstrap_comparator_chosen_on_validation(tmp_path):
    cfg = _results(tmp_path, seeds=(SEED,))
    p = tmp_path / cfg["dataset"] / "results" / f"{SEED}_arrays.npz"
    arr = dict(np.load(p))
    is_oos_v = arr["oodb__val_labels"] == -1
    is_oos_t = arr["oodb__labels"] == -1
    rng = np.random.default_rng(0)
    for b in ("msp", "energy", "maha", "mc_entropy"):  # all baselines: chance on val
        arr[f"oodb_{b}__val_oos_score"] = rng.random(len(is_oos_v))
    # energy: perfect on validation but worst on test -> must still be the comparator
    arr["oodb_energy__val_oos_score"] = is_oos_v.astype(float)
    arr["oodb_energy__oos_score"] = (~is_oos_t).astype(float)
    # ECE comparator from validation ECE too: make mc_bert look best on val
    arr["bert_baseline__val_ece"] = np.float64(0.5)
    arr["mc_bert__val_ece"] = np.float64(0.01)
    np.savez(p, **arr)
    text = R.build_bootstrap(cfg, tmp_path, tmp_path / "reports").read_text()
    rows = _bootstrap_rows(text)
    assert rows["AUROC"][2] == "energy"
    assert rows["AUROC"][5] == "yes" and rows["AUROC"][6] == "CAUAC"
    assert rows["ECE"][2] == "mc_bert"


def _fake_results(d, seeds_feasible, with_no_oe=(42,), t_bound=False):
    """Hand-written results JSONs. seeds_feasible: {seed: cauac search feasible?}."""
    d.mkdir(parents=True, exist_ok=True)
    for i, (s, feas) in enumerate(seeds_feasible.items()):
        def sys_entry(thr, feasible, T):
            return {"accuracy": 0.9, "ece": 0.03, "brier": 0.1, "nll": 0.2, "auroc": 0.9,
                    "aurc": 0.05 + 0.01 * i, "coverage": 0.8, "answered_acc": 0.97,
                    "clarification": {}, "simulated_user": {"success_rate": 0.9,
                                                            "mean_extra_turns": 0.1},
                    "thresholds": thr, "temperature": T,
                    "search": None if thr is None else {"thresholds": thr, "feasible": feasible}}
        res = {k: sys_entry(None, None, None) for k in ("bert_baseline", "mc_bert", "never_ask")}
        res["cauac"] = sys_entry({"mi": 0.1 + 0.1 * i, "head": 0.5, "conf": 0.6}, feas, 1.2)
        res["answer_or_defer"] = sys_entry({"mi": 0.1, "head": 0.5, "conf": 0.0}, True, 1.2)
        res["cauac_maha_only"] = sys_entry({"maha": 30.0, "conf": 0.6}, True, 1.2)
        if s in with_no_oe:
            res["cauac_no_oe"] = sys_entry({"mi": 0.2, "head": 0.4, "conf": 0.5}, True, 1.4)
        else:
            res["cauac_no_oe"] = {"skipped": "run 'cauac_no_oe' or its val/test cache missing"}
        res["temperature"] = {"T_A": 1.2 + 0.2 * i, "T_B": 1.1}
        res["temperature_at_bound"] = {"T_A": t_bound, "T_B": False}
        res["meta"] = {"extras": []}
        (d / f"{s}.json").write_text(json.dumps(res))


def test_thresholds_table_and_flags(tmp_path):
    cfg = {"dataset": "fake", "seeds": [42, 43]}
    _fake_results(tmp_path / "runs" / "fake" / "results", {42: True, 43: False}, t_bound=True)
    R.build_tables(cfg, tmp_path / "runs", tmp_path / "reports")
    t = tmp_path / "reports" / "tables"
    rows = list(csv.reader(open(t / "fake_thresholds.csv")))
    h = rows[0]
    for c in ("τ_conf", "τ_MI", "τ_head", "τ_maha", "T", "Feasible (seeds)"):
        assert c in h, c
    by = {r[0]: dict(zip(h, r)) for r in rows[1:]}
    assert by["CAUAC (ours)"]["τ_MI"] == "0.150 ± 0.071"
    assert by["CAUAC (ours)"]["τ_conf"] == "0.600 ± 0.000"
    assert by["CAUAC (ours)"]["Feasible (seeds)"] == "1/2"
    maha = by["- entropy (Mahalanobis only)"]
    assert maha["τ_maha"] == "30.000 ± 0.000" and maha["τ_entropy"] == "—"
    assert by["Answer or defer"]["Feasible (seeds)"] == "2/2"
    no_oe_t = by["- outlier exposure"]
    assert no_oe_t["Feasible (seeds)"] == "1/1" and no_oe_t["T"] == "1.400 (n=1)"
    assert by["T_A"]["T"] == "1.300 ± 0.141" and by["T_B"]["T"] == "1.100 ± 0.000"
    md = (t / "fake_thresholds.md").read_text()
    assert "T_A" in md and "bound" in md  # at-bound note
    # infeasible flags + footnote in ablation and simulated-user tables
    for name in ("ablation", "simulated_user"):
        md = (t / f"fake_{name}.md").read_text()
        assert "| CAUAC (ours) † |" in md
        assert "| Answer or defer |" in md or name == "ablation"
        assert "† threshold search infeasible" in md and "1/2" in md, name
    abl = list(csv.reader(open(t / "fake_ablation.csv")))
    assert "AURC" in abl[0]
    cauac = next(r for r in abl if r[0].startswith("CAUAC"))
    assert cauac[abl[0].index("AURC")] == "0.055 ± 0.007"
    no_oe = next(r for r in abl if r[0] == "- outlier exposure")
    assert no_oe[abl[0].index("ECE")] == "0.030 (n=1)"  # partial seeds are marked
    assert "over 2 seeds (42, 43)" in (t / "fake_accuracy.md").read_text()


def test_bootstrap_no_oos_lists_only_present_comparators(tmp_path):
    cfg = _results(tmp_path, "fake_sst2", oos=False, head=False, seeds=(SEED,))
    text = R.build_bootstrap(cfg, tmp_path, tmp_path / "reports").read_text()
    assert "answer_or_defer" not in text and "| AUROC" not in text
    assert "never_ask" in text and "validation set" in text


def test_figures_written(tmp_path):
    cfg = _results(tmp_path, seeds=(SEED,))
    paths = R.build_figures(cfg, tmp_path, tmp_path / "reports")
    fig = tmp_path / "reports" / "figures"
    for name in ["reliability", "hist_mutual_information", "hist_total_entropy", "risk_coverage"]:
        for ext in ("pdf", "png"):
            f = fig / f"fake_clinc_{name}.{ext}"
            assert f.exists() and f.stat().st_size > 0, f
    assert len(paths) == 8


def test_figures_skip_oos_histograms(tmp_path):
    cfg = _results(tmp_path, "fake_sst2", oos=False, head=False, seeds=(SEED,))
    R.build_figures(cfg, tmp_path, tmp_path / "reports")
    fig = tmp_path / "reports" / "figures"
    assert (fig / "fake_sst2_reliability.png").exists()
    assert (fig / "fake_sst2_risk_coverage.pdf").exists()
    assert not list(fig.glob("*hist*"))


def test_examples_md():
    names = ["card_lost", "pin_change", "top_up"]
    texts = [f"q{i}" for i in range(12)]
    probs = np.tile([0.6, 0.3, 0.1], (12, 1))
    decisions = np.array([ANSWER] * 6 + [CLARIFY] * 4 + [DEFER] * 2)
    labels = np.array([0] * 10 + [-1, -1])
    md = R.build_examples_md(texts, names, decisions, probs, labels, n_per_type=5)
    assert md.count("**Query:**") == 5 + 4 + 2
    assert "Did you mean 'card lost' or 'pin change'?" in md
    assert "I'm not sure I understand. Could you rephrase?" in md
    assert "Response: card lost" in md and "True intent: OOS" in md
    assert md == R.build_examples_md(texts, names, decisions, probs, labels, n_per_type=5)


def test_test_view_texts_alignment():
    sp = lambda t, y: Split(t, np.array(y))  # noqa: E731
    b = DatasetBundle("x", ["a"], sp([], []), sp([], []), sp(["t1", "t2"], [0, -1]),
                      {"e1": sp(["i1", "o1"], [0, -1]), "e2": sp(["o2"], [-1])})
    assert R.test_view_texts(b, ["e1", "e2"]) == ["t1", "t2", "o1", "o2"]


def test_measure_latency_tiny():
    from transformers import AutoTokenizer
    torch.manual_seed(0)
    model = IntentModel(TINY, 4, 0.1, True)
    tok = AutoTokenizer.from_pretrained(TINY)
    cfg = {"mc_passes": 3, "max_length": 16}
    out = R.measure_latency(model, tok, ["hello there", "card lost"], cfg, n_queries=5, warmup=2)
    for k in ("deterministic_ms", "full_mc_ms", "fast_mc_ms"):
        assert out[k] > 0
    assert out["full_mc_ms"] > out["deterministic_ms"]
    assert out["device"] and out["n_queries"] == 5 and out["mc_passes"] == 3
    assert out["device_type"] == "cpu"  # test env has no GPU


def test_latency_filename_has_device_tag():
    assert R.latency_filename("clinc_plus", "cuda") == "clinc_plus_latency_cuda.json"
    assert R.latency_filename("sst2", torch.device("cpu")) == "sst2_latency_cpu.json"
    assert R.latency_filename("x", torch.device("mps")) == "x_latency_mps.json"


def test_after_clarification_table(tmp_path):
    cfg = {"dataset": "fake", "seeds": [42]}
    d = tmp_path / "runs" / "fake" / "results"
    d.mkdir(parents=True)
    after = {"acc_all": 0.8147, "acc_handled": 0.9614, "handled_rate": 0.8473}
    res = {k: {"accuracy": 0.873, "after_clarification": after} for k in ("cauac", "never_ask")}
    res["meta"] = {"extras": []}
    (d / "42.json").write_text(json.dumps(res))
    R.build_tables(cfg, tmp_path / "runs", tmp_path / "reports")
    rows = list(csv.reader(open(tmp_path / "reports" / "tables" / "fake_after_clarification.csv")))
    assert rows[0] == ["System", "Top-1 acc. (%)", "Acc. after clarification, all in-scope (%)",
                       "Acc. after clarification, handled (%)", "Handled (%)"]
    cauac = next(r for r in rows if r[0] == "CAUAC (ours)")
    assert cauac[1:] == ["87.30", "81.47", "96.14", "84.73"]
    assert next(r for r in rows if r[0] == "BERT baseline")[1:] == ["—"] * 4
