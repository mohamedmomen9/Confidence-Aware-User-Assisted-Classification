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
                 "device": "cpu"}, tmp_path / "reports" / "fake_clinc_latency.json")
    R.build_tables(cfg, tmp_path, tmp_path / "reports")
    t = tmp_path / "reports" / "tables"
    for name in ["accuracy", "calibration", "ood", "clarification", "simulated_user",
                 "ablation", "latency"]:
        assert (t / f"fake_clinc_{name}.md").exists() and (t / f"fake_clinc_{name}.csv").exists()
    ood = list(csv.reader(open(t / "fake_clinc_ood.csv")))
    assert "id_oos AUROC" in ood[0] and "ood_oos FPR@95" in ood[0]
    labels = [r[0] for r in ood]
    assert "MSP (baseline)" in labels and "Ensemble (MSP)" in labels and "CAUAC" in labels
    ens = next(r for r in ood if r[0] == "Ensemble (MSP)")
    assert "—" not in ens and "±" not in ens[1]
    calib = list(csv.reader(open(t / "fake_clinc_calibration.csv")))
    assert [r[0] for r in calib[1:]][-1] == "Ensemble" and "±" in calib[1][1]
    assert "±" in (t / "fake_clinc_accuracy.md").read_text()
    assert "1.500" in (t / "fake_clinc_latency.md").read_text()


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
    assert "never_ask" in text and "95% CI" in text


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
