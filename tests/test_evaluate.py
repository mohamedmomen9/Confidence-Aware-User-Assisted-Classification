import json
import zlib

import numpy as np
import pytest

from cauac import evaluate as E
from cauac.decision import ANSWER, DEFER
from cauac.metrics import auroc
from cauac.scores import mc_probs, mutual_information
from cauac.utils import run_dir

K, T, D = 4, 3, 8
SEED = 42

SYSTEMS = ["bert_baseline", "mc_bert", "cauac", "cauac_paper_rule", "cauac_head_only",
           "cauac_mi_only", "cauac_no_oe", "cauac_no_temp", "cauac_temp_B",
           "cauac_fast_mc", "answer_or_defer", "never_ask", "cauac_entropy_only",
           "cauac_maha_only", "cauac_coverage", "cauac_mi_head", "cauac_mi_head_success"]


def make_cfg(dataset="fake_clinc", oos=True, seeds=(SEED,)):
    return {"dataset": dataset, "seeds": list(seeds), "grid_quantiles": 10,
            "target_answered_acc": 0.9, "target_oos_recall": 0.8 if oos else None,
            "temperature_range": [0.5, 5.0], "ece_bins": 15}


def _split(rng, n_ind, n_oos, head=True, name=""):
    # labels depend on the split only, so all runs/seeds share the same test labels
    lab_rng = np.random.default_rng(zlib.crc32(name.encode()))
    labels = np.concatenate([lab_rng.integers(0, K, n_ind), np.full(n_oos, -1)])
    n = len(labels)
    centers = np.eye(K, D) * 4.0
    det = rng.normal(size=(n, K)) * 0.8
    feats = rng.normal(size=(n, D))
    ind = labels >= 0
    det[ind, labels[ind]] += 3.0
    feats[ind] += centers[labels[ind]]
    feats[~ind] += 6.0
    mc = det[:, None, :] + rng.normal(size=(n, T, K)) * np.where(ind, 0.3, 1.5)[:, None, None]
    ood = np.where(ind, -3.0, 2.0) + rng.normal(size=n)
    mc_ood = ood[:, None] + rng.normal(size=(n, T)) * 0.5
    if not head:
        ood = np.full(n, np.nan)
        mc_ood = np.full((n, T), np.nan)
    return dict(labels=labels, det_logits=det.astype(np.float32), det_ood=ood.astype(np.float32),
                mc_logits=mc.astype(np.float32), mc_ood=mc_ood.astype(np.float32),
                features=feats.astype(np.float32))


def make_run(root, cfg, variant, seed=SEED, oos=True, head=True, extras=(), fast=False):
    rng = np.random.default_rng(zlib.crc32(f"{variant}/{seed}".encode()))
    d = run_dir(cfg, variant, seed, root=root)
    d.mkdir(parents=True, exist_ok=True)
    n_oos = 20 if oos else 0
    test_oos = 0 if extras else n_oos
    splits = {"val": _split(rng, 120, n_oos, head, "val"),
              "test": _split(rng, 120, test_oos, head, "test")}
    for e in extras:
        splits[e] = _split(rng, 0, 25, head, e)
    for name, s in splits.items():
        np.savez(d / f"outputs_{name}.npz", **s)
        if fast:
            np.savez(d / f"outputs_{name}_fast.npz", **s)
    tr = _split(rng, 200, 0, head, "train")
    np.savez(d / "features_train.npz", features=tr["features"], labels=tr["labels"])
    return d


def make_all(root, cfg, oos=True, head=True, extras=(), seed=SEED):
    make_run(root, cfg, "baseline", seed, oos=oos, head=False, extras=extras)
    make_run(root, cfg, "cauac", seed, oos=oos, head=head, extras=extras, fast=True)
    make_run(root, cfg, "cauac_no_oe", seed, oos=oos, head=head, extras=extras)


def test_evaluate_run_all_systems_present(tmp_path):
    cfg = make_cfg()
    make_all(tmp_path, cfg)
    res = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    fields = ["accuracy", "ece", "brier", "nll", "auroc", "fpr95", "clarification",
              "simulated_user", "aurc", "coverage", "answered_acc", "oos_recall",
              "thresholds", "search", "temperature"]
    for s in SYSTEMS:
        assert s in res and "skipped" not in res[s], s
        for f in fields:
            assert f in res[s], (s, f)
        assert res[s]["auroc"] is not None
    assert res["cauac"]["auroc"] > 0.8
    # main CAUAC: entropy + Mahalanobis deferral, success objective
    assert set(res["cauac"]["thresholds"]) == {"entropy", "maha", "conf"}
    assert res["cauac"]["search"]["objective"] == "success"
    assert set(res["cauac_maha_only"]["thresholds"]) == {"maha", "conf"}
    assert set(res["cauac_mi_head"]["thresholds"]) == {"mi", "head", "conf"}
    assert res["cauac_mi_head"]["search"]["objective"] == "coverage"
    assert set(res["cauac_entropy_only"]["thresholds"]) == {"entropy", "conf"}
    assert set(res["cauac_coverage"]["thresholds"]) == {"entropy", "maha", "conf"}
    assert res["cauac_coverage"]["search"]["objective"] == "coverage"
    for s in ["cauac_no_temp", "cauac_temp_B", "cauac_no_oe", "cauac_fast_mc", "answer_or_defer"]:
        assert set(res[s]["thresholds"]) == {"entropy", "maha", "conf"}, s
        assert res[s]["search"]["objective"] == "success", s
    # same constraints, success objective: val success can only go up
    assert res["cauac"]["search"]["val_success"] >= res["cauac_coverage"]["search"]["val_success"] - 1e-12
    assert "feasible" not in res["cauac"] and isinstance(res["cauac"]["search"]["feasible"], bool)
    assert res["meta"]["has_oos"] is True
    assert res["answer_or_defer"]["thresholds"]["conf"] == 0.0
    assert res["answer_or_defer"]["clarification"]["clarified_rate"] == 0.0
    for s in ["bert_baseline", "mc_bert", "never_ask"]:
        assert res[s]["coverage"] == 1.0 and res[s]["thresholds"] is None
        assert res[s]["search"] is None
    assert res["cauac_no_temp"]["temperature"] == 1.0
    assert res["cauac"]["temperature"] == res["temperature"]["T_A"]
    assert res["cauac_temp_B"]["temperature"] == res["temperature"]["T_B"]
    for m in ["msp", "energy", "maha", "mc_entropy"]:
        assert res["ood_baselines"][m]["auroc"] is not None
        assert res["ood_baselines"][m]["fpr95"] is not None
    out = tmp_path / cfg["dataset"] / "results"
    assert json.loads((out / f"{SEED}.json").read_text())["cauac"]["accuracy"] == res["cauac"]["accuracy"]
    arr = np.load(out / f"{SEED}_arrays.npz")
    for s in SYSTEMS:
        for k in ["probs", "labels", "decisions", "oos_score"]:
            assert f"{s}__{k}" in arr.files
    assert (arr["never_ask__decisions"] == ANSWER).all()


def test_no_test_leakage(tmp_path):
    cfg = make_cfg()
    make_all(tmp_path, cfg)
    a = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    rng = np.random.default_rng(1)
    for v in ["baseline", "cauac", "cauac_no_oe"]:
        for suf in ["", "_fast"]:
            p = run_dir(cfg, v, SEED, root=tmp_path) / f"outputs_test{suf}.npz"
            if not p.exists():
                continue
            z = dict(np.load(p))
            z["labels"] = rng.permutation(z["labels"])
            np.savez(p, **z)
    b = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    assert a["temperature"] == b["temperature"]
    for s in SYSTEMS:
        assert a[s]["thresholds"] == b[s]["thresholds"], s
        assert a[s]["search"] == b[s]["search"], s
        assert a[s]["temperature"] == b[s]["temperature"], s
    assert a["cauac"]["accuracy"] != b["cauac"]["accuracy"]  # the perturbation did take effect


NO_DEFER_SKIPPED = ["answer_or_defer", "cauac_head_only", "cauac_mi_only", "cauac_paper_rule",
                    "cauac_entropy_only", "cauac_maha_only", "cauac_coverage", "cauac_mi_head",
                    "cauac_mi_head_success"]


def test_sst2_like_no_oos(tmp_path):
    cfg = make_cfg("fake_sst2", oos=False)
    make_all(tmp_path, cfg, oos=False, head=False)
    res = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    for s in NO_DEFER_SKIPPED:
        assert res[s] == {"skipped": "no OOS data"}, s
    arr = np.load(tmp_path / cfg["dataset"] / "results" / f"{SEED}_arrays.npz")
    for s in SYSTEMS:
        if s in NO_DEFER_SKIPPED:
            assert f"{s}__decisions" not in arr.files
            continue
        r = res[s]
        assert "skipped" not in r, s
        assert r["auroc"] is None and r["fpr95"] is None and r["oos_recall"] is None
        assert r["accuracy"] is not None
        assert (arr[f"{s}__decisions"] != DEFER).all(), s
    for s in ["cauac", "cauac_no_temp", "cauac_temp_B", "cauac_fast_mc", "cauac_no_oe"]:
        assert set(res[s]["thresholds"]) == {"conf"}, s
        assert res[s]["search"]["oos_recall"] is None
    assert res["meta"]["has_oos"] is False
    for m in res["ood_baselines"].values():
        assert m["auroc"] is None and m["fpr95"] is None
    json.dumps(res)  # serializable as-is (no NaN-only surprises)


def test_no_oos_target_none_disables_deferral(tmp_path):
    """Val has OOS rows but target_oos_recall is None -> same no-deferral mode."""
    cfg = make_cfg("fake_clinc_notarget")
    cfg["target_oos_recall"] = None
    make_all(tmp_path, cfg)
    res = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    assert set(res["cauac"]["thresholds"]) == {"conf"}
    assert res["answer_or_defer"] == {"skipped": "no OOS data"}


def test_sst2_missing_no_oe_skipped(tmp_path):
    cfg = make_cfg("fake_sst2b", oos=False)
    make_run(tmp_path, cfg, "baseline", oos=False, head=False)
    make_run(tmp_path, cfg, "cauac", oos=False, head=False, fast=True)
    res = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    assert res["cauac_no_oe"]["skipped"].startswith("no OOS data") and "skipped" not in res["cauac"]


def test_banking_like_per_extra(tmp_path):
    cfg = make_cfg("fake_banking")
    make_all(tmp_path, cfg, extras=("id_oos", "ood_oos"))
    res = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    for s in ["cauac", "bert_baseline", "never_ask"]:
        pe = res[s]["per_extra"]
        assert set(pe) == {"id_oos", "ood_oos"}
        for v in pe.values():
            assert v["auroc"] is not None and "success_rate" in v["simulated_user"]
        assert res[s]["auroc"] is not None
    arr = np.load(tmp_path / cfg["dataset"] / "results" / f"{SEED}_arrays.npz")
    assert (arr["cauac__labels"] == -1).sum() == 50  # all extra OOS rows in the main view


def test_missing_fast_and_runs_skipped(tmp_path):
    cfg = make_cfg()
    make_run(tmp_path, cfg, "cauac")  # no fast, no baseline, no no_oe
    res = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    for s in ["cauac_fast_mc", "bert_baseline", "mc_bert", "cauac_no_oe"]:
        assert "skipped" in res[s], s
    assert "skipped" in res["ood_baselines"]
    assert "skipped" not in res["cauac"]


def test_single_signal_percentile_keeps_auroc(tmp_path):
    cfg = make_cfg()
    make_all(tmp_path, cfg)
    res = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    z = np.load(run_dir(cfg, "cauac", SEED, root=tmp_path) / "outputs_test.npz")
    mi = mutual_information(mc_probs(z["mc_logits"], res["temperature"]["T_A"]))
    raw = auroc(mi, z["labels"] == -1)
    assert res["cauac_mi_only"]["auroc"] == pytest.approx(raw, abs=0.02)


def test_percentile_combination():
    val = {"a": np.array([1.0, 2.0, 3.0, 4.0]), "b": np.array([10.0, 20.0, 30.0, 40.0])}
    test = {"a": np.array([0.0, 2.5, 5.0]), "b": np.array([45.0, 10.0, 0.0])}
    np.testing.assert_allclose(E.percentile_score(val, test), [1.0, 0.5, 1.0])


def test_ensemble(tmp_path):
    cfg = make_cfg(seeds=(42, 43, 44))
    for s in (42, 43):
        make_run(tmp_path, cfg, "baseline", s)
    res = E.evaluate_ensemble(cfg, cfg["dataset"], root=tmp_path)
    assert res["seeds_used"] == [42, 43]
    for k in ["accuracy", "ece", "brier", "nll", "auroc_msp", "fpr95_msp",
              "auroc_entropy", "fpr95_entropy"]:
        assert res[k] is not None, k
    assert (tmp_path / cfg["dataset"] / "results" / "ensemble.json").exists()
    cfg1 = make_cfg("other", seeds=(42,))
    make_run(tmp_path, cfg1, "baseline", 42)
    assert "skipped" in E.evaluate_ensemble(cfg1, "other", root=tmp_path)


def test_meta_records_search_settings(tmp_path):
    cfg = make_cfg()
    make_all(tmp_path, cfg)
    meta = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)["meta"]
    assert meta["target_answered_acc"] == 0.9 and meta["target_oos_recall"] == 0.8
    assert meta["grid_quantiles"] == 10


def test_temperature_at_bound_helper():
    cfg = {"temperature_range": [0.5, 5.0]}
    assert E.temperature_at_bound(cfg, 0.5) and E.temperature_at_bound(cfg, 0.504)
    assert E.temperature_at_bound(cfg, 4.96) and E.temperature_at_bound(cfg, 5.0)
    assert not E.temperature_at_bound(cfg, 0.51) and not E.temperature_at_bound(cfg, 1.3)
    assert not E.temperature_at_bound(cfg, 4.94)


def test_temperature_at_bound_flag(tmp_path, caplog):
    # the synthetic logits are under-confident: the NLL optimum is far below 0.5, so every
    # option-A/B fit is pinned at the lower bound of the default range
    cfg = make_cfg()
    make_all(tmp_path, cfg)
    with caplog.at_level("WARNING", logger="cauac.evaluate"):
        res = E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    assert set(res["temperature_at_bound"]) == set(res["temperature"])
    for k in ("T_A", "T_B"):
        assert res["temperature"][k] == pytest.approx(0.5, abs=0.005)
        assert res["temperature_at_bound"][k] is True
    assert any("T_A" in r.getMessage() and "bound" in r.getMessage() for r in caplog.records)
    caplog.clear()
    cfg2 = {**cfg, "temperature_range": [0.01, 5.0]}  # optimum now interior for the no-OE run
    with caplog.at_level("WARNING", logger="cauac.evaluate"):
        res2 = E.evaluate_run(cfg2, cfg["dataset"], SEED, root=tmp_path)
    assert res2["temperature_at_bound"]["T_A_no_oe"] is False
    assert not any("T_A_no_oe" in r.getMessage() for r in caplog.records)


def test_ood_baseline_arrays_saved(tmp_path):
    cfg = make_cfg()
    make_all(tmp_path, cfg)
    E.evaluate_run(cfg, cfg["dataset"], SEED, root=tmp_path)
    arr = np.load(tmp_path / cfg["dataset"] / "results" / f"{SEED}_arrays.npz")
    for m in ["msp", "energy", "maha", "mc_entropy"]:
        assert arr[f"oodb_{m}__oos_score"].shape == arr["oodb__labels"].shape
        assert arr[f"oodb_{m}__val_oos_score"].shape == arr["oodb__val_labels"].shape
    np.testing.assert_array_equal(arr["oodb__labels"], arr["cauac__labels"])
    assert (arr["oodb__val_labels"] == -1).any()
    res = json.loads((tmp_path / cfg["dataset"] / "results" / f"{SEED}.json").read_text())
    assert auroc(arr["oodb_energy__oos_score"], arr["oodb__labels"] == -1) == pytest.approx(
        res["ood_baselines"]["energy"]["auroc"])
    for s in ["bert_baseline", "mc_bert"]:
        assert 0.0 <= float(arr[f"{s}__val_ece"]) <= 1.0
