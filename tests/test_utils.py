from pathlib import Path

import torch

from cauac.config import load_config
from cauac.utils import load_json, run_dir, save_json, set_seed

ROOT = Path(__file__).resolve().parents[1]
CLINC = str(ROOT / "configs" / "clinc_plus.yaml")


def test_set_seed_reproducible():
    set_seed(42)
    a = torch.rand(3)
    set_seed(42)
    b = torch.rand(3)
    assert torch.equal(a, b)


def test_load_config_debug_merge():
    cfg = load_config(CLINC, {"debug": True})
    assert cfg["epochs"] == 1
    assert cfg["max_length"] == 64
    assert cfg["debug"] is True
    assert cfg["train_subset"] == 300 and cfg["eval_subset"] == 200
    assert cfg["model_name_or_path"].endswith("tiny-random-bert")


def test_load_config_plain_and_overrides():
    cfg = load_config(CLINC)
    assert cfg["epochs"] == 5 and cfg["debug"] is False
    cfg = load_config(CLINC, {"debug": True, "epochs": 2})
    assert cfg["epochs"] == 2 and cfg["mc_passes"] == 2


def test_sst2_has_no_oos_target():
    cfg = load_config(str(ROOT / "configs" / "sst2.yaml"))
    assert cfg["target_oos_recall"] is None and cfg["epochs"] == 3


def test_run_dir_layout(tmp_path):
    cfg = load_config(CLINC)
    p = run_dir(cfg, "cauac", 42, root=tmp_path / "runs")
    assert p.parts[-4:] == ("runs", "clinc_plus", "cauac", "42")
    assert str(run_dir(cfg, "cauac", 42)).endswith("runs/clinc_plus/cauac/42")


def test_json_roundtrip(tmp_path):
    p = tmp_path / "a" / "b.json"
    save_json({"x": [1, 2], "y": None}, p)
    assert load_json(p) == {"x": [1, 2], "y": None}


def test_debug_config_isolated_roots():
    dbg = load_config(CLINC, {"debug": True})
    assert dbg["runs_root"] == "runs_debug" and dbg["reports_root"] == "reports_debug"
    real = load_config(CLINC)
    assert real["runs_root"] == "runs" and real["reports_root"] == "reports"


def test_config_may_set_own_roots_but_debug_still_isolated():
    small = str(ROOT / "configs" / "clinc_plus_small.yaml")
    cfg = load_config(small)
    assert cfg["runs_root"] == "runs_small" and cfg["reports_root"] == "reports_small"
    assert cfg["dataset"] == "clinc_plus"
    dbg = load_config(small, {"debug": True})
    assert dbg["runs_root"] == "runs_debug" and dbg["reports_root"] == "reports_debug"


def test_atomic_write_failure_leaves_no_target(tmp_path):
    import pytest
    from cauac.utils import atomic_write
    target = tmp_path / "x.bin"
    with pytest.raises(RuntimeError):
        with atomic_write(target) as f:
            f.write(b"partial")
            raise RuntimeError("boom")
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []  # temp file cleaned up too
    with atomic_write(target) as f:
        f.write(b"ok")
    assert target.read_bytes() == b"ok" and list(tmp_path.iterdir()) == [target]


def test_atomic_write_keeps_previous_on_failure(tmp_path):
    import pytest
    from cauac.utils import atomic_write
    target = tmp_path / "x.json"
    save_json({"a": 1}, target)
    with pytest.raises(TypeError):
        save_json({"a": object()}, target)  # not serializable -> fails mid-write
    assert load_json(target) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]
