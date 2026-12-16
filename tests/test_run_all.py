"""run_all.sh orchestration, with a stub interpreter: `-c` snippets go to the real Python,
the pipeline scripts only log their arguments and create the files they would create."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_all.sh"
DS = "fake_runall"

STUB = r'''#!/usr/bin/env bash
if [[ "$1" == "-c" ]]; then exec "{real}" "$@"; fi
echo "$*" >> "{log}"
script="$1"; shift
variant=""; seed=""; fast=""
while [[ $# -gt 0 ]]; do
  case "$1" in --variant) variant="$2"; shift;; --seed) seed="$2"; shift;; --fast) fast=1;; esac
  shift
done
d="runs_debug/{ds}/$variant/$seed"
case "$script" in
  scripts/train.py) mkdir -p "$d"; echo x > "$d/best.pt"; echo '[{{"epoch": 1}}]' > "$d/train_log.json";;
  scripts/predict.py)
    if [[ -n "$fast" ]]; then touch "$d/outputs_val_fast.npz" "$d/outputs_test_fast.npz"
    else touch "$d/outputs_val.npz" "$d/outputs_test.npz" "$d/features_train.npz"; fi;;
esac
exit 0
'''


@pytest.fixture
def env(tmp_path, request):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "debug.yaml").write_text("epochs: 1\n")
    target = getattr(request, "param", "0.9")
    (cfg_dir / f"{DS}.yaml").write_text(
        f"dataset: {DS}\nepochs: 1\nseeds: [42, 43, 44]\ntarget_oos_recall: {target}\n")
    log = tmp_path / "calls.log"
    stub = tmp_path / "py"
    stub.write_text(STUB.format(real=sys.executable, log=log, ds=DS))
    stub.chmod(0o755)
    runs = ROOT / "runs_debug" / DS
    shutil.rmtree(runs, ignore_errors=True)
    yield {"cfg": cfg_dir / f"{DS}.yaml", "log": log, "stub": stub, "runs": runs, "tmp": tmp_path}
    shutil.rmtree(runs, ignore_errors=True)
    for p in (ROOT / "reports_debug").glob(f"{DS}*"):
        p.unlink()


def _run(env, *args, cwd=None):
    e = {**os.environ, "PYTHON": str(env["stub"])}
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=cwd or env["tmp"], env=e,
                          capture_output=True, text=True)


def _calls(env, script):
    if not env["log"].exists():
        return []
    return [l for l in env["log"].read_text().splitlines() if l.startswith(script)]


def test_rejects_unknown_arguments(env):
    for args in (["--bogus"], [str(env["cfg"]), "--debgu"], [str(env["cfg"]), "x.yaml"], []):
        r = _run(env, *args)
        assert r.returncode == 2, (args, r.stdout, r.stderr)
        assert "usage" in r.stderr
    assert not _calls(env, "scripts/")


def test_marker_and_checkpoint_deletion_and_skip(env):
    # relative config path, resolved before the script cd's to the repo root
    rel = os.path.relpath(env["cfg"], env["tmp"])
    r = _run(env, rel, "--debug")
    assert r.returncode == 0, r.stdout + r.stderr
    runs = env["runs"]
    for v in ("baseline", "cauac", "cauac_no_oe"):
        for s in ("42", "43"):  # debug: first 2 seeds
            d = runs / v / s
            assert (d / "predicted.done").exists(), d
            assert (d / "best.pt").exists() == (v == "cauac" and s == "42"), d
    assert not (runs / "baseline" / "44").exists()
    assert len(_calls(env, "scripts/train.py")) == 6
    assert len(_calls(env, "scripts/predict.py")) == 8  # 6 normal + 2 fast
    env["log"].unlink()
    r = _run(env, str(env["cfg"]), "--debug")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not _calls(env, "scripts/train.py") and not _calls(env, "scripts/predict.py")
    assert _calls(env, "scripts/evaluate.py") and _calls(env, "scripts/latency.py")
    order = [l.split()[0] for l in env["log"].read_text().splitlines()]
    assert order.index("scripts/latency.py") < order.index("scripts/make_tables.py")


def test_unfinished_run_without_marker_is_retrained(env):
    d = env["runs"] / "baseline" / "42"
    d.mkdir(parents=True)
    (d / "train_log.json").write_text("[]")  # no best.pt, no marker
    r = _run(env, str(env["cfg"]), "--debug")
    assert r.returncode == 0, r.stdout + r.stderr
    assert any("--variant baseline --seed 42" in c for c in _calls(env, "scripts/train.py"))


@pytest.mark.parametrize("env", ["null"], indirect=True)
def test_no_oos_dataset_skips_no_oe(env):
    r = _run(env, str(env["cfg"]), "--debug")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not any("cauac_no_oe" in c for c in _calls(env, "scripts/"))
    assert not (env["runs"] / "cauac_no_oe").exists()
    assert (env["runs"] / "cauac" / "43" / "predicted.done").exists()
