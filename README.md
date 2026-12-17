# CAUAC

Confidence-aware user-assisted classification (answer / clarify / defer) with MC Dropout,
temperature scaling and Outlier Exposure. CAUAC defers when predictive entropy or Mahalanobis distance
is high, clarifies with the top-2 intents when confidence is low, and answers otherwise; thresholds are
chosen on validation to maximize simulated-user success under an answered-accuracy floor (97%) and an
OOS-recall floor (90%). Datasets: CLINC150-plus, BANKING77-OOS, SST-2.

## Setup (Mac, CPU)

```bash
uv venv -p python3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Use Python 3.11 only (not the system Python). Device selection is automatic: CUDA, then MPS, then CPU.

## Tests

```bash
.venv/bin/python -m pytest -v                  # everything (includes network tests that download data/models)
.venv/bin/python -m pytest -m "not network"    # offline subset
```

## Debug run (Mac, minutes)

Uses a tiny random BERT and small subsets (see `configs/debug.yaml`); numbers are meaningless, it only checks the pipeline.

```bash
bash scripts/run_all.sh configs/clinc_plus.yaml --debug
bash scripts/run_all.sh configs/banking77_oos.yaml --debug
bash scripts/run_all.sh configs/sst2.yaml --debug
```

In debug mode only the first 2 seeds run (so the ensemble step has at least 2 members). SST-2 has no OOS
examples, so its OOS columns show as `—`, CAUAC never defers there (it only answers or clarifies), the
deferral-only variants (answer-or-defer and the deferral-signal ablations) are recorded as
skipped, and the `cauac_no_oe` model is not trained (it would be identical to `cauac`).

`run_all.sh` takes exactly one config path and an optional `--debug`; anything else exits with a usage
message (status 2).

## Full run on Colab (GPU)

Open `notebooks/colab.ipynb` in Colab, select a GPU runtime, and run the cells top to bottom.
It mounts Drive, installs `requirements-colab.txt` (Colab's own torch is kept; restart the runtime if numpy
was downgraded), symlinks `runs/` and `reports/` to `MyDrive/cauac/`, and runs
`bash scripts/run_all.sh configs/<dataset>.yaml` once per dataset (seeds 42-46).

**Before the real runs, run the smoke test on the Colab GPU** (the notebook has a cell for it):

```bash
bash scripts/run_all.sh configs/clinc_plus.yaml --debug
```

It takes a few minutes and is the only check of the CUDA-only code paths (fp16 autocast + GradScaler, fp16
checkpoints) and of the Colab dependency pins; the Mac runs never exercise them. Its output goes to
`runs_debug/` / `reports_debug/` in the Colab working copy, not to Drive.

### Drive space and what gets deleted

Expect about **10 GB** on Drive for all three datasets, mostly the cached MC outputs (`outputs_*.npz`,
`features_train.npz`), which every later step needs and which are never deleted. To keep it there:

- `best.pt` stores the weights in fp16 (~220 MB for BERT-base); loading casts them back to float32.
- `last.pt` (weights + optimizer + scheduler + RNG state, ~1.3 GB) exists only while a run is training; it is
  deleted when the final epoch is done.
- Once all predict steps of a run have succeeded (for `cauac` also the `--fast` caches), `run_all.sh` writes
  `predicted.done` in the run dir and deletes its `best.pt`, **except `runs/<dataset>/cauac/42/best.pt`**,
  which `latency.py` needs. A run dir with `predicted.done` is never trained or predicted again, so re-running
  `run_all.sh` after the deletion is safe. To recompute a run, delete its whole run dir.

Files deleted through the Colab Drive mount go to Drive's Trash and can keep counting against the quota until
the Trash is emptied.

## Outputs

| Path | Content |
|---|---|
| `runs/<dataset>/<variant>/<seed>/` | `train_log.json`, `config.yaml`, cached MC outputs `outputs_*.npz`, `features_train.npz`, `predicted.done`; `best.pt` only for `cauac/42` once predicted (see above) |
| `runs/<dataset>/results/` | per-seed `<seed>.json` (+ `<seed>_arrays.npz` with test arrays and OOD-baseline val/test scores), `ensemble.json` |
| `reports/tables/` | `<dataset>_<table>.md/.csv` (accuracy, calibration, ood, clarification, simulated_user, ablation, thresholds, latency), `<dataset>_bootstrap.md` |
| `reports/figures/` | reliability, MI / entropy histograms, risk–coverage (`.pdf`, `.png`) |
| `reports/<dataset>_examples.md` | qualitative examples (cauac seed 42) |
| `reports/<dataset>_latency_<cuda\|cpu\|mps>.json` | latency, one file per device type; the latency table has one row per file |

In each per-seed `<seed>.json`, a searched system's `search` entry holds the chosen thresholds and whether the
validation targets were met (`search.feasible`); `meta` records the targets and grid size used and
`temperature_at_bound` flags temperatures fit within 1% of a `temperature_range` bound (also logged). Tables
note the seeds used and mark cells computed from fewer seeds with `(n=k)`; systems whose threshold search was
infeasible on some seed get a `†` in the ablation and simulated-user tables. The bootstrap picks its AUROC and
ECE comparators on the validation set.

Debug runs write to `runs_debug/` and `reports_debug/` instead.

## Regenerating tables from existing results

Post-processing only reads cached outputs, no GPU needed (the checkpoints are not required):

```bash
.venv/bin/python scripts/evaluate.py --config configs/clinc_plus.yaml --seed 42
.venv/bin/python scripts/evaluate.py --config configs/clinc_plus.yaml --ensemble
.venv/bin/python scripts/make_tables.py --config configs/clinc_plus.yaml
.venv/bin/python scripts/make_figures.py --config configs/clinc_plus.yaml
```

Changing thresholds or targets in the config only requires re-running `evaluate.py` and the report scripts.

## Resume behaviour

`run_all.sh` can be re-run at any time (e.g. after a Colab disconnect). A run dir with `predicted.done` is
skipped entirely. Otherwise a train step is skipped when `best.pt` exists and `train_log.json` shows all
epochs done; else `train.py --resume` continues from the last epoch checkpoint (`last.pt`) and finishes with
the configured number of total epochs. Predict steps are skipped when their output files already exist.
Checkpoints, caches and JSON files are written atomically (temp file + rename), so a disconnect never
leaves a half-written file behind. Evaluation and reports are cheap and always re-run.
