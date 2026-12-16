# CAUAC

Confidence-aware user-assisted classification (answer / clarify / defer) with MC Dropout,
temperature scaling, an OOD head and Outlier Exposure. Datasets: CLINC150-plus, BANKING77-OOS, SST-2.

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
examples, so its OOS columns show as `—`.

## Full run on Colab (GPU)

Open `notebooks/colab.ipynb` in Colab, select a GPU runtime, set `REPO_URL`, and run the cells top to bottom.
It mounts Drive, installs `requirements-colab.txt` (Colab's own torch is kept; restart the runtime if numpy
was downgraded), symlinks `runs/` and `reports/` to `MyDrive/cauac/`, and runs
`bash scripts/run_all.sh configs/<dataset>.yaml` once per dataset (seeds 42-46).

## Outputs

| Path | Content |
|---|---|
| `runs/<dataset>/<variant>/<seed>/` | `best.pt`, `last.pt`, `train_log.json`, cached MC outputs `outputs_*.npz`, `features_train.npz` |
| `runs/<dataset>/results/` | per-seed `<seed>.json`, `ensemble.json` |
| `reports/tables/` | `<dataset>_<table>.md/.csv`, bootstrap tests |
| `reports/figures/`, `reports/examples/`, latency output | figures, qualitative examples, latency |

Debug runs write to `runs_debug/` and `reports_debug/` instead.

## Regenerating tables from existing results

Post-processing only reads cached outputs, no GPU needed:

```bash
.venv/bin/python scripts/evaluate.py --config configs/clinc_plus.yaml --seed 42
.venv/bin/python scripts/evaluate.py --config configs/clinc_plus.yaml --ensemble
.venv/bin/python scripts/make_tables.py --config configs/clinc_plus.yaml
.venv/bin/python scripts/make_figures.py --config configs/clinc_plus.yaml
```

Changing thresholds or targets in the config only requires re-running `evaluate.py` and the report scripts.

## Resume behaviour

`run_all.sh` can be re-run at any time (e.g. after a Colab disconnect). A train step is skipped when
`best.pt` exists and `train_log.json` shows all epochs done; otherwise `train.py --resume` continues from the
last epoch checkpoint (`last.pt`) and finishes with the configured number of total epochs. Predict steps are
skipped when their output files already exist; delete them to force recomputation. Evaluation and reports
are cheap and always re-run.
