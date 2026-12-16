#!/usr/bin/env bash
# Usage: bash scripts/run_all.sh <config.yaml> [--debug]
# Runs the whole pipeline for one dataset. Safe to re-run: finished train/predict steps are skipped,
# unfinished training resumes from its last epoch checkpoint.
set -euo pipefail

CONFIG="${1:?usage: run_all.sh <config> [--debug]}"
DEBUG=""
if [[ "${2:-}" == "--debug" ]]; then DEBUG="--debug"; fi

cd "$(dirname "$0")/.."
if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"
elif [[ -x .venv/bin/python ]]; then PY=".venv/bin/python"
else PY="python"; fi

# cfg_get <expr>: evaluate a python expression on the loaded config dict `cfg`
cfg_get() {
  "$PY" -c "
import sys
from cauac.config import load_config
cfg = load_config(sys.argv[1], {'debug': True} if sys.argv[2] else None)
print($1)" "$CONFIG" "$DEBUG"
}

SEEDS=$(cfg_get "' '.join(str(s) for s in (cfg['seeds'][:2] if sys.argv[2] else cfg['seeds']))")
RUNS_ROOT=$(cfg_get "cfg['runs_root']")
DATASET=$(cfg_get "cfg['dataset']")
EPOCHS=$(cfg_get "cfg['epochs']")
VARIANTS="baseline cauac cauac_no_oe"

step() { echo; echo "== $* =="; }

train_done() {  # $1 = run dir
  [[ -f "$1/best.pt" && -f "$1/train_log.json" ]] || return 1
  "$PY" -c "
import json, sys
sys.exit(0 if len(json.load(open(sys.argv[1]))) >= int(sys.argv[2]) else 1)" "$1/train_log.json" "$EPOCHS"
}

for SEED in $SEEDS; do
  for V in $VARIANTS; do
    DIR="$RUNS_ROOT/$DATASET/$V/$SEED"
    step "train $DATASET $V seed=$SEED"
    if train_done "$DIR"; then echo "skip (already trained)"; else
      "$PY" scripts/train.py --config "$CONFIG" --variant "$V" --seed "$SEED" --resume $DEBUG
    fi
    step "predict $DATASET $V seed=$SEED"
    if [[ -f "$DIR/outputs_test.npz" && -f "$DIR/outputs_val.npz" && -f "$DIR/features_train.npz" ]]; then
      echo "skip (outputs exist)"
    else
      "$PY" scripts/predict.py --config "$CONFIG" --variant "$V" --seed "$SEED" $DEBUG
    fi
    if [[ "$V" == "cauac" ]]; then
      step "predict --fast $DATASET $V seed=$SEED"
      if [[ -f "$DIR/outputs_test_fast.npz" && -f "$DIR/outputs_val_fast.npz" ]]; then
        echo "skip (outputs exist)"
      else
        "$PY" scripts/predict.py --config "$CONFIG" --variant "$V" --seed "$SEED" --fast $DEBUG
      fi
    fi
  done
  step "evaluate $DATASET seed=$SEED"
  "$PY" scripts/evaluate.py --config "$CONFIG" --seed "$SEED" $DEBUG
done

step "evaluate --ensemble $DATASET"
"$PY" scripts/evaluate.py --config "$CONFIG" --ensemble $DEBUG
step "make_tables $DATASET"
"$PY" scripts/make_tables.py --config "$CONFIG" $DEBUG
step "make_figures $DATASET"
"$PY" scripts/make_figures.py --config "$CONFIG" $DEBUG
step "examples $DATASET"
"$PY" scripts/examples.py --config "$CONFIG" $DEBUG
step "latency $DATASET"
"$PY" scripts/latency.py --config "$CONFIG" $DEBUG
echo; echo "== done $DATASET =="
