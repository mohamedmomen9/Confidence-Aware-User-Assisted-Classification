#!/usr/bin/env bash
# Usage: bash scripts/run_all.sh <config.yaml> [--debug]
# Runs the whole pipeline for one dataset. Safe to re-run: finished train/predict steps are skipped,
# unfinished training resumes from its last epoch checkpoint.
#
# Storage policy (keeps Drive usage low): once every predict step of a run has succeeded, the run dir
# gets a `predicted.done` marker and its best.pt is deleted, except <runs_root>/<dataset>/cauac/42
# (needed by latency.py). A run with `predicted.done` is never trained or predicted again.
set -euo pipefail

usage() { echo "usage: bash scripts/run_all.sh <config.yaml> [--debug]" >&2; exit 2; }

CONFIG=""
DEBUG=""
for arg in "$@"; do
  case "$arg" in
    --debug) DEBUG="--debug" ;;
    -*) echo "unknown option: $arg" >&2; usage ;;
    *) if [[ -z "$CONFIG" ]]; then CONFIG="$arg"; else echo "unexpected argument: $arg" >&2; usage; fi ;;
  esac
done
[[ -n "$CONFIG" ]] || usage
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG" >&2; usage; }
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"  # absolute, before cd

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
HAS_OOS=$(cfg_get "__import__('cauac.data', fromlist=['x']).config_has_oos(cfg)")
if [[ "$HAS_OOS" == "True" ]]; then VARIANTS="baseline cauac cauac_no_oe"
else VARIANTS="baseline cauac"; fi  # no OOS data: cauac_no_oe would be identical to cauac
KEEP_CKPT="cauac/42"  # the only best.pt kept after prediction (latency)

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
    if [[ -f "$DIR/predicted.done" ]]; then
      step "train+predict $DATASET $V seed=$SEED"; echo "skip (predicted.done)"; continue
    fi
    step "train $DATASET $V seed=$SEED"
    if train_done "$DIR"; then echo "skip (already trained)"; else
      "$PY" scripts/train.py --config "$CONFIG" --variant "$V" --seed "$SEED" --resume $DEBUG
    fi
    step "predict $DATASET $V seed=$SEED"
    # predict.py writes atomically and in a fixed order: features_train.npz last
    if [[ -f "$DIR/outputs_test.npz" && -f "$DIR/outputs_val.npz" && -f "$DIR/features_train.npz" ]]; then
      echo "skip (outputs exist)"
    else
      "$PY" scripts/predict.py --config "$CONFIG" --variant "$V" --seed "$SEED" $DEBUG
    fi
    if [[ "$V" == "cauac" ]]; then
      step "predict --fast $DATASET $V seed=$SEED"
      # fast mode writes outputs_test_fast.npz last
      if [[ -f "$DIR/outputs_test_fast.npz" && -f "$DIR/outputs_val_fast.npz" ]]; then
        echo "skip (outputs exist)"
      else
        "$PY" scripts/predict.py --config "$CONFIG" --variant "$V" --seed "$SEED" --fast $DEBUG
      fi
    fi
    touch "$DIR/predicted.done"
    if [[ "$V/$SEED" != "$KEEP_CKPT" ]]; then
      rm -f "$DIR/best.pt" "$DIR/last.pt"
      echo "predicted.done written; best.pt deleted"
    else
      echo "predicted.done written; best.pt kept (latency)"
    fi
  done
  step "evaluate $DATASET seed=$SEED"
  "$PY" scripts/evaluate.py --config "$CONFIG" --seed "$SEED" $DEBUG
done

step "evaluate --ensemble $DATASET"
"$PY" scripts/evaluate.py --config "$CONFIG" --ensemble $DEBUG
step "latency $DATASET"  # before make_tables, so the latency table is built on the first run
"$PY" scripts/latency.py --config "$CONFIG" $DEBUG
step "make_tables $DATASET"
"$PY" scripts/make_tables.py --config "$CONFIG" $DEBUG
step "make_figures $DATASET"
"$PY" scripts/make_figures.py --config "$CONFIG" $DEBUG
step "examples $DATASET"
"$PY" scripts/examples.py --config "$CONFIG" $DEBUG
echo; echo "== done $DATASET =="
