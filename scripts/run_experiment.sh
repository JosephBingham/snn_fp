#!/usr/bin/env bash
# run_experiment.sh — Full pipeline for one dataset config.
#
# Usage:
#   bash scripts/run_experiment.sh <config> [seeds...]
#
# Examples:
#   bash scripts/run_experiment.sh configs/nmnist_scnn.yaml
#   bash scripts/run_experiment.sh configs/nmnist_scnn.yaml 0 1 2
#   bash scripts/run_experiment.sh configs/tiny_imagenet_resnet19snn.yaml 0 1 2 3 4
#
# For each seed:
#   1. Train source model (skipped if checkpoint already exists)
#   2. Fine-Pruning: global scope
#   3. Fine-Pruning: per-layer + BN recalib
#   4. Baselines: random, magnitude, SNIP, GraSP (+ BN recalib)
#
# All output logs go to logs/<config_name>_seed<N>_<stage>.log
# Results go to results/<config_name>/

set -e

CONFIG=${1:?"Usage: bash scripts/run_experiment.sh <config> [seeds...]"}
SEEDS="${@:2}"
if [ -z "$SEEDS" ]; then
    SEEDS="0 1 2 3 4"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT:$PYTHONPATH"

# Extract config name for log file naming
CONFIG_NAME=$(python3 -c "
import yaml
with open('$CONFIG') as f:
    print(yaml.safe_load(f)['name'])
")

mkdir -p logs

echo "========================================================"
echo "Config: $CONFIG  ($CONFIG_NAME)"
echo "Seeds:  $SEEDS"
echo "Root:   $ROOT"
echo "========================================================"

for SEED in $SEEDS; do
    CKPT="results/${CONFIG_NAME}/source_seed${SEED}.pt"

    # ---------------------------------------------------------------
    # 1. Train source model (skip if checkpoint already exists)
    # ---------------------------------------------------------------
    if [ -f "$CKPT" ]; then
        echo "[Seed $SEED] Source checkpoint found at $CKPT — skipping training."
    else
        echo "[Seed $SEED] Training source model..."
        python3 -u scripts/train_source.py \
            --config "$CONFIG" --seed "$SEED" \
            2>&1 | tee "logs/${CONFIG_NAME}_seed${SEED}_train.log"
        echo "[Seed $SEED] Training complete."
    fi

    # ---------------------------------------------------------------
    # 2. Fine-Pruning: global scope (no BN recalib)
    # ---------------------------------------------------------------
    echo "[Seed $SEED] Fine-Pruning (global)..."
    python3 -u scripts/run_fine_pruning.py \
        --config "$CONFIG" --seeds "$SEED" --scope global \
        2>&1 | tee "logs/${CONFIG_NAME}_seed${SEED}_fp_global.log"

    # ---------------------------------------------------------------
    # 3. Fine-Pruning: per-layer + BN recalib
    # ---------------------------------------------------------------
    echo "[Seed $SEED] Fine-Pruning (per-layer + BN recalib)..."
    python3 -u scripts/run_fine_pruning.py \
        --config "$CONFIG" --seeds "$SEED" --scope per_layer --bn-recalib \
        2>&1 | tee "logs/${CONFIG_NAME}_seed${SEED}_fp_perlayer_bnrecalib.log"

    # ---------------------------------------------------------------
    # 4. Baselines with BN recalib (fairest comparison)
    # ---------------------------------------------------------------
    echo "[Seed $SEED] Baselines (+ BN recalib)..."
    python3 -u scripts/run_baselines.py \
        --config "$CONFIG" --seeds "$SEED" \
        --pruners random magnitude snip grasp --bn-recalib \
        2>&1 | tee "logs/${CONFIG_NAME}_seed${SEED}_baselines_bnrecalib.log"

    echo "[Seed $SEED] All stages complete."
    echo "--------------------------------------------------------"
done

echo "========================================================"
echo "All seeds done for $CONFIG_NAME."
echo "Run aggregate_results.py to generate tables and figures:"
echo "  python3 scripts/aggregate_results.py \\"
echo "    --results-dir results/${CONFIG_NAME} \\"
echo "    --out figures/${CONFIG_NAME}"
echo "========================================================"
