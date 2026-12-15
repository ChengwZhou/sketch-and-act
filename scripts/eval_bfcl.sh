#!/bin/bash
# Evaluate Sketch-and-Act on BFCL (Berkeley Function-Call Leaderboard, multi-turn SR)
# Submit via: sbatch scripts/eval_bfcl.sh
#
# Requires the BFCL repo to be installed alongside this repo.
# See bfcl/README.md for setup instructions.
#
#SBATCH -J sa_bfcl
#SBATCH -o logs/bfcl_%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 04:00:00
#SBATCH -p mi2101x

set -euo pipefail

# ── Paths (edit these) ────────────────────────────────────────────────────────
MODEL_PATH=${MODEL_PATH:-"/path/to/DreamReasoner-8B"}
CKPT_DIR=${CKPT_DIR:-"/path/to/sketch_and_act_adapters"}
BFCL_DIR=${BFCL_DIR:-"/path/to/gorilla/berkeley-function-call-leaderboard"}
OUTPUT_DIR=${OUTPUT_DIR:-"results/bfcl"}

mkdir -p "$OUTPUT_DIR" logs

source .venv/bin/activate 2>/dev/null || true

# 1. Start the DiffuAgent server in background
DA_PORT=${DA_PORT:-7891}
python bfcl/da_server.py \
    --model_path "$MODEL_PATH" \
    --adapters "gen=${CKPT_DIR}/sketch/gen,search=${CKPT_DIR}/sketch/search,fill=${CKPT_DIR}/sketch/fill" \
    --port "$DA_PORT" &
DA_PID=$!
echo "DiffuAgent server PID: $DA_PID"
sleep 15   # wait for model to load

# 2. Run BFCL evaluation against the server
cd "$BFCL_DIR"
python openfunctions_evaluation.py \
    --model "diffuagent-8b" \
    --test-category multi_turn_base multi_turn_long_context \
    --result-dir "$OUTPUT_DIR" \
    --server-url "http://localhost:${DA_PORT}"

# 3. Shut down server
kill "$DA_PID" 2>/dev/null || true

echo "Done. Results: $OUTPUT_DIR"
