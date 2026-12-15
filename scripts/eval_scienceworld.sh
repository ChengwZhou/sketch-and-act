#!/bin/bash
# Evaluate Sketch-and-Act on ScienceWorld (90 tasks)
# Submit via: sbatch scripts/eval_scienceworld.sh
#
#SBATCH -J sa_sciworld
#SBATCH -o logs/sciworld_%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 12:00:00
#SBATCH -p mi2101x

set -euo pipefail

MODEL_PATH=${MODEL_PATH:-"/path/to/DreamReasoner-8B"}
CKPT_DIR=${CKPT_DIR:-"/path/to/checkpoints/scienceworld"}
AGENTBOARD_DIR=${AGENTBOARD_DIR:-"/path/to/AgentBoard/agentboard"}
OUTPUT=${OUTPUT:-"results/scienceworld.json"}

mkdir -p results logs
source .venv/bin/activate 2>/dev/null || true

export AGENTBOARD_DIR="$AGENTBOARD_DIR"
SA_ENV=scienceworld python eval/eval_alfworld.py \
    --model_type dream \
    --model_path "$MODEL_PATH" \
    --agent sketch_and_act \
    --adapters "gen=${CKPT_DIR}/sketch/gen,search=${CKPT_DIR}/sketch/search,fill=${CKPT_DIR}/sketch/fill" \
    --detector revise \
    --adapters_edit "tag=${CKPT_DIR}/revise/tag,span=${CKPT_DIR}/revise/span" \
    --explore \
    --max_steps 50 \
    --max_repair_attempts 1 \
    --gen_steps 128 --block_size 4 --max_gen_length 512 \
    --output_path "$OUTPUT" \
    --log_path "logs/sciworld_$(date +%Y%m%d_%H%M%S).log"

echo "Done. Results: $OUTPUT"
