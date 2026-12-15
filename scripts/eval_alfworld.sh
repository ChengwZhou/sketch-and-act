#!/bin/bash
# Evaluate Sketch-and-Act on ALFWorld (134 tasks)
# Submit via: sbatch scripts/eval_alfworld.sh
#
#SBATCH -J sa_alfworld
#SBATCH -o logs/alfworld_%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 12:00:00
#SBATCH -p mi2101x

set -euo pipefail

MODEL_PATH=${MODEL_PATH:-"/path/to/DreamReasoner-8B"}
CKPT_DIR=${CKPT_DIR:-"/path/to/checkpoints/alfworld"}
OUTPUT=${OUTPUT:-"results/alfworld.json"}

mkdir -p results logs
source .venv/bin/activate 2>/dev/null || true

SA_ENV=alfworld python eval/eval_alfworld.py \
    --model_type dream \
    --model_path "$MODEL_PATH" \
    --agent sketch_and_act \
    --adapters "gen=${CKPT_DIR}/sketch/gen,search=${CKPT_DIR}/sketch/search,fill=${CKPT_DIR}/sketch/fill" \
    --detector revise \
    --adapters_edit "tag=${CKPT_DIR}/revise/tag,span=${CKPT_DIR}/revise/span" \
    --explore \
    --max_steps 60 \
    --max_repair_attempts 1 \
    --gen_steps 128 --block_size 4 --max_gen_length 512 \
    --output_path "$OUTPUT" \
    --log_path "logs/alfworld_$(date +%Y%m%d_%H%M%S).log"

echo "Done. Results: $OUTPUT"
