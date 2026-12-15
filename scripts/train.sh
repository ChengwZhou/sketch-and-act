#!/bin/bash
# Train Sketch-and-Act LoRA adapters on DreamReasoner-8B
#
# Trains 5 role-specific adapters (3 for Sketch, 2 for Revise) per benchmark.
# Run once per benchmark by setting SA_ENV before invoking.
#
# Submit via: SA_ENV=alfworld sbatch scripts/train.sh
#
#SBATCH -J sa_train
#SBATCH -o logs/train_%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 12:00:00
#SBATCH -p mi2104x

set -euo pipefail

MODEL_PATH=${MODEL_PATH:-"/path/to/DreamReasoner-8B"}
DATA_DIR=${DATA_DIR:-"/path/to/training_data"}
OUT_DIR=${OUT_DIR:-"checkpoints/${SA_ENV:-alfworld}"}

mkdir -p logs "$OUT_DIR"
source .venv/bin/activate 2>/dev/null || true

NGPU=$(nproc)
LAUNCH="torchrun --nproc_per_node $NGPU"

train_role() {
    local role=$1 train=$2 dev=$3 out=$4
    echo "=== Training role: $role ==="
    $LAUNCH training/train_sft.py \
        --model "$MODEL_PATH" \
        --train "${DATA_DIR}/${train}" \
        --dev   "${DATA_DIR}/${dev}" \
        --out   "$out" \
        --stage "$role" \
        --lora_r 64 --lora_alpha 128 --lora_dropout 0.05 \
        --epochs 3 --lr 1e-4 --global_batch 16 \
        --max_len 4096 --seed 42 \
        --export_best_per_type \
        --time_budget_min 680
}

# Sketch adapters (plan generation, object search, hole filling)
train_role sketch gen   tok_sketch_gen_train.jsonl   tok_sketch_gen_dev.jsonl   "${OUT_DIR}/sketch/gen"
train_role sketch search tok_sketch_search_train.jsonl tok_sketch_search_dev.jsonl "${OUT_DIR}/sketch/search"
train_role sketch fill  tok_sketch_fill_train.jsonl  tok_sketch_fill_dev.jsonl  "${OUT_DIR}/sketch/fill"

# Revise adapters (KEEP/FIX token tagging, span insertion)
train_role revise tag  tok_revise_tag_train.jsonl  tok_revise_tag_dev.jsonl  "${OUT_DIR}/revise/tag"
train_role revise span tok_revise_span_train.jsonl tok_revise_span_dev.jsonl "${OUT_DIR}/revise/span"

echo "All adapters trained. Checkpoints in: $OUT_DIR"
