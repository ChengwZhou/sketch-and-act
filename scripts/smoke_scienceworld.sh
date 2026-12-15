#!/bin/bash
#SBATCH -J sa-smoke-sw
#SBATCH -N 1 -n 4 -p devel -t 00:30:00
#SBATCH -o /work1/gouravdatta/cxz760/pp_sft/logs/%x.%j.out
set -euo pipefail
W=/work1/gouravdatta/cxz760; P=$W/pp_sft; REPO=/home1/cxz760/sketch-and-act
OUT=$P/smoke_sa/scienceworld; mkdir -p $OUT
PY=$W/envs/torch/bin/python
H=$P/multienv/scienceworld_v2/runs/holes_v5
E=$P/multienv/scienceworld_v2/runs/holes_edit_v6
AB=$W/agent_data/unified_envs/AgentBoard/agentboard

export PYTHONPATH=$REPO HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore SA_GEN_SHOTS=0 SA_REPAIR_HISTORY=full
export SA_REVISE_SLACK=48 SA_FIX_BUDGET=0.255
export SA_ENV=scienceworld AGENTBOARD_DIR=$AB
export PATH=$W/envs/java/bin:$PATH JAVA_HOME=$W/envs/java
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"

$PY $REPO/eval/eval_alfworld.py \
    --model_type dream \
    --model_path $W/models/DreamReasoner-8B \
    --agent sketch_and_act \
    --adapters "gen=$H/lora_best_gen,search=$H/lora_best_search,fill=$H/lora_best_fill,tag=$E/lora_best_tag,span=$E/lora_best_span" \
    --detector revise \
    --explore --max_steps 50 --max_repair_attempts 1 \
    --gen_steps 128 --block_size 4 --max_gen_length 512 \
    --num_exams 3 --seed 1 \
    --output_path $OUT/out.json --log_path $OUT/eval.log

echo "--- results ---"
$PY -c "
import json
d = json.load(open('$OUT/out.json'))
for r in d['results']:
    print(r['task_id'], 'success=%s' % r['success'], 'steps=%s' % r['steps_taken'], r.get('exit_reason',''))
sr = sum(r['success'] for r in d['results'])
print(f'SR: {sr}/{len(d[\"results\"])}')
"
echo "end=$(date)"
