#!/bin/bash
#SBATCH -J bf-da
#SBATCH -p mi2508x
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 12:00:00
#SBATCH -o /work1/gouravdatta/cxz760/pp_sft/ext/bfcl_da/logs/%x.%j.out
# Qwen3-8B / Dream-7B in the DiffuAgent BFCL framework (lu2026bitter, handlers diffuagent-chatbase/*) on
# the multi-turn entries of the current release.  One local model server and one generation process per
# GPU (entries dealt round-robin); resumable (BFCL skips entries that already have a result).
#   sbatch --export=ALL,WHO=qwen run_da.sh      WHO=qwen|dream   N=<entries per category, default all>
set -uo pipefail
W=/work1/gouravdatta/cxz760; B=$W/pp_sft/ext/bfcl_da
WHO=${WHO:?}; N=${N:-200}; RUN=${RUN:-full}
case $WHO in
  qwen)  KIND=llm;   MP=$W/models/Qwen3-8B;             MODEL=diffuagent-chatbase/qwen3-8b ;;
  dream) KIND=dream; MP=$W/models/Dream-v0-Instruct-7B; MODEL=diffuagent-chatbase/dream ;;
  *) echo "unknown WHO"; exit 1 ;;
esac
OUT=$B/runs/$WHO/$RUN; mkdir -p $OUT $B/logs
OFF=${OFF:-0}   # shard directory offset: a resumed run writes new shard directories and is merged with the old ones
export SA_MAX_CALLS_PER_TURN=${CALLS:-20}   # a turn ends after 20 live calls, as for the plan-based agents
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
PYT=$W/envs/torch/bin/python; PYB=$W/envs/bfcl3/bin/python
NGPU=$($PYT -c "import torch; print(torch.cuda.device_count())")
echo "host=$(hostname) job=${SLURM_JOB_ID:-} who=$WHO model=$MODEL gpus=$NGPU n_per_cat=$N start=$(date)"
$PYB - <<EOF
import json
cats = ["multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"]
ids = [(c, f"{c}_{i}") for i in range($N) for c in cats]
import glob
done = {json.loads(l)["id"] for p in glob.glob("$OUT/shard*/result/*/multi_turn/*.json") for l in open(p) if l.strip()}
ids = [x for x in ids if x[1] not in done]   # resume: only the entries without a result, spread over all GPUs
print("to generate:", len(ids), "done:", len(done))
for g in range($NGPU):
    import os
    os.makedirs("$OUT/shard%d" % (g + $OFF), exist_ok=True)
    d = {c: [] for c in cats}
    for c, i in ids[g::$NGPU]:
        d[c].append(i)
    json.dump(d, open("$OUT/shard%d/test_case_ids_to_generate.json" % (g + $OFF), "w"))
EOF
pids=()
for g in $(seq 0 $((NGPU - 1))); do
  port=$((23400 + g))
  HIP_VISIBLE_DEVICES=$g $PYT $B/da_server.py --kind $KIND --model $MP --port $port \
      --max_new ${MAX_NEW:-4096} --max_steps ${MAX_STEPS:-256} --thinking ${THINKING:-0} --tokens_per_step ${TPS:-4} > $OUT/shard$((g + OFF))/server.log 2>&1 &
  pids+=($!)
done
for g in $(seq 0 $((NGPU - 1))); do
  until curl -s -o /dev/null http://127.0.0.1:$((23400 + g))/models; do
    kill -0 ${pids[$g]} 2>/dev/null || { echo "server $g died"; tail -5 $OUT/shard$((g + OFF))/server.log; exit 1; }
    sleep 5
  done
done
echo "servers ready $(date)"
gens=()
for g in $(seq 0 $((NGPU - 1))); do
  u=http://127.0.0.1:$((23400 + g))
  ( cd $B/pkg && BFCL_PROJECT_ROOT=$OUT/shard$((g + OFF)) PYTHONPATH=$B/pkg MAIN_AGENT_BASE_URL=$u MAIN_AGENT_API_KEY=none \
      FEATURES_BASE_URL=$u FEATURES_API_KEY=none \
      $PYB -m bfcl_eval generate --model $MODEL --run-ids --num-threads 1 > $OUT/shard$((g + OFF))/gen.log 2>&1 ) &
  gens+=($!)
done
fail=0; for p in "${gens[@]}"; do wait $p || fail=1; done
for g in $(seq 0 $((NGPU - 1))); do curl -s http://127.0.0.1:$((23400 + g))/models | cut -c1-200; echo; done
kill "${pids[@]}" 2>/dev/null
[[ $fail == 0 ]] || { echo "a generation process failed"; tail -5 $OUT/shard0/gen.log; exit 1; }
# merge the shards and score with the official checker
D=${MODEL//\//_}; mkdir -p $OUT/all/result/$D/multi_turn
$PYB - <<EOF
import json, glob, os, collections
rows = collections.defaultdict(dict)
for p in sorted(glob.glob("$OUT/shard*/result/$D/multi_turn/*.json")):
    for l in open(p):
        if l.strip():
            r = json.loads(l); rows[os.path.basename(p)][r["id"]] = l.rstrip("\n")
for name, d in rows.items():
    with open("$OUT/all/result/$D/multi_turn/" + name, "w") as f:
        for k in sorted(d, key=lambda x: int(x.rsplit("_", 1)[1])):
            f.write(d[k] + "\n")
EOF
wc -l $OUT/all/result/$D/multi_turn/*.json
cd $B/pkg && BFCL_PROJECT_ROOT=$OUT/all PYTHONPATH=$B/pkg $PYB -m bfcl_eval evaluate --model $MODEL \
    --test-category multi_turn ${PARTIAL:+--partial-eval} 2>&1 | tail -15
cat $OUT/all/score/data_multi_turn.csv 2>/dev/null
echo "end=$(date)"
