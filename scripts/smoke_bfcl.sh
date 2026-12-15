#!/bin/bash
#SBATCH -J sa-smoke-bfcl
#SBATCH -N 1 -n 4 -p devel -t 00:30:00
#SBATCH -o /work1/gouravdatta/cxz760/pp_sft/logs/%x.%j.out
set -euo pipefail
W=/work1/gouravdatta/cxz760; P=$W/pp_sft; REPO=/home1/cxz760/sketch-and-act
OUT=$P/smoke_sa/bfcl; mkdir -p $OUT
PY=$W/envs/torch/bin/python   # model server
PYB=$W/envs/bfcl3/bin/python  # BFCL handlers (needs bfcl_eval package)
PORT=7892

BFCL_PKG=$W/pp_sft/ext/bfcl_da/pkg
export PYTHONPATH=$REPO:$BFCL_PKG HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"

# 1. Start the DiffuAgent server (dream mode)
$PY $REPO/bfcl/da_server.py \
    --kind dream \
    --model $W/models/DreamReasoner-8B \
    --port $PORT > $OUT/server.log 2>&1 &
SERVER_PID=$!
echo "Server PID=$SERVER_PID, waiting for load..."

# Wait until server responds
for i in $(seq 1 60); do
    sleep 5
    if curl -sf http://localhost:$PORT/models > /dev/null 2>&1; then
        echo "Server ready after $((i*5))s"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "Server died. Last log:" && tail -20 $OUT/server.log
        exit 1
    fi
done

# 2. Smoke: query /models and /generate with a tiny prompt
echo "=== /models ==="
curl -s http://localhost:$PORT/models | $PY -c "import json,sys; d=json.load(sys.stdin); print('model:', d['data'][0]['id'])"

echo "=== /generate (1 token) ==="
$PY - << PYEOF
import json, urllib.request
payload = json.dumps({
    "model": "$W/models/DreamReasoner-8B",
    "messages": [{"role": "user", "content": "What is 1+1?"}],
    "max_new_tokens": 32,
    "steps": 8,
}).encode()
req = urllib.request.Request(
    "http://localhost:$PORT/generate",
    data=payload, headers={"Content-Type": "application/json"}
)
resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
print("response text:", resp.get("response", str(resp))[:200])
PYEOF

# 3. Validate function-call format via /generate (simulates BFCL task prompt)
echo "=== /generate (function-call prompt) ==="
$PY - << PYEOF3
import json, urllib.request
fc_prompt = (
    "You have access to: get_weather(location: str) -> dict\n"
    "User: What is the weather in Paris?\n"
    "Call the function:"
)
payload = json.dumps({
    "model": "$W/models/DreamReasoner-8B",
    "messages": [{"role": "user", "content": fc_prompt}],
    "max_new_tokens": 64,
    "steps": 16,
}).encode()
req = urllib.request.Request(
    "http://localhost:$PORT/generate",
    data=payload, headers={"Content-Type": "application/json"}
)
resp = json.loads(urllib.request.urlopen(req, timeout=180).read())
out = resp.get("response", str(resp))
print("fc response:", out[:300])
json.dump({"fc_response": out}, open("$OUT/out.json", "w"), indent=2)
print("BFCL server OK")
PYEOF3

kill $SERVER_PID 2>/dev/null || true
echo "end=$(date)"
