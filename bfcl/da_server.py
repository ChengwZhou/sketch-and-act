"""Local model server for the DiffuAgent BFCL handlers (api_inference/utils/request_{llm,dllm}.py).

  --kind llm   : the endpoints REQUEST_LLM uses of a vLLM server (GET /models, POST /v1/chat/completions,
                 POST /tokenize); the model's own chat template (Qwen3: thinking on, as with a default
                 vLLM server; the handler strips the text up to </think>).
  --kind dream : the endpoints REQUEST_DLLM uses (GET /models, POST /generate, POST /tokens); Dream's
                 own diffusion_generate (entropy remasking).  The Fast-dLLM options of the request
                 (dual_cache, block_size, threshold) are not implemented and are ignored; the number of
                 steps is the request's, capped by --max_steps.
One request at a time (a lock); one server per GPU.
"""
import argparse
import threading
import time

import torch
import uvicorn
from fastapi import FastAPI, Request

ap = argparse.ArgumentParser()
ap.add_argument("--kind", required=True, choices=["llm", "dream"])
ap.add_argument("--model", required=True)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--max_new", type=int, default=4096)
ap.add_argument("--max_steps", type=int, default=256)
ap.add_argument("--thinking", type=int, default=0)          # Qwen3 thinking; 0 as for the executor of the plan-based agents
ap.add_argument("--tokens_per_step", type=int, default=4)   # Dream: tokens revealed per denoising step, as the planners (block size 4)
a = ap.parse_args()

app = FastAPI()
lock = threading.Lock()
STAT = {"calls": 0, "sec": 0.0, "out_tokens": 0}

if a.kind == "llm":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
else:
    import sys
    import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from sketch_and_act.models.compat import safe_load_model, safe_load_tokenizer
    tok = safe_load_tokenizer(a.model)
    model = safe_load_model(a.model, torch_dtype=torch.bfloat16).to("cuda").eval()
    _mask = getattr(model.config, "mask_token_id", None) or tok.mask_token_id


def encode(messages):
    kw = {"enable_thinking": bool(a.thinking)} if a.kind == "llm" else {}
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
                                   return_dict=True, **kw)


@app.get("/models")
def models():
    return {"data": [{"id": a.model}], "stat": STAT}


@app.post("/tokenize")
async def tokenize(req: Request):
    b = await req.json()
    return {"count": int(encode(b["messages"])["input_ids"].shape[1])}


@app.post("/tokens")
async def tokens(req: Request):
    b = await req.json()
    return {"num_of_tokens": int(encode(b["messages"])["input_ids"].shape[1])}


@app.post("/v1/chat/completions")
def chat(b: dict):
    enc = encode(b["messages"]).to("cuda")
    n_in = enc["input_ids"].shape[1]
    temp = float(b.get("temperature", 0.0))
    kw = dict(do_sample=True, temperature=temp) if temp > 0.01 else dict(do_sample=False, temperature=None,
                                                                         top_p=None, top_k=None)
    with lock, torch.no_grad():
        t0 = time.time()
        out = model.generate(**enc, max_new_tokens=max(1, min(int(b.get("max_tokens", 256)), a.max_new)),
                             pad_token_id=tok.eos_token_id, **kw)
        STAT["calls"] += 1; STAT["sec"] += time.time() - t0; STAT["out_tokens"] += out.shape[1] - n_in
    text = tok.decode(out[0, n_in:], skip_special_tokens=True)
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": n_in, "completion_tokens": int(out.shape[1] - n_in),
                      "total_tokens": int(out.shape[1])}}


@app.post("/generate")
def generate(b: dict):
    enc = encode(b["messages"]).to("cuda")
    n_in = enc["input_ids"].shape[1]
    n = max(1, int(b.get("gen_length", 256)))
    steps = max(1, min(int(b.get("steps", n)), a.max_steps, -(-n // a.tokens_per_step)))
    with lock, torch.no_grad():
        t0 = time.time()
        out = model.block_diffusion_generate(enc["input_ids"], max_new_tokens=n,
                                       denoising_steps=steps, mask_token_id=_mask,
                                       temperature=float(b.get("temperature", 0.0)), top_p=0.95,
                                       return_dict_in_generate=True)
        STAT["calls"] += 1; STAT["sec"] += time.time() - t0; STAT["out_tokens"] += n
    ids = out.sequences[0, n_in:]
    text = tok.decode(ids, skip_special_tokens=True)
    for stop in ("<|im_end|>", "<|endoftext|>", "<|dlm_pad|>"):
        text = text.split(stop)[0]
    return {"response": text.strip(), "token": int(n)}


uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
