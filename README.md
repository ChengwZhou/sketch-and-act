<div align="center">

<h1>Sketch-and-Act</h1>
<h3>Rethinking Planning for Diffusion Language Agents</h3>

<p>
  <a href="https://arxiv.org/abs/2612.21593"><img src="https://img.shields.io/badge/arXiv-2612.21593-b31b1b?style=flat&logo=arxiv" alt="arXiv"></a>
  <a href="https://huggingface.co/Dream-org/DreamReasoner-8B"><img src="https://img.shields.io/badge/🤗 Model-DreamReasoner--8B-yellow?style=flat" alt="Model"></a>
  <a href="https://huggingface.co/WillZhou200012/sketch-and-act-adapters"><img src="https://img.shields.io/badge/🤗 Adapters-sketch--and--act-yellow?style=flat" alt="Adapters"></a>
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=flat&logo=python" alt="Python 3.12">
  <img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat" alt="License">
</p>

<img src="demo.gif" width="90%" alt="Sketch-and-Act demo" />

<br/>

> **Sketch-and-Act** equips diffusion language models (dLLMs) with structured, repairable plans for sequential decision-making.  
> The agent **Sketches** a symbolic plan, **Grounds** variables to observed objects at runtime, and **Revises** failed steps with token-level KEEP/FIX repair — without full replanning.

</div>

---

## How It Works

```
┌─────────────────────────────────────────────────────────────────┐
│                      Sketch-and-Act                             │
│                                                                 │
│  ① SKETCH    dLLM generates plan with symbolic variables        │
│              [K1] [D1] [K2] [D2] [B1] for unknown objects      │
│                                                                 │
│  ② GROUND    As objects are observed, variables are bound:      │
│              [K1] ← blue key 1,  [D1] ← purple door 1          │
│                                                                 │
│  ③ REVISE    On failure, token-level KEEP/FIX diagnosis         │
│              masks the broken span and re-generates the fix     │
└─────────────────────────────────────────────────────────────────┘
```

---

## Installation

### 1. Clone

```bash
git clone https://github.com/YOUR_ORG/sketch-and-act.git
cd sketch-and-act
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Environments

**ALFWorld · BabyAI · ScienceWorld** — via [AgentBoard](https://github.com/hkust-nlp/AgentBoard) (data layer only):

```bash
git clone --no-checkout --depth 1 https://github.com/hkust-nlp/AgentBoard.git
cd AgentBoard
git sparse-checkout init --cone
git sparse-checkout set agentboard/data agentboard/environment
git checkout
export AGENTBOARD_DIR=$PWD/agentboard
```

```bash
pip install alfworld[full] scienceworld
pip install git+https://github.com/MathiasGrabowski/babyai-text
```

**BFCL** — see [`bfcl/handlers/ENV_CONFIG.md`](bfcl/handlers/ENV_CONFIG.md) for the DiffuAgent server setup.

---

## Checkpoints

Download all pre-trained LoRA adapters (15 total, 666 MB each):

```bash
huggingface-cli download WillZhou200012/sketch-and-act-adapters --local-dir checkpoints
```

Each benchmark has its own independently-trained adapter set:

```
checkpoints/
├── alfworld/
│   ├── sketch/
│   │   ├── gen/      # plan-sketch generation
│   │   ├── search/   # object search
│   │   └── fill/     # hole filling
│   └── revise/
│       ├── tag/      # KEEP/FIX token tagging
│       └── span/     # span insertion
├── babyai/           # same structure
└── scienceworld/     # same structure
```

All adapters are LoRA (r=64, α=128) on [DreamReasoner-8B](https://huggingface.co/Dream-org/DreamReasoner-8B).  
BFCL uses the base model directly (no LoRA).

```bash
# Verify all adapters loaded correctly
python scripts/validate_ckpts.py --ckpt_dir checkpoints
```

---

## Evaluation

```bash
export MODEL_PATH=/path/to/DreamReasoner-8B
export AGENTBOARD_DIR=/path/to/AgentBoard/agentboard
```

<details>
<summary><b>ALFWorld</b> (134 tasks)</summary>

```bash
SA_ENV=alfworld python eval/eval_alfworld.py \
    --model_type dream --model_path $MODEL_PATH \
    --agent sketch_and_act \
    --adapters "gen=checkpoints/alfworld/sketch/gen,\
search=checkpoints/alfworld/sketch/search,\
fill=checkpoints/alfworld/sketch/fill,\
tag=checkpoints/alfworld/revise/tag,\
span=checkpoints/alfworld/revise/span" \
    --detector revise \
    --explore --max_steps 60 --output_path results/alfworld.json

# Slurm:  sbatch scripts/eval_alfworld.sh
```
</details>

<details>
<summary><b>BabyAI</b> (112 tasks, 28 levels × 4 seeds)</summary>

```bash
SA_ENV=babyai python eval/eval_alfworld.py \
    --model_type dream --model_path $MODEL_PATH \
    --agent sketch_and_act \
    --adapters "gen=checkpoints/babyai/sketch/gen,\
search=checkpoints/babyai/sketch/search,\
fill=checkpoints/babyai/sketch/fill,\
tag=checkpoints/babyai/revise/tag,\
span=checkpoints/babyai/revise/span" \
    --detector revise \
    --explore --max_steps 30 --output_path results/babyai.json

# Slurm:  sbatch scripts/eval_babyai.sh
```
</details>

<details>
<summary><b>ScienceWorld</b> (90 tasks, 16 task types)</summary>

```bash
SA_ENV=scienceworld python eval/eval_alfworld.py \
    --model_type dream --model_path $MODEL_PATH \
    --agent sketch_and_act \
    --adapters "gen=checkpoints/scienceworld/sketch/gen,\
search=checkpoints/scienceworld/sketch/search,\
fill=checkpoints/scienceworld/sketch/fill,\
tag=checkpoints/scienceworld/revise/tag,\
span=checkpoints/scienceworld/revise/span" \
    --detector revise \
    --explore --max_steps 50 --output_path results/scienceworld.json

# Slurm:  sbatch scripts/eval_scienceworld.sh
```
</details>

<details>
<summary><b>BFCL</b> (multi-turn function calling)</summary>

```bash
# Start DiffuAgent inference server + run BFCL evaluation
sbatch scripts/eval_bfcl.sh
# See bfcl/handlers/ENV_CONFIG.md for full setup
```
</details>

```bash
# Print results summary
python eval/eval_report.py results/alfworld.json
```

---

## Training from Scratch

Build tokenized training data first (`training/build_data.py`), then train each adapter role:

```bash
# All 5 roles on one node (Slurm):
SA_ENV=alfworld sbatch scripts/train.sh

# Individual role (torchrun):
torchrun --nproc_per_node 4 training/train_sft.py \
    --model /path/to/DreamReasoner-8B \
    --train data/tok_sketch_gen_train.jsonl \
    --dev   data/tok_sketch_gen_dev.jsonl \
    --out   checkpoints/alfworld/sketch/gen \
    --stage sketch \
    --lora_r 64 --lora_alpha 128 --epochs 3 --lr 1e-4
```

Roles: `sketch` (gen / search / fill) · `revise` (tag / span)

---

## Repository Structure

```
sketch-and-act/
├── sketch_and_act/        # Core library
│   ├── pipeline.py        # Sketch-and-Act pipeline (orchestrates all three phases)
│   ├── sketch.py          # Phase 1+2: plan sketch generation + grounding
│   ├── sketch_me.py       # Phase 1+2: BabyAI / ScienceWorld variant
│   ├── revise.py          # Phase 3: token-level KEEP/FIX repair
│   ├── executor.py        # Action execution + object explorer
│   ├── failure_detector.py
│   ├── plan_parser.py
│   ├── plan_representation.py
│   ├── models/            # dLLM wrappers (DreamReasoner-8B, LLaDA-8B)
│   ├── envs/              # Environment specs (ALFWorld, BabyAI, ScienceWorld)
│   ├── llm/               # Qwen3 executor agent
│   ├── prompts/
│   └── configs/           # Model YAML configs
├── training/              # SFT training
│   ├── train_sft.py       # LoRA fine-tuning script
│   ├── build_data.py      # Tokenized training data builder
│   ├── sketch_data.py     # Sketch-phase training examples
│   ├── revise_data.py     # Revise-phase training examples
│   └── formats.py         # Canvas / token-layout builders
├── eval/
│   ├── eval_alfworld.py   # Unified eval script (ALFWorld · BabyAI · ScienceWorld)
│   └── eval_report.py     # Results summary
├── bfcl/                  # BFCL integration
│   ├── da_server.py       # DiffuAgent inference server (FastAPI)
│   ├── register.py        # Register handler with BFCL leaderboard
│   └── handlers/
├── scripts/               # Slurm batch scripts
└── requirements.txt
```

---

## Citation

```bibtex
@article{zhou2026sketchandact,
  title   = {Sketch-and-Act: Rethinking Planning for Diffusion Language Agents},
  author  = {Chengwei Zhou and Zhaoyan Jia and Massoud Pedram and Gourav Datta},
  journal = {arXiv preprint arXiv:2612.21593},
  year    = {2026},
}
```

---

## Acknowledgement

This work was supported in part by Advanced Micro Devices, Inc. under the AMD University Program's AI & HPC Cluster.
