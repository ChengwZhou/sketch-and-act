"""
Plan-and-Patch ALFWorld Evaluation Script.

Evaluates the Plan-and-Patch framework on 134 ALFWorld test tasks using
a diffusion language model (DreamReasoner-8B or LLaDA-8B-Instruct).

Usage (single GPU):
    python eval_alfworld.py \\
        --model_type dream \\
        --model_path /path/to/DreamReasoner-8B \\
        --cfg_path /path/to/agentboard_config.yaml \\
        --output_path results/dream_plan_patch.json \\
        --log_path logs/dream_plan_patch.log

Usage (multi-GPU device_map):
    python eval_alfworld.py \\
        --model_type dream \\
        --model_path /path/to/DreamReasoner-8B \\
        --device_map_auto \\
        --n_gpus 4 \\
        --output_path results/dream_plan_patch.json

Usage (torchrun DDP):
    torchrun --nproc_per_node=4 eval_alfworld.py \\
        --model_type dream \\
        --model_path /path/to/DreamReasoner-8B \\
        --ddp \\
        --output_path results/dream_plan_patch.json
"""
import sys
import os

# Make parent Agentboard package importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import logging
import time
import traceback
from typing import Any, Dict, List, Optional

import yaml

# ------------------------------------------------------------------ #
# Logging setup                                                       #
# ------------------------------------------------------------------ #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("eval_alfworld")

# ALFWorld task type → example prefix mapping (from existing codebase)
PREFIXES = {
    "pick_and_place": "put",
    "pick_clean_then_place": "clean",
    "pick_heat_then_place": "heat",
    "pick_cool_then_place": "cool",
    "look_at_obj": "examine",
    "pick_two_obj": "puttwo",
}


# ------------------------------------------------------------------ #
# Argument parsing                                                    #
# ------------------------------------------------------------------ #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plan-and-Patch evaluation on ALFWorld",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    parser.add_argument(
        "--model_type", choices=["dream", "llada"], default="dream",
        help="Diffusion LM type to use as planner"
    )
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="Local path to the model directory"
    )
    parser.add_argument(
        "--config_path", type=str, default=None,
        help="Path to a YAML config (dream_8b.yaml or llada_8b.yaml). "
             "If not given, defaults are used."
    )
    parser.add_argument(
        "--dtype", type=str, default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Model dtype"
    )

    # Multi-GPU
    parser.add_argument(
        "--ddp", action="store_true",
        help="Enable torch.distributed DDP (launch with torchrun)"
    )
    parser.add_argument(
        "--device_map_auto", action="store_true",
        help="Use device_map='auto' for model parallelism (single process)"
    )
    parser.add_argument(
        "--n_gpus", type=int, default=1,
        help="Number of GPUs for device_map_auto mode"
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device for single-GPU mode"
    )

    # ALFWorld environment
    parser.add_argument(
        "--env_cfg_path", type=str, default=None,
        help="Path to ALFWorld environment YAML config"
    )
    parser.add_argument(
        "--num_exams", type=int, default=134,
        help="Number of ALFWorld test tasks to evaluate (paper: 134)"
    )

    # Pipeline
    parser.add_argument(
        "--max_steps", type=int, default=60,
        help="Max leaf steps per execution attempt (paper: 60)"
    )
    parser.add_argument(
        "--max_repair_attempts", type=int, default=1,
        help="Max repair cycles per episode (paper: 1)"
    )
    # Generation — must satisfy: gen_steps * block_size == max_gen_length
    parser.add_argument(
        "--gen_steps", type=int, default=128,
        help="MDM denoising steps (default: 128). "
             "Must satisfy gen_steps * block_size == max_gen_length."
    )
    parser.add_argument(
        "--block_size", type=int, default=4,
        help="Tokens unmasked per step (default: 4). "
             "Must satisfy gen_steps * block_size == max_gen_length."
    )
    parser.add_argument(
        "--max_gen_length", type=int, default=512,
        help="Tokens to generate for initial plan (default: 512). "
             "Must satisfy gen_steps * block_size == max_gen_length."
    )

    # Qwen3-8B agent (action translation + failure detection + region selection)
    parser.add_argument(
        "--init_plan_cache", type=str, default=None,
        help="Results JSON from a previous run; reuse its initial_plan_text "
             "per task_id instead of regenerating (greedy decode => identical).",
    )
    parser.add_argument(
        "--explore", action="store_true",
        help="Closed-loop recovery in the executor: search for objects, open "
             "containers and retry failed leaves (explorer.py). max_steps then "
             "bounds env actions per attempt.",
    )
    parser.add_argument(
        "--detector", choices=["default", "blame", "oracle", "status", "revise"], default="default",
        help="Idea A: 'blame' = dLLM evidence-conditioned masked-likelihood "
             "blame selects the repair region (replaces Qwen/rule detector; "
             "SA_BLAME_MULTI=1 for the multi-step variant).  'oracle' = region "
             "from the minimal edit set w.r.t. the verified reference plan "
             "(--oracle_refs; upper bound).",
    )
    parser.add_argument("--agent", choices=["pipeline", "sketch_and_act"], default="pipeline",
                        help="holes: plans with holes (defer unknown arguments, search and "
                             "infill them during execution; sketch_and_act/holes.py)")
    parser.add_argument("--adapters", type=str, default=None,
                        help="sketch-and-act agent: role=adapter_dir,... (e.g. gen=..,search=..,fill=..) "
                             "loaded on the base --model_path and switched per role")
    parser.add_argument("--oracle_refs", type=str, default=None,
                        help="refs jsonl (build_data refs_test) for --detector oracle")
    parser.add_argument("--seed", type=int, default=0,
                        help="per-task RNG seed base (executor sampling is stochastic)")
    parser.add_argument("--shard", type=int, default=0,
                        help="this process evaluates tasks i with i %% nshards == shard")
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument(
        "--repair_mode", choices=["relaxed", "legacy"], default="relaxed",
        help="relaxed: iterative RelaxedConfidence infill (fixed); "
             "legacy: original one-shot 2|R| canvas (for A/B)",
    )
    parser.add_argument(
        "--qwen_path", type=str, default=None,
        help=(
            "Path to Qwen3-8B model directory. When set, enables: "
            "(1) LLM-based action translation in the executor, "
            "(2) Qwen3-based failure detection and region selection. "
            "e.g. /work1/gouravdatta/cxz760/models/Qwen3-8B"
        )
    )
    parser.add_argument(
        "--qwen_dtype", type=str, default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Dtype for Qwen3 model (default: bfloat16)"
    )
    # Failure detector (legacy flags, still usable without --qwen_path)
    parser.add_argument(
        "--use_llm_detector", action="store_true",
        help="Use LLM-based failure detector (requires --qwen_path or --detector_model_path)"
    )
    parser.add_argument(
        "--detector_model_path", type=str, default=None,
        help="Path to a separate LLM for failure detection (overrides --qwen_path for detection)"
    )

    # Output
    parser.add_argument(
        "--output_path", type=str, default="results/plan_patch_results.json",
        help="Path to save JSON results"
    )
    parser.add_argument(
        "--log_path", type=str, default="",
        help="Path to save detailed logs (leave empty to use stdout only)"
    )
    parser.add_argument(
        "--continue_from", type=str, default="",
        help="Path to an existing results JSON to continue from (skip completed tasks)"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable DEBUG-level logging"
    )

    args = parser.parse_args()

    # Enforce gen_steps * block_size == max_gen_length
    product = args.gen_steps * args.block_size
    if product != args.max_gen_length:
        parser.error(
            f"gen_steps ({args.gen_steps}) * block_size ({args.block_size}) "
            f"= {product} ≠ max_gen_length ({args.max_gen_length}).\n"
            f"  Adjust so that gen_steps * block_size == max_gen_length."
        )
    return args


# ------------------------------------------------------------------ #
# Config loading                                                      #
# ------------------------------------------------------------------ #

def _default_config(
    model_type: str,
    model_path: str,
    dtype: str,
    device: str,
    gen_steps: int = 128,
    block_size: int = 4,
    max_gen_length: int = 512,
) -> dict:
    """Build a default config dict matching the YAML schemas."""
    return {
        "model_type": model_type,
        "model_path": model_path,
        "dtype": dtype,
        "device": device,
        "generation": {
            "block_size": block_size,
            "confidence_threshold": 0.95,
            "steps": gen_steps,
            "max_gen_length": max_gen_length,
            "temperature": 0.0,
        },
        "repair": {
            "block_size": block_size,
            "confidence_threshold": 0.95,
            "eta_min": 0.7,
            "kappa": 0.7,
            "radius": 4,
            "steps": gen_steps,
            "canvas_multiplier": 2,
        },
        "multi_gpu": {
            "mode": "device_map_auto",
            "n_gpus": 1,
        },
    }


def load_config(args: argparse.Namespace) -> dict:
    """Load or build the planner configuration."""
    if args.config_path and os.path.exists(args.config_path):
        with open(args.config_path, "r") as f:
            config = yaml.safe_load(f)
        config["model_path"] = args.model_path
        config.setdefault("dtype", args.dtype)
        config.setdefault("device", args.device)
        logger.info(f"Loaded config from {args.config_path}")
    else:
        config = _default_config(
            model_type=args.model_type,
            model_path=args.model_path,
            dtype=args.dtype,
            device=args.device,
            gen_steps=args.gen_steps,
            block_size=args.block_size,
            max_gen_length=args.max_gen_length,
        )
        logger.info("Using default config (no --config_path provided)")

    # CLI args always override YAML values for generation params
    config["generation"]["steps"] = args.gen_steps
    config["generation"]["block_size"] = args.block_size
    config["generation"]["max_gen_length"] = args.max_gen_length
    config["repair"]["steps"] = args.gen_steps
    config["repair"]["block_size"] = args.block_size
    return config


# ------------------------------------------------------------------ #
# Planner construction                                                #
# ------------------------------------------------------------------ #

def build_planner(args: argparse.Namespace, config: dict) -> Any:
    """Construct the appropriate planner based on CLI flags."""
    from sketch_and_act.models.ddp_inference import DDPPlannerWrapper, build_planner as _bp
    from sketch_and_act.models.dream_planner import DreamPlanner
    from sketch_and_act.models.llada_planner import LLaDAPlanner

    cls_map = {"dream": DreamPlanner, "llada": LLaDAPlanner}
    planner_cls = cls_map[args.model_type]

    if args.ddp:
        logger.info("Building DDP planner (torch.distributed)")
        return DDPPlannerWrapper(planner_cls, config, mode="ddp", n_gpus=args.n_gpus)
    elif args.device_map_auto or args.n_gpus > 1:
        logger.info(f"Building device_map=auto planner ({args.n_gpus} GPU(s))")
        return DDPPlannerWrapper(
            planner_cls, config, mode="device_map_auto", n_gpus=args.n_gpus
        )
    else:
        logger.info(f"Building single-GPU planner on {args.device}")
        return planner_cls.from_config(config)


# ------------------------------------------------------------------ #
# ALFWorld environment loading                                        #
# ------------------------------------------------------------------ #

class _AlfWorldEnvWrapper:
    """Normalises ALFWorld's batched TextWorld interface.

        reset()          -> ([obs_string], info)   next game in the split
        reset_to(idx)    -> ([obs_string], info)   game ``idx`` of the split
        reset_same()     -> ([obs_string], info)   reload the current game
        step(action)     -> (obs_string, float, bool, info)

    ``reset_to``/``reset_same`` build a fresh single-game TextWorld env for
    the requested game file, so repair re-execution really happens on the
    SAME task (the old counter-decrement hack silently advanced to the next
    task) and task indices stay aligned when resuming or sharding.

    ``admissible_commands`` holds the env's valid commands for the current
    state; the executor uses it to snap near-miss actions.
    """

    def __init__(self, env: Any, alfred: Any = None) -> None:
        self._env = env              # batch env iterating over the split
        self._alfred = alfred        # AlfredTWEnv (has config + game_files)
        self._single = None          # single-game env currently in use
        self.current_gamefile: Optional[str] = None
        self.admissible_commands: List[str] = []

    # -- helpers ---------------------------------------------------------
    @property
    def _active(self):
        return self._single if self._single is not None else self._env

    def _update_info(self, info) -> None:
        if not isinstance(info, dict):
            return
        adm = info.get("admissible_commands")
        if adm is not None:
            self.admissible_commands = list(adm[0] if adm and isinstance(adm[0], (list, tuple)) else adm)
        gf = info.get("extra.gamefile")
        if isinstance(gf, (list, tuple)):
            gf = gf[0] if gf else None
        if gf:  # info often has [None]; never clobber a known gamefile
            self.current_gamefile = gf

    def _close_single(self) -> None:
        if self._single is not None:
            try:
                self._single.close()
            except Exception:
                pass
            self._single = None

    @property
    def game_files(self) -> List[str]:
        return list(getattr(self._alfred, "game_files", []) or [])

    def _load_game(self, gamefile: str):
        if self._alfred is None:
            raise RuntimeError("reset_to/reset_same need the AlfredTWEnv handle")
        self._close_single()
        saved = self._alfred.game_files
        try:
            self._alfred.game_files = [gamefile]
            self._single = self._alfred.init_env(batch_size=1)
        finally:
            self._alfred.game_files = saved
        # info never carries 'extra.gamefile' (not in requested infos), so
        # record it here; otherwise reset_same() silently loads the NEXT game.
        self.current_gamefile = gamefile
        obs, info = self._single.reset()
        if not isinstance(obs, (list, tuple)):
            obs = [obs]
        self._update_info(info)
        return obs, info

    # -- public API ------------------------------------------------------
    def reset(self):
        self._close_single()
        obs, info = self._env.reset()
        if not isinstance(obs, (list, tuple)):
            obs = [obs]
        self._update_info(info)
        return obs, info

    def reset_to(self, idx: int):
        return self._load_game(self.game_files[idx])

    def reset_same(self):
        if self.current_gamefile is None:
            logger.warning("[env] reset_same: no current game file; using reset()")
            return self.reset()
        return self._load_game(self.current_gamefile)

    def step(self, action: str):
        obs, rewards, dones, info = self._active.step([action])
        obs_s   = obs[0]     if isinstance(obs,     (list, tuple)) else obs
        reward  = rewards[0] if isinstance(rewards, (list, tuple)) else rewards
        done    = dones[0]   if isinstance(dones,   (list, tuple)) else dones
        self._update_info(info)
        return obs_s, float(reward), bool(done), info


def load_alfworld_env(env_cfg_path: Optional[str]) -> Any:
    """Load the ALFWorld environment directly via the ``alfworld`` package.

    Requires ``pip install alfworld[full]``.  The env config YAML must
    contain at least::

        env:
          type: AlfredTWEnv        # or AlfredDeTWEnv for BUTLER
          ...

    Returns an :class:`_AlfWorldEnvWrapper` around the native env.
    """
    try:
        import alfworld.agents.environment as _alf_env  # noqa: F401
    except ImportError:
        raise ImportError(
            "The 'alfworld' package is not installed.\n"
            "Install it with:\n"
            "  pip install alfworld[full]\n"
            "or:\n"
            "  git clone https://github.com/alfworld/alfworld\n"
            "  pip install -e './alfworld[full]'\n"
            "Then download the data:  alfworld-download"
        )

    # Resolve config path: explicit > package default > env var
    if not env_cfg_path or not os.path.exists(env_cfg_path):
        # Try the config bundled with the alfworld package
        import alfworld as _alf_pkg
        _pkg_root = os.path.dirname(_alf_pkg.__file__)
        _candidates = [
            os.path.join(_pkg_root, "agents", "config", "base_config.yaml"),
            os.path.join(_pkg_root, "agents", "config", "eval_config.yaml"),
            # ALFWORLD_DATA env var path
            os.path.join(os.environ.get("ALFWORLD_DATA", ""), "base_config.yaml"),
        ]
        for _c in _candidates:
            if _c and os.path.exists(_c):
                env_cfg_path = _c
                logger.info(f"Auto-detected ALFWorld config: {env_cfg_path}")
                break
        else:
            raise FileNotFoundError(
                f"ALFWorld config not found (searched: {_candidates}).\n"
                "Pass --env_cfg_path pointing to a config.yaml, or set ALFWORLD_DATA."
            )

    with open(env_cfg_path, "r") as f:
        env_cfg = yaml.safe_load(f)
    logger.info(f"Loaded ALFWorld env config from {env_cfg_path}")

    env_type = env_cfg.get("env", {}).get("type", "AlfredTWEnv")

    # Try direct attribute on the package, then known submodule locations
    env_cls = getattr(_alf_env, env_type, None)
    if env_cls is None:
        import importlib
        _submod_map = {
            "AlfredTWEnv":     "alfworld.agents.environment.alfred_tw_env",
            "AlfredThorEnv":   "alfworld.agents.environment.alfred_thor_env",
            "AlfredHybridEnv": "alfworld.agents.environment.alfred_hybrid",
        }
        submod_name = _submod_map.get(env_type)
        if submod_name:
            try:
                submod = importlib.import_module(submod_name)
                env_cls = getattr(submod, env_type, None)
            except ImportError:
                pass
    if env_cls is None:
        raise ValueError(
            f"Unknown ALFWorld env type {env_type!r}. "
            f"Direct attrs: {[x for x in dir(_alf_env) if 'Env' in x or 'env' in x.lower()]}"
        )

    split = env_cfg.get("eval_split", "eval_out_of_distribution")
    alfred = env_cls(env_cfg, train_eval=split)
    native_env = alfred.init_env(batch_size=1)
    logger.info(f"ALFWorld env ready: type={env_type}, split={split}")
    return _AlfWorldEnvWrapper(native_env, alfred)


# ------------------------------------------------------------------ #
# Results loading/saving                                              #
# ------------------------------------------------------------------ #

def _seed_everything(seed: int) -> None:
    """Per-task seeding: results do not depend on sharding or resume order."""
    import random
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2 ** 32))
    except ImportError:
        pass
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_existing_results(path: str) -> Dict[str, dict]:
    """Load existing results dict keyed by task_id for continuation."""
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            return {r["task_id"]: r for r in data if "task_id" in r}
        if isinstance(data, dict) and "results" in data:
            return {r["task_id"]: r for r in data["results"] if "task_id" in r}
        return {}
    except Exception as e:
        logger.warning(f"Could not load existing results from {path}: {e}")
        return {}


def save_results(results: List[dict], output_path: str, summary: dict) -> None:
    """Save results and summary to a JSON file."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    payload = {"summary": summary, "results": results}
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Results saved to {output_path}")


# ------------------------------------------------------------------ #
# Metrics                                                             #
# ------------------------------------------------------------------ #

def compute_summary(results: List[dict]) -> dict:
    """Compute aggregate metrics from a list of result dicts."""
    n = len(results)
    if n == 0:
        return {}

    successes = [r["success"] for r in results]
    progress_rates = [r["progress_rate"] for r in results]
    repair_attempted = [r["repair_attempted"] for r in results]
    repair_success = [r["repair_success"] for r in results if r["repair_attempted"]]
    latencies = [r["latency_total"] for r in results]

    n_repair = sum(repair_attempted)
    n_repair_success = sum(repair_success)

    return {
        "n_tasks": n,
        "success_rate": sum(successes) / n,
        "avg_progress_rate": sum(progress_rates) / n,
        "n_repair_attempted": n_repair,
        "repair_attempt_rate": n_repair / n if n > 0 else 0.0,
        "repair_success_rate": n_repair_success / n_repair if n_repair > 0 else 0.0,
        "avg_latency_total": sum(latencies) / n if latencies else 0.0,
    }


# ------------------------------------------------------------------ #
# Main evaluation loop                                               #
# ------------------------------------------------------------------ #

def run_evaluation(args: argparse.Namespace) -> None:
    """Main evaluation loop: run Plan-and-Patch on ALFWorld tasks."""
    from sketch_and_act.executor import ALFWorldExecutor
    from sketch_and_act.failure_detector import FailureDetector
    from sketch_and_act.pipeline import PlanAndPatchPipeline
    from sketch_and_act.prompts.alfworld_prompts import ALFWORLD_ACTION_GRAMMAR

    # ----------------------------------------------------------------
    # Build planner
    # ----------------------------------------------------------------
    config = load_config(args)
    planner = build_planner(args, config)
    planner.repair_mode = args.repair_mode
    logger.info(f"Repair mode: {args.repair_mode} | Explore: {args.explore} | "
                f"Detector: {args.detector}")
    _plan_cache = {}
    if args.init_plan_cache:
        with open(args.init_plan_cache) as _f:
            _plan_cache = {r["task_id"]: r["initial_plan_text"]
                           for r in json.load(_f)["results"]}
        logger.info(f"Loaded {len(_plan_cache)} cached initial plans")
        _orig_gen = planner.generate_plan
        def _cached_gen(goal, obs, actions, *a, **k):
            cached = getattr(planner, "_cached_plan", None)
            if cached is not None:
                planner._cached_plan = None
                logger.info("[cache] using cached initial plan")
                return cached
            return _orig_gen(goal, obs, actions, *a, **k)
        planner.generate_plan = _cached_gen

    # Determine if we are a DDP worker
    is_ddp = args.ddp
    rank = 0
    world_size = 1
    if is_ddp:
        import torch.distributed as dist
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()

    # ----------------------------------------------------------------
    # Build Qwen3 agent (optional)
    # ----------------------------------------------------------------
    qwen_agent = None
    if args.qwen_path:
        from sketch_and_act.llm.qwen_agent import QwenAgent
        logger.info(f"Loading Qwen3 agent from {args.qwen_path}")
        qwen_agent = QwenAgent(
            model_path=args.qwen_path,
            dtype=args.qwen_dtype,
        )
        logger.info("Qwen3 agent ready")

    # ----------------------------------------------------------------
    # Build pipeline components
    # ----------------------------------------------------------------
    executor = ALFWorldExecutor(
        max_steps=args.max_steps,
        action_translator=qwen_agent,   # None → rule-based mapping
        explore=args.explore,
    )

    # Failure detector: prefer Qwen3 if available, else legacy flags
    use_llm = args.use_llm_detector or (qwen_agent is not None)
    detector_planner = None
    if use_llm:
        if qwen_agent is not None:
            detector_planner = qwen_agent          # Qwen3 for detection + region selection
        elif args.detector_model_path and args.detector_model_path != args.model_path:
            logger.info(f"Loading separate detector LLM from {args.detector_model_path}")
            det_config = _default_config(
                args.model_type, args.detector_model_path, args.dtype, args.device
            )
            from sketch_and_act.models.dream_planner import DreamPlanner
            from sketch_and_act.models.llada_planner import LLaDAPlanner
            det_cls = {"dream": DreamPlanner, "llada": LLaDAPlanner}[args.model_type]
            detector_planner = det_cls.from_config(det_config)
        else:
            detector_planner = planner             # reuse dLLM planner

    oracle_refs = None
    if args.detector == "oracle":
        from sketch_and_act.sft.alfenv import task_id as _tid
        oracle_refs = {}
        with open(args.oracle_refs) as f:
            for line in f:
                r = json.loads(line)
                oracle_refs[_tid(r["gamefile"])] = r
        logger.info(f"Oracle detector: {len(oracle_refs)} reference plans")
    failure_detector = FailureDetector(
        use_llm=use_llm,
        planner=detector_planner,
        blame_planner=planner if args.detector == "blame" else None,
        oracle_refs=oracle_refs,
        status_planner=planner if args.detector == "status" else None,
        edit_planner=planner if args.detector == "revise" else None,
    )
    online_runner = None

    hole_agent = None
    if args.agent == "sketch_and_act":
        from sketch_and_act.sketch import SketchAgent, load_role_adapters
        if args.adapters:
            load_role_adapters(planner, dict(kv.split("=", 1) for kv in args.adapters.split(",")))
            logger.info(f"Holes agent adapters: {args.adapters}")
        from sketch_and_act.envs import is_alfworld as _is_alf
        if _is_alf():
            hole_agent = SketchAgent(planner, executor, max_steps=args.max_steps,
                                   repair_rounds=args.max_repair_attempts)
        else:
            from sketch_and_act.sketch_me import SketchAgentME
            hole_agent = SketchAgentME(planner, executor, max_steps=args.max_steps,
                                     repair_rounds=args.max_repair_attempts)
    pipeline = PlanAndPatchPipeline(
        planner=planner,
        executor=executor,
        failure_detector=failure_detector,
        max_repair_attempts=args.max_repair_attempts,
        available_actions=ALFWORLD_ACTION_GRAMMAR,
        online_runner=online_runner,
    )

    # ----------------------------------------------------------------
    # Load environment
    # ----------------------------------------------------------------
    from sketch_and_act.envs import is_alfworld, name as _env_name, spec as _spec
    me_tasks = None
    if is_alfworld():
        logger.info("Loading ALFWorld environment...")
        env = load_alfworld_env(args.env_cfg_path)
    else:                                   # ScienceWorld / BabyAI: one env per test task
        me_tasks = _spec().list_tasks("test")
        args.num_exams = min(args.num_exams, len(me_tasks)) if args.num_exams else len(me_tasks)
        logger.info(f"{_env_name()}: {len(me_tasks)} test tasks, evaluating {args.num_exams}")

    # ----------------------------------------------------------------
    # Load existing results (for continuation)
    # ----------------------------------------------------------------
    existing_results = load_existing_results(args.continue_from)
    if existing_results:
        logger.info(f"Resuming from {len(existing_results)} existing results")

    # ----------------------------------------------------------------
    # Determine task indices for this rank
    # ----------------------------------------------------------------
    all_indices = list(range(args.num_exams))
    if is_ddp and world_size > 1:
        my_indices = [i for i in all_indices if i % world_size == rank]
        logger.info(f"[rank {rank}] Handling tasks: {my_indices}")
    else:
        my_indices = all_indices
    if args.nshards > 1:
        my_indices = [i for i in my_indices if i % args.nshards == args.shard]
        logger.info(f"[shard {args.shard}/{args.nshards}] tasks: {my_indices}")

    # ----------------------------------------------------------------
    # Main loop
    # ----------------------------------------------------------------
    results: List[dict] = []
    t_eval_start = time.time()

    for task_idx in my_indices:
        task_id = f"alfworld_{task_idx}" if me_tasks is None else _spec().task_id(me_tasks[task_idx])

        # Skip if already completed
        if task_id in existing_results:
            logger.info(f"[{task_id}] Already completed — skipping")
            results.append(existing_results[task_id])
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Task {task_idx + 1}/{args.num_exams}  [{task_id}]")
        logger.info(f"{'='*60}")

        _seed_everything(args.seed * 1_000_003 + task_idx)
        try:
          if me_tasks is not None:
            env = _spec().make_env(me_tasks[task_idx], test=True)
            initial_obs, goal = env.initial_obs, env.goal
            logger.info(f"Goal: {goal}")
            logger.info(f"Initial obs: {initial_obs[:500]}")
            planner._cached_plan = _plan_cache.get(task_id)
            if hole_agent is not None:
                result_dict = hole_agent.run(env, goal, initial_obs, ALFWORLD_ACTION_GRAMMAR, task_id)
            else:
                result_dict = pipeline.run(goal=goal, initial_obs=initial_obs, env=env,
                                           task_id=task_id).to_dict()
            result_dict["gamefile"] = task_id
            result_dict["env_progress"] = env.progress
            if not result_dict.get("success"):      # AgentBoard PR of the final run
                result_dict["progress_rate"] = env.progress
          else:
            # Load game ``task_idx`` explicitly so resume/DDP stay aligned
            ob, info = env.reset_to(task_idx)
            # ALFWorld observation format: multi-line string, second line has goal
            ob_text = "\n".join(ob[0].split("\n\n")[1:]) if isinstance(ob, (list, tuple)) else str(ob)
            ob_lines = ob_text.strip().split("\n")
            initial_obs = ob_lines[0].strip() if ob_lines else ob_text

            # Extract goal
            goal = ""
            for line in ob_lines:
                if "your task is to:" in line.lower():
                    goal = line.split(":", 1)[-1].strip()
                    break
            if not goal:
                goal = ob_text.strip()

            logger.info(f"Goal: {goal}")
            logger.info(f"Initial obs: {initial_obs}")

            # Run Plan-and-Patch
            planner._cached_plan = _plan_cache.get(task_id)
            if hole_agent is not None:
                result_dict = hole_agent.run(env, goal, initial_obs, ALFWORLD_ACTION_GRAMMAR, task_id)
            else:
                pipeline_result = pipeline.run(
                    goal=goal,
                    initial_obs=initial_obs,
                    env=env,
                    task_id=task_id,
                )
                result_dict = pipeline_result.to_dict()
            result_dict["gamefile"] = getattr(env, "current_gamefile", None)

        except Exception as e:
            logger.error(f"[{task_id}] Unexpected error: {e}")
            logger.debug(traceback.format_exc())
            result_dict = {
                "task_id": task_id,
                "goal": "",
                "success": False,
                "progress_rate": 0.0,
                "steps_taken": 0,
                "plan_text": "",
                "initial_plan_text": "",
                "repair_attempted": False,
                "repair_success": False,
                "execution_history": [],
                "failure_info": None,
                "latency_generate": 0.0,
                "latency_execute": 0.0,
                "latency_repair": 0.0,
                "latency_total": 0.0,
                "exit_reason": "env_error",
                "error": str(e),
            }

        results.append(result_dict)

        # Log per-task summary
        logger.info(
            f"[{task_id}] success={result_dict['success']} | "
            f"progress={result_dict['progress_rate']:.3f} | "
            f"steps={result_dict['steps_taken']} | "
            f"repair={result_dict['repair_attempted']} | "
            f"latency={result_dict['latency_total']:.1f}s"
        )

        # Running summary
        n_done = len(results)
        sr = sum(r["success"] for r in results) / n_done
        pr = sum(r["progress_rate"] for r in results) / n_done
        logger.info(
            f"Running metrics ({n_done}/{args.num_exams}): "
            f"SR={sr:.3f}, PR={pr:.3f}"
        )

        # Periodic intermediate save (every 10 tasks)
        if n_done % 10 == 0 and rank == 0:
            summary = compute_summary(results)
            save_results(results, args.output_path + ".partial", summary)

    # ----------------------------------------------------------------
    # DDP: gather results from all ranks
    # ----------------------------------------------------------------
    if is_ddp and world_size > 1:
        import torch.distributed as dist
        import pickle

        # Gather results
        serialized = pickle.dumps(results)
        tensor = __import__("torch").ByteTensor(list(serialized))
        size = __import__("torch").tensor([len(serialized)], dtype=__import__("torch").long)

        sizes = [__import__("torch").zeros(1, dtype=__import__("torch").long) for _ in range(world_size)]
        dist.all_gather(sizes, size)

        max_size = max(s.item() for s in sizes)
        padded = __import__("torch").zeros(max_size, dtype=__import__("torch").uint8)
        padded[:len(serialized)] = tensor

        gathered = [__import__("torch").zeros(max_size, dtype=__import__("torch").uint8)
                    for _ in range(world_size)]
        dist.all_gather(gathered, padded)

        if rank == 0:
            all_results = []
            for buf, sz in zip(gathered, sizes):
                chunk = pickle.loads(bytes(buf[:sz.item()].tolist()))
                all_results.extend(chunk)
            # Sort by task_id
            all_results.sort(key=lambda r: int(r["task_id"].split("_")[-1]))
            results = all_results

    # ----------------------------------------------------------------
    # Save final results (rank 0 only)
    # ----------------------------------------------------------------
    if rank == 0:
        summary = compute_summary(results)
        save_results(results, args.output_path, summary)

        elapsed = time.time() - t_eval_start
        logger.info("\n" + "=" * 60)
        logger.info("FINAL RESULTS")
        logger.info("=" * 60)
        logger.info(f"Tasks evaluated:      {summary.get('n_tasks', 0)}")
        logger.info(f"Success Rate:         {summary.get('success_rate', 0):.3f}")
        logger.info(f"Avg Progress Rate:    {summary.get('avg_progress_rate', 0):.3f}")
        logger.info(f"Repair Attempted:     {summary.get('n_repair_attempted', 0)}")
        logger.info(f"Repair Success Rate:  {summary.get('repair_success_rate', 0):.3f}")
        logger.info(f"Avg Latency:          {summary.get('avg_latency_total', 0):.1f}s")
        logger.info(f"Total wall time:      {elapsed:.1f}s")
        logger.info(f"Results saved to:     {args.output_path}")
        logger.info("=" * 60)


# ------------------------------------------------------------------ #
# Entry point                                                         #
# ------------------------------------------------------------------ #

def main() -> None:
    args = parse_args()

    # Setup file logger if requested
    if args.log_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_path)), exist_ok=True)
        file_handler = logging.FileHandler(args.log_path)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        logging.getLogger().addHandler(file_handler)

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("Plan-and-Patch ALFWorld Evaluation")
    logger.info(f"Planner  : {args.model_type} @ {args.model_path}")
    logger.info(f"Qwen3    : {args.qwen_path or '(disabled — rule-based executor + detector)'}")
    logger.info(
        f"Tasks: {args.num_exams} | Max steps: {args.max_steps} | "
        f"Max repairs: {args.max_repair_attempts}"
    )
    logger.info(
        f"Generation: steps={args.gen_steps} × block_size={args.block_size} "
        f"= {args.max_gen_length} tokens"
    )

    run_evaluation(args)


if __name__ == "__main__":
    main()
