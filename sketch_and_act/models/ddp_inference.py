"""
Multi-GPU DDP wrapper for Plan-and-Patch planners.

Supports two parallelism modes:

Mode 1 - device_map="auto" (model parallelism):
    Single process; Hugging Face Accelerate spreads model layers across all
    available GPUs automatically. No torch.distributed required. This is the
    default mode and works out of the box without torchrun.

Mode 2 - torch.distributed data parallelism:
    Multiple processes launched via:
        torchrun --nproc_per_node=N eval_alfworld.py --ddp ...
    Each rank handles a disjoint subset of tasks. Results are gathered on rank 0.

Usage:
    # Mode 1 (device_map auto)
    wrapper = DDPPlannerWrapper(planner_cls, config, mode="device_map_auto")
    plan = wrapper.generate_plan(goal, obs, actions)

    # Mode 2 (torchrun)
    wrapper = DDPPlannerWrapper(planner_cls, config, mode="ddp")
    # Each rank calls wrapper.generate_plan() independently on its shard
"""
from __future__ import annotations
import logging
import os
from typing import Any, Dict, List, Optional, Type

from .base_planner import BasePlanner

logger = logging.getLogger(__name__)


class DDPPlannerWrapper:
    """Wraps a BasePlanner subclass for multi-GPU inference.

    Args:
        planner_cls:  A BasePlanner subclass (DreamPlanner or LLaDAPlanner).
        config:       Configuration dict passed to planner_cls.from_config().
        mode:         "device_map_auto" or "ddp".
        n_gpus:       Number of GPUs (used in device_map_auto mode to set
                      CUDA_VISIBLE_DEVICES if needed).
    """

    def __init__(
        self,
        planner_cls: Type[BasePlanner],
        config: dict,
        mode: str = "device_map_auto",
        n_gpus: int = 1,
    ) -> None:
        self.mode = mode
        self.n_gpus = n_gpus
        self._planner: Optional[BasePlanner] = None

        if mode == "device_map_auto":
            self._init_device_map_auto(planner_cls, config)
        elif mode == "ddp":
            self._init_ddp(planner_cls, config)
        else:
            raise ValueError(f"Unknown DDP mode: {mode!r}. Use 'device_map_auto' or 'ddp'.")

    # ------------------------------------------------------------------ #
    # Mode 1: device_map="auto"                                           #
    # ------------------------------------------------------------------ #

    def _init_device_map_auto(self, planner_cls: Type[BasePlanner], config: dict) -> None:
        """Load model with device_map="auto" for automatic layer sharding."""
        import torch
        from .compat import safe_load_model, safe_load_tokenizer

        model_path = config["model_path"]
        dtype_str = config.get("dtype", "bfloat16")
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype_str, torch.bfloat16)

        logger.info(f"[device_map_auto] Loading model from {model_path} across {self.n_gpus} GPU(s)")

        tokenizer = safe_load_tokenizer(model_path)
        model = safe_load_model(
            model_path,
            torch_dtype=torch_dtype,
            device_map="auto",
        )
        model.eval()

        # Patch the planner_cls instance to use the shared model/tokenizer
        # instead of loading again. We do this by constructing a minimal
        # planner and replacing its model/tokenizer attributes.
        planner = planner_cls.__new__(planner_cls)
        # Copy config attributes
        gen_cfg = config.get("generation", {})
        repair_cfg = config.get("repair", {})
        planner.model_path = model_path
        planner.device = "auto"
        planner.torch_dtype = torch_dtype
        planner.gen_block_size = gen_cfg.get("block_size", 4)
        planner.gen_threshold = gen_cfg.get("confidence_threshold", 0.95)
        planner.gen_steps = gen_cfg.get("steps", 128)
        planner.max_gen_length = gen_cfg.get("max_gen_length", 1024)
        planner.gen_temperature = gen_cfg.get("temperature", 0.0)
        planner.repair_block_size = repair_cfg.get("block_size", 256)
        planner.repair_threshold = repair_cfg.get("confidence_threshold", 0.95)
        planner.repair_eta_min = repair_cfg.get("eta_min", 0.7)
        planner.repair_kappa = repair_cfg.get("kappa", 0.7)
        planner.repair_radius = repair_cfg.get("radius", 4)
        planner.repair_steps = repair_cfg.get("steps", 128)
        planner.canvas_multiplier = repair_cfg.get("canvas_multiplier", 2)
        planner.tokenizer = tokenizer
        planner.model = model
        from .compat import safe_apply_chat_template, safe_generate, get_mask_token_id
        planner.mask_id = get_mask_token_id(tokenizer)

        # Monkey-patch _generate to not send input_ids to a specific device
        # since device_map=auto handles placement internally
        def _generate_auto(messages: List[dict], gen_length: int) -> str:
            import torch as _torch
            text = safe_apply_chat_template(tokenizer, messages)
            input_ids = tokenizer(text, return_tensors="pt").input_ids
            first_device = next(model.parameters()).device
            input_ids = input_ids.to(first_device)
            prompt_len = input_ids.shape[1]
            output_ids = safe_generate(
                model,
                input_ids,
                steps=planner.gen_steps,
                gen_length=gen_length,
                block_size=planner.gen_block_size,
                temperature=planner.gen_temperature,
            )
            generated = output_ids[0][prompt_len:]
            return tokenizer.decode(generated, skip_special_tokens=True)

        import types
        planner._generate = types.MethodType(
            lambda self, messages, gen_length: _generate_auto(messages, gen_length),
            planner,
        )

        self._planner = planner
        logger.info("[device_map_auto] Planner ready")

    # ------------------------------------------------------------------ #
    # Mode 2: torch.distributed DDP                                       #
    # ------------------------------------------------------------------ #

    def _init_ddp(self, planner_cls: Type[BasePlanner], config: dict) -> None:
        """Initialize torch.distributed and load model on the local rank's GPU."""
        import torch
        import torch.distributed as dist

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")

        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"

        logger.info(f"[DDP] rank={dist.get_rank()}, local_rank={local_rank}, device={device}")

        # Override device in config
        cfg = dict(config)
        cfg["device"] = device

        self._planner = planner_cls.from_config(cfg)
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        logger.info(f"[DDP] rank {self.rank}/{self.world_size} ready")

    # ------------------------------------------------------------------ #
    # Delegation                                                          #
    # ------------------------------------------------------------------ #

    def generate_plan(self, goal: str, initial_obs: str, available_actions: str) -> str:
        """Delegate to the wrapped planner's generate_plan()."""
        return self._planner.generate_plan(goal, initial_obs, available_actions)

    def repair_plan(
        self,
        prefix: str,
        suffix: str,
        repair_context: dict,
        gen_length: Optional[int] = None,
    ) -> str:
        """Delegate to the wrapped planner's repair_plan()."""
        return self._planner.repair_plan(prefix, suffix, repair_context, gen_length)

    def detect_failure(
        self,
        goal: str,
        plan_text: str,
        execution_history: List[dict],
        failure_feedback: str,
    ) -> dict:
        """Delegate to the wrapped planner's detect_failure()."""
        return self._planner.detect_failure(
            goal, plan_text, execution_history, failure_feedback
        )

    # ------------------------------------------------------------------ #
    # DDP task sharding helpers                                           #
    # ------------------------------------------------------------------ #

    def get_rank(self) -> int:
        """Return current process rank (0 for non-DDP modes)."""
        if self.mode == "ddp":
            import torch.distributed as dist
            return dist.get_rank() if dist.is_initialized() else 0
        return 0

    def get_world_size(self) -> int:
        """Return number of parallel processes (1 for non-DDP modes)."""
        if self.mode == "ddp":
            import torch.distributed as dist
            return dist.get_world_size() if dist.is_initialized() else 1
        return 1

    def get_task_shard(self, task_indices: List[int]) -> List[int]:
        """Return the subset of task_indices assigned to this rank."""
        rank = self.get_rank()
        world_size = self.get_world_size()
        return [idx for i, idx in enumerate(task_indices) if i % world_size == rank]

    def gather_results(self, local_results: List[dict]) -> Optional[List[dict]]:
        """Gather results from all ranks to rank 0 (DDP mode only).

        Returns the full list on rank 0, None on other ranks.
        Non-DDP mode returns local_results directly.
        """
        if self.mode != "ddp":
            return local_results

        import torch
        import torch.distributed as dist

        if not dist.is_initialized():
            return local_results

        import pickle
        serialized = pickle.dumps(local_results)
        tensor = torch.ByteTensor(list(serialized))
        size = torch.tensor([len(serialized)], dtype=torch.long)

        # Gather sizes
        sizes = [torch.zeros(1, dtype=torch.long) for _ in range(self.world_size)]
        dist.all_gather(sizes, size)

        max_size = max(s.item() for s in sizes)
        padded = torch.zeros(max_size, dtype=torch.uint8)
        padded[: len(serialized)] = tensor

        gathered = [torch.zeros(max_size, dtype=torch.uint8) for _ in range(self.world_size)]
        dist.all_gather(gathered, padded)

        if self.rank == 0:
            all_results = []
            for i, (buf, sz) in enumerate(zip(gathered, sizes)):
                data = pickle.loads(bytes(buf[: sz.item()].tolist()))
                all_results.extend(data)
            return all_results
        return None


def build_planner(model_type: str, config: dict, ddp: bool = False, n_gpus: int = 1) -> Any:
    """Factory: build the appropriate planner given model_type and flags.

    Args:
        model_type: "dream" or "llada"
        config:     Configuration dict (from YAML)
        ddp:        If True, wrap in DDPPlannerWrapper with mode="ddp"
        n_gpus:     Number of GPUs for device_map_auto mode

    Returns:
        A BasePlanner instance or DDPPlannerWrapper
    """
    from .dream_planner import DreamPlanner
    from .llada_planner import LLaDAPlanner

    cls_map = {
        "dream": DreamPlanner,
        "llada": LLaDAPlanner,
    }
    planner_cls = cls_map.get(model_type.lower())
    if planner_cls is None:
        raise ValueError(f"Unknown model_type: {model_type!r}. Use 'dream' or 'llada'.")

    if ddp:
        return DDPPlannerWrapper(planner_cls, config, mode="ddp", n_gpus=n_gpus)

    multi_gpu_cfg = config.get("multi_gpu", {})
    gpu_mode = multi_gpu_cfg.get("mode", "device_map_auto")

    if n_gpus > 1 or gpu_mode == "device_map_auto":
        return DDPPlannerWrapper(planner_cls, config, mode="device_map_auto", n_gpus=n_gpus)

    # Single GPU: load directly
    return planner_cls.from_config(config)
