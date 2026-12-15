"""
LLaDA-8B-Instruct planner for Plan-and-Patch.

Structurally identical to DreamPlanner but uses LLaDA-specific model loading.
LLaDA uses the same masked-diffusion generate() API as DreamReasoner, with
some differences in supported generate() kwargs (no RelaxedConfidence kwargs
in earlier checkpoints).

Paper decoding settings from Table A.11 apply equally to both models.
"""
from __future__ import annotations
import logging
import re
from typing import List, Optional

import torch

from .base_planner import BasePlanner
from .compat import (
    safe_load_model, safe_load_tokenizer,
    safe_apply_chat_template, safe_generate, ltr_block_generate, get_mask_token_id,
)
from .dream_planner import _parse_detector_response
from ..plan_parser import extract_plan_from_response

logger = logging.getLogger(__name__)

_DEFAULT_MASK_ID = 126336  # LLaDA mask token id


class LLaDAPlanner(BasePlanner):
    """Planner backed by LLaDA-8B-Instruct (masked diffusion LM).

    LLaDA differs from DreamReasoner mainly in the generate() signature:
    - LLaDA's generate() may not accept RelaxedConfidence kwargs
    - Fallback: standard block decoding is used for repair if RC not supported

    Args: (same as DreamPlanner)
        model_path, dtype, device,
        gen_block_size, gen_threshold, gen_steps, max_gen_length, gen_temperature,
        repair_block_size, repair_threshold, repair_eta_min, repair_kappa,
        repair_radius, repair_steps, canvas_multiplier
    """

    def __init__(
        self,
        model_path: str,
        dtype: str = "bfloat16",
        device: str = "cuda",
        # generation
        gen_block_size: int = 4,
        gen_threshold: float = 0.95,
        gen_steps: int = 128,
        max_gen_length: int = 1024,
        gen_temperature: float = 0.0,
        # repair
        repair_block_size: int = 256,
        repair_threshold: float = 0.95,
        repair_eta_min: float = 0.7,
        repair_kappa: float = 0.7,
        repair_radius: int = 4,
        repair_steps: int = 128,
        canvas_multiplier: int = 2,
    ) -> None:
        self.model_path = model_path
        self.device = device

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self.torch_dtype = dtype_map.get(dtype, torch.bfloat16)

        self.gen_block_size = gen_block_size
        self.gen_threshold = gen_threshold
        self.gen_steps = gen_steps
        self.max_gen_length = max_gen_length
        self.gen_temperature = gen_temperature

        self.repair_block_size = repair_block_size
        self.repair_threshold = repair_threshold
        self.repair_eta_min = repair_eta_min
        self.repair_kappa = repair_kappa
        self.repair_radius = repair_radius
        self.repair_steps = repair_steps
        self.canvas_multiplier = canvas_multiplier

        logger.info(f"Loading LLaDA tokenizer from {model_path}")
        self.tokenizer = safe_load_tokenizer(model_path)
        logger.info(f"Loading LLaDA model ({dtype}) from {model_path}")
        self.model = safe_load_model(model_path, torch_dtype=self.torch_dtype)
        self.model = self.model.to(device).eval()
        logger.info("LLaDA loaded")

        self.mask_id = get_mask_token_id(self.tokenizer, default=_DEFAULT_MASK_ID)

    # ------------------------------------------------------------------ #
    # Plan generation                                                     #
    # ------------------------------------------------------------------ #

    def generate_plan(
        self,
        goal: str,
        initial_obs: str,
        available_actions: str,
    ) -> str:
        """Generate a complete structured plan.

        Uses block-decoding with block_size=4, threshold=0.95 (Table A.11).
        """
        from ..prompts.alfworld_prompts import build_generation_prompt
        messages = build_generation_prompt(goal, initial_obs, available_actions)
        response = self._generate(messages, gen_length=self.max_gen_length)
        return extract_plan_from_response(response)

    # ------------------------------------------------------------------ #
    # Plan repair                                                         #
    # ------------------------------------------------------------------ #

    def repair_plan(
        self,
        prefix: str,
        suffix: str,
        repair_context: dict,
        gen_length: Optional[int] = None,
    ) -> str:
        """Full-canvas RelaxedConfidence infilling repair (paper A.4.3)."""
        if getattr(self, "repair_mode", "relaxed") == "legacy":
            return self._legacy_repair(prefix, suffix, repair_context, gen_length)
        return self._diffusion_repair(prefix, suffix, repair_context, gen_length)

    # ------------------------------------------------------------------ #
    # LLM-based failure detection                                         #
    # ------------------------------------------------------------------ #

    def detect_failure(
        self,
        goal: str,
        plan_text: str,
        execution_history: List[dict],
        failure_feedback: str,
    ) -> dict:
        """Use LLaDA to detect failing steps."""
        from ..prompts.alfworld_prompts import build_failure_detector_prompt
        messages = build_failure_detector_prompt(
            goal=goal,
            plan_text=plan_text,
            execution_history=execution_history,
            failure_feedback=failure_feedback,
        )
        raw = self._generate(messages, gen_length=256)
        return _parse_detector_response(raw)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _stop_token_ids(self) -> List[int]:
        ids = []
        for t in (self.tokenizer.eos_token_id, self.tokenizer.pad_token_id):
            if isinstance(t, int) and t != self.mask_id:
                ids.append(t)
        for name in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(name)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id and tid != self.mask_id:
                ids.append(tid)
        return sorted(set(ids))

    def _plan_end_reached(self, gen_ids) -> bool:
        tail = self.tokenizer.decode(gen_ids[-24:].tolist(), skip_special_tokens=True)
        return re.search(r"\[\s*PLAN[_ ]END", tail) is not None

    def _generate(self, messages: List[dict], gen_length: int) -> str:
        """Left-to-right block generation for LLaDA (Table A.11)."""
        text = safe_apply_chat_template(self.tokenizer, messages)
        input_ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        prompt_len = input_ids.shape[1]

        output_ids = ltr_block_generate(
            self.model,
            input_ids,
            gen_length=gen_length,
            block_size=self.gen_block_size,
            gen_steps=self.gen_steps,
            temperature=self.gen_temperature,
            threshold=self.gen_threshold,
            mask_id=self.mask_id,
            stop_fn=self._plan_end_reached,
            stop_token_ids=self._stop_token_ids(),
        )

        generated = output_ids[0, prompt_len:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    @classmethod
    def from_config(cls, config: dict) -> "LLaDAPlanner":
        """Construct from a YAML-loaded configuration dict."""
        gen_cfg = config.get("generation", {})
        repair_cfg = config.get("repair", {})
        return cls(
            model_path=config["model_path"],
            dtype=config.get("dtype", "bfloat16"),
            device=config.get("device", "cuda"),
            gen_block_size=gen_cfg.get("block_size", 4),
            gen_threshold=gen_cfg.get("confidence_threshold", 0.95),
            gen_steps=gen_cfg.get("steps", 128),
            max_gen_length=gen_cfg.get("max_gen_length", 1024),
            gen_temperature=gen_cfg.get("temperature", 0.0),
            repair_block_size=repair_cfg.get("block_size", 256),
            repair_threshold=repair_cfg.get("confidence_threshold", 0.95),
            repair_eta_min=repair_cfg.get("eta_min", 0.7),
            repair_kappa=repair_cfg.get("kappa", 0.7),
            repair_radius=repair_cfg.get("radius", 4),
            repair_steps=repair_cfg.get("steps", 128),
            canvas_multiplier=repair_cfg.get("canvas_multiplier", 2),
        )
