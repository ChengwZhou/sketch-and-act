"""
Transformers version compatibility utilities for LLaDA / DreamReasoner models.

Key design principle
--------------------
We NEVER call ``model.generate()`` / ``GenerationMixin``.
Instead we call ``model(x).logits`` directly inside a standalone masked-diffusion
sampling loop — the same approach used in the reference LLaDA inference scripts.
This bypasses every transformers-version issue around GenerationMixin.

Loading patches are still needed because ``AutoModel.from_pretrained`` internals
changed across transformers versions.

Public API
----------
    safe_load_model(path, *, torch_dtype, device_map)  -> nn.Module
    safe_load_tokenizer(path)                          -> PreTrainedTokenizer
    safe_apply_chat_template(tok, messages, ...)       -> str
    safe_generate(model, input_ids, **kwargs)          -> torch.Tensor
    get_mask_token_id(tokenizer, default)              -> int
"""
from __future__ import annotations

import inspect
import logging
import numpy as np
from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# 0. Attention masks.  DreamReasoner-8B is a *block-diffusion* model: its
#    modeling file sets ``is_causal=True`` and SDPA falls back to a purely
#    causal mask whenever ``attention_mask`` is None.  Every forward pass must
#    therefore pass an explicit mask: block-causal (blocks aligned at absolute
#    position 0, as in the official generation_utils) or all-ones for
#    full-canvas (bidirectional) scoring/infilling.  ``SA_ATTN=causal``
#    restores the old (buggy) behaviour for reproducing earlier runs.
# ──────────────────────────────────────────────────────────────────────────────
import os as _os


def block_causal_mask(L: int, block: int, device) -> Optional[torch.Tensor]:
    """(1, L, L) bool mask; position i attends j iff block(j) <= block(i)."""
    if _os.environ.get("SA_ATTN", "") == "causal":
        return None
    b = torch.arange(L, device=device) // max(1, block)
    return (b[None, :] <= b[:, None])[None]


def full_mask(L: int, device) -> Optional[torch.Tensor]:
    if _os.environ.get("SA_ATTN", "") == "causal":
        return None
    return torch.ones(1, L, L, dtype=torch.bool, device=device)


def dlm_logits(model, ids: torch.Tensor, block: Optional[int] = None) -> torch.Tensor:
    """Forward with the right attention mask (block=None -> bidirectional)."""
    if str(getattr(getattr(model, "config", None), "model_type", "")).lower() != "dream":
        return model(input_ids=ids).logits  # LLaDA etc.: natively bidirectional
    L = ids.shape[1]
    m = full_mask(L, ids.device) if block is None or block >= L else block_causal_mask(L, block, ids.device)
    if m is not None and ids.shape[0] > 1:
        m = m.expand(ids.shape[0], -1, -1)
    return model(input_ids=ids, attention_mask=m).logits


def dlm_logits_at(model, ids: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Bidirectional forward returning logits only at positions ``keep``
    ([B, len(keep), V]); avoids materialising [B, L, V] for batched scoring."""
    if str(getattr(getattr(model, "config", None), "model_type", "")).lower() != "dream":
        return model(input_ids=ids).logits[:, keep]
    L = ids.shape[1]
    m = full_mask(L, ids.device)
    if m is not None and ids.shape[0] > 1:
        m = m.expand(ids.shape[0], -1, -1)
    try:
        return model(input_ids=ids, attention_mask=m, logits_to_keep=keep).logits
    except TypeError:
        return model(input_ids=ids, attention_mask=m).logits[:, keep]


# ──────────────────────────────────────────────────────────────────────────────
# 1. Model loading patches
# ──────────────────────────────────────────────────────────────────────────────

def _patch_model_config(model) -> None:
    """Inject config attributes that transformers ≥ 4.46 / 5.x accesses during
    model initialisation.  Custom dLLM configs may not define them.
    """
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    for attr, val in {
        "use_cache": False,
        "is_encoder_decoder": False,
        "output_attentions": False,
        "output_hidden_states": False,
    }.items():
        if not hasattr(cfg, attr):
            setattr(cfg, attr, val)
            logger.debug("[compat] Injected config.%s=%r", attr, val)


def _inject_all_tied_weights_keys(model_instance) -> None:
    """Add ``all_tied_weights_keys`` property + patch ``tie_weights`` on the
    model class if either is missing / incompatible (transformers ≥ 4.46).
    """
    cls = type(model_instance)

    # all_tied_weights_keys
    # Always inject on the concrete class (not just when absent from the MRO).
    # Returning an empty dict prevents the base PreTrainedModel.tie_weights from
    # iterating over {key: None} pairs and calling get_parameter(None), which
    # raises AttributeError: 'NoneType' has no attribute 'rpartition'.
    # DreamReasoner / LLaDA are diffusion models — they do not tie
    # embedding ↔ lm_head weights, so skipping the tie is correct.
    if "all_tied_weights_keys" not in cls.__dict__:
        cls.all_tied_weights_keys = property(lambda self: {})
        logger.debug("[compat] Injected all_tied_weights_keys into %s", cls.__name__)

    # tie_weights kwarg stripping
    _patch_tie_weights(cls)


def _patch_tie_weights(cls) -> None:
    """Wrap cls.tie_weights to silently drop kwargs the custom model doesn't accept
    (e.g. ``missing_keys``, ``recompute_mapping`` added in transformers ≥ 4.46).
    """
    if getattr(cls, "_compat_tie_weights_patched", False):
        return

    original_tie = cls.__dict__.get("tie_weights") or getattr(cls, "tie_weights", None)
    if original_tie is None:
        return

    try:
        sig = inspect.signature(original_tie)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            cls._compat_tie_weights_patched = True
            return
        accepted = frozenset(params.keys()) - {"self"}
    except (ValueError, TypeError):
        return

    def _safe_tie_weights(self, **kwargs):
        dropped = set(kwargs) - accepted
        if dropped:
            logger.debug("[compat] tie_weights: dropping %s", dropped)
        return original_tie(self, **{k: v for k, v in kwargs.items() if k in accepted})

    cls.tie_weights = _safe_tie_weights
    cls._compat_tie_weights_patched = True
    logger.debug("[compat] Patched tie_weights on %s", cls.__name__)


@contextmanager
def _patched_loading():
    """Monkey-patch PreTrainedModel internals for the duration of from_pretrained."""
    from transformers import modeling_utils as _mu

    patches: list[tuple] = []

    _orig_move = getattr(_mu.PreTrainedModel, "_move_missing_keys_from_meta_to_device", None)
    if _orig_move is not None:
        def _patched_move(self, missing_keys, *args, **kwargs):
            _inject_all_tied_weights_keys(self)
            return _orig_move(self, missing_keys, *args, **kwargs)
        _mu.PreTrainedModel._move_missing_keys_from_meta_to_device = _patched_move
        patches.append((_mu.PreTrainedModel, "_move_missing_keys_from_meta_to_device", _orig_move))

    _orig_finalize = getattr(_mu.PreTrainedModel, "_finalize_model_loading", None)
    if _orig_finalize is not None:
        raw = _mu.PreTrainedModel.__dict__.get("_finalize_model_loading")
        is_cm = isinstance(raw, classmethod)
        if is_cm:
            @classmethod
            def _patched_finalize(cls, model, load_config, loading_info):
                _inject_all_tied_weights_keys(model)
                return _orig_finalize.__func__(cls, model, load_config, loading_info)
        else:
            def _patched_finalize(self, *args, **kwargs):
                _inject_all_tied_weights_keys(self)
                return _orig_finalize(self, *args, **kwargs)
        _mu.PreTrainedModel._finalize_model_loading = _patched_finalize
        patches.append((_mu.PreTrainedModel, "_finalize_model_loading", raw))

    try:
        yield
    finally:
        for owner, name, original in patches:
            if original is None:
                try:
                    delattr(owner, name)
                except AttributeError:
                    pass
            else:
                setattr(owner, name, original)


def safe_load_model(
    model_path: str,
    *,
    trust_remote_code: bool = True,
    torch_dtype: Optional[torch.dtype] = None,
    device_map: Optional[str] = None,
    **kwargs,
) -> AutoModel:
    """Load a HuggingFace model tolerating transformers version mismatches."""
    import transformers as _tf
    _tf_major = int(_tf.__version__.split(".")[0])

    load_kw: dict = dict(trust_remote_code=trust_remote_code, **kwargs)
    if torch_dtype is not None:
        # transformers ≥ 5.x renamed torch_dtype → dtype
        load_kw["dtype" if _tf_major >= 5 else "torch_dtype"] = torch_dtype
    if device_map is not None:
        load_kw["device_map"] = device_map

    with _patched_loading():
        try:
            model = AutoModel.from_pretrained(model_path, **load_kw)
            _patch_model_config(model)
            return model
        except AttributeError as exc:
            if "all_tied_weights_keys" not in str(exc):
                raise

    logger.warning("[compat] all_tied_weights_keys persisted; retrying with low_cpu_mem_usage=False")
    fallback_kw = {k: v for k, v in load_kw.items() if k != "device_map"}
    fallback_kw["low_cpu_mem_usage"] = False
    with _patched_loading():
        model = AutoModel.from_pretrained(model_path, **fallback_kw)
        _patch_model_config(model)
        return model


def safe_load_tokenizer(
    model_path: str,
    *,
    trust_remote_code: bool = True,
    **kwargs,
) -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code, **kwargs
    )


# ──────────────────────────────────────────────────────────────────────────────
# 2. Chat template
# ──────────────────────────────────────────────────────────────────────────────

def safe_apply_chat_template(
    tokenizer,
    messages: list,
    *,
    add_generation_prompt: bool = True,
    tokenize: bool = False,
    enable_thinking: Optional[bool] = None,
) -> str:
    """Apply chat template with graceful fallbacks for older transformers.

    Args:
        enable_thinking: If False, suppress the <think> reasoning preamble
            (Qwen3 / DreamReasoner-style thinking models).  Pass False for
            DreamReasoner to avoid the model spending all generation tokens on
            chain-of-thought text before the structured plan.  None = do not
            pass the flag (default behaviour for LLaDA and non-thinking models).
    """
    fn = getattr(tokenizer, "apply_chat_template", None)
    if fn is None:
        return _manual_chat_format(messages, add_generation_prompt)

    # Build kwargs incrementally, dropping unsupported ones on TypeError.
    base_kw: dict = dict(tokenize=tokenize, add_generation_prompt=add_generation_prompt)
    if enable_thinking is not None:
        base_kw["enable_thinking"] = enable_thinking

    try:
        return fn(messages, **base_kw)
    except TypeError as exc:
        err = str(exc)
        # Drop enable_thinking if not supported by this tokenizer version.
        if "enable_thinking" in err and enable_thinking is not None:
            base_kw.pop("enable_thinking")
            try:
                return fn(messages, **base_kw)
            except TypeError:
                pass
        elif "add_generation_prompt" not in err and "tokenize" not in err:
            raise

    try:
        text = fn(messages, tokenize=tokenize)
    except TypeError:
        text = fn(messages)

    if isinstance(text, list):
        text = tokenizer.decode(text)

    if add_generation_prompt:
        asst = getattr(tokenizer, "bos_token", "") or ""
        text = text.rstrip() + "\n" + asst
    return text


def _manual_chat_format(messages: list, add_generation_prompt: bool) -> str:
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            parts.append(f"<|system|>\n{content}")
        elif role == "user":
            parts.append(f"<|user|>\n{content}")
        elif role == "assistant":
            parts.append(f"<|assistant|>\n{content}")
        else:
            parts.append(content)
    if add_generation_prompt:
        parts.append("<|assistant|>")
    return "\n".join(parts)


# ──────────────────────────────────────────────────────────────────────────────
# 3. Standalone MDM generation  (never calls model.generate())
# ──────────────────────────────────────────────────────────────────────────────
# Ported from the reference LLaDA inference scripts; calls model(x).logits
# directly, completely bypassing GenerationMixin and all transformers-version
# compatibility issues around generate().

def _add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Gumbel-max sampling for MDM.  Uses float64 per the LLaDA paper."""
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def _get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """Pre-compute how many tokens to unmask per step (linear noise schedule)."""
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer = torch.zeros(
        mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64
    ) + base
    for i in range(mask_num.size(0)):
        num_transfer[i, :remainder[i]] += 1
    return num_transfer


@torch.no_grad()
def _mdm_generate(
    model,
    input_ids: torch.Tensor,
    steps: int = 128,
    gen_length: int = 512,
    block_size: int = 4,
    temperature: float = 0.,
    cfg_scale: float = 0.,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    mask_start: Optional[int] = None,
    mask_end: Optional[int] = None,
) -> torch.Tensor:
    """Block-decoding MDM generation (LLaDA paper style).

    At each of ``steps`` denoising steps the model does one full forward pass,
    then unmasks the ``block_size`` highest-confidence MASK positions.
    Total tokens generated = steps * block_size = fill_len.

    Uses integer-index assignment (``state[b, positions] = tokens``) instead
    of boolean masked-scatter, which silently fails on some CUDA/PyTorch builds.

    Two modes
    ---------
    Generation  (mask_start / mask_end are None):
        Appends ``gen_length`` [MASK] tokens after the prompt, then denoises.
        Expects: steps * block_size == gen_length.

    Infilling   (mask_start and mask_end are given):
        Denoises positions [mask_start, mask_end) only; everything else is fixed.
        Expects: steps * block_size == (mask_end - mask_start).
    """
    device = input_ids.device
    B = input_ids.shape[0]

    if mask_start is not None and mask_end is not None:
        # ── Infilling mode ───────────────────────────────────────────────
        state = input_ids.clone().to(device)
        fill_start = mask_start
        fill_end   = mask_end
    else:
        # ── Generation mode ──────────────────────────────────────────────
        prompt_len = input_ids.shape[1]
        state = torch.full(
            (B, prompt_len + gen_length),
            mask_id, dtype=torch.long, device=device,
        )
        state[:, :prompt_len] = input_ids.clone()
        fill_start = prompt_len
        fill_end   = prompt_len + gen_length

    fill_len = fill_end - fill_start

    # Clamp steps so we never try to unmask more tokens than exist
    steps = min(steps, fill_len)

    logger.info(
        "[mdm] block decode: fill_start=%d fill_end=%d fill_len=%d "
        "steps=%d block_size=%d mask_id=%d",
        fill_start, fill_end, fill_len, steps, block_size, mask_id,
    )

    for step in range(steps):
        # ── Forward pass ─────────────────────────────────────────────────
        logits = dlm_logits(model, state)  # (B, seq_len, vocab), full canvas

        # ── Predict x0 for the fill region ───────────────────────────────
        fill_logits = logits[:, fill_start:fill_end, :]  # (B, fill_len, vocab)

        if temperature == 0.:
            fill_x0 = fill_logits.argmax(dim=-1)          # (B, fill_len)
            fill_conf = fill_logits.softmax(dim=-1).max(dim=-1).values  # (B, fill_len)
        else:
            # Gumbel-max sampling (float64 for precision, same as LLaDA paper)
            lf = fill_logits.to(torch.float64)
            u  = torch.rand_like(lf)
            sampled = (lf.exp() / (-u.log()).pow(temperature))
            fill_x0   = sampled.argmax(dim=-1)             # (B, fill_len)
            fill_conf = sampled.softmax(dim=-1).max(dim=-1).values

        # ── Confidence mask: only consider still-masked positions ─────────
        fill_state = state[:, fill_start:fill_end]          # (B, fill_len)
        is_masked  = (fill_state == mask_id)                # (B, fill_len) bool
        # Set confidence of already-unmasked positions to -inf so topk skips them
        conf_masked = torch.where(is_masked, fill_conf,
                                  fill_conf.new_full((), float('-inf')))

        # ── Pick top block_size positions to unmask this step ────────────
        k = min(block_size, int(is_masked[0].sum().item()))
        if k == 0:
            break  # nothing left to unmask

        _, topk_local = conf_masked.topk(k, dim=-1)  # (B, k) indices in fill region

        # ── Assign tokens using integer indices (safe, no bool scatter) ───
        for b in range(B):
            abs_positions = topk_local[b] + fill_start          # absolute in state
            tokens        = fill_x0[b][topk_local[b]]           # predicted tokens
            state[b, abs_positions] = tokens                    # integer-index assign

        if step == 0 or step == steps - 1:
            logger.info(
                "[mdm] step=%d still_mask=%d",
                step, (state[0, fill_start:fill_end] == mask_id).sum().item(),
            )

    logger.info(
        "[mdm final] still_mask=%d unique(first10)=%s",
        (state[0, fill_start:fill_end] == mask_id).sum().item(),
        state[0, fill_start:fill_end].unique().tolist()[:10],
    )
    return state


@torch.no_grad()
def ltr_block_generate(
    model,
    input_ids: torch.Tensor,
    *,
    gen_length: int = 512,
    block_size: int = 4,
    gen_steps: int = 128,
    temperature: float = 0.,
    threshold: float = 0.95,
    mask_id: int = 126336,
    stop_fn=None,
    stop_token_ids=None,
) -> torch.Tensor:
    """Left-to-right block generation for diffusion plan generation (Table A.11).

    Scheduling
    ----------
    Tokens are committed block by block from left to right.  Within each block,
    tokens are committed in parallel whenever their predicted confidence exceeds
    ``threshold`` (0.95).  A block may therefore require *multiple* forward
    passes before all its positions are committed.  Only after the current block
    is fully committed does the pointer advance to the next block.

    This matches the paper description: "Left-to-right block scheduling with
    parallel confidence-based token unmasking within each block."

    Parameters
    ----------
    gen_steps:  Total budget of forward passes across all blocks.  With
                block_size=4 and gen_length=512 this gives 128 steps / 128
                blocks = 1 pass per block on average; blocks that need extra
                passes consume from the shared budget.
    threshold:  Confidence threshold for committing a position (default 0.95).
                If no position in the current block exceeds the threshold, the
                single most-confident masked position is committed (fallback to
                avoid stalling).
    """
    device = input_ids.device
    B = input_ids.shape[0]
    prompt_len = input_ids.shape[1]

    # Build state: [prompt | MASK * gen_length]
    state = torch.full(
        (B, prompt_len + gen_length), mask_id, dtype=torch.long, device=device
    )
    state[:, :prompt_len] = input_ids

    # Blocks live on the absolute grid (multiples of block_size from 0), as
    # in DreamReasoner training/decoding; the first generation block may be
    # shorter because it shares its grid cell with the end of the prompt.
    total = prompt_len + gen_length
    first = prompt_len // block_size
    n_blocks = (total + block_size - 1) // block_size - first

    def _blk(i):
        s0 = max(prompt_len, (first + i) * block_size)
        return s0, min((first + i + 1) * block_size, total)

    current_block = 0
    # Every block needs >= 1 forward pass, so a total budget below n_blocks
    # silently degrades the tail to one-shot argmax.  Treat ``gen_steps`` as a
    # floor and allow up to one pass per token in the worst case.
    gen_steps = max(gen_steps, gen_length)
    stop_token_ids = set(stop_token_ids or [])
    stopped_early = False

    logger.info(
        "[ltr] gen_length=%d block_size=%d n_blocks=%d gen_steps=%d threshold=%.2f",
        gen_length, block_size, n_blocks, gen_steps, threshold,
    )

    for step in range(gen_steps):
        if current_block >= n_blocks:
            break

        blk_start, blk_end = _blk(current_block)
        # block-causal forward over [0, blk_end): later (all-mask) blocks are
        # invisible, exactly as in DreamReasoner's own block decoding
        logits     = dlm_logits(model, state[:, :blk_end], block_size)
        blk_logits = logits[:, blk_start:blk_end, :]       # (B, blk_len, vocab)

        if temperature == 0.:
            tokens = blk_logits.argmax(dim=-1)              # (B, blk_len)
            conf   = blk_logits.softmax(dim=-1).max(dim=-1).values
        else:
            lf     = blk_logits.to(torch.float64)
            u      = torch.rand_like(lf)
            sampled = lf.exp() / (-u.log()).pow(temperature)
            tokens = sampled.argmax(dim=-1)
            conf   = sampled.softmax(dim=-1).max(dim=-1).values

        is_masked = (state[:, blk_start:blk_end] == mask_id)   # (B, blk_len)
        commit    = is_masked & (conf >= threshold)              # (B, blk_len)

        # Fallback: if threshold not met for any masked position, commit the
        # single most-confident one to ensure progress.
        if not commit.any():
            masked_conf = torch.where(is_masked, conf, conf.new_full((), float('-inf')))
            best = masked_conf.argmax(dim=-1)                    # (B,)
            for b in range(B):
                if is_masked[b].any():
                    state[b, blk_start + best[b].item()] = tokens[b, best[b].item()]
        else:
            for b in range(B):
                for pos in range(blk_end - blk_start):
                    if commit[b, pos]:
                        state[b, blk_start + pos] = tokens[b, pos]

        # Advance to next block once all positions in current block are committed
        if (state[:, blk_start:blk_end] == mask_id).sum() == 0:
            logger.debug("[ltr] block %d/%d done at step %d", current_block, n_blocks, step)
            current_block += 1
            # Early stop: EOS/pad committed, or caller's stop condition met
            blk_tokens = set(state[0, blk_start:blk_end].tolist())
            if (stop_token_ids & blk_tokens) or (
                stop_fn is not None and stop_fn(state[0, prompt_len:blk_end])
            ):
                stopped_early = True
                # Fill the unused tail with the first stop token (or mask->pad)
                fill_tok = next(iter(stop_token_ids)) if stop_token_ids else mask_id
                state[:, blk_end:] = fill_tok
                logger.info("[ltr] early stop after block %d/%d (step %d)",
                            current_block, n_blocks, step)
                break

    if current_block < n_blocks and not stopped_early:
        logger.warning(
            "[ltr] gen_steps budget exhausted with %d/%d blocks remaining; "
            "filling rest with argmax",
            n_blocks - current_block, n_blocks,
        )
        # Flush remaining MASK positions with a single forward pass per block
        while current_block < n_blocks:
            blk_start, blk_end = _blk(current_block)
            logits = dlm_logits(model, state[:, :blk_end], block_size)
            state[:, blk_start:blk_end] = logits[:, blk_start:blk_end, :].argmax(dim=-1)
            current_block += 1

    logger.info(
        "[ltr final] still_mask=%d",
        (state[0, prompt_len:] == mask_id).sum().item(),
    )
    return state


def safe_generate(model, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
    """Standalone MDM generation — never calls model.generate().

    Accepts the same kwargs as the planners pass:
        steps, gen_length, block_size, temperature, cfg_scale, remasking,
        mask_start, mask_end, mask_id,
        (RelaxedConfidence kwargs eta_min/kappa/radius are accepted but ignored
         for LLaDA; DreamReasoner uses them via the same loop as low_confidence)
    """
    return _mdm_generate(
        model,
        input_ids,
        steps=kwargs.get("steps", 128),
        gen_length=kwargs.get("gen_length", 512),
        block_size=kwargs.get("block_size", 4),
        temperature=kwargs.get("temperature", 0.),
        cfg_scale=kwargs.get("cfg_scale", 0.),
        remasking=kwargs.get("remasking", "low_confidence"),
        mask_id=kwargs.get("mask_id", 126336),
        mask_start=kwargs.get("mask_start", None),
        mask_end=kwargs.get("mask_end", None),
    )


# ──────────────────────────────────────────────────────────────────────────────
# 4. Mask token ID discovery
# ──────────────────────────────────────────────────────────────────────────────

_DEFAULT_MASK_ID = 126336


def get_mask_token_id(tokenizer, default: int = _DEFAULT_MASK_ID) -> int:
    """Robustly discover the [MASK] token ID from a tokenizer.

    For LLaDA / DreamReasoner the MDM mask token is 126336 ("<|mask|>").
    The base tokenizer (Qwen2 / LLaMA-3) may also expose a "[MASK]" token
    at a much lower index (e.g. 71607) which is the WRONG token for masked
    diffusion — we must not use it.

    Fallback order
    --------------
    1. vocab lookup for <|mask|> only (the LLaDA / DreamReasoner MDM token)
    2. tokenizer.mask_token_id — only accepted when id >= 100_000 (heuristic:
       the MDM token was added on top of the base vocab, so its index is high)
    3. encode(tokenizer.mask_token) — only accepted when id >= 100_000
    4. default (126336 for LLaDA / DreamReasoner)

    Steps 2–3 are intentionally skipped for low-index values to avoid picking
    up base-vocab "[MASK]" tokens that the dLLM was not trained with.
    """
    # Step 1: look for the LLaDA-style mask token in the full vocabulary
    try:
        vocab = tokenizer.get_vocab()
        if "<|mask|>" in vocab:
            mid = int(vocab["<|mask|>"])
            logger.info("[compat] get_mask_token_id: vocab['<|mask|>'] = %d", mid)
            return mid
    except Exception:
        pass

    # Step 2: tokenizer.mask_token_id — only trust high-index values
    raw_mid = getattr(tokenizer, "mask_token_id", None)
    if raw_mid is not None and int(raw_mid) >= 100_000:
        logger.info("[compat] get_mask_token_id: tokenizer.mask_token_id = %d", raw_mid)
        return int(raw_mid)

    # Step 3: encode the mask_token string — only trust high-index values
    mask_str = getattr(tokenizer, "mask_token", None)
    if mask_str:
        try:
            ids = tokenizer.encode(mask_str, add_special_tokens=False)
            if ids and int(ids[0]) >= 100_000:
                logger.info("[compat] get_mask_token_id: encode(%r) = %d", mask_str, ids[0])
                return int(ids[0])
        except Exception:
            pass

    # Step 4: default (126336 for LLaDA / DreamReasoner)
    logger.info("[compat] get_mask_token_id: using default %d", default)
    return default


# ──────────────────────────────────────────────────────────────────────────────
# 5. Full-canvas infilling with RelaxedConfidence (paper A.4.1 / Table A.11)
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def relaxed_infill(
    model,
    input_ids: torch.Tensor,
    *,
    mask_start: int,
    mask_end: int,
    mask_id: int,
    threshold: float = 0.95,
    eta_min: float = 0.7,
    kappa: float = 0.7,
    radius: int = 4,
    max_steps: Optional[int] = None,
    temperature: float = 0.0,
    banned_token_ids=None,
):
    """Iterative any-order infilling of ``[mask_start, mask_end)``.

    Each forward pass commits every masked position whose confidence is
    >= ``threshold``; a position with confidence >= ``eta_min`` is also
    committed when its neighbourhood (``radius`` positions each side) is
    reliable, i.e. the mean of neighbour confidences (already-committed
    neighbours count as 1.0) is >= ``kappa``.  At least one position is
    committed per pass.  Unlike the old ``_mdm_generate`` path (block_size=256
    -> the whole region committed in ONE pass) this actually iterates.

    Returns (state, token_conf) where token_conf[i] is the confidence with
    which fill position i was committed.
    """
    state = input_ids.clone()
    L = mask_end - mask_start
    max_steps = max_steps or L
    committed_conf = torch.zeros(L, device=state.device, dtype=torch.float32)
    banned = list(banned_token_ids or [])

    for step in range(max_steps):
        fill = state[0, mask_start:mask_end]
        is_masked = fill == mask_id
        if not is_masked.any():
            break
        logits = dlm_logits(model, state)[0, mask_start:mask_end].float()  # full canvas
        if banned:
            logits[:, banned] = float("-inf")
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            x0 = torch.multinomial(probs, 1).squeeze(-1)
            conf = probs.gather(-1, x0[:, None]).squeeze(-1)
        else:
            probs = torch.softmax(logits, dim=-1)
            conf, x0 = probs.max(dim=-1)

        # neighbour support: committed neighbours count as fully reliable
        eff = torch.where(is_masked, conf, torch.ones_like(conf))
        k = 2 * radius + 1
        pad = torch.nn.functional.pad(eff[None, None], (radius, radius), value=1.0)
        win_sum = torch.nn.functional.avg_pool1d(pad, k, stride=1)[0, 0] * k
        support = (win_sum - eff) / (k - 1)

        commit = is_masked & ((conf >= threshold) | ((conf >= eta_min) & (support >= kappa)))
        if not commit.any():
            masked_conf = torch.where(is_masked, conf, torch.full_like(conf, -1.0))
            commit = torch.zeros_like(is_masked)
            commit[masked_conf.argmax()] = True
        idx = commit.nonzero(as_tuple=True)[0]
        state[0, mask_start + idx] = x0[idx]
        committed_conf[idx] = conf[idx]

    return state, committed_conf


@torch.no_grad()
def relaxed_infill_multi(
    model, input_ids: torch.Tensor, spans, *, mask_id: int, threshold: float = 0.95,
    eta_min: float = 0.7, kappa: float = 0.7, radius: int = 4,
    max_steps: Optional[int] = None, temperature: float = 0.0,
):
    """RelaxedConfidence infilling of several masked spans jointly (one
    bidirectional canvas).  Neighbour support is computed within each span.
    Returns (state, [per-span committed confidences])."""
    state = input_ids.clone()
    pos = torch.cat([torch.arange(a, b, device=state.device) for a, b in spans])
    seg = torch.cat([torch.full((b - a,), k, device=state.device) for k, (a, b) in enumerate(spans)])
    committed = torch.zeros(len(pos), device=state.device, dtype=torch.float32)
    max_steps = max_steps or len(pos)
    k = 2 * radius + 1
    for _ in range(max_steps):
        is_masked = state[0, pos] == mask_id
        if not is_masked.any():
            break
        logits = dlm_logits(model, state)[0, pos].float()
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            x0 = torch.multinomial(probs, 1).squeeze(-1)
            conf = probs.gather(-1, x0[:, None]).squeeze(-1)
        else:
            conf, x0 = torch.softmax(logits, dim=-1).max(dim=-1)
        eff = torch.where(is_masked, conf, torch.ones_like(conf))
        support = torch.zeros_like(eff)
        for j in range(len(spans)):
            sel = seg == j
            e = eff[sel]
            pad = torch.nn.functional.pad(e[None, None], (radius, radius), value=1.0)
            win = torch.nn.functional.avg_pool1d(pad, k, stride=1)[0, 0] * k
            support[sel] = (win - e) / (k - 1)
        commit = is_masked & ((conf >= threshold) | ((conf >= eta_min) & (support >= kappa)))
        if not commit.any():
            mc = torch.where(is_masked, conf, torch.full_like(conf, -1.0))
            commit = torch.zeros_like(is_masked)
            commit[mc.argmax()] = True
        idx = commit.nonzero(as_tuple=True)[0]
        state[0, pos[idx]] = x0[idx]
        committed[idx] = conf[idx]
    out, off = [], 0
    for a, b in spans:
        out.append(committed[off: off + (b - a)]); off += b - a
    return state, out
