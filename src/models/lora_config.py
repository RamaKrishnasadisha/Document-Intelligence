"""
Build a ``PEFT LoraConfig`` and training-parameter config from a YAML/JSON dict.

The ``LoRATrainingConfig`` dataclass is the single typed representation of
all experiment parameters — model loading, quantization, LoRA hyperparams,
training loop, and tracking.

Usage::

    import yaml
    from src.models.lora_config import build_lora_config

    with open("configs/default.yaml") as f:
        cfg = build_lora_config(yaml.safe_load(f))
"""

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Consolidated config dataclass
# ---------------------------------------------------------------------------


@dataclass
class LoRATrainingConfig:
    """
    Consolidated config for LoRA-based training.

    Every field has a default so partial configs can be merged.
    """

    # ---------- Model ----------
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    """Hugging Face model identifier."""

    # ---------- Quantisation ----------
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    """One of ``"nf4"`` (recommended) or ``"fp4"``."""
    bnb_4bit_compute_dtype: str = "float16"
    """Must be ``"float16"`` for T4 (no BF16 support)."""
    bnb_4bit_use_double_quant: bool = True
    """Double quantisation — saves ~0.5 GB."""

    # ---------- LoRA ----------
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Optional[List[str]] = None
    """e.g. ``["q_proj", "k_proj", "v_proj", "o_proj"]``."""
    bias: str = "none"

    # ---------- Training ----------
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-4
    warmup_steps: int = 50
    lr_scheduler_type: str = "cosine"
    num_train_epochs: int = 3
    max_steps: int = -1
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 200
    save_total_limit: int = 3

    # ---------- Sequence ----------
    max_seq_length: int = 1024
    packing: bool = False

    # ---------- Gradient checkpointing ----------
    gradient_checkpointing: bool = False

    # ---------- Project ----------
    wandb_project: str = "peft-docintel"
    wandb_run_name: Optional[str] = None

    # ---------- Generation (for eval) ----------
    max_new_tokens: int = 256
    do_sample: bool = False
    num_beams: int = 1


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------


def build_lora_config(cfg: Dict[str, Any]) -> LoRATrainingConfig:
    """
    Parse a config dict (from YAML) into a ``LoRATrainingConfig``.

    Unrecognised keys in ``cfg`` are silently ignored (so you can keep
    documentation comments in YAML alongside real fields).

    Parameters
    ----------
    cfg : Dict[str, Any]
        Loaded from a YAML file in ``configs/``.

    Returns
    -------
    LoRATrainingConfig
        Validated config dataclass.

    Raises
    ------
    TypeError
        If any recognised key has an incompatible type.
    """
    # Build a filtered dict: only keys that exist on the dataclass
    valid_keys = {f.name for f in field(LoRATrainingConfig)}  # noqa: F821
    filtered = {k: v for k, v in cfg.items() if k in valid_keys}
    return LoRATrainingConfig(**filtered)


def build_peft_lora_config(cfg: LoRATrainingConfig) -> "LoraConfig":  # noqa: F821
    """
    Build a PEFT ``LoraConfig`` from the training config.

    Parameters
    ----------
    cfg : LoRATrainingConfig
        The experiment config (must have LoRA-related fields set).

    Returns
    -------
    LoraConfig
        Ready to pass to ``get_peft_model()``.
    """
    from peft import LoraConfig

    target_modules = cfg.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
    return LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules,
        bias=cfg.bias,
        task_type="CAUSAL_LM",
    )
