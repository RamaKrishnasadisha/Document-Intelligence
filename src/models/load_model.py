"""
Load Qwen2.5-1.5B-Instruct with 4-bit NF4 quantisation and attach LoRA adapters.

The base model is loaded frozen (4-bit). Trainable LoRA adapters are injected
via PEFT. The combination is the core of QLoRA.

Key T4-specific choices:
  - ``compute_dtype=float16`` (not bfloat16 — no T4 support).
  - ``device_map="cuda:0"`` (not ``"auto"`` — Qwen2.5 + 4-bit can spuriously
    split layers across devices with ``"auto"``).
"""

from typing import Optional, Tuple

import torch
from peft import PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from src.models.lora_config import LoRATrainingConfig


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_base_model(
    model_id: str,
    quantise: bool = True,
    use_double_quant: bool = True,
    compute_dtype: str = "float16",
    device_map: str = "cuda:0",
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Load the quantised base model and its tokeniser.

    Parameters
    ----------
    model_id : str
        Hugging Face model name (e.g. ``"Qwen/Qwen2.5-1.5B-Instruct"``).
    quantise : bool
        If True, load in 4-bit NF4. If False, load in FP16 (not recommended
        for T4 — OOM risk).
    use_double_quant : bool
        Use NF4 double quantisation (saves ~0.5 GB).
    compute_dtype : str
        One of ``"float16"`` (T4-compatible) or ``"bfloat16"`` (not on T4).
    device_map : str
        ``"cuda:0"`` for single-GPU.

    Returns
    -------
    Tuple[PreTrainedModel, PreTrainedTokenizerBase]
        ``(model, tokenizer)``. Model is in eval mode.

    Notes
    -----
    The model is returned in evaluation mode. Call ``model.train()`` when
    entering the training loop.

    Raises
    ------
    ValueError
        If ``compute_dtype="bfloat16"`` (T4 has no BF16 tensor cores).
    ImportError
        If ``bitsandbytes`` is not installed (needed for 4-bit loading).
    """
    # Guard: BF16 is not supported on T4 (sm75)
    if compute_dtype not in ("float16", "fp16", torch.float16):
        raise ValueError(
            f"compute_dtype='{compute_dtype}' is not supported on T4 (sm75). "
            "Use 'float16'."
        )

    tokenizer = get_tokenizer(model_id)

    if quantise:
        quant_config = _build_quant_config(
            use_double_quant=use_double_quant,
            compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quant_config,
            device_map=device_map,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map=device_map,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )

    model.eval()
    return model, tokenizer


def load_lora_model(
    base_model: PreTrainedModel,
    lora_config: "LoraConfig",  # noqa: F821
) -> PeftModel:
    """
    Wrap the quantised base model with LoRA adapters.

    Parameters
    ----------
    base_model : PreTrainedModel
        Output of ``load_base_model`` (4-bit quantised).
    lora_config : LoraConfig
        PEFT ``LoraConfig`` built by ``build_peft_lora_config()``.

    Returns
    -------
    PeftModel
        The model with trainable LoRA adapters injected. Only adapter
        parameters have ``requires_grad=True``.

    Notes
    -----
    After wrapping, call ``peft_model.print_trainable_parameters()`` to
    verify the param count (expect ~4.7M for r=16 on Q/K/V/O).
    """
    peft_model = get_peft_model(base_model, lora_config)
    return peft_model


def load_adapter_checkpoint(
    base_model: PreTrainedModel,
    checkpoint_path: str,
) -> PeftModel:
    """
    Load a previously-saved LoRA adapter checkpoint for inference/eval.

    Parameters
    ----------
    base_model : PreTrainedModel
        The *same* quantised base model (must match the one used during
        training — same model_id, same quantization config).
    checkpoint_path : str
        Path to a PEFT checkpoint directory (containing
        ``adapter_config.json`` and ``adapter_model.safetensors``).

    Returns
    -------
    PeftModel
        The base model + loaded LoRA adapters, ready for inference.
    """
    peft_model = PeftModel.from_pretrained(base_model, checkpoint_path)
    peft_model.eval()
    return peft_model


def get_tokenizer(model_id: str) -> PreTrainedTokenizerBase:
    """
    Load the tokeniser for Qwen2.5, ensuring pad token is set.

    Qwen2.5's tokeniser does not set ``pad_token`` by default. We set it
    to ``eos_token`` so dynamic padding works correctly.

    Parameters
    ----------
    model_id : str
        Hugging Face model name.

    Returns
    -------
    PreTrainedTokenizerBase
        Tokeniser with ``pad_token = eos_token``.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# ---------------------------------------------------------------------------
# Quantisation config builder
# ---------------------------------------------------------------------------


def _build_quant_config(
    use_double_quant: bool = True,
    compute_dtype: str = "float16",
) -> BitsAndBytesConfig:
    """
    Build the NF4 quantisation configuration.

    Parameters
    ----------
    use_double_quant : bool
        Enable double quantisation (zero-point + scaling factor in FP8).
    compute_dtype : str
        Computation dtype for dequantised weights during forward/backward.

    Returns
    -------
    BitsAndBytesConfig
    """
    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    compute = dtype_map.get(compute_dtype, torch.float16)

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute,
        bnb_4bit_use_double_quant=use_double_quant,
    )
