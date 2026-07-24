"""
Generative inference for structured JSON extraction from receipt OCR text.

Two modes
---------
1. **Single-sample** (``run_inference``) — one OCR text → one JSON string.
2. **Padded-batch** (``run_batch_inference``) — N OCR texts → N JSON strings
   using a single ``model.generate()`` call per batch for maximum throughput.

=============================================================================
Batching strategy under T4 memory constraints
=============================================================================

With a 1.5B model in 4-bit NF4, the base weights occupy ~1.5 GB of VRAM.
During generation the dominant cost is the KV cache:

  For Qwen2.5-1.5B (24 layers, 1536 hidden, 2 KV heads, head_dim=128):
    KV cache per token = 2 × 2 × 128 × 24 × 4 bytes = ~49 KB/token
    At 1024 prompt + 256 generation = 1280 tokens:
      ~63 MB per sample for KV cache

A T4 has 15 GB usable VRAM. With the model using ~1.5 GB, we have ~13 GB
for KV cache + activations.  batch_size=4 → ~250 MB KV cache (comfortable).
batch_size=8 → ~500 MB KV cache (still fine).  batch_size=16 → ~1 GB.

We default to batch_size=4 to leave headroom for:
- Activation memory (intermediate tensors during forward pass)
- A second concurrent process (e.g. data loading, metrics computation)
- Peak memory from the first forward step before the KV cache is filled

If memory is tight, reduce ``batch_size``.  If latency is critical and the
model is the only consumer of VRAM, increase to 8.

=============================================================================
Tokenisation and padding (left-padding for decoder-only models)
=============================================================================

Decoder-only models (Qwen2.5, Llama, GPT, etc.) are **causal language models**:
they generate tokens at the *rightmost* position and attend only to preceding
tokens.  This creates a specific constraint for batched generation:

  RIGHT-PADDING (WRONG)
  ~~~~~~~~~~~~~~~~~~~~~
    [tok_a] [tok_b] [tok_c] [PAD] [PAD]  ← sample A (short)
    [tok_d] [tok_e] [tok_f] [tok_g] [tok_h]  ← sample B (long)

  Sample A generates at position 2 (after ``tok_c``), but the model's output
  logits at position 2 are based only on ``[tok_a, tok_b, tok_c]``.  Position
  3 and 4 are PAD tokens.  The model tries to generate there too, wasting
  compute and potentially producing garbage.  The ``attention_mask`` masks
  PAD *during attention*, but the generation still happens at those positions.

  LEFT-PADDING (CORRECT)
  ~~~~~~~~~~~~~~~~~~~~~~
    [PAD] [PAD] [tok_a] [tok_b] [tok_c]  ← sample A (short)
    [tok_d] [tok_e] [tok_f] [tok_g] [tok_h]  ← sample B (long)

  Now ALL samples generate at position 4 (the rightmost position).  Sample A
  pays attention to ``[PAD, PAD, tok_a, tok_b, tok_c]`` but the PADs are
  masked by ``attention_mask``.  Sample B pays attention to all its tokens.
  Every sample produces output at the *same logical position* — the model's
  forward pass is fully vectorised with no wasted generation.

  THE RULE:  Right-pad for encoder-decoder (T5, BART).
             Left-pad for decoder-only (Qwen, Llama, GPT).

Implementation
~~~~~~~~~~~~~~
Each prompt is tokenised independently, then all sequences in the batch are
left-padded to the longest prompt length (measured in tokens, not characters).
The padding token ID (``tokenizer.pad_token_id``, set to EOS during model
loading) fills the left gap.  ``attention_mask`` is set to 0 for PAD tokens
and 1 for real tokens.

After generation, we slice off the prompt prefix by taking
``output_ids[:, max_prompt_len:]`` — because every sequence in the batch
shares the same rightmost boundary (``max_prompt_len``), this single slice
correctly extracts the generated portion for every sample.

=============================================================================
Decoding strategy: greedy (low-temperature) for structured extraction
=============================================================================

Greedy decoding (``do_sample=False, temperature=1.0, num_beams=1``) is the
default for structured extraction, NOT creative generation.  The rationale:

1. **Determinism**:  Same input → same output every time.  Essential for
   regression testing and debugging.  With sampling, the same OCR text could
   produce different JSON on each run, making it impossible to tell whether a
   code change helped or hurt.

2. **Precision over diversity**:  Structured extraction has one correct answer
   per field.  Sampling would generate diverse outputs (good for dialogue,
   story generation) but harmful here — the model should always pick the
   single most likely field value, not a random one from the probability
   distribution.

3. **Beam search is available**:  If you need higher JSON validity at the
   cost of ~4× latency, set ``num_beams=4``.  Beam search maintains multiple
   candidate sequences and picks the highest-scoring one — useful when the
   model is uncertain about a field value.

=============================================================================
``max_new_tokens`` sizing
=============================================================================

A typical CORD receipt JSON is 100–200 tokens (30–50 fields across 5
categories).  We set ``max_new_tokens=256`` as a safe upper bound:

  - Too low (e.g. 128):  The model runs out of generation budget for
    receipts with many menu items, producing truncated JSON.
  - Too high (e.g. 512):  Wasted compute on every sample.  If no EOS token
    is generated, the model generates exactly this many tokens, then the
    post-processor must handle the truncated trailing content.
  - 256:  Covers the 99th percentile of CORD outputs with headroom.
    The average generation is ~150 tokens, so 256 adds ~100 wasted tokens
    (negligible latency cost since after EOS the model stops).

This is configurable via ``gen_config["max_new_tokens"]``.

=============================================================================
Stop sequences
=============================================================================

The primary stop signal is the EOS token (``<|im_end|>`` for Qwen2.5).
When the model finishes generating the JSON, it emits ``<|im_end|>`` and
``model.generate()`` stops per-sequence.  We decode with
``skip_special_tokens=True``, which strips the EOS token from the output.

We do NOT use ``stop_strings`` or ``stopping_criteria`` hooks — the EOS token
is sufficient for this model family.  For models that don't emit EOS reliably,
pass a ``StoppingCriteria`` via ``gen_config``.

=============================================================================
Post-processing repair rate as reliability signal
=============================================================================

The ``repair_rate`` (fraction of outputs that required heuristic repair to
become valid JSON) is a critical diagnostic.  A high repair rate indicates
that:

  - The model is struggling with JSON syntax (common in zero-shot 1.5B).
  - ``max_new_tokens`` may be too low (truncation causes unbalanced braces).
  - The prompt template may need adjustment.

The repair rate is NOT a direct quality metric (repaired JSON can still have
wrong field values) but a **reliability signal**: if 40% of outputs need
repair, the generation strategy needs attention even if field F1 looks OK.

Full repair statistics are returned by ``postprocess_batch()`` and
``batch_predict()`` in ``pipeline.py``.
"""

from typing import Any, Dict, List, Optional

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.data.prompt_templates import build_prompt


# ---------------------------------------------------------------------------
# Generation configuration
# ---------------------------------------------------------------------------


def default_gen_config() -> Dict[str, Any]:
    """
    Default generation hyperparameters for structured JSON extraction.

    Returns
    -------
    Dict[str, Any]
        Keys include ``max_new_tokens``, ``do_sample``, ``num_beams``,
        ``eos_token_id``, ``pad_token_id``.

    Notes
    -----
    - ``do_sample=False``: greedy decoding for deterministic extraction.
      See module docstring for the rationale against sampling.
    - ``num_beams=1``: no beam search (1× speed).  Set to 4 for higher
      JSON validity at ~4× latency.
    - ``max_new_tokens=256``: safe upper bound for CORD JSON (typical
      output is 100–200 tokens).  Tune for your dataset.
    """
    return {
        "max_new_tokens": 256,
        "do_sample": False,
        "temperature": 1.0,
        "num_beams": 1,
        "eos_token_id": None,  # Filled at call time
        "pad_token_id": None,  # Filled at call time
    }


# ---------------------------------------------------------------------------
# Single-sample inference
# ---------------------------------------------------------------------------


def run_inference(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    ocr_text: str,
    gen_config: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Generate a structured JSON string for a single receipt OCR text.

    Steps
    -----
    1. Build the prompt via ``build_prompt()`` (identity with training).
    2. Apply the chat template (``add_generation_prompt=True``).
    3. Tokenize and move to device.
    4. ``model.generate()`` with no gradient.
    5. Decode the output to a raw string, stripping the prompt prefix.

    Parameters
    ----------
    model : PreTrainedModel
        The quantised base model, optionally with LoRA adapters.
    tokenizer : PreTrainedTokenizerBase
        The model's tokenizer (with ``pad_token`` set).
    ocr_text : str
        Spatially-sorted OCR text from a receipt.
    gen_config : Dict[str, Any], optional
        Overrides for generation parameters. Merged over ``default_gen_config()``.

    Returns
    -------
    str
        Raw generated text (the assistant response **only**, with prompt
        prefix stripped). Pass to ``postprocess.postprocess_single()``.
    """
    # Step 1-2: Build prompt with correct special tokens
    messages = build_prompt(ocr_text)
    model_input = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # Step 3: Tokenize
    inputs = tokenizer(
        model_input,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    # Step 4: Generate
    config = default_gen_config()
    if gen_config:
        config.update(gen_config)
    # Fill token IDs from tokenizer if not overridden
    if config.get("eos_token_id") is None:
        config["eos_token_id"] = tokenizer.eos_token_id
    if config.get("pad_token_id") is None:
        config["pad_token_id"] = tokenizer.pad_token_id

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config["max_new_tokens"],
            do_sample=config["do_sample"],
            temperature=config.get("temperature", 1.0),
            num_beams=config.get("num_beams", 1),
            eos_token_id=config["eos_token_id"],
            pad_token_id=config["pad_token_id"],
        )

    # Step 5: Decode and strip the prompt prefix
    # output_ids[0] includes the prompt tokens + generated tokens.
    # We slice off only the newly generated tokens.
    generated = output_ids[0][input_ids.shape[1]:]
    raw_text = tokenizer.decode(generated, skip_special_tokens=True)

    return raw_text.strip()


# ---------------------------------------------------------------------------
# Padded-batch inference (left-padding for decoder-only models)
# ---------------------------------------------------------------------------


def run_batch_inference(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    ocr_texts: List[str],
    gen_config: Optional[Dict[str, Any]] = None,
    batch_size: int = 4,
) -> List[str]:
    """
    Run inference over a list of OCR texts using true padded batch generation.

    Unlike a sequential loop over ``run_inference()``, this function
    tokenises all prompts in each batch, **left-pads** them to the longest
    sequence length in the batch, and calls ``model.generate()`` **once**
    per batch.  This gives substantially higher throughput on GPU because
    the attention and MLP computations are vectorised across the batch.

    Parameters
    ----------
    model : PreTrainedModel
        The model (quantised, optionally with LoRA adapters).
    tokenizer : PreTrainedTokenizerBase
        Tokenizer with ``pad_token_id`` set.
    ocr_texts : List[str]
        List of OCR texts to process (one per receipt).
    gen_config : Dict[str, Any], optional
        Overrides for generation parameters. Merged over ``default_gen_config()``.
    batch_size : int
        Number of samples per batch.  Default 4 — see module docstring
        for T4 memory analysis.

    Returns
    -------
    List[str]
        One raw generated string per input.  The order matches ``ocr_texts``.
        Pass the full list to ``postprocess.postprocess_batch()``.

    Notes
    -----
    - **Left-padding is critical** for decoder-only models.  See the module
      docstring for an explanation of why right-padding produces garbage.
    - Each batch is padded to the longest *prompt* in that batch, not a
      global maximum.  This minimises wasted tokens for variable-length
      receipts.
    - After generation, we slice ``output_ids[:, max_prompt_len:]`` to
      extract the generated portion.  Because every sequence in the batch
      has the same rightmost prompt boundary (left-padding), this single
      slice correctly extracts all generated texts.
    """
    config = default_gen_config()
    if gen_config:
        config.update(gen_config)
    if config.get("eos_token_id") is None:
        config["eos_token_id"] = tokenizer.eos_token_id
    if config.get("pad_token_id") is None:
        config["pad_token_id"] = tokenizer.pad_token_id

    all_outputs: List[str] = []

    for i in range(0, len(ocr_texts), batch_size):
        batch_texts = ocr_texts[i:i + batch_size]

        # ---- 1. Build prompts via build_prompt() (identity with training) ----
        batch_prompts: List[str] = []
        for ocr_text in batch_texts:
            messages = build_prompt(ocr_text)
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            batch_prompts.append(prompt)

        # ---- 2. Tokenise each prompt independently ----
        tokenized = [
            tokenizer(prompt, truncation=True, max_length=1024)
            for prompt in batch_prompts
        ]

        # ---- 3. Left-pad to the longest prompt in this batch ----
        max_prompt_len = max(len(t.input_ids) for t in tokenized)

        batch_input_ids = torch.full(
            (len(batch_texts), max_prompt_len),
            tokenizer.pad_token_id,
            dtype=torch.long,
        )
        batch_attention_mask = torch.zeros(
            (len(batch_texts), max_prompt_len),
            dtype=torch.long,
        )

        for j, t in enumerate(tokenized):
            seq_len = len(t.input_ids)
            batch_input_ids[j, max_prompt_len - seq_len:] = torch.tensor(
                t.input_ids, dtype=torch.long
            )
            batch_attention_mask[j, max_prompt_len - seq_len:] = 1

        batch_input_ids = batch_input_ids.to(model.device)
        batch_attention_mask = batch_attention_mask.to(model.device)

        # ---- 4. Generate (single call per batch) ----
        with torch.no_grad():
            output_ids = model.generate(
                input_ids=batch_input_ids,
                attention_mask=batch_attention_mask,
                max_new_tokens=config["max_new_tokens"],
                do_sample=config["do_sample"],
                temperature=config.get("temperature", 1.0),
                num_beams=config.get("num_beams", 1),
                eos_token_id=config["eos_token_id"],
                pad_token_id=config["pad_token_id"],
            )

        # ---- 5. Decode: slice off prompt tokens ----
        # All prompts end at max_prompt_len (left-padding).
        # Generated tokens start at position max_prompt_len for every sample.
        generated_ids = output_ids[:, max_prompt_len:]
        for j in range(len(batch_texts)):
            raw_text = tokenizer.decode(
                generated_ids[j], skip_special_tokens=True
            )
            all_outputs.append(raw_text.strip())

        if i + len(batch_texts) < len(ocr_texts):
            print(f"    Inference: {i + len(batch_texts)} / {len(ocr_texts)}")

    return all_outputs
