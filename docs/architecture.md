# Architecture: PEFT for Document Intelligence

## Overview

Parameter-efficient fine-tuning (LoRA/QLoRA) of Qwen2.5-1.5B-Instruct for structured extraction from receipts. The system is designed to run on a single NVIDIA T4 (16 GB) GPU — every design decision flows from this constraint.

**Model**: Qwen2.5-1.5B-Instruct (24 layers, 1536 hidden dim, 12 attention heads, 2 KV heads, 1.5B params)
**Dataset**: CORD (Consolidated Receipt Dataset) — ~800 train / ~100 dev / ~100 test, 3-level nested hierarchy, 30+ entity types across 5 top-level categories (menu, total, sub_total, payment_info, void_menu)
**Quantisation**: 4-bit NF4 (normal float 4) via bitsandbytes
**Adapter**: LoRA r=16, α=32, dropout=0.05 on attention projections (q_proj, k_proj, v_proj, o_proj)

---

## System Architecture (5 Flows)

```mermaid
flowchart LR
    subgraph Data["📦 Data Pipeline"]
        A1[CORD ZIP] --> A2[download.py]
        A2 --> A3[clean.py<br/>normalise schema<br/>extract OCR text]
        A3 --> A4[prompt_templates.py<br/>build_prompt]
        A4 --> A5[tokenize.py<br/>label-masked tokenisation]
    end

    subgraph Train["🏋️ Training Pipeline"]
        B1[load_model.py<br/>4-bit NF4 QLoRA] --> B2[lora_config.py<br/>LoRA r=16]
        B2 --> B3[train.py<br/>Trainer + W&B]
        B3 --> B4[Adapter weights<br/>~10 MB]
    end

    subgraph Infer["🔮 Inference Pipeline"]
        C1[generate.py<br/>left-padded batch gen]
        C1 --> C2[postprocess.py<br/>parse → repair → normalise]
        C2 --> C3[pipeline.py<br/>batch_predict]
    end

    subgraph Eval["📊 Evaluation Pipeline"]
        D1[metrics.py<br/>EM • field F1 • schema-val]
        D1 --> D2[evaluate.py<br/>orchestrator + W&B]
    end

    subgraph Compare["📈 Comparison"]
        E1[run_comparison.py]
        E1 --> E2[Markdown table<br/>zero-shot vs LoRA Δ]
    end

    Data --> Train
    Data -->|same build_prompt| Infer
    Train --> Infer
    Infer --> Eval
    Data -->|zero-shot path| Infer
    Eval --> Compare
```

### Flow 1: Data Pipeline (`src/data/`)

```
CORD JSON → normalize_schema → flatten to dot-separated keys
         → extract_ocr_text (spatially-sorted)
         → build_prompt (system + user template)
         → build_full_training_text (add assistant completion)
         → tokenize_with_prompt_masking (-100 for prompt tokens)
```

- `download.py` — Downloads CORD from GitHub, extracts to `data/raw/cord/`, verifies train/dev/test splits.
- `clean.py` — `CORDCategory` frozen dataclass encoding the full CORD schema. `normalize_schema()` flattens the 3-level hierarchy to dot-separated keys (`menu.0.nm`, `total.total_price`). `extract_ocr_text()` concatenates OCR tokens in spatial reading order (top-to-bottom, left-to-right).
- `prompt_templates.py` — **Single source of truth for prompting** (`PROMPT_VERSION`, `PROMPT_HASH`). `build_prompt()` is called identically by training and inference — verified by `test_prompt_identity_train_vs_inference` which compares byte-level output. `build_full_training_text()` appends the assistant completion for training.
- `tokenize.py` — `tokenize_with_prompt_masking()` tokenises the prompt separately to compute the exact label boundary, then masks prompt tokens with `-100`. Returns `input_ids`, `labels`, `attention_mask`.

### Flow 2: Training Pipeline (`src/models/` + `src/train/`)

```
Base model (Qwen2.5-1.5B) → 4-bit NF4 quantisation → prepare_for_kbit_training
→ LoRA adapter (r=16) → get_peft_model → Trainer (FP16, adamw_8bit) → adapter weights
```

- `load_model.py` — `load_base_model()` loads with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)`. Guards against BF16 on T4. `get_tokenizer()` sets `pad_token = eos_token`.
- `lora_config.py` — `LoRATrainingConfig` dataclass with 40+ fields covering model, quantisation, LoRA, training, and tracking parameters. `build_peft_lora_config()` creates `LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj","k_proj","v_proj","o_proj"])`.
- `train.py` — `GPUMetricsCallback` logs memory at each step. Training uses: FP16 (not BF16), AdamW 8-bit, cosine LR with 50-step warmup, LR=2e-4, batch=4 × grad_acc 2 = effective 8, 3 epochs. After training: adapter saved as W&B Artifact.

### Flow 3: Inference Pipeline (`src/inference/`)

```
OCR text → build_prompt → tokenize → model.generate()
→ raw string → parse_json_safe → [repair_and_reparse fallback]
→ normalize_fields → flattened dict
```

- `generate.py` — **Left-padded batch generation** for decoder-only models. `run_batch_inference()` tokenises all prompts in a batch, left-pads to the longest sequence, and calls `model.generate()` once per batch. Greedy decoding (`do_sample=False`) for deterministic extraction. `max_new_tokens=256` (CORD JSON is typically 100-200 tokens). EOS token (`<|im_end|>`) is the stop signal.
- `postprocess.py` — Pipeline: `extract_json_from_text()` (brace-depth tracking with string-aware parsing) → `parse_json_safe()` → `repair_and_reparse()` (4 strategies: trailing commas, single quotes, unbalanced braces, unquoted keys) → `normalize_fields()` (flatten + filter to schema keys). `RepairStats` dataclass tracks `parsed_first_try` / `repaired` / `failed` as a reliability signal.
- `pipeline.py` — `batch_predict()` combines batch inference + post-processing + GPU metrics into a single call. Returns `BatchPredictionResult` with `.summary()`.

### Flow 4: Evaluation Pipeline (`src/eval/`)

```
Raw outputs → postprocess → exact_match + field_f1 + schema_validity
→ per-category F1 + per-field-type F1 → system metrics → W&B
```

- `metrics.py` — Three primary metrics: **Exact Match** (full dict equality), **Per-field F1** (macro-averaged across all field types), **Schema-Validity** (structurally valid JSON with correct keys). Two breakdowns: per-category (`menu`, `total`, etc.) and per-field-type (`menu.*.nm`, `total.total_price`). `SystemMetricsCollector` captures latency/throughput/GPU memory. `ParseRates` shows pre-repair/post-repair/failed breakdown.
- `evaluate.py` — `run_evaluation()` orchestrates: model loading → batch inference → post-processing → metric computation → JSON results file → W&B logging. Supports zero-shot mode (base model only) and LoRA checkpoint evaluation.

### Flow 5: Comparison (`scripts/run_comparison.py`)

```
results/zeroshot/ + results/<lora-run>/ → delta computation → comparison_YYYYMMDD.md
```

Side-by-side Markdown table with zero-shot vs LoRA values and deltas for all metrics, parse rates, category F1, and system performance. Can either combine existing results or run both evaluations from scratch.

---

## Hardware Constraints (T4 sm75)

| Constraint | Impact | Mitigation |
|---|---|---|
| No BF16 tensor cores | Must use FP16 | `fp16=True, bf16=False` in TrainingArguments, `bnb_4bit_compute_dtype="float16"` |
| No Flash Attention v2 | Native SDPA only | PyTorch 2.2 `scaled_dot_product_attention` on sm75 (less efficient but works) |
| 16 GB VRAM (~15 GB usable) | Limits batch size, sequence length | 4-bit quantisation (~1.5 GB model), batch_size=4, max_seq_length=1024 |
| `torch.compile` limited benefit | Full-graph missing critical optimizations | Accepts ~5-10% speedup on individual kernels rather than 30-50% |
| Windows driver complexity | bitsandbytes wheel availability | Documented 3 install paths; Windows users directed to jllllll custom wheel |

---

## Prompt Identity Guarantee

The single highest-risk design decision in this project:

> `build_prompt()` in `src/data/prompt_templates.py` is called identically by the training data pipeline AND the inference pipeline.

Any drift between these two uses silently breaks the LoRA fine-tuning — the model learns to respond to one prompt format during training but receives a different format during evaluation.

**Enforcement**:
- Single source of truth: `build_prompt(ocr_text)` — no separate "train prompt" and "infer prompt" functions.
- `PROMPT_HASH` = SHA-256 of (version + system prompt + user template + schema description), logged in W&B config as `data/prompt_hash`.
- `test_prompt_identity_train_vs_inference` in `tests/test_prompt_templates.py` asserts byte-level equality between the inference prompt prefix and the training-text prefix.

---

## Module Map

| Module | Files | Responsibility |
|---|---|---|
| `src/data/` | `download.py`, `clean.py`, `prompt_templates.py`, `tokenize.py` | CORD ingestion, schema normalisation, prompt construction, tokenisation with label masking |
| `src/models/` | `lora_config.py`, `load_model.py` | Config dataclass (40+ fields), 4-bit quantisation, LoRA adapter injection |
| `src/train/` | `train.py` | Training loop, W&B initialisation, GPU-memory callback, checkpointing |
| `src/inference/` | `generate.py`, `postprocess.py`, `pipeline.py` | Left-padded batch generation, JSON repair pipeline, end-to-end orchestrator |
| `src/eval/` | `metrics.py`, `evaluate.py` | Exact Match, per-field F1, schema-validity, system metrics, W&B logging |
| `scripts/` | 8 entry points | Thin CLI wrappers — no business logic |
| `configs/` | `default.yaml`, `accelerate_config.yaml` | YAML hyperparameter configuration |
| `tests/` | `test_metrics.py`, `test_postprocess.py`, `test_prompt_templates.py` | Unit tests for core logic |

---

## Metrics Summary

| Metric | Description | Range |
|---|---|---|
| Exact Match | Full JSON dict equality per receipt | [0, 1] |
| Per-field F1 | Macro-averaged precision/recall/F1 across all entity types | [0, 1] |
| Schema Validity | Fraction of predictions that are valid JSON with correct keys | [0, 1] |
| Pre-repair parse rate | Fraction that parsed on first `json.loads()` attempt | [0, 1] |
| Repair rate | Fraction that needed heuristic repair to parse | [0, 1] (reliability signal) |
| Per-category F1 | F1 broken down by CORD top-level category | Per-category [0, 1] |
| Per-field-type F1 | F1 by individual field type (e.g. `menu.*.nm`) | Per-field [0, 1] |
