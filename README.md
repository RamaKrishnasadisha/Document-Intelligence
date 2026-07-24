# PEFT for Document Intelligence

Parameter-efficient fine-tuning (LoRA/QLoRA) of Qwen2.5-1.5B-Instruct for structured extraction from receipts using the [CORD dataset](https://github.com/clovaai/cord).

**Research question:** How much does supervised LoRA fine-tuning improve structured document extraction over zero-shot prompting, when using a 4-bit quantized 1.5B instruction-tuned LLM on a single T4 GPU?

---

## Setup

### Hardware Target

| Specification | Value |
|---|---|
| GPU | NVIDIA T4 (Turing) |
| Compute Capability | **7.5** |
| VRAM | 16 GB (~15 GB usable) |
| Tensor Cores | FP16 only — **no BF16** |
| Flash Attention v2 | **Not supported** (requires sm80+, Ampere+) |
| `torch.compile` full-graph | Minimal benefit on sm75 |

**Why compute capability 7.5 matters:**

- **FP16 tensor cores** ✅ — `torch.cuda.amp` with `dtype=torch.float16` works at full speed (~8.1 TFLOPS).
- **BF16** ❌ — T4 has no BF16 tensor cores. Using `torch.bfloat16` falls back to software emulation (~10-20× slower). This project uses FP16 with loss scaling.
- **Flash Attention v2** ❌ — Requires sm80+ (Ampere). PyTorch's native `scaled_dot_product_attention` (SDPA) is used instead.
- **`bitsandbytes` 4-bit (NF4)** ✅ — Works natively on sm75. Tested with `bitsandbytes>=0.43.0`.

### Python Version

**Recommended: Python 3.11.** Python 3.12 has limited pre-built wheels for `bitsandbytes` on Windows.

```bash
# Check your version
python --version

# If using conda (recommended for CUDA environment management)
conda create -n peft-docintel python=3.11
conda activate peft-docintel
```

### CUDA Toolkit

| CUDA Version | Notes |
|---|---|
| **12.1** (recommended) | PyPI wheels + jllllll Windows wheels available. Driver ≥ 525.60.13 |
| 11.8 | Older but stable. Driver ≥ 450.80.02 |
| 12.4+ | Less tested for wheel compatibility |

Verify your driver supports the required CUDA version:
```bash
nvidia-smi
# "CUDA Version" in the top-right = max CUDA your driver supports
```

### Install Commands

#### Option A: Linux / WSL2 (Recommended)

```bash
# 1. Install PyTorch 2.2.2 with CUDA 12.1
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121

# 2. Install everything else
pip install -r requirements.txt

# 3. Verify
python scripts/check_env.py
```

#### Option B: Windows Native (CUDA 12.1)

```bash
# 1. Install PyTorch 2.2.2 with CUDA 12.1
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121

# 2. Install bitsandbytes from the Windows wheel (PyPI version won't work)
pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/v0.44.0/bitsandbytes-0.44.0-py3-none-win_amd64.whl

# 3. Install everything else
pip install -r requirements.txt

# 4. Verify
python scripts/check_env.py
```

#### Option C: WSL2 (Best for Windows Users)

Gives you a real Linux kernel with native `bitsandbytes` support — no wheel-hunting.

```powershell
# In PowerShell (admin):
wsl --install -d Ubuntu-22.04

# Inside WSL2, follow Option A above
```

### Version Compatibility

All pinned versions in `requirements.txt` are tested together:

```
torch 2.2.2   +  transformers 4.45.2   +  accelerate 0.29.3
              +  peft 0.12.0            +  bitsandbytes 0.44.0
              +  datasets 2.21.0        +  CUDA 11.8 / 12.1
```

The most brittle dependency chain: `bitsandbytes ↔ torch ↔ transformers` (4-bit loading path). Changing `torch` or `transformers` without adjusting `bitsandbytes` is the #1 source of silent 4-bit failures.

### Accelerate Config

No distributed setup needed (single GPU). The config at `configs/accelerate_config.yaml`:

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: 'NO'
fp16: true
mixed_precision: fp16
```

```bash
cp configs/accelerate_config.yaml .
```

### Windows-Specific Gotchas

| Issue | Symptom | Fix |
|---|---|---|
| `bitsandbytes` install fails | `ERROR: No matching distribution found` | Use the jllllll Windows wheel (Option B above) |
| CUDA not available in Python | `torch.cuda.is_available()` returns `False` | PyTorch may have installed CPU-only. Reinstall with the `--index-url` flag |
| `dataloader` multiprocessing crash | `RuntimeError: DataLoader worker` | Set `dataloader_num_workers=0` (already in defaults) |
| Path too long errors | `FileNotFoundError` on deep paths | `git config --system core.longpaths true` |
| bitsandbytes CUDA init fails | `CUDA error: no kernel image is available` | Verify T4: `python -c "import torch; print(torch.cuda.get_device_capability())"` should print `(7, 5)` |

---

## Quick Start

```bash
# 1. Download and clean CORD
python scripts/run_clean.py

# 2. Tokenize and cache as HuggingFace Dataset
python scripts/run_tokenize.py

# 3. Train LoRA adapters (requires GPU)
python scripts/run_train.py --config configs/default.yaml

# 4. Evaluate LoRA checkpoint
python scripts/run_eval.py --checkpoint experiments/lora-*/final

# 5. Run zero-shot baseline
python scripts/run_zeroshot_baseline.py

# 6. Compare zero-shot vs LoRA
python scripts/run_comparison.py --lora-checkpoint experiments/lora-*/final --no-run

# 7. Interactive inference (single receipt)
python scripts/run_inference.py --zeroshot --ocr-text "Nasi Goreng 15000"
```

---

## Full Pipeline

```
CORD JSON → clean + normalize → build prompt → tokenize → train LoRA
                                                           ↓
OCR text → build_prompt (IDENTICAL) → left-padded batch gen → post-process → metrics
```

### 1. Data Preparation (`scripts/run_clean.py`)

Downloads CORD from GitHub, extracts OCR text in spatial reading order, normalises the 3-level JSON hierarchy to dot-separated keys, and saves train/dev/test splits as JSONL.

```bash
python scripts/run_clean.py
python scripts/run_clean.py --splits train dev          # specify splits
python scripts/run_clean.py --force                      # re-download + re-clean
```

### 2. Tokenization (`scripts/run_tokenize.py`)

Tokenizes each prompt-completion pair with label masking (prompt tokens → `-100` so the loss is computed only on the assistant's JSON output). Caches as a HuggingFace `datasets.Dataset` for fast training.

```bash
python scripts/run_tokenize.py
python scripts/run_tokenize.py --max-length 1024 --splits train dev test
```

### 3. Training (`scripts/run_train.py`)

LoRA fine-tuning with QLoRA (4-bit NF4). Uses HuggingFace `Trainer` with FP16, AdamW 8-bit, cosine LR schedule, and W&B tracking.

```bash
python scripts/run_train.py --config configs/default.yaml

# Override any config parameter from the CLI
python scripts/run_train.py --config configs/default.yaml --override lora/r=32 train/learning_rate=5e-4

# Resume from checkpoint
python scripts/run_train.py --config configs/default.yaml --resume experiments/lora-*/checkpoint-500
```

**Key hyperparameters:**

| Parameter | Value | Rationale |
|---|---|---|
| LoRA rank | 16 | Good trade-off for 1.5B (r=8 is too constrained, r=32 overfits on 800 samples) |
| LoRA alpha | 32 | Default 2× scaling (α/r = 2) |
| Target modules | q_proj, k_proj, v_proj, o_proj | Attention projections only (MLP layers add noise on small data) |
| Effective batch size | 8 | 4 × gradient_accumulation 2 — fits T4 16 GB |
| Learning rate | 2e-4 | Standard for LoRA on 1.5B-class models |
| Scheduler | Cosine with 50-step warmup | Cosine avoids abrupt LR drops on small datasets |
| Precision | FP16 | T4 has no BF16 tensor cores |
| Epochs | 3 | CORD train set is small (~800); more than 3 risks overfitting |

### 4. Evaluation (`scripts/run_eval.py`, `scripts/run_zeroshot_baseline.py`)

Evaluates a trained checkpoint (or zero-shot base model) on the test split. Computes Exact Match, per-field F1, schema-validity, per-category breakdown, and system metrics (latency, throughput, GPU memory).

```bash
# Evaluate LoRA checkpoint
python scripts/run_eval.py --checkpoint experiments/lora-*/final

# Zero-shot baseline
python scripts/run_zeroshot_baseline.py

# Without W&B
python scripts/run_eval.py --checkpoint experiments/lora-*/final --no-wandb
```

### 5. Comparison (`scripts/run_comparison.py`)

Generates a side-by-side Markdown table comparing zero-shot vs LoRA across all metrics with deltas.

```bash
# Combine existing results (no GPU needed)
python scripts/run_comparison.py --lora-checkpoint experiments/lora-*/final --no-run

# Run both evaluations then compare
python scripts/run_comparison.py --lora-checkpoint experiments/lora-*/final --run
```

Output: `reports/comparison_YYYYMMDD_HHMMSS.md` — see `reports/comparison_SAMPLE.md` for an example.

### 6. Inference (`scripts/run_inference.py`)

Interactive or batch-mode inference for single receipts or full dataset splits.

```bash
# Single receipt (inline text)
python scripts/run_inference.py --zeroshot --ocr-text "Nasi Goreng 15000"

# Single receipt (CORD JSON file)
python scripts/run_inference.py --zeroshot --input-file data/raw/cord/test/1.json

# Batch mode — process entire test split with repair stats
python scripts/run_inference.py --zeroshot --batch --split test

# With trained LoRA adapter
python scripts/run_inference.py --checkpoint experiments/lora-*/final --ocr-text "..."
```

---

## Inference Strategy

The inference pipeline uses **left-padded batch generation** for decoder-only models. This is critical for correctness:

```
RIGHT-PADDING (WRONG)          LEFT-PADDING (CORRECT)
[tok_a] [tok_b] [PAD] [PAD]   [PAD] [PAD] [tok_a] [tok_b]
[tok_d] [tok_e] [tok_f] [tok] [tok_d] [tok_e] [tok_f] [tok]
   ^ model generates here           ^ ALL samples generate here
   at different positions           at same position — vectorised
```

**Key design decisions:**

- **Decoding:** Greedy (`do_sample=False`) — deterministic, reproducible. Structured extraction needs precision over diversity, unlike creative generation.
- **max_new_tokens:** 256 — safe upper bound for CORD JSON (typical output is 100-200 tokens).
- **Stop signal:** EOS token (`<|im_end|>`) — sufficient for Qwen2.5. No `stopping_criteria` hooks needed.
- **Repair rate:** Tracked as a **reliability signal** — the fraction of outputs needing heuristic repair. High repair rate means the generation strategy needs attention, even if field F1 looks acceptable.

**Post-processing pipeline:**
```
raw text → extract_json_from_text → parse_json_safe
  → [on failure] repair_and_reparse (4 strategies: trailing commas,
     single quotes, unbalanced braces, unquoted keys)
  → normalize_fields (flatten + filter to schema keys)
  → flattened dict
```

See `architecture.md` for full system architecture.

---

## Results

Evaluation produces JSON reports in `results/` with:

| Metric | Description |
|---|---|
| Exact Match | Full JSON dict equality per receipt |
| Per-field F1 | Macro-averaged precision/recall/F1 across all entity types |
| Schema Validity | Fraction of predictions valid as JSON with correct keys |
| Pre-repair parse rate | Fraction parsed on first `json.loads()` attempt |
| Repair rate | Fraction needing heuristic repair (reliability signal) |
| Per-category F1 | F1 by CORD top-level category (menu, total, sub_total, etc.) |
| Per-field-type F1 | F1 by individual field type (e.g. `menu.*.nm`, `total.total_price`) |

Sample comparison table: `reports/comparison_SAMPLE.md`

---

## Project Structure

```
├── src/                          # Core library (never run directly)
│   ├── data/                     # CORD ingestion, cleaning, prompting, tokenization
│   │   ├── download.py           # Download CORD from GitHub
│   │   ├── clean.py              # Schema normalisation, OCR extraction
│   │   ├── prompt_templates.py   # Prompt identity (critical: same prompt for train + infer)
│   │   └── tokenize.py           # Label-masked tokenisation
│   ├── models/                   # Model loading and LoRA configuration
│   │   ├── load_model.py         # 4-bit NF4 quantisation, adapter checkpoint loading
│   │   └── lora_config.py        # LoRATrainingConfig dataclass (40+ fields)
│   ├── train/                    # Training orchestrator
│   │   └── train.py              # Trainer + W&B + GPU memory callback
│   ├── inference/                # Generation and post-processing
│   │   ├── generate.py           # Left-padded batch generation (single + batch)
│   │   ├── postprocess.py        # JSON repair pipeline + RepairStats dataclass
│   │   └── pipeline.py           # batch_predict() orchestrator
│   └── eval/                     # Evaluation metrics
│       ├── metrics.py            # EM, per-field F1, schema-validity, system metrics
│       └── evaluate.py           # Evaluation orchestrator + W&B logging
├── scripts/                      # CLI entry points (thin wrappers)
│   ├── run_clean.py              # Data preparation
│   ├── run_tokenize.py           # Tokenization
│   ├── run_train.py              # Training
│   ├── run_eval.py               # LoRA evaluation
│   ├── run_zeroshot_baseline.py  # Zero-shot evaluation
│   ├── run_inference.py          # Interactive/batch inference
│   ├── run_comparison.py         # Zero-shot vs LoRA comparison
│   └── check_env.py              # Environment validation
├── configs/                      # YAML configurations
│   ├── default.yaml              # Default hyperparameters
│   └── accelerate_config.yaml    # Single-GPU FP16 config
├── tests/                        # Unit tests
│   ├── test_metrics.py           # Metric tests
│   ├── test_postprocess.py       # JSON repair tests
│   └── test_prompt_templates.py  # Prompt identity tests
├── data/                         # Dataset pipeline (gitignored except .gitkeep)
│   ├── raw/cord/                 # Raw CORD JSON (downloaded)
│   ├── processed/                # Cleaned JSONL files
│   └── tokenized/                # HF Dataset cache
├── reports/                      # Write-ups and comparison tables
├── experiments/                  # Training outputs (checkpoints)
├── notebooks/                    # Exploratory analysis (not source of truth)
├── requirements.txt              # Pinned dependencies
└── architecture.md               # Full system architecture
```

---

## Tracking

All training runs and evaluations are logged to Weights & Biases (`peft-docintel` project):

- **Training runs**: tagged `lora`, grouped by `lora` — log loss, learning rate, GPU memory, eval loss
- **Zero-shot evaluation**: tagged `zeroshot`, grouped as `baseline`
- **LoRA evaluation**: tagged `lora`, grouped as `lora`
- **Adapters**: saved as versioned W&B Artifacts (`adapter-<run-id>`)
- **Config**: frozen at run start — `model_id`, `lora/*`, `train/*`, `data/*`, `system/*`

---

## License

See `LICENSE` (if applicable). Model weights remain under their respective licenses (Qwen2.5: Apache 2.0, CORD: AI Hub research license).
