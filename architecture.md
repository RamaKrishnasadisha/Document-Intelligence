# System Architecture: PEFT for Document Intelligence

> Qwen2.5-1.5B-Instruct + CORD + 4-bit QLoRA (NF4) + FP16 Adapter

---

## 1. Dataset Flow

```mermaid
flowchart LR
    A["Raw CORD<br/>(JSON lines)"] -->|"load_dataset()<br/>HF Datasets"| B["DatasetDict<br/>{train, val, test}"]
    B -->|"normalize_schema()<br/>flatten hierarchy<br/>& rename keys"| C["Normalized<br/>Dict per split"]
    C -->|"build_prompt()<br/>same fn used at inference"| D["Prompt text<br/>+<br/>Completion text"]
    D -->|"tokenize()<br/>with label masking"| E["tokenized_dataset<br/>(input_ids,<br/>labels,<br/>attention_mask)"]
    E -->|"save_to_disk()<br/>Parquet format"| F["Cached HF Dataset<br/>on local SSD<br/>(avoid re-tokenize)"]
    
    style A fill:#f9f,stroke:#333,color:#000
    style D fill:#bbf,stroke:#333,color:#000
    style F fill:#bfb,stroke:#333,color:#000
```

### Step-by-step with arrow explanations:

**Arrow 1: `load_dataset()` → HF DatasetDict**

- We call `load_dataset("cord", trust_remote_code=True)` or load raw JSON from the CORD directory structure. CORD ships as a `.zip` with three splits (`train/`, `dev/`, `test/`) where each receipt is a JSON file containing OCR boxes + text + annotations.
- `load_dataset` from HF Datasets reads these into a `DatasetDict` — one dataset per split. This is lazy; files aren't in memory until accessed.

**Arrow 2: `normalize_schema()` → Normalized Dict**

- Raw CORD annotations are deeply nested. Example:
  ```json
  {
    "menu": [{"name": "Nasi Goreng", "price": "15000"}],
    "total": {"total_price": {"value": "15000", "currency": "IDR"}}
  }
  ```
- `normalize_schema()` flattens this to a consistent key-value dict: `{"menu.0.name": "Nasi Goreng", "menu.0.price": "15000", "total.total_price.value": "15000", "total.total_price.currency": "IDR"}`.
- This normalization MUST be deterministic — the same function is used at evaluation time to flatten ground truth for metric comparison. If the normalization changes between train and eval, the metrics compare apples to oranges.

**Arrow 3: `build_prompt()` → Prompt + Completion**

- This is the **critical template identity point** (see Section 6). We construct:
  ```
  <|im_start|>system
  You are a receipt data extraction expert. Given OCR text from a receipt,
  extract the structured information following this JSON schema:
  {schema_definition}
  <|im_end|>
  <|im_start|>user
  Receipt OCR text:
  {ocr_text}
  <|im_end|>
  <|im_start|>assistant
  {ground_truth_json}
  <|im_end|>
  ```
- The `{ocr_text}` is built from the receipt's OCR boxes sorted spatially (top-to-bottom, left-to-right). The `{ground_truth_json}` is the structured extraction target — the normalized CORD label, serialized as compact JSON.
- The **same `build_prompt()` function** is used at inference time, but with `{ground_truth_json}` omitted (the model generates it).

**Arrow 4: `tokenize()` → Tokenized Dataset**

- We apply the Qwen2.5 tokenizer with `truncation=True`, `max_length=1024` (to be tuned).
- **Label masking**: Tokens corresponding to the prompt (system + user turns) get `label = -100` (ignored in loss computation). Only the assistant's response tokens contribute to the loss.
  - Why: We don't want the model to learn to predict the prompt — we want it to learn to predict the structured JSON *given* the prompt.
  - Implementation: We tokenize the full sequence, get the length of the prompt portion, then set `labels[:prompt_len] = -100`.
- This produces three tensors: `input_ids`, `attention_mask`, `labels`.

**Arrow 5: `save_to_disk()` → Cached Dataset**

- Tokenized datasets are saved to local SSD as Parquet files via `dataset.save_to_disk()`.
- This avoids re-tokenizing on every training run — crucial for rapid iteration. Tokenizing ~1000 receipts at ~1024 tokens each takes ~2 minutes on a single core. Caching reduces startup to ~5 seconds.
- The cache is **versioned by prompt template hash** — if we change the prompt, we invalidate the cache.

---

## 2. Training Flow

```mermaid
flowchart LR
    A["Cached Tokenized<br/>Dataset"] -->|"DataLoader<br/>with collator"| B["Dynamic-Padding<br/>Collator<br/>(pad to longest in batch)"]
    B -->|"input_ids, labels,<br/>attention_mask<br/>(padded batch)"| C["Quantized Base Model<br/>NF4, device_map='cuda:0'<br/>Frozen"]
    C --> D["LoRA Adapters<br/>(r=16, alpha=32,<br/>target Q/K/V/O)"]
    D -->|"forward()"| E["Logits<br/>+<br/>Cross-Entropy Loss<br/>(only on non -100 labels)"]
    E -->|"loss.backward()<br/>gradients flow<br/>THROUGH adapters only"| F["LoRA A/B Gradients<br/>(FP16)"]
    F -->|"GradientScaler<br/>(FP16 underflow guard)"| G["Optimizer<br/>(AdamW 8-bit)"]
    G -->|"lr_scheduler<br/>(cosine, warmup)"| H["Updated LoRA<br/>Adapter Weights"]
    H -->|"every N steps:<br/>adapter_state_dict<br/>+ trainer_state"| I["Checkpoint<br/>(adapters only,<br/>~10 MB)"]
    I -->|"save to W&B<br/>as Artifact"| J["W&B Artifacts<br/>(versioned)"]
    
    style C fill:#f9f,stroke:#333,color:#000
    style F fill:#bbf,stroke:#333,color:#000
    style J fill:#bfb,stroke:#333,color:#000
```

### Step-by-step with arrow explanations:

**Arrow 1-2: DataLoader with Dynamic-Padding Collator**

- Standard `DataLoader` batches tokenized samples. But tokenized sequences have *different lengths* (because receipts have different numbers of OCR tokens). A naive collator would truncate everything to `max_length` or error.
- Our `DynamicPaddingCollator` pads each batch to the *longest sequence in that batch* (not the global max). This saves GPU memory — if 90% of receipts are 600 tokens and one is 1024, we don't waste padding on the 600-token batches.
- "Dynamic" means padding is computed per-batch, not fixed. The collator returns: `input_ids`, `labels`, `attention_mask` (all [batch, padded_len]).

**Arrow 3: Quantized Base Model (NF4, Frozen)**

- `AutoModelForCausalLM.from_pretrained(..., quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))`.
- The model is loaded in 4-bit. All parameters are frozen (`requires_grad=False`).
- Forward pass: NF4 weights are **dequantized on-the-fly** to FP16 during the forward pass, then the FP16 computation proceeds. This is where the memory/compute tradeoff happens — the weights stay compact on GPU, but every forward pass pays a small dequantization cost (~5-10% overhead).

**Arrow 4: LoRA Adapters (Trainable)**

- `peft.get_peft_model()` wraps the quantized base model. It injects `nn.Linear` adapters (A and B matrices) next to target modules.
- Target modules for Qwen2.5: `["q_proj", "k_proj", "v_proj", "o_proj"]` — all attention projection matrices.
- A is initialized with Kaiming uniform; B is initialized to zeros. So at step 0, the adapter output is zero, and the model behaves exactly like the base model.
- Only adapters have `requires_grad=True`. The optimizer only sees adapter parameters (~4.7M for r=16 on all 4 projections).
- **Why all 4 projections and not just Q/V?** For structured extraction, we hypothesize that different projections specialize differently: Q/K for the attention distribution over receipt tokens, V/O for the transformation of attended values. Restricting to Q/V (the original LoRA paper's choice for GPT-2) may limit adaptation for schema-following behavior. We include all 4 but can ablate.

**Arrow 5: Forward → Logits → Loss**

- Standard causal LM forward pass: `logits = model(input_ids=input_ids, labels=labels).logits`.
- Inside HF `transformers`, when `labels` is passed, the model computes `CrossEntropyLoss(logits.view(-1, vocab_size), labels.view(-1))`.
- Labels with `-100` are ignored by `CrossEntropyLoss(ignore_index=-100)`. So only the assistant response tokens contribute.
- The loss is the *negative log-likelihood* of the ground truth tokens under the model's distribution, averaged over non-masked positions.

**Arrow 6: Backward — Gradients ONLY Through Adapters**

- `loss.backward()` computes gradients.
- Because base model parameters have `requires_grad=False`, the autograd graph stops at them. Gradients flow through the *computation* (dequantized weights), but no gradients are computed for the 4-bit parameters themselves.
- Gradients are computed for LoRA's A and B matrices only. This is the entire efficiency win: we're storing gradients for ~4.7M params instead of 1.5B.
- The backward pass still needs to hold activations for the full forward pass — that's why gradient checkpointing may be needed.

**Arrow 7: GradientScaler (FP16 Underflow Guard)**

- `accelerate`'s `GradientScaler` wraps the optimizer step.
- It multiplies the loss by a scale factor before backward (so small gradients don't underflow FP16's ~6×10⁻⁸ minimum), then divides the optimizer's updates by the same factor after.
- The scale factor is dynamic: if a gradient overflows FP16's max (~6×10⁴), the scale is halved and the step retried. If no overflow for a while, the scale is gradually increased.
- For LoRA adapters, gradients are typically small (they're delta corrections), so scaling is important.

**Arrow 8: Optimizer + LR Scheduler**

- **AdamW 8-bit** (from `bitsandbytes.optim.AdamW8bit`): The optimizer states (first and second moments) are stored in 8-bit instead of FP32, saving ~75% of optimizer memory. For 4.7M adapter parameters, this saves ~35 MB — modest, but every MB counts.
- **Cosine schedule with linear warmup**: Warmup (e.g., 50 steps) prevents early large updates that destabilize the adapters. Cosine decay slowly reduces the learning rate to near-zero at the end, helping convergence.
- Learning rate: We start with `lr=2e-4` (standard for LoRA on LLMs). This is *much higher* than full FT learning rates (~1e-5) because only a tiny fraction of parameters are being updated.

**Arrow 9: Adapter-Only Checkpointing**

- `peft`'s `save_pretrained()` saves only the adapter weights (`adapter_config.json` + `adapter_model.safetensors`, ~10 MB).
- We *never* save the full model. This is a key design point: the base Qwen2.5 checkpoint is immutable and always loaded fresh from Hugging Face. Only the adapter is checkpointed.
- The checkpoint also saves `trainer_state.json` (step, loss, epoch, best metric) for resuming.
- Frequency: Save every `save_steps` steps (e.g., 100). Only keep the best N checkpoints (by validation loss) to avoid filling the disk.

**Arrow 10: W&B Artifacts**

- Each checkpoint is logged to W&B as an Artifact under the run. This creates a lineage: we can always trace which adapter produced which evaluation result.
- Artifacts are named `{run_name}-checkpoint-{step}` and tagged with the run's unique ID.

---

## 3. Inference Flow

```mermaid
flowchart LR
    A["OCR Text<br/>(raw receipt text)"] -->|"build_prompt()<br/>SAME function<br/>as training"| B["Prompt text<br/>(no completion)"]
    B -->|"tokenizer.apply_chat_template()<br/>+ model.generate()"| C["Generated Token IDs<br/>(greedy or beam)"]
    C -->|"tokenizer.decode()<br/>strip special tokens"| D["Raw String<br/>(JSON candidate)"]
    D -->|"json.loads()"| E{"Valid JSON?"}
    E -->|"Yes"| F["Parsed JSON Dict"]
    E -->|"No"| G["repair_and_reparse()<br/>(fix truncated brackets,<br/>escape bad strings)"]
    G -->|"attempt repair"| H{"Repair<br/>Successful?"}
    H -->|"Yes"| F
    H -->|"No"| I["Partial recovery<br/>+ warning flag"]
    F -->|"normalize_fields()<br/>(sort keys,<br/>type coercion)"| J["Normalized<br/>Structured JSON"]
    I -->|"also normalize<br/>what we got"| J
    
    style A fill:#f9f,stroke:#333,color:#000
    style B fill:#bbf,stroke:#333,color:#000
    style J fill:#bfb,stroke:#333,color:#000
```

### Step-by-step with arrow explanations:

**Arrow 1: build_prompt() — Same Function as Training**

- This is the **highest-risk point** in the entire project (see Section 6). The function that constructs `system + user + assistant` turns must produce identical output for identical OCR text, whether used at train time or inference time.
- At inference, we omit the assistant completion (the model generates it). The prompt ends with `<|im_start|>assistant` and generation starts from there.

**Arrow 2: tokenize() + model.generate()**

- `tokenizer.apply_chat_template()` converts the prompt list to the Qwen2.5 chat format. This ensures the exact same special tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) as training.
- Generation parameters:
  - `max_new_tokens=256`: Receipt JSON is typically 100-200 tokens.
  - `do_sample=False` for greedy decoding (reproducible, deterministic evaluation).
  - We also evaluate with `num_beams=4` for comparison — beam search sometimes produces more valid JSON but is slower.
  - `eos_token_id=tokenizer.eos_token_id`: Stop generation at the end token.

**Arrow 3-4: Decode → Raw String**

- `tokenizer.decode(output_ids[0], skip_special_tokens=True)` converts token IDs back to text.
- The model may generate extra tokens beyond the JSON (like trailing newlines or "The answer is..."). We extract only the JSON portion by looking for `{` and the matching `}`. This is `extract_json_from_text()`.

**Arrow 5-8: parse_json_safe + repair_and_reparse Fallback**

- `json.loads()` is tried first. LLMs commonly generate JSON with two classes of errors:
  1. **Truncation**: The JSON cuts off because `max_new_tokens` was hit mid-structure — missing final `}` or closing brackets.
  2. **Malformed**: Trailing commas, unescaped quotes within strings, single quotes instead of double quotes.
- `repair_and_reparse()` attempts heuristic fixes:
  - Add missing closing brackets (count `{` vs `}` and `[` vs `]`)
  - Replace single quotes with double quotes (carefully — only where syntactically unambiguous)
  - Strip trailing commas before `]` or `}`
- If repair fails, we return a partial dict with what we could extract and a `"_parse_error": True` flag. This sample contributes a lower schema-validity score but may still contribute to per-field F1 for the fields we did extract.

**Arrow 9: normalize_fields()**

- Ensures the output dict uses the same key structure as the normalized ground truth:
  - Keys are sorted alphabetically for consistent comparison.
  - Numeric strings are coerced to numbers where the schema expects numeric types.
  - This MUST match the normalization in `normalize_schema()` from the dataset flow.

---

## 4. Evaluation Flow

```mermaid
flowchart LR
    A["predictions.jsonl<br/>(model output per sample)"] --> B["metrics.py"]
    C["ground_truth.jsonl<br/>(normalized labels)"] --> B
    B -->|"compare per field"| D["Per-Field F1<br/>(precision/recall<br/>per entity type)"]
    B -->|"full dict compare"| E["Exact Match<br/>(exact JSON match<br/>per receipt)"]
    B -->|"schema check"| F["Schema-Validity<br/>(valid JSON?<br/>correct keys?<br/>correct types?)"]
    D --> G["W&B Eval Table<br/>(per-sample<br/>breakdown)"]
    E --> G
    F --> G
    D --> H["reports/<br/>eval_summary.json"]
    E --> H
    F --> H
    
    style B fill:#bbf,stroke:#333,color:#000
    style G fill:#bfb,stroke:#333,color:#000
```

### Step-by-step with arrow explanations:

**Arrow 1-2: metrics.py**

- A single `metrics.py` module takes two JSONL files (predictions and ground truth). Both have matching sample IDs.
- The module is **model-agnostic**: it doesn't know whether predictions came from zero-shot or LoRA. This ensures fair comparison.
- All metric functions are **pure functions**: given a prediction dict and a ground truth dict, return scores. This makes them unit-testable.

**Arrow 3: Per-Field F1**

- For each field in the CORD schema (e.g., `total.total_price.value`, `menu.0.name`), we compute per-sample precision and recall:
  - **Precision**: Does the predicted value correctly match the ground truth? (True positive) or is it wrong/extraneous? (False positive)
  - **Recall**: Was the field correctly extracted? (True positive) or was it missing entirely? (False negative)
- F1 = 2 × (P × R) / (P + R) per field, then averaged across all fields.
- Fields missing from the prediction get 0 precision and 0 recall.
- Fields present in the prediction but not in ground truth get 0 precision (false positive).

**Arrow 4: Exact Match**

- The strictest metric: `pred_dict == gt_dict` (deep equality).
- A single character difference → 0 for that sample.
- EM is useful for tracking "how often does the model get it perfectly right" — but on complex CORD receipts with ~30 fields, even human experts don't achieve 100% EM. A reasonable EM target is ~15-30% for zero-shot and ~40-60% for LoRA.

**Arrow 5: Schema-Validity**

- We check three conditions:
  1. **Valid JSON** (parses successfully)
  2. **Correct keys** (only keys present in the CORD schema — penalizes hallucinations)
  3. **Correct types** (string fields contain strings, number fields contain numbers, array fields contain arrays)
- Score: 0, 1/3, 2/3, or 1 per sample.
- This metric specifically catches the failure mode where the model outputs fluent-looking but structurally incorrect JSON.

**Arrow 6: Aggregation to W&B + reports/**

- Metrics are logged to W&B as a table (`wandb.Table`) showing each sample's individual scores, making it easy to find failure cases.
- Summary metrics (mean per-field F1, mean EM, mean schema-validity) are logged as `wandb.Metric` objects.
- A local `reports/eval_summary.json` is written for offline analysis. This contains per-category breakdowns (e.g., F1 for "menu" fields vs. "total" fields — menu fields are harder because there are many items with similar names).
- The evaluation is run **separately from training** — `eval.py` loads the checkpoint, runs inference over the test split, then calls `metrics.py`. This ensures the evaluation isn't affected by training-mode states like dropout or batch norm.

---

## 5. Experiment Tracking Flow

```mermaid
flowchart LR
    A["wandb.init()<br/>(project='peft-docintel')"] -->|"config = ALL<br/>hyperparameters"| B["W&B Run<br/>{run_id, run_name}"]
    B -->|"every log_steps:<br/>loss, lr, grad_norm"| C["W&B Time Series<br/>(training curves)"]
    B -->|"each eval:<br/>per-field F1, EM,<br/>schema-validity"| D["W&B Eval Panels"]
    B -->|"each checkpoint:<br/>adapter weights"| E["W&B Artifact<br/>{run}-ckpt-{step}"]
    F["Zero-Shot Baseline<br/>(separate run)"] -->|"eval only,<br/>no training logged"| D
    F -->|"same metrics.py<br/>on same test set"| D
    
    style A fill:#f9f,stroke:#333,color:#000
    style F fill:#bbf,stroke:#333,color:#000
    style E fill:#bfb,stroke:#333,color:#000
```

### Step-by-step with arrow explanations:

**Arrow 1: wandb.init() with Full Config**

- Every run starts with `wandb.init(project="peft-docintel", config={...})`.
- The config dict captures **all** hyperparameters for reproducibility:
  - Model ID, quantization config (NF4, compute_dtype, etc.)
  - LoRA config (r, alpha, dropout, target_modules)
  - Training config (lr, batch_size, epochs, warmup_steps, scheduler, optimizer)
  - Dataset config (dataset name, train/val/test splits, max_seq_length)
  - Prompt template hash (see Section 6)
- This is frozen at run start. If config changes mid-run, it's a new run.

**Arrow 2: Per-Step Logging**

- Every `logging_steps` (e.g., 10 steps), we log: `train/loss`, `train/lr`, `train/grad_norm`.
- `train/grad_norm` is crucial for diagnosing the FP16 underflow issue: if it drops below 1e-8, the scaler is too aggressive and we need to adjust.
- Loss curves should show smooth decay. Spiky loss curves indicate learning rate instability or data issues.

**Arrow 3: Per-Eval Logging**

- At each evaluation (end of epoch or every N steps), we run the full eval pipeline and log:
  - `eval/loss`, `eval/per_field_f1`, `eval/exact_match`, `eval/schema_validity`
  - `eval/per_field_f1_by_category` — breakdown by CORD top-level category (menu, total, payment_info, etc.)
- These are logged as both scalars (for the loss curve) and tables (for per-sample inspection).

**Arrow 4: Checkpoint Artifacts**

- Each saved checkpoint is logged to W&B as an Artifact: `wandb.log_artifact("checkpoint-{step}", type="model")`.
- The Artifact stores the adapter weights (`adapter_model.safetensors`) and config (`adapter_config.json`).
- Artifacts are aliased (e.g., "best", "latest") for easy retrieval.
- Zero-shot baseline does NOT produce checkpoints — there are no adapters to save.

**Arrow 5: Zero-Shot Baseline as Separate Run**

- The zero-shot evaluation is a separate W&B run with the same project name but `run_name="zero-shot-baseline"`.
- It logs only eval metrics (no training). This creates a clean comparison in W&B's Compare interface.
- Having it as a separate run (not a column in the training run) makes the comparison explicit: LoRA runs and zero-shot runs are distinct experiments with different configurations.

---

## 6. The Prompt Template Identity Requirement

### ⚠️ This is the highest-risk bug in the project.

**The statement:**

> `build_prompt()` — the function that constructs the model's input text — must produce **identical output** for the same OCR text whether called from the training pipeline (where it precedes the ground-truth JSON) or the inference pipeline (where the model generates the JSON).

**Why drift is catastrophic:**

If the prompt template drifts between training and inference, the model sees a different distribution at inference than it was trained on. This is a form of **distribution shift** that invalidates all metrics. Here's how it manifests:

| Drift Type | Example | Effect |
|---|---|---|
| **Whitespace change** | Training: `"Receipt OCR text:\n{ocr_text}"`<br/>Inference: `"Receipt OCR text:\n\n{ocr_text}"` | Token IDs shift by one newline token. The model learned that after `text:` + `\n` the OCR starts. At inference, it sees `text:` + `\n` + `\n` and the learned pattern doesn't trigger correctly. |
| **Schema description change** | Training schema definition writes `"price"` as a field, inference schema drops it | The model never learned to suppress hallucinated fields it wasn't trained to see. Schema-validity drops. |
| **Special token mismatch** | Training uses `apply_chat_template()`, inference manually formats with string concatenation | The model learned that `<|im_start|>` starts a turn. If inference uses `[INST]` or some other format, the model doesn't know when to start generating the response. |
| **Ordering of fields in schema** | Training lists fields in one order, inference in another | The model learned a specific generation order. Changing it increases generation uncertainty, potentially producing malformed JSON. |

**How we enforce identity:**

1. **Single source of truth**: `build_prompt()` lives in `utils/prompt_templates.py` and is imported by both `train.py` and `infer.py`. It is never duplicated.
2. **Prompt template hash**: The SHA256 hash of the template string is computed at import time and logged to W&B config. Both train and inference runs log the same hash. If they differ, the comparison is invalid.
3. **Unit test**: A test sends the same OCR text through both the train-time prompt builder (with completion) and inference-time prompt builder (without), and verifies the prompt prefix is byte-identical.
4. **No argparse string templates**: The prompt template is never passed as a command-line argument. If it exists in code, it exists in exactly one place.

---

## 7. File & Directory Layout (Blueprint)

```
peft-docintel/
├── README.md
├── requirements.txt
├── pyproject.toml
├── config/
│   ├── default.yaml              # All hyperparameters
│   └── lora_config.py            # PEFT LoRA config builder
├── data/
│   ├── load_cord.py              # Dataset loading + normalization
│   └── tokenize_dataset.py       # Tokenization + caching
├── utils/
│   ├── prompt_templates.py       # ** THE SINGLE SOURCE **
│   ├── collators.py              # DynamicPaddingCollator
│   ├── json_utils.py             # parse_json_safe, repair_and_reparse
│   └── logging_utils.py          # W&B helpers
├── train.py                      # Training entry point
├── infer.py                      # Inference entry point
├── eval.py                       # Evaluation entry point
├── metrics.py                    # EM, per-field F1, schema-validity
├── run_zeroshot_baseline.py      # Zero-shot comparison
├── tests/
│   ├── test_metrics.py           # Unit tests for metrics
│   ├── test_prompt_identity.py   # ** CRITICAL TEST **
│   └── test_json_utils.py        # JSON parse/repair tests
├── reports/                      # Generated eval reports (gitignored)
└── docs/
    └── architecture.md           # This file
```

---

Ready for your confirmation before Phase 3.