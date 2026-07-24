# Source: `src/`

Core library code — never run directly, always called via scripts.

| Module | Purpose |
|---|---|
| `src/data/` | CORD loading, cleaning, prompt construction, tokenization |
| `src/models/` | LoRA config builder, model loading (4-bit NF4) |
| `src/train/` | Training loop orchestrator |
| `src/inference/` | Left-padded batch generation + JSON repair pipeline |
| `src/eval/` | Exact Match, per-field F1, schema-validity metrics |

See `docs/architecture.md` for the full system architecture and data flow.
