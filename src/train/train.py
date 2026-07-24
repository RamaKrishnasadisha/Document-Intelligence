"""
Training loop orchestrator for LoRA fine-tuning with QLoRA (4-bit NF4).

This module coordinates model loading, LoRA injection, dataset loading,
Trainer setup, W&B initialisation, training execution, and artifact logging.

W&B integration
---------------
- ``wandb.init()`` at run start with **every** hyperparameter logged as config.
- Auto-logged per step (via ``report_to="wandb"``): train/loss, learning_rate,
  grad_norm, epoch, global_step.
- Custom GPU-memory callback logs gpu/memory_allocated_mb at each logging step.
- Eval-step logging of eval/loss (auto via Trainer).
- Final adapter weights saved as a versioned W&B Artifact.
- Run is tagged ``"lora"`` for filtering in the W&B dashboard.

Hyperparameter rationale — see Phase 7 documentation for full T4-specific
justification of every value.
"""

import os
import shutil
import time
from pathlib import Path
from typing import Optional

import torch
from datasets import load_from_disk
from peft import prepare_model_for_kbit_training, get_peft_model
from transformers import (
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from src.data.prompt_templates import PROMPT_HASH, PROMPT_VERSION
from src.data.tokenize import get_collator
from src.models.load_model import load_base_model
from src.models.lora_config import LoRATrainingConfig, build_peft_lora_config


# ===========================================================================
# Custom callback: GPU memory metrics
# ===========================================================================


class GPUMetricsCallback(TrainerCallback):
    """
    Log GPU memory usage at each logging step.

    Fields logged to W&B at ``on_log``:
    - ``gpu/memory_allocated_mb``
    - ``gpu/memory_reserved_mb``
    - ``gpu/memory_peak_mb`` (peak since last reset)
    """

    def on_log(
        self,
        args: TrainingArguments,
        state,
        control,
        logs=None,
        **kwargs,
    ) -> None:
        if logs is None or not torch.cuda.is_available():
            return
        logs["gpu/memory_allocated_mb"] = round(
            torch.cuda.memory_allocated() / 1_000_000, 1
        )
        logs["gpu/memory_reserved_mb"] = round(
            torch.cuda.memory_reserved() / 1_000_000, 1
        )
        logs["gpu/memory_peak_mb"] = round(
            torch.cuda.max_memory_allocated() / 1_000_000, 1
        )


# ===========================================================================
# Main training function
# ===========================================================================


def run_training(
    cfg: LoRATrainingConfig,
    resume_from_checkpoint: Optional[str] = None,
    tokenized_data_dir: str = "data/tokenized",
    output_base_dir: str = "experiments",
) -> None:
    """
    Run the full LoRA fine-tuning pipeline with W&B tracking.

    Parameters
    ----------
    cfg : LoRATrainingConfig
        Full experiment configuration.
    resume_from_checkpoint : str, optional
        Path to a PEFT checkpoint to resume from.
    tokenized_data_dir : str
        Directory containing tokenised HF Datasets (``train/``, ``dev/``).
    output_base_dir : str
        Base directory for experiment outputs (checkpoints, logs).
    """
    set_seed(42)

    # ---- Generate run name ----
    run_name = cfg.wandb_run_name or (
        f"lora-r{cfg.r}-lr{cfg.learning_rate}-{time.strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir = Path(output_base_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # ====================================================================
    # 0. Initialise W&B (before model loading to capture all config)
    # ====================================================================
    print("\n[0/6] Initialising W&B run ...")
    try:
        import wandb

        # Build the full config dict that W&B logs at run start.
        # This is frozen — any change creates a new run.
        wandb_config = {
            # Model
            "model_id": cfg.model_id,
            # Quantization
            "load_in_4bit": cfg.load_in_4bit,
            "bnb_4bit_quant_type": cfg.bnb_4bit_quant_type,
            "bnb_4bit_compute_dtype": cfg.bnb_4bit_compute_dtype,
            "bnb_4bit_use_double_quant": cfg.bnb_4bit_use_double_quant,
            # LoRA
            "lora/r": cfg.r,
            "lora/alpha": cfg.lora_alpha,
            "lora/dropout": cfg.lora_dropout,
            "lora/target_modules": cfg.target_modules,
            "lora/bias": cfg.bias,
            # Training
            "train/per_device_batch_size": cfg.per_device_train_batch_size,
            "train/gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "train/effective_batch_size": cfg.per_device_train_batch_size
            * cfg.gradient_accumulation_steps,
            "train/learning_rate": cfg.learning_rate,
            "train/warmup_steps": cfg.warmup_steps,
            "train/lr_scheduler": cfg.lr_scheduler_type,
            "train/num_epochs": cfg.num_train_epochs,
            "train/weight_decay": 0.01,
            "train/max_grad_norm": 1.0,
            "train/optimizer": "adamw_8bit",
            # Data
            "data/max_seq_length": cfg.max_seq_length,
            "data/packing": cfg.packing,
            "data/prompt_version": PROMPT_VERSION,
            "data/prompt_hash": PROMPT_HASH,
            # System
            "system/gradient_checkpointing": cfg.gradient_checkpointing,
            "system/mixed_precision": "fp16",
            "system/gpu": "T4 (sm75)",
        }

        run = wandb.init(
            project=cfg.wandb_project,
            name=run_name,
            tags=["lora"],
            group="lora",
            config=wandb_config,
            # Allow resume: if the same `run_id` is used again, W&B
            # continues the same run (useful for checkpoint resume).
            resume="allow",
        )
        run_id = run.id
        print(f"  W&B run: {run_name} (id={run_id})")
        print(f"  Dashboard: https://wandb.ai/{run.project}/{run.id}")
        del run  # We keep wandb.run from the module

    except ImportError:
        print("  WARNING: wandb not installed — metrics will NOT be logged.")
        print("  Install with: pip install wandb")
        run_id = "no-wandb"
    except Exception as e:
        print(f"  WARNING: W&B init failed (non-fatal): {e}")
        run_id = "no-wandb"

    # ====================================================================
    # 1. Load quantised base model + tokeniser
    # ====================================================================
    print(f"\n[1/6] Loading base model: {cfg.model_id}")
    print(f"      Quantisation: 4-bit {cfg.bnb_4bit_quant_type}, "
          f"compute={cfg.bnb_4bit_compute_dtype}, "
          f"double_quant={cfg.bnb_4bit_use_double_quant}")

    model, tokenizer = load_base_model(
        model_id=cfg.model_id,
        quantise=True,
        use_double_quant=cfg.bnb_4bit_use_double_quant,
        compute_dtype=cfg.bnb_4bit_compute_dtype,
    )

    # ====================================================================
    # 2. Prepare model for k-bit training
    # ====================================================================
    print("\n[2/6] Preparing model for k-bit fine-tuning ...")
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=cfg.gradient_checkpointing,
    )

    # ====================================================================
    # 3. Inject LoRA adapters
    # ====================================================================
    print("\n[3/6] Injecting LoRA adapters ...")
    peft_config = build_peft_lora_config(cfg)
    print(f"      LoRA: rank={cfg.r}, alpha={cfg.lora_alpha}, "
          f"dropout={cfg.lora_dropout}, targets={cfg.target_modules}")

    model = get_peft_model(model, peft_config)

    # ---- Sanity check: print trainable vs total parameter count ----
    print("\n" + "=" * 60)
    print("  PARAMETER COUNT (SANITY CHECK)")
    print("=" * 60)
    model.print_trainable_parameters()
    print("=" * 60 + "\n")

    # ---- Log config snapshot locally ----
    config_snapshot_path = output_dir / "config_snapshot.yaml"
    with open(config_snapshot_path, "w") as f:
        import yaml
        yaml.dump(vars(cfg), f, default_flow_style=False)

    # ====================================================================
    # 4. Load tokenised datasets
    # ====================================================================
    print("[4/6] Loading tokenised datasets ...")
    train_path = Path(tokenized_data_dir) / "train"
    dev_path = Path(tokenized_data_dir) / "dev"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Tokenised training data not found at {train_path}. "
            "Run `python scripts/run_tokenize.py` first."
        )
    if not dev_path.exists():
        raise FileNotFoundError(
            f"Tokenised dev data not found at {dev_path}. "
            "Run `python scripts/run_tokenize.py` first."
        )

    train_dataset = load_from_disk(str(train_path))
    eval_dataset = load_from_disk(str(dev_path))
    print(f"      Train samples: {len(train_dataset)}")
    print(f"      Eval samples:  {len(eval_dataset)}")

    collator = get_collator(tokenizer)

    # ====================================================================
    # 5. Set up TrainingArguments + Trainer
    # ====================================================================
    print("[5/6] Setting up Trainer ...")

    training_args = TrainingArguments(
        # ---- Output ----
        output_dir=str(output_dir),
        logging_dir=str(output_dir / "logs"),
        run_name=run_name,

        # ---- Batch & steps ----
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,

        # ---- Learning rate ----
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        lr_scheduler_type=cfg.lr_scheduler_type,
        weight_decay=0.01,

        # ---- Epochs ----
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,

        # ---- Precision -----
        fp16=True,
        bf16=False,

        # ---- Gradient checkpointing ----
        gradient_checkpointing=cfg.gradient_checkpointing,

        # ---- Logging ----
        logging_steps=cfg.logging_steps,
        logging_first_step=True,
        log_on_each_node=False,

        # ---- Evaluation ----
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # ---- Checkpointing ----
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        save_only_model=False,

        # ---- Optimiser ----
        optim="adamw_8bit",
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,

        # ---- W&B Integration ----
        report_to="wandb",            # Auto-log loss, lr, grad_norm, eval_loss
        # ---- Misc ----
        remove_unused_columns=False,
        seed=42,
        data_seed=42,
        ddp_find_unused_parameters=False,
        group_by_length=False,
        length_column_name="length",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        callbacks=[GPUMetricsCallback()],
    )

    # ====================================================================
    # 6. Train
    # ====================================================================
    print("[6/6] Starting training ...")
    eff_bs = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    steps_per_epoch = len(train_dataset) // eff_bs
    total_steps = steps_per_epoch * cfg.num_train_epochs
    print(f"      Effective batch size = {cfg.per_device_train_batch_size} "
          f"× {cfg.gradient_accumulation_steps} = {eff_bs}")
    print(f"      Steps per epoch ≈ {steps_per_epoch}")
    print(f"      Total steps ≈ {total_steps}")
    print(f"      Logging every {cfg.logging_steps} steps")
    print(f"      Saving every {cfg.save_steps} steps")
    print(f"      Eval every {cfg.eval_steps} steps")

    if torch.cuda.is_available():
        print(f"\n      GPU: {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"      Memory: {mem_gb:.1f} GB")
        allocated = torch.cuda.memory_allocated() / 1e6
        reserved = torch.cuda.memory_reserved() / 1e6
        print(f"      Pre-training memory: {allocated:.0f} MB alloc, "
              f"{reserved:.0f} MB reserved")

    print("\n" + "-" * 60)
    print("  TRAINING STARTED")
    print("-" * 60)

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    print("-" * 60)
    print("  TRAINING COMPLETE")
    print("-" * 60)

    # ====================================================================
    # 7. Save final adapter + log as W&B Artifact
    # ====================================================================
    print("\nSaving final adapter checkpoint ...")
    final_checkpoint_path = output_dir / "final"
    model.save_pretrained(str(final_checkpoint_path))
    tokenizer.save_pretrained(str(final_checkpoint_path))
    print(f"      Saved to {final_checkpoint_path}")

    # ---- Log adapter as versioned W&B Artifact ----
    try:
        import wandb

        if wandb.run is not None:
            best_metric = (
                trainer.state.best_metric
                if trainer.state and trainer.state.best_metric is not None
                else None
            )
            artifact = wandb.Artifact(
                name=f"adapter-{wandb.run.id}",
                type="model",
                description=(
                    f"LoRA adapter after {trainer.state.global_step} steps "
                    f"({cfg.r=}, {cfg.lora_alpha=})"
                ),
                metadata={
                    "global_step": trainer.state.global_step,
                    "epoch": trainer.state.epoch,
                    "best_eval_loss": best_metric,
                    "r": cfg.r,
                    "lora_alpha": cfg.lora_alpha,
                    "lora_dropout": cfg.lora_dropout,
                    "learning_rate": cfg.learning_rate,
                    "prompt_hash": PROMPT_HASH,
                },
            )
            artifact.add_dir(str(final_checkpoint_path))
            wandb.run.log_artifact(artifact)
            print(f"      Logged as W&B Artifact: adapter-{wandb.run.id}")

            # Mark the run as complete
            wandb.run.finish()
            print(f"      W&B run finished.")
    except ImportError:
        pass
    except Exception as e:
        print(f"      W&B artifact logging failed (non-fatal): {e}")

    # ---- Training summary ----
    if trainer.state is not None:
        print(f"\nTraining summary:")
        print(f"      Total steps:      {trainer.state.global_step}")
        print(f"      Epochs completed: {trainer.state.epoch:.2f}")
        if trainer.state.best_metric is not None:
            print(f"      Best eval loss:   {trainer.state.best_metric:.4f}")
        if trainer.state.best_model_checkpoint is not None:
            print(f"      Best checkpoint:  {trainer.state.best_model_checkpoint}")

    print(f"\nAll outputs in: {output_dir}")
