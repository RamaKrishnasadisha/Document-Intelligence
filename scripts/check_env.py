#!/usr/bin/env python
"""
Environment validation script for the PEFT Document Intelligence project.

Run this after installing dependencies to verify:
  - Python version
  - GPU / CUDA availability
  - Compute capability (expects sm75 for T4)
  - BF16 support (should be **False** on T4 — flags if someone runs on
    different hardware later)
  - Key library versions and their compatibility

Usage:
    python scripts/check_env.py
"""

import importlib
import platform
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# ANSI colours for terminal output
# ---------------------------------------------------------------------------

class Colours:
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    END = "\033[0m"


def ok(msg: str) -> None:
    print(f"  {Colours.GREEN}✓{Colours.END} {msg}")


def warn(msg: str) -> None:
    print(f"  {Colours.YELLOW}⚠ {msg}{Colours.END}")


def fail(msg: str) -> None:
    print(f"  {Colours.RED}✗ {msg}{Colours.END}")


def header(title: str) -> None:
    print(f"\n{Colours.CYAN}{Colours.BOLD}{title}{Colours.END}")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _check_python() -> None:
    header("1. Python")
    v = sys.version_info
    print(f"  Version: {sys.version.strip()}")
    if v >= (3, 10) and v < (3, 13):
        ok(f"Python {v.major}.{v.minor}.{v.micro} is supported (>=3.10, <3.13)")
    else:
        fail(f"Python {v.major}.{v.minor} is not supported. Use 3.10, 3.11, or 3.12.")


def _check_torch() -> dict:
    header("2. PyTorch + CUDA")
    try:
        import torch
    except ImportError as e:
        fail(f"PyTorch not installed: {e}")
        return {}

    print(f"  PyTorch version: {torch.__version__}")

    info = {"torch_version": torch.__version__}

    # --- CUDA availability ---
    cuda_avail = torch.cuda.is_available()
    if cuda_avail:
        ok("CUDA is available")
        cuda_version = torch.version.cuda or "unknown"
        print(f"  CUDA version (from torch): {cuda_version}")
        info["cuda_version"] = cuda_version
    else:
        fail("CUDA is NOT available. Check your PyTorch installation and NVIDIA driver.")
        return info

    # --- GPU count ---
    ngpu = torch.cuda.device_count()
    print(f"  GPU count: {ngpu}")
    info["gpu_count"] = ngpu

    for i in range(ngpu):
        name = torch.cuda.get_device_name(i)
        cap = torch.cuda.get_device_capability(i)
        mem_total = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        print(f"  [{i}] {name}")
        print(f"       Compute Capability: {cap[0]}.{cap[1]}")
        print(f"       Memory (total):     {mem_total:.1f} GiB")
        info[f"gpu_{i}_name"] = name
        info[f"gpu_{i}_cap"] = f"{cap[0]}.{cap[1]}"
        info[f"gpu_{i}_mem_gb"] = f"{mem_total:.1f}"

        # --- sm75 check for T4 ---
        if cap == (7, 5):
            ok("Compute capability 7.5 (T4 / Turing) — expected")
        elif cap >= (8, 0):
            warn(
                f"Compute capability {cap[0]}.{cap[1]} — Ampere or newer. "
                "BF16 and Flash Attention v2 are available. "
                "The project was designed for T4 (sm75); remove FP16 restrictions "
                "in config if using this GPU."
            )
        else:
            warn(
                f"Compute capability {cap[0]}.{cap[1]} — older than sm75. "
                "4-bit QLoRA may not work."
            )

    # --- BF16 support ---
    header("3. BF16 Support")
    bf16_supported = (
        cuda_avail and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    )
    if bf16_supported:
        warn(
            "BF16 is SUPPORTED. This GPU is NOT a T4 (or is a T4 with newer driver\n"
            "         that enables BF16 via software fallback). The project is configured\n"
            "         for FP16 — update configs/bnb_4bit_compute_dtype if using BF16."
        )
    else:
        ok("BF16 is NOT supported (expected for T4 sm75 — using FP16)")

    info["bf16_supported"] = bf16_supported

    # --- Flash Attention ---
    header("4. Flash Attention")
    try:
        import flash_attn  # noqa: F401
        warn("Flash Attention is installed but NOT used on T4 (requires sm80+)")
        info["flash_attn_installed"] = True
    except ImportError:
        ok("Flash Attention not installed (correct — not needed on T4)")

    # --- bitsandbytes ---
    header("5. bitsandbytes")
    try:
        import bitsandbytes as bnb
        print(f"  Version: {bnb.__version__}")
        ok("bitsandbytes loaded successfully")

        # Check if 4-bit is available
        if hasattr(bnb, "functional") and hasattr(bnb.functional, "quantize_4bit"):
            ok("4-bit NF4 quantization functions available")
        else:
            warn("4-bit quantization functions not found in this bitsandbytes version")

        info["bnb_version"] = bnb.__version__
    except ImportError as e:
        fail(f"bitsandbytes not installed: {e}")
    except Exception as e:
        fail(f"bitsandbytes failed to load: {e}")

    # --- Library versions ---
    header("6. Library Versions")

    libs = [
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
        ("peft", "peft"),
        ("datasets", "datasets"),
        ("wandb", "wandb"),
        ("safetensors", "safetensors"),
        ("pyyaml", "yaml"),
    ]

    for name, import_name in libs:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "unknown")
            print(f"  {name:<20} {version}")
            info[f"{name}_version"] = version
        except ImportError:
            fail(f"{name:<20} NOT INSTALLED")
            info[f"{name}_version"] = None

    return info


def _check_nvidia_smi() -> None:
    header("7. NVIDIA Driver (nvidia-smi)")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,name",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split("\n"):
                if "," in line:
                    driver, gpu_name = line.split(",")
                    print(f"  Driver: {driver.strip()}")
                    print(f"  GPU:    {gpu_name.strip()}")
        else:
            # stderr may have the error; that's fine
            warn("nvidia-smi ran but returned no GPU info")
    except FileNotFoundError:
        fail("nvidia-smi not found. NVIDIA driver may not be installed.")
    except subprocess.TimeoutExpired:
        warn("nvidia-smi timed out.")
    except Exception as e:
        warn(f"nvidia-smi check failed: {e}")


def _check_disk_structure() -> None:
    header("8. Project Structure")
    project_root = Path(__file__).resolve().parent.parent
    required_dirs = [
        "src/data",
        "src/models",
        "src/train",
        "src/inference",
        "src/eval",
        "scripts",
        "data/raw",
        "data/processed",
        "data/tokenized",
        "configs",
        "tests",
    ]
    for d in required_dirs:
        p = project_root / d
        if p.is_dir():
            ok(f"{d}/")
        else:
            fail(f"{d}/ — MISSING")

    required_files = [
        "requirements.txt",
        "configs/default.yaml",
    ]
    for f in required_files:
        p = project_root / f
        if p.is_file():
            ok(f)
        else:
            fail(f" — MISSING")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print(f"\n{'='*60}")
    print(f"  Environment Check — PEFT for Document Intelligence")
    print(f"  Platform: {platform.system()} {platform.release()}")
    print(f"  Hostname: {platform.node()}")
    print(f"{'='*60}")

    results = {}
    try:
        _check_python()
        tc_results = _check_torch()
        results.update(tc_results)
        _check_nvidia_smi()
        _check_disk_structure()
    except Exception as e:
        fail(f"Unexpected error during environment check: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Summary
    header("Summary")
    cuda_ok = results.get("cuda_version") is not None
    torch_ok = results.get("torch_version") is not None
    bnb_ok = results.get("bnb_version") is not None

    if cuda_ok and torch_ok and bnb_ok:
        ok("All critical components are installed and compatible.")
        print(f"  Ready to train on {results.get('gpu_0_name', 'unknown GPU')} ({results.get('gpu_0_cap', '?')})")
        print(f"  Compute dtype: float16 (BF16 supported: {results.get('bf16_supported', 'unknown')})")
    else:
        fail("Some critical components are missing or misconfigured.")
        if not cuda_ok:
            print("  → Fix: Install CUDA-compatible PyTorch (see README.md)")
        if not bnb_ok:
            print("  → Fix: Install bitsandbytes (see README.md)")
        sys.exit(1)

    print("")


if __name__ == "__main__":
    main()
