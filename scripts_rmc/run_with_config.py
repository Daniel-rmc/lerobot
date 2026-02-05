#!/usr/bin/env python3
"""
Launcher: run training with a JSON config file.
Usage: python run_with_config.py path/to/config.json [--dry-run]
"""
import json
import sys
from pathlib import Path
import subprocess

if len(sys.argv) < 2:
    print("Usage: run_with_config.py path/to/config.json [--dry-run]")
    sys.exit(1)

config_path = Path(sys.argv[1])
if not config_path.exists():
    print(f"Config not found: {config_path}")
    sys.exit(1)

dry_run = "--dry-run" in sys.argv[2:]

with config_path.open() as f:
    cfg = json.load(f)

# base script path (relative to this script)
script = (Path(__file__).resolve().parent / "train_pi05.sh").resolve()
cmd = [str(script)]

# map simple keys to CLI args
if cfg.get("gpu_num") is not None:
    cmd.append(f"--gpu_num={int(cfg['gpu_num'])}")
if cfg.get("gpu_ids"):
    cmd.append(f"--gpu_ids={cfg['gpu_ids']}")
if cfg.get("epochs") is not None:
    cmd.append(f"--epochs={int(cfg['epochs'])}")
if cfg.get("fast"):
    cmd.append("--fast")

# LoRA options
if cfg.get("lora"):
    cmd.append("--lora")
else:
    # explicit no-lora only if provided and false
    if "lora" in cfg and not cfg.get("lora"):
        cmd.append("--no-lora")

if cfg.get("lora_rank") is not None:
    cmd.append(f"--lora_rank={int(cfg['lora_rank'])}")
if cfg.get("lora_alpha") is not None:
    cmd.append(f"--lora_alpha={int(cfg['lora_alpha'])}")
if cfg.get("lora_dropout") is not None:
    cmd.append(f"--lora_dropout={float(cfg['lora_dropout'])}")
if cfg.get("lora_targets"):
    # expect comma-separated string
    cmd.append(f"--lora_targets={cfg['lora_targets']}")
if cfg.get("freeze_base"):
    cmd.append("--freeze_base")

print("Launching training with command:")
print(" ".join(map(lambda s: (s if ' ' not in s else '"'+s+'"'), cmd)))

if dry_run:
    print("Dry run only; not executing.")
    sys.exit(0)

# Execute the training script (preserve environment)
ret = subprocess.run(cmd)
if ret.returncode != 0:
    print(f"Training process exited with code {ret.returncode}")
    sys.exit(ret.returncode)

print("Training launcher finished successfully.")
