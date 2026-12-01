"""
DZECK-1 — Checkpoint manager.

- save: model + optimizer + scheduler + posisi data + RNG (resume persis)
- rotate: simpan ckpt_stepN terakhir (keep N) + ckpt_latest + ckpt_best
- load: muat kembali untuk melanjutkan training
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from config import CHECKPOINT_DIR, LOG_DIR


def ckpt_path(step: int) -> Path:
    return CHECKPOINT_DIR / f"ckpt_step{step:07d}.pt"


def latest_path() -> Path:
    return CHECKPOINT_DIR / "ckpt_latest.pt"


def best_path() -> Path:
    return CHECKPOINT_DIR / "ckpt_best.pt"


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    state: dict,
    path: Path,
) -> None:
    """state: step, epoch, data_pos, max_steps, best_val_loss, rng, config..."""
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "state": state,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # atomic: tidak ada checkpoint setengah jadi


def find_resumable() -> Path | None:
    """Checkpoint terbaik untuk resume: latest jika ada, kalau tidak best."""
    for p in (latest_path(), best_path()):
        if p.exists():
            return p
    steps = sorted(CHECKPOINT_DIR.glob("ckpt_step*.pt"))
    return steps[-1] if steps else None


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    map_location: str = "cpu",
) -> dict:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer"):
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler"):
        scheduler.load_state_dict(payload["scheduler"])
    return payload.get("state", {})


def rotate_step_checkpoints(keep: int = 3) -> None:
    steps = sorted(CHECKPOINT_DIR.glob("ckpt_step*.pt"))
    for old in steps[:-keep]:
        old.unlink(missing_ok=True)


def log_event(event: dict, path: Path | None = None) -> None:
    """Append satu baris JSON ke file log (untuk metrics/samples)."""
    path = path or (LOG_DIR / "metrics.jsonl")
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def restore_rng(state: dict) -> None:
    """Pulihkan seluruh generator acak agar resume deterministik."""
    if "rng_python" in state:
        import random

        random.setstate(state["rng_python"])
    if "rng_numpy" in state:
        np.random.set_state(state["rng_numpy"])
    if "rng_torch" in state:
        torch.set_rng_state(torch.ByteTensor(state["rng_torch"]))


def capture_rng() -> dict:
    import random

    return {
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state().tolist(),
    }
