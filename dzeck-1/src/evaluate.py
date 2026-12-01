"""
DZECK-1 — Evaluation.

- Perplexity pada validation set (batch penuh, tidak sampling)
- Perbandingan train vs val loss (deteksi overfitting / data leakage)
- Analisis kurva loss dari logs/metrics.jsonl
- Hasil ditulis ke logs/eval.json + stdout

CLI:
  python -m src.evaluate            # evaluasi checkpoint best
  python -m src.evaluate --latest   # evaluasi checkpoint latest
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import EVAL_FILE, LOG_DIR, METRICS_FILE, TRAIN_BIN, VAL_BIN  # noqa: E402
from src import checkpoint as ckpt  # noqa: E402
from src.dataset import TokenDataset  # noqa: E402
from src.generate import load_trained  # noqa: E402


@torch.no_grad()
def eval_split(model, bin_path: Path, ctx: int, batch_size: int = 16,
               max_batches: int = 40) -> dict:
    ds = TokenDataset(bin_path, ctx, batch_size, seed=999)
    losses = []
    for _ in range(min(max_batches, ds.steps_per_epoch)):
        x, y = ds.next_batch()
        _, loss = model(x, y)
        losses.append(loss.item())
    mean = float(np.mean(losses))
    return {
        "loss": round(mean, 4),
        "perplexity": round(float(math.exp(mean)), 2),
        "n_batches": len(losses),
        "n_tokens": len(losses) * batch_size * ctx,
    }


def analyze_curves() -> dict:
    """Analisis metrics.jsonl: tren loss, gap train-val, overfitting."""
    if not METRICS_FILE.exists():
        return {}
    trains, vals = [], []
    for line in METRICS_FILE.read_text().splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "train":
            trains.append((ev["step"], ev["loss"]))
        elif ev.get("type") == "val":
            vals.append((ev["step"], ev.get("val_loss")))
    out = {
        "n_train_points": len(trains),
        "n_val_points": len(vals),
    }
    if len(trains) >= 2:
        first = [l for _, l in trains[: max(1, len(trains) // 20)][:3]]
        last = [l for _, l in trains[-3:]]
        out["train_loss_awal"] = round(float(np.mean(first)), 4)
        out["train_loss_akhir"] = round(float(np.mean(last)), 4)
        out["penurunan_loss"] = round(out["train_loss_awal"] - out["train_loss_akhir"], 4)
    if len(vals) >= 2:
        steps = [s for s, _ in vals]
        losses = [l for _, l in vals]
        best_i = int(np.argmin(losses))
        out["val_loss_terbaik"] = losses[best_i]
        out["step_val_terbaik"] = steps[best_i]
        out["val_loss_terakhir"] = losses[-1]
        out["val_step_terakhir"] = steps[-1]
        # overfitting: val memburuk >= 0.05 dari titik terbaik
        out["indikasi_overfitting"] = bool(losses[-1] - losses[best_i] > 0.05)
        out["catatan"] = (
            "val loss memburuk dari titik terbaiknya -> tanda overfitting; "
            "gunakan ckpt_best"
            if out["indikasi_overfitting"]
            else "val loss masih membaik / stabil"
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="DZECK-1 evaluation")
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--ctx", type=int, default=None)
    args = ap.parse_args()

    model, tok, meta = load_trained(prefer_best=not args.latest)
    ctx = args.ctx or model.cfg.context_len
    print(f"Evaluasi checkpoint: {meta['checkpoint']} (step {meta['step']})")

    val = eval_split(model, VAL_BIN, ctx)
    train = eval_split(model, TRAIN_BIN, ctx, max_batches=40)
    curves = analyze_curves()

    result = {
        "model": meta["checkpoint"],
        "step": meta["step"],
        "params": meta["params"],
        "vocab_size": tok.vocab_size,
        "context_len": ctx,
        "val": val,
        "train_eval": train,
        "gap_train_val": round(val["loss"] - train["loss"], 4),
        "kurva": curves,
        "kesimpulan": (
            "Gap train-val kecil (<0.3): model belajar general, belum overfit."
            if val["loss"] - train["loss"] < 0.3
            else "Gap train-val besar: indikasi overfitting, pertimbangkan data lebih banyak / early stop."
        ),
    }
    EVAL_FILE.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
