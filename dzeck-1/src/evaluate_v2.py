"""
DZECK-1 v2 — Evaluasi perplexity pada val set (tokenizer GPT-2).

Mode:
  default  : evaluasi model v2 terbaik yang tersedia (final / checkpoint)
  --base   : evaluasi backbone GPT-2 mentah (titik awal sebelum continued
             training) — untuk perbandingan before/after

Hasil ditulis ke logs/eval_v2.json (atau eval_v2_base.json) dan mencantumkan
perbandingan dengan v1 (logs/eval.json) bila ada.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (  # noqa: E402
    EVAL_FILE,
    EVAL_V2_BASE_FILE,
    EVAL_V2_FILE,
    GPT2_PRETRAINED_DIR,
    VAL_GPT2_BIN,
    GPT2TrainConfig,
)
from src.dataset import TokenDataset, build_bins_gpt2, load_bin_gpt2_meta  # noqa: E402
from src.generate_v2 import load_trained_v2  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="DZECK-1 v2 evaluation")
    ap.add_argument("--base", action="store_true",
                    help="evaluasi backbone GPT-2 mentah (sebelum continued training)")
    ap.add_argument("--batches", type=int, default=24,
                    help="jumlah batch val yang disampel (default 24, ~25 ribu token)")
    args = ap.parse_args()

    cfg = GPT2TrainConfig()
    torch.set_num_threads(cfg.num_threads)

    # --- data val (tokenizer GPT-2) ---
    from transformers import AutoTokenizer

    meta = load_bin_gpt2_meta()
    if not meta:
        print("Tokenisasi korpus dengan tokenizer GPT-2 ...")
        tok = AutoTokenizer.from_pretrained(str(GPT2_PRETRAINED_DIR))
        meta = build_bins_gpt2(tok)
    val_ds = TokenDataset(VAL_GPT2_BIN, cfg.context_len, cfg.batch_size, seed=cfg.seed + 7)

    # --- model ---
    if args.base:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(str(GPT2_PRETRAINED_DIR))
        engine = "dzeck-1-v2-base (backbone MIT, sebelum continued training)"
        model_name = "backbone-gpt2-small-indonesian"
    else:
        model, _tok, _meta, engine = load_trained_v2()
        model_name = engine
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    print(f"Evaluasi: {engine} | {args.batches} batch x "
          f"{cfg.batch_size}x{cfg.context_len} token ...")
    t0 = time.time()
    losses = []
    with torch.no_grad():
        val_ds.set_state(0, 0)
        for i in range(args.batches):
            try:
                x, _y = val_ds.next_batch()
            except Exception:
                break
            # label = x (HF menggeser label secara internal; y TokenDataset
            # sudah digeser — kontrak engine v1, tidak dipakai di sini).
            out = model(input_ids=x, labels=x)
            losses.append(out.loss.item())
            if (i + 1) % 6 == 0:
                print(f"  batch {i + 1}/{args.batches}: loss berjalan "
                      f"{float(np.mean(losses)):.4f}")
    mean_loss = float(np.mean(losses))
    ppl = float(math.exp(mean_loss))
    n_tokens = int(sum(cfg.batch_size * cfg.context_len for _ in losses))

    # --- perbandingan dengan v1 ---
    v1 = {}
    if EVAL_FILE.exists():
        try:
            e1 = json.loads(EVAL_FILE.read_text())
            v1 = {
                "val_loss": e1.get("val", {}).get("loss"),
                "val_perplexity": e1.get("val", {}).get("perplexity"),
                "params": e1.get("params"),
                "catatan": "v1 = model 3,36 jt parameter dilatih dari nol (selesai)",
            }
        except (json.JSONDecodeError, OSError):
            pass

    result = {
        "model": model_name,
        "engine": engine,
        "params": n_params,
        "vocab_size": 50257,
        "context_len": cfg.context_len,
        "val": {
            "loss": round(mean_loss, 4),
            "perplexity": round(ppl, 2),
            "n_batches": len(losses),
            "n_tokens": n_tokens,
            "catatan": f"disampel {len(losses)} batch (eval penuh terlalu lambat di CPU)",
        },
        "eval_seconds": round(time.time() - t0, 1),
        "perbandingan_v1": v1 if v1 else None,
        "backbone": "cahya/gpt2-small-indonesian-522M (MIT)",
        "corpus": "Wikipedia Bahasa Indonesia (CC BY-SA 4.0) — val split DZECK-1",
    }

    out_path = EVAL_V2_BASE_FILE if args.base else EVAL_V2_FILE
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nHasil ditulis ke {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
