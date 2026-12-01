"""
DZECK-1 — Text generation engine & inference CLI.

Memuat checkpoint terbaik (atau latest), lalu menghasilkan teks Bahasa
Indonesia dengan temperature, top-k, dan top-p sampling.

CLI:
  python -m src.generate --prompt "Indonesia adalah" --max-tokens 80
  python -m src.generate --prompt "..." --json   (untuk integrasi Web UI)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ExperimentConfig  # noqa: E402
from src import checkpoint as ckpt  # noqa: E402
from src.model import build_model  # noqa: E402
from src.tokenizer import DzeckTokenizer  # noqa: E402


def load_trained(tokenizer: DzeckTokenizer | None = None, prefer_best: bool = True):
    """Muat model terlatih + tokenizer. Kembalikan (model, tokenizer, meta)."""
    tokenizer = tokenizer or DzeckTokenizer()
    if not tokenizer.is_trained:
        raise RuntimeError("Tokenizer belum dilatih")
    path = ckpt.best_path() if prefer_best and ckpt.best_path().exists() else ckpt.find_resumable()
    if path is None:
        raise RuntimeError("Belum ada checkpoint — latih model dulu (src/train.py)")
    # muat konfigurasi yang tersimpan di checkpoint (bukan default!)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved_cfg = payload.get("state", {}).get("config", {})
    mcfg = saved_cfg.get("model", {})
    from config import ModelConfig

    model_cfg = ModelConfig()
    for k, v in mcfg.items():
        if k in ModelConfig.__dataclass_fields__:
            setattr(model_cfg, k, v)
    model_cfg.vocab_size = tokenizer.vocab_size  # pastikan sinkron dgn tokenizer
    model = build_model(model_cfg)
    model.load_state_dict(payload["model"])
    model.eval()
    meta = {
        "checkpoint": str(path.name),
        "step": payload.get("state", {}).get("step"),
        "best_val_loss": payload.get("state", {}).get("best_val_loss"),
        "val_loss": payload.get("state", {}).get("val_loss"),
        "params": payload.get("state", {}).get("params"),
    }
    return model, tokenizer, meta


@torch.no_grad()
def generate_text(
    model,
    tokenizer: DzeckTokenizer,
    prompt: str,
    max_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
) -> str:
    ids = tokenizer.encode(prompt, add_bos=True)
    if not ids:
        ids = [tokenizer.bos_id]
    idx = torch.tensor([ids], dtype=torch.long)
    t0 = time.time()
    out = model.generate(
        idx,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_id=None,
    )
    gen_ids = out[0].tolist()
    # tampilkan prompt + lanjutan generation
    return tokenizer.decode(gen_ids), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description="DZECK-1 generation")
    ap.add_argument("--prompt", type=str, default="Indonesia adalah negara")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--latest", action="store_true", help="pakai latest, bukan best")
    ap.add_argument("--json", action="store_true", help="keluarkan JSON")
    args = ap.parse_args()

    try:
        model, tok, meta = load_trained(prefer_best=not args.latest)
    except RuntimeError as e:
        if args.json:
            print(json.dumps({"error": str(e)}))
        else:
            print(f"ERROR: {e}")
        return 1

    text, dt = generate_text(
        model,
        tok,
        args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "prompt": args.prompt,
                    "output": text,
                    "gen_seconds": round(dt, 2),
                    "tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "top_k": args.top_k,
                    "top_p": args.top_p,
                    **meta,
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"[checkpoint: {meta['checkpoint']} | step {meta['step']}]")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
