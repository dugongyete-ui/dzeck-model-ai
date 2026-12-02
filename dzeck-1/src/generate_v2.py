"""
DZECK-1 v2 — Generation engine & CLI (model merge GPT-2 Indonesian).

SATU model DZECK-1 (bukan model terpisah). Urutan pemuatan:
  1. models/dzeck1-v2        -> model final hasil continued pretraining
  2. checkpoints_v2/latest   -> snapshot terakhir saat training masih berjalan
  3. pretrained/gpt2-...     -> backbone (MIT) sebelum continued training selesai
(v1 di /checkpoints tetap tersedia lewat src.generate lama sebagai fallback.)

CLI:
  python -m src.generate_v2 --prompt "Indonesia adalah" --max-tokens 80 --json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DZECK_V2_DIR, GPT2_PRETRAINED_DIR  # noqa: E402
from src.train_v2 import latest_v2_path  # noqa: E402


def load_trained_v2():
    """Muat model DZECK-1 v2. Return (model, tokenizer, meta, engine)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 1) model final hasil continued pretraining
    if (DZECK_V2_DIR / "config.json").exists():
        model = AutoModelForCausalLM.from_pretrained(str(DZECK_V2_DIR))
        tokenizer = AutoTokenizer.from_pretrained(str(DZECK_V2_DIR))
        meta_file = DZECK_V2_DIR / "meta.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        meta = {"checkpoint": "models/dzeck1-v2 (final)", **meta}
        engine = "dzeck-1-v2"
    # 2) snapshot training berjalan
    elif latest_v2_path().exists():
        payload = torch.load(latest_v2_path(), map_location="cpu", weights_only=False)
        model = AutoModelForCausalLM.from_pretrained(str(GPT2_PRETRAINED_DIR))
        model.load_state_dict(payload["model"])
        tokenizer = AutoTokenizer.from_pretrained(str(GPT2_PRETRAINED_DIR))
        st = payload.get("state", {})
        meta = {
            "checkpoint": latest_v2_path().name,
            "step": st.get("step"),
            "best_val_loss": st.get("best_val_loss"),
            "params": st.get("params"),
        }
        engine = "dzeck-1-v2-ckpt"
    # 3) backbone (sebelum continued training selesai / dimulai)
    elif (GPT2_PRETRAINED_DIR / "pytorch_model.bin").exists():
        model = AutoModelForCausalLM.from_pretrained(str(GPT2_PRETRAINED_DIR))
        tokenizer = AutoTokenizer.from_pretrained(str(GPT2_PRETRAINED_DIR))
        meta = {
            "checkpoint": "backbone-gpt2-small-indonesian (MIT)",
            "note": "continued pretraining v2 belum selesai — memakai backbone",
            "params": sum(p.numel() for p in model.parameters()),
        }
        engine = "dzeck-1-v2-base"
    else:
        raise RuntimeError(
            "Model v2 belum ada — jalankan scripts/pretrained_setup.sh lalu "
            "bash scripts/train_v2.sh (atau lanjutkan src.generate untuk v1)"
        )
    model.eval()
    return model, tokenizer, meta, engine


@torch.no_grad()
def generate_text_v2(model, tokenizer, prompt: str, max_tokens: int = 80,
                     temperature: float = 0.8, top_k: int = 50,
                     top_p: float = 0.95):
    """Return (teks_prompt+lanjutan, detik)."""
    enc = tokenizer(prompt, return_tensors="pt")
    t0 = time.time()
    out = model.generate(
        **enc,
        max_new_tokens=max(5, min(300, max_tokens)),
        do_sample=True,
        temperature=max(0.1, min(2.0, temperature)),
        top_k=max(0, min(200, top_k)),
        top_p=max(0.1, min(1.0, top_p)),
        pad_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return text, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description="DZECK-1 v2 generation (merge GPT-2)")
    ap.add_argument("--prompt", type=str, default="Indonesia adalah negara")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--json", action="store_true", help="keluarkan JSON")
    args = ap.parse_args()

    try:
        model, tok, meta, engine = load_trained_v2()
    except RuntimeError as e:
        if args.json:
            print(json.dumps({"error": str(e)}))
        else:
            print(f"ERROR: {e}")
        return 1

    text, dt = generate_text_v2(
        model, tok, args.prompt,
        max_tokens=args.max_tokens, temperature=args.temperature,
        top_k=args.top_k, top_p=args.top_p,
    )
    payload = {
        "prompt": args.prompt,
        "output": text,
        "gen_seconds": round(dt, 2),
        "tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "engine": engine,
        **meta,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(f"[{engine} | {meta.get('checkpoint')} | step {meta.get('step')}]")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
