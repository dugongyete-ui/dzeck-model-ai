"""DZECK-1 — Serving model open-source (.pt) INSTAN via FastAPI (port 8001).

Model (bobot PyTorch .bin, siap pakai tanpa training):
  - gpt2-id  : cahya/gpt2-small-indonesian-522M (GPT-2 124M, byte-BPE, MIT)
  - indogpt  : indobenchmark/indogpt (GPT-2 arsitektur, SentencePiece, MIT)
               tokenizer memakai IndoNLGTokenizer (vendor Apache-2.0, file
               src/tokenization_indonlg.py dari indobenchmark/indonlg).
Model di-load on-demand lalu di-cache di RAM (latensi berikutnya jauh lebih cepat).
"""
import threading
import time
from pathlib import Path
from typing import Dict

import torch
from fastapi import FastAPI
from pydantic import BaseModel

from src.tokenization_indonlg import IndoNLGTokenizer

ROOT = Path("/data/dzeck-1/models/opensource")
MODELS = {
    "gpt2-id": {
        "dir": ROOT / "gpt2-small-indonesian",
        "label": "GPT-2 Indonesian 124M (cahya/gpt2-small-indonesian-522M, MIT)",
    },
    "indogpt": {
        "dir": ROOT / "indogpt",
        "label": "IndoGPT (indobenchmark/indogpt, MIT)",
    },
}

app = FastAPI(title="DZECK Open-Source Serving")
_lock = threading.Lock()
_cache: Dict[str, dict] = {}


def get_model(name: str) -> dict:
    """Lazy-load + cache (thread-safe)."""
    with _lock:
        if name in _cache:
            return _cache[name]
        from transformers import AutoModelForCausalLM, AutoTokenizer

        d = str(MODELS[name]["dir"])
        if name == "indogpt":
            tok = IndoNLGTokenizer(str(MODELS[name]["dir"] / "sentencepiece.bpe.model"))
        else:
            tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForCausalLM.from_pretrained(d)
        model.eval()
        _cache[name] = {"tok": tok, "model": model}
        return _cache[name]


class GenReq(BaseModel):
    prompt: str
    model: str = "gpt2-id"
    max_tokens: int = 80
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95


@app.get("/health")
def health():
    return {
        "ok": True,
        "available": {k: str(v["dir"]) for k, v in MODELS.items()},
        "loaded": sorted(_cache.keys()),
    }


@app.post("/generate")
def generate(r: GenReq):
    try:
        name = r.model if r.model in MODELS else "gpt2-id"
        missing = [
            k
            for k, v in MODELS.items()
            if not (v["dir"] / "pytorch_model.bin").exists()
        ]
        if name in missing:
            return {
                "ok": False,
                "error": f"bobot {name} belum terunduh — jalankan scripts/opensource_setup.sh",
            }
        entry = get_model(name)
        tok, model = entry["tok"], entry["model"]
        enc = tok(r.prompt, return_tensors="pt")
        n_in = enc["input_ids"].shape[1]
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max(5, min(300, r.max_tokens)),
                do_sample=True,
                temperature=max(0.1, min(2.0, r.temperature)),
                top_k=max(0, min(200, r.top_k)),
                top_p=max(0.1, min(1.0, r.top_p)),
                pad_token_id=tok.eos_token_id,
            )
        dt = time.time() - t0
        text = tok.decode(out[0][n_in:], skip_special_tokens=True)
        return {
            "ok": True,
            "model": name,
            "label": MODELS[name]["label"],
            "gen_seconds": round(dt, 2),
            "output": text,
        }
    except Exception as e:  # jangan biarkan 500 Internal Server Error telanjang
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
