"""
DZECK-1 — REST API inference (FastAPI) — SATU model, dua generasi.

DZECK-1 v2 (utama): hasil merge GPT-2 Indonesian 124M (MIT) yang dilanjutkan
training-nya pada korpus Wikipedia sendiri — dimuat lewat src.generate_v2.
DZECK-1 v1 (fallback): model 3,36 jt parameter hasil training dari nol.

Endpoint:
  GET  /health   -> engine aktif + meta + RAM
  POST /generate -> {prompt, max_tokens, temperature, top_k, top_p} -> teks

Batas aman (inference tidak boleh memakan RAM mesin training):
  - prompt maksimal 512 karakter, max_tokens 200
  - satu generasi pada satu waktu (lock)
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

app = FastAPI(title="DZECK-1 Inference API", version="2.0.0")

_state = {
    "engine": None,        # "dzeck-1-v2*" | "dzeck-1-v1"
    "model": None,
    "tokenizer": None,
    "meta": None,
    "gen": None,           # fungsi generation sesuai engine
    "error": None,
}
_gen_lock = threading.Lock()
_started_at = time.time()


def rss_mb() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


@app.on_event("startup")
def load_model() -> None:
    torch.set_num_threads(3)
    # 1) DZECK-1 v2 (merge GPT-2 Indonesian + continued pretraining)
    try:
        from src.generate_v2 import generate_text_v2, load_trained_v2

        model, tok, meta, engine = load_trained_v2()
        _state.update(
            engine=engine, model=model, tokenizer=tok, meta=meta,
            gen=lambda p, n, t, k, pp: generate_text_v2(
                model, tok, p, max_tokens=n, temperature=t, top_k=k, top_p=pp
            ),
            error=None,
        )
        return
    except Exception as e:
        v2_error = str(e)
    # 2) fallback: DZECK-1 v1 (dari nol)
    try:
        from src.generate import generate_text, load_trained

        model, tok, meta = load_trained(prefer_best=True)
        _state.update(
            engine="dzeck-1-v1", model=model, tokenizer=tok, meta=meta,
            gen=lambda p, n, t, k, pp: generate_text(
                model, tok, p, max_tokens=n, temperature=t, top_k=k, top_p=pp
            ),
            error=None,
        )
    except Exception as e:
        _state["error"] = f"v2: {v2_error} | v1: {e}"


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=512)
    max_tokens: int = Field(default=80, ge=5, le=200)
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    top_k: int = Field(default=50, ge=0, le=200)
    top_p: float = Field(default=0.95, ge=0.1, le=1.0)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if _state["model"] is not None else "no_model",
        "model_loaded": _state["model"] is not None,
        "engine": _state["engine"],
        "error": _state["error"],
        "meta": _state["meta"],
        "ram_mb": rss_mb(),
        "uptime_s": round(time.time() - _started_at, 1),
    }


@app.post("/generate")
def generate(req: GenerateRequest) -> dict:
    if _state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model belum termuat: {_state['error']}",
        )
    with _gen_lock:  # cegah generasi paralel (RAM & CPU aman)
        text, dt = _state["gen"](
            req.prompt, req.max_tokens, req.temperature, req.top_k, req.top_p
        )
    return {
        "prompt": req.prompt,
        "output": text,
        "gen_seconds": round(dt, 2),
        "engine": _state["engine"],
        "meta": _state["meta"],
    }
