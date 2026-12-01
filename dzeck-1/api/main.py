"""
DZECK-1 — REST API inference (FastAPI).

Endpoint:
  GET  /health   -> status model + RAM
  POST /generate -> {prompt, max_tokens, temperature, top_k, top_p} -> teks

Batas aman (inference tidak boleh memakan RAM):
  - prompt maksimal 512 karakter
  - max_tokens maksimal 200
  - satu generasi pada satu waktu (lock)

Jalankan dari root proyek:
  ./venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.generate import generate_text, load_trained  # noqa: E402

app = FastAPI(title="DZECK-1 Inference API", version="1.0.0")

_state = {"model": None, "tokenizer": None, "meta": None, "error": None}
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
    try:
        model, tok, meta = load_trained(prefer_best=True)
        _state.update(model=model, tokenizer=tok, meta=meta, error=None)
    except Exception as e:  # model belum ada = tetap hidup, /health melaporkan
        _state["error"] = str(e)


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
        "error": _state["error"],
        "meta": _state["meta"],
        "ram_mb": rss_mb(),
        "uptime_s": round(time.time() - _started_at, 1),
        "engine": "dzeck-1",
    }


@app.post("/generate")
def generate(req: GenerateRequest) -> dict:
    if _state["model"] is None:
        raise HTTPException(status_code=503, detail="Model belum termuat (belum ada checkpoint?)")
    with _gen_lock:  # cegah generasi paralel (RAM & CPU aman)
        text, dt = generate_text(
            _state["model"],
            _state["tokenizer"],
            req.prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
        )
    return {
        "prompt": req.prompt,
        "output": text,
        "gen_seconds": round(dt, 2),
        "meta": _state["meta"],
    }
