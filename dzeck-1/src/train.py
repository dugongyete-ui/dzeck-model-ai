"""
DZECK-1 — Training engine (true pretraining from random initialization).

- Next-token prediction + cross entropy loss
- Backpropagation + AdamW (param groups decay / no-decay)
- Gradient clipping 1.0
- LR scheduler: linear warmup + cosine decay
- Logging metrics JSONL (untuk Web UI) + status.json
- Validation loss & perplexity berkala
- Checkpoint otomatis + resume setelah restart server
- Early stopping berbasis val loss (deteksi overfitting)
- Sampling otomatis berkala (bukti model belajar)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (  # noqa: E402
    CHECKPOINT_DIR,
    CONTROL_DIR,
    LOG_DIR,
    METRICS_FILE,
    SAMPLES_FILE,
    STATUS_FILE,
    STOP_FILE,
    ExperimentConfig,
    TOKENIZER_PREFIX,
    base_preset,
    ensure_dirs,
    smoke_preset,
)
from src import checkpoint as ckpt  # noqa: E402
from src.dataset import TokenDataset, build_bins, load_bin_meta  # noqa: E402
from src.model import build_model  # noqa: E402
from src.tokenizer import DzeckTokenizer  # noqa: E402


# ----------------------------------------------------------------------------
# util
# ----------------------------------------------------------------------------
def rss_mb() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def write_status(payload: dict) -> None:
    payload = {"updated_at": now_iso(), **payload}
    tmp = STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    tmp.replace(STATUS_FILE)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_jsonl(path: Path, obj: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------
# optimizer & scheduler
# ----------------------------------------------------------------------------
def build_optimizer(model: torch.nn.Module, cfg: ExperimentConfig):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.dim() <= 1 else decay).append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.train.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=cfg.train.lr,
        betas=(cfg.train.beta1, cfg.train.beta2),
    )


def build_scheduler(optimizer, cfg: ExperimentConfig, total_steps: int):
    warmup = cfg.train.warmup_steps
    min_factor = cfg.train.min_lr / max(cfg.train.lr, 1e-9)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ----------------------------------------------------------------------------
# validation & sampling
# ----------------------------------------------------------------------------
@torch.no_grad()
def validate(model, val_ds: TokenDataset, n_batches: int) -> tuple[float, float]:
    model.eval()
    losses = []
    saved_state = (val_ds.state.epoch, val_ds.state.pos)
    val_ds.set_state(0, 0)
    for _ in range(n_batches):
        try:
            x, y = val_ds.next_batch()
        except Exception:
            break
        _, loss = model(x, y)
        losses.append(loss.item())
    val_ds.set_state(*saved_state)
    model.train()
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    return mean_loss, float(math.exp(mean_loss)) if losses else float("nan")


@torch.no_grad()
def sample_text(model, tokenizer: DzeckTokenizer, prompt: str, cfg: ExperimentConfig) -> str:
    model.eval()
    ids = tokenizer.encode(prompt, add_bos=True)
    idx = torch.tensor([ids], dtype=torch.long)
    out = model.generate(
        idx,
        max_new_tokens=cfg.train.sample_tokens,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
    )
    model.train()
    return tokenizer.decode(out[0].tolist())


# ----------------------------------------------------------------------------
# main training
# ----------------------------------------------------------------------------
def train(args) -> int:
    ensure_dirs()
    cfg = smoke_preset() if args.preset == "smoke" else base_preset()
    if args.max_steps:
        cfg.train.max_steps = args.max_steps

    torch.set_num_threads(cfg.train.num_threads)
    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)

    # --- tokenizer (harus sudah dilatih) ---
    tokenizer = DzeckTokenizer()
    if not tokenizer.is_trained:
        write_status({"state": "error", "message": "Tokenizer belum ada — jalankan training tokenizer dulu"})
        print("ERROR: tokenizer belum dilatih. Jalankan: python -m src.tokenizer")
        return 1
    cfg.model.vocab_size = tokenizer.vocab_size

    # --- bins (tokenisasi korpus) ---
    meta = load_bin_meta()
    if not (args.skip_bins_if_done and meta) or meta.get("vocab_size") != tokenizer.vocab_size:
        print("Tokenisasi korpus -> bin ...")
        meta = build_bins(tokenizer, cfg.data.max_doc_tokens)
        print(f"train={meta['train_tokens']} token, val={meta['val_tokens']} token")
    if meta["train_tokens"] < cfg.model.context_len * 40:
        write_status({"state": "error", "message": "Korpus terlalu kecil untuk training"})
        print("ERROR: korpus terlalu kecil")
        return 1

    # --- dataset ---
    train_ds = TokenDataset(
        _train_bin(),
        cfg.model.context_len,
        cfg.train.batch_size,
        seed=cfg.train.seed,
    )
    val_ds = TokenDataset(
        _val_bin(), cfg.model.context_len, cfg.train.batch_size, seed=cfg.train.seed + 7
    )

    # --- model (random init) ---
    model = build_model(cfg.model)
    n_params, _ = model.count_params()
    print(f"Parameter: {n_params:,} ({model.param_size_mb():.1f} MB FP32)")
    print(f"Konfigurasi: {cfg.model}")
    print(f"Train: {cfg.train}")

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, cfg.train.max_steps)

    # --- resume ---
    start_step = 0
    best_val = float("inf")
    bad_vals = 0
    tokens_seen = 0
    started_at = time.time()
    run_history_seconds = 0.0
    last_val_loss = None
    last_val_ppl = None
    if args.resume:
        path = ckpt.find_resumable()
        if path:
            state = ckpt.load_checkpoint(path, model, optimizer, scheduler)
            start_step = state.get("step", 0)
            best_val = state.get("best_val_loss", float("inf"))
            tokens_seen = state.get("tokens_seen", 0)
            run_history_seconds = state.get("total_train_seconds", 0.0)
            train_ds.set_state(state.get("epoch", 0), state.get("data_pos", 0))
            bad_vals = state.get("bad_vals", 0)
            last_val_loss = state.get("val_loss")
            last_val_ppl = state.get("val_ppl")
            ckpt.restore_rng(state.get("rng", {}))
            if state.get("max_steps"):
                cfg.train.max_steps = max(cfg.train.max_steps, state["max_steps"])
            print(f"RESUME dari {path.name}: step={start_step} best_val={best_val:.4f}")
        else:
            print("Tidak ada checkpoint untuk di-resume — mulai dari nol.")

    # --- kontrol stop yang rapi ---
    stop_requested = {"flag": False}

    def request_stop(signum, frame):
        stop_requested["flag"] = True
        print(f"\n[master] sinyal stop diterima ({signum}); menyimpan checkpoint ...")

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def check_stop_file() -> bool:
        if STOP_FILE.exists():
            STOP_FILE.unlink(missing_ok=True)
            stop_requested["flag"] = True
            return True
        return False

    write_status(
        {
            "state": "training",
            "preset": cfg.train.preset,
            "step": start_step,
            "max_steps": cfg.train.max_steps,
            "params": n_params,
            "vocab_size": cfg.model.vocab_size,
            "context_len": cfg.model.context_len,
            "batch_size": cfg.train.batch_size,
            "layers": cfg.model.num_layers,
            "heads": cfg.model.num_heads,
            "embed_dim": cfg.model.embed_dim,
            "corpus_tokens": meta["train_tokens"],
            "val_tokens": meta["val_tokens"],
            "train_docs": meta.get("train_docs"),
            "val_docs": meta.get("val_docs"),
            "message": "training berjalan",
            "started_at": now_iso(),
        }
    )

    # --- loop training ---
    model.train()
    t_last = time.time()
    tok_last = tokens_seen
    loss_acc = 0.0
    n_acc = 0
    log_file = open(LOG_DIR / "train_console.log", "a", encoding="utf-8")

    def cprint(msg: str) -> None:
        # HANYA satu penulis untuk train_console.log. Jangan juga print ke stdout:
        # stdout shell sudah di-redirect ke file lain, dan dua fd yang menulis
        # ke file yang sama membuat baris saling menimpa (disk FUSE tidak atomik).
        log_file.write(msg + "\n")
        log_file.flush()

    cprint(
        f"[{now_iso()}] mulai training step {start_step} -> {cfg.train.max_steps} "
        f"| threads={cfg.train.num_threads} batch={cfg.train.batch_size}"
    )

    step = start_step
    while step < cfg.train.max_steps:
        if stop_requested["flag"] or check_stop_file():
            break

        x, y = train_ds.next_batch()
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()
        scheduler.step()

        step += 1
        tokens_seen += x.numel()
        loss_acc += loss.item()
        n_acc += 1

        # --- logging berkala ---
        if step % cfg.train.log_interval == 0:
            now = time.time()
            dt = now - t_last
            tps = (tokens_seen - tok_last) / dt if dt > 0 else 0.0
            mean_loss = loss_acc / max(1, n_acc)
            lr_now = optimizer.param_groups[0]["lr"]
            event = {
                "type": "train",
                "t": now_iso(),
                "step": step,
                "epoch": train_ds.state.epoch,
                "loss": round(mean_loss, 4),
                "lr": round(lr_now, 8),
                "tps": round(tps, 1),
                "ram_mb": rss_mb(),
                "tokens_seen": tokens_seen,
                "sec_per_step": round(dt / max(1, n_acc), 3),
            }
            append_jsonl(METRICS_FILE, event)
            eta = (cfg.train.max_steps - step) * (dt / max(1, n_acc))
            write_status(
                {
                    "state": "training",
                    "step": step,
                    "max_steps": cfg.train.max_steps,
                    "epoch": train_ds.state.epoch,
                    "loss": round(mean_loss, 4),
                    "lr": round(lr_now, 8),
                    "tps": round(tps, 1),
                    "ram_mb": rss_mb(),
                    "tokens_seen": tokens_seen,
                    "eta_seconds": round(eta),
                    "run_seconds": round(now - started_at + run_history_seconds),
                    "params": n_params,
                    "vocab_size": cfg.model.vocab_size,
                    "val_loss": last_val_loss,
                    "val_ppl": last_val_ppl,
                    "best_val_loss": (
                        round(best_val, 4) if math.isfinite(best_val) else None
                    ),
                    "message": "training berjalan",
                }
            )
            cprint(
                f"step {step:>6}/{cfg.train.max_steps} | loss {mean_loss:.4f} "
                f"| lr {lr_now:.2e} | {tps:,.0f} tok/s | {event['sec_per_step']}s/step "
                f"| RSS {event['ram_mb']}MB"
            )
            loss_acc, n_acc = 0.0, 0
            t_last, tok_last = now, tokens_seen

        # --- validasi + checkpoint + sampling berkala ---
        if step % cfg.train.val_interval == 0 or step == cfg.train.max_steps:
            val_loss, val_ppl = validate(model, val_ds, cfg.train.val_batches)
            last_val_loss = round(val_loss, 4)
            last_val_ppl = round(val_ppl, 2)
            append_jsonl(
                METRICS_FILE,
                {
                    "type": "val",
                    "t": now_iso(),
                    "step": step,
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(val_ppl, 2),
                    "ram_mb": rss_mb(),
                },
            )
            cprint(
                f"  >> VAL step {step}: loss {val_loss:.4f} | ppl {val_ppl:.2f}"
            )
            improved = val_loss < best_val - cfg.train.min_val_improve
            if improved:
                best_val = val_loss
                bad_vals = 0
            else:
                bad_vals += 1

            sample = sample_text(model, tokenizer, cfg.train.sample_prompt, cfg)
            append_jsonl(
                SAMPLES_FILE,
                {
                    "t": now_iso(),
                    "step": step,
                    "prompt": cfg.train.sample_prompt,
                    "output": sample,
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(val_ppl, 2),
                },
            )
            cprint(f"  >> SAMPLE step {step}: {sample!r}")

            state = {
                "step": step,
                "epoch": train_ds.state.epoch,
                "data_pos": train_ds.state.pos,
                "max_steps": cfg.train.max_steps,
                "best_val_loss": best_val,
                "bad_vals": bad_vals,
                "tokens_seen": tokens_seen,
                "total_train_seconds": time.time() - started_at + run_history_seconds,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "rng": ckpt.capture_rng(),
                "config": cfg.to_dict(),
                "params": n_params,
            }
            ckpt.save_checkpoint(model, optimizer, scheduler, state, ckpt.latest_path())
            if step % cfg.train.ckpt_interval == 0:
                ckpt.save_checkpoint(
                    model, optimizer, scheduler, state, ckpt.ckpt_path(step)
                )
                ckpt.rotate_step_checkpoints(keep=3)
            if improved:
                ckpt.save_checkpoint(
                    model, optimizer, scheduler, state, ckpt.best_path()
                )

            write_status(
                {
                    "state": "training",
                    "step": step,
                    "max_steps": cfg.train.max_steps,
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(val_ppl, 2),
                    "best_val_loss": round(best_val, 4),
                    "loss": round(loss_acc / max(1, n_acc), 4),
                    "tokens_seen": tokens_seen,
                    "ram_mb": rss_mb(),
                    "params": n_params,
                    "message": "training berjalan",
                }
            )
            if bad_vals >= cfg.train.early_stop_patience:
                cprint(
                    f"EARLY STOP: val loss tidak membaik {bad_vals}x berturut-turut "
                    f"(overfitting). best_val={best_val:.4f}"
                )
                write_status(
                    {
                        "state": "completed",
                        "step": step,
                        "max_steps": cfg.train.max_steps,
                        "best_val_loss": round(best_val, 4),
                        "params": n_params,
                        "message": f"early stop (overfitting) pada step {step}; "
                        f"best val loss {best_val:.4f}",
                    }
                )
                final_save(model, optimizer, scheduler, cfg, state, n_params, train_ds,
                           tokens_seen, best_val, run_history_seconds, started_at,
                           early=True)
                return 0

    # --- selesai (target tercapai atau stop manual) ---
    final_save(model, optimizer, scheduler, cfg,
               {
                   "step": step,
                   "epoch": train_ds.state.epoch,
                   "data_pos": train_ds.state.pos,
                   "max_steps": cfg.train.max_steps,
                   "best_val_loss": best_val,
                   "bad_vals": bad_vals,
                   "tokens_seen": tokens_seen,
                   "total_train_seconds": time.time() - started_at + run_history_seconds,
                   "val_loss": None,
                   "rng": ckpt.capture_rng(),
                   "config": cfg.to_dict(),
                   "params": n_params,
               },
               n_params, train_ds, tokens_seen, best_val,
               run_history_seconds, started_at, early=False,
               stopped=stop_requested["flag"])
    return 0


def final_save(model, optimizer, scheduler, cfg, state, n_params, train_ds,
               tokens_seen, best_val, run_history_seconds, started_at,
               early: bool, stopped: bool = False):
    ckpt.save_checkpoint(model, optimizer, scheduler, state, ckpt.latest_path())
    completed = not stopped
    write_status(
        {
            "state": "completed" if completed else "stopped",
            "step": state["step"],
            "max_steps": state["max_steps"],
            "best_val_loss": round(best_val, 4) if math.isfinite(best_val) else None,
            "tokens_seen": tokens_seen,
            "params": n_params,
            "message": (
                "target step tercapai — training selesai"
                if completed
                else "dihentikan manual; checkpoint tersimpan, bisa di-resume"
            ),
        }
    )
    print(
        f"[{now_iso()}] training {'selesai' if completed else 'berhenti'} "
        f"di step {state['step']}; best_val={best_val:.4f}"
    )


def _train_bin():
    from config import TRAIN_BIN

    return TRAIN_BIN


def _val_bin():
    from config import VAL_BIN

    return VAL_BIN


def main() -> int:
    ap = argparse.ArgumentParser(description="DZECK-1 training")
    ap.add_argument("--preset", choices=["smoke", "base"], default="base")
    ap.add_argument("--resume", action="store_true", help="lanjutkan dari checkpoint")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--skip-bins-if-done", action="store_true", default=True)
    args = ap.parse_args()
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
