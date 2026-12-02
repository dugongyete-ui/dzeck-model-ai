"""
DZECK-1 v2 — Continued pretraining (merge GPT-2 Indonesian, MIT).

DZECK-1 v2 BUKAN model terpisah: ini kelanjutan langsung proyek DZECK-1.
Backbone: cahya/gpt2-small-indonesian-522M (GPT-2 124M, byte-BPE 50257, MIT)
dimuat dari pretrained/gpt2-small-indonesian, lalu DILANJUTKAN training-nya
(warm-start, LR kecil) pada korpus Wikipedia Bahasa Indonesia milik sendiri.

- Korpus yang sama dengan v1 (train.jsonl / val.jsonl), di-tokenisasi ulang
  memakai tokenizer GPT-2 byte-BPE bawaan backbone.
- AdamW (lr 5e-5, cosine ke 5e-6, warmup 50) — konservatif agar pengetahuan
  awal backbone tidak rusak.
- Format log & checkpoint kompatibel penuh dengan dashboard v1:
  metrics.jsonl / samples.jsonl / status.json / control/stop / SIGTERM.
- Checkpoint: checkpoints_v2/ckpt_v2_latest.pt (lengkap: optimizer) untuk
  resume lintas restart mesin; ckpt_v2_best.pt & step (model saja, hemat disk).
- Saat selesai: model disimpan utuh ke models/dzeck1-v2/ (save_pretrained)
  untuk serving API.
"""

from __future__ import annotations

import argparse
import json
import math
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
    CHECKPOINT_V2_DIR,
    CONTROL_DIR,
    DZECK_V2_DIR,
    GPT2_PRETRAINED_DIR,
    LOG_DIR,
    METRICS_FILE,
    SAMPLES_FILE,
    STATUS_FILE,
    STOP_FILE,
    TRAIN_GPT2_BIN,
    VAL_GPT2_BIN,
    GPT2TrainConfig,
    ensure_dirs,
)
from src.dataset import TokenDataset, build_bins_gpt2, load_bin_gpt2_meta  # noqa: E402


# ----------------------------------------------------------------------------
# util (pola sama dengan train.py v1)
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


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_status(payload: dict) -> None:
    payload = {"updated_at": now_iso(), "engine": "v2-merge-gpt2", **payload}
    tmp = STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    tmp.replace(STATUS_FILE)


def append_jsonl(path: Path, obj: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def latest_v2_path() -> Path:
    return CHECKPOINT_V2_DIR / "ckpt_v2_latest.pt"


def best_v2_path() -> Path:
    return CHECKPOINT_V2_DIR / "ckpt_v2_best.pt"


def step_v2_path(step: int) -> Path:
    return CHECKPOINT_V2_DIR / f"ckpt_v2_step{step:07d}.pt"


def save_ckpt(model, optimizer, scheduler, state: dict, path: Path,
              with_optimizer: bool = True) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if with_optimizer else None,
        "scheduler": scheduler.state_dict() if (with_optimizer and scheduler) else None,
        "state": state,
        "saved_at": now_iso(),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def rotate_step_ckpts(keep: int = 2) -> None:
    steps = sorted(CHECKPOINT_V2_DIR.glob("ckpt_v2_step*.pt"))
    for old in steps[:-keep]:
        old.unlink(missing_ok=True)


def capture_rng() -> dict:
    return {
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state().tolist(),
    }


def restore_rng(state: dict) -> None:
    if "rng_python" in state:
        random.setstate(state["rng_python"])
    if "rng_numpy" in state:
        np.random.set_state(state["rng_numpy"])
    if "rng_torch" in state:
        torch.set_rng_state(torch.ByteTensor(state["rng_torch"]))


def archive_v1_history() -> None:
    """Sekali di awal run v2: pindahkan riwayat metrik v1 agar grafik
    dashboard bersih menampilkan kurva v2 (pola yang sama dengan fase 2)."""
    marker = LOG_DIR / "v2_metrics_started.marker"
    if marker.exists():
        return
    for src_name, arch_name in (
        ("metrics.jsonl", "metrics_v1.jsonl"),
        ("samples.jsonl", "samples_v1.jsonl"),
    ):
        src = LOG_DIR / src_name
        arch = LOG_DIR / arch_name
        if not src.exists():
            continue
        with src.open("rb") as i, arch.open("ab") as o:
            o.write(i.read())
        src.unlink()
    marker.touch()


# ----------------------------------------------------------------------------
# optimizer & scheduler
# ----------------------------------------------------------------------------
def build_optimizer(model, cfg: GPT2TrainConfig):
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.dim() <= 1 else decay).append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))


def build_scheduler(optimizer, cfg: GPT2TrainConfig, total_steps: int):
    warmup = cfg.warmup_steps
    min_factor = cfg.min_lr / max(cfg.lr, 1e-12)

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
    saved = (val_ds.state.epoch, val_ds.state.pos)
    val_ds.set_state(0, 0)
    for _ in range(n_batches):
        try:
            x, _y = val_ds.next_batch()
        except Exception:
            break
        # PENTING: HF GPT2LMHeadModel menggeser label SECARA INTERNAL
        # (logits[:, :-1] vs labels[:, 1:]). TokenDataset mengembalikan y
        # yang SUDAH digeser (kontrak engine v1), jadi di sini label yang
        # benar untuk HF adalah x sendiri (prediksi x[t+1] dari x[<=t]).
        out = model(input_ids=x, labels=x)
        losses.append(out.loss.item())
    val_ds.set_state(*saved)
    model.train()
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    return mean_loss, float(math.exp(mean_loss)) if losses else float("nan")


@torch.no_grad()
def sample_text(model, tokenizer, prompt: str, cfg: GPT2TrainConfig) -> str:
    model.eval()
    enc = tokenizer(prompt, return_tensors="pt")
    n_in = enc["input_ids"].shape[1]
    out = model.generate(
        **enc,
        max_new_tokens=cfg.sample_tokens,
        do_sample=True,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        pad_token_id=tokenizer.eos_token_id,
    )
    model.train()
    return tokenizer.decode(out[0][: n_in + cfg.sample_tokens], skip_special_tokens=True)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def train(args) -> int:
    ensure_dirs()
    cfg = GPT2TrainConfig()
    if args.max_steps:
        cfg.max_steps = args.max_steps

    torch.set_num_threads(cfg.num_threads)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # --- tokenizer GPT-2 (bawaan backbone) ---
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not (GPT2_PRETRAINED_DIR / "pytorch_model.bin").exists():
        write_status({"state": "error", "message":
                      "Bobot backbone belum ada — jalankan scripts/pretrained_setup.sh"})
        print("ERROR: bobot GPT-2 belum terunduh. Jalankan: bash scripts/pretrained_setup.sh")
        return 1
    tokenizer = AutoTokenizer.from_pretrained(str(GPT2_PRETRAINED_DIR))

    # --- bins korpus (tokenizer GPT-2) ---
    meta = load_bin_gpt2_meta()
    if not (args.skip_bins_if_done and meta) or meta.get("vocab_size") != 50257:
        print("Tokenisasi korpus dengan tokenizer GPT-2 ...")
        meta = build_bins_gpt2(tokenizer)
        print(f"train={meta['train_tokens']} token, val={meta['val_tokens']} token")
    if meta["train_tokens"] < cfg.context_len * 40:
        write_status({"state": "error", "message": "Korpus terlalu kecil untuk training v2"})
        print("ERROR: korpus terlalu kecil")
        return 1

    train_ds = TokenDataset(TRAIN_GPT2_BIN, cfg.context_len, cfg.batch_size, seed=cfg.seed)
    val_ds = TokenDataset(VAL_GPT2_BIN, cfg.context_len, cfg.batch_size, seed=cfg.seed + 7)

    # --- model: backbone GPT-2 Indonesian (merge, bukan random init) ---
    print("Memuat backbone GPT-2 Indonesian 124M (MIT) ...")
    model = AutoModelForCausalLM.from_pretrained(str(GPT2_PRETRAINED_DIR))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameter: {n_params:,} ({n_params * 4 / 1024 / 1024:.1f} MB FP32)")
    print(f"Train: {cfg}")

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, cfg.max_steps)

    # --- resume ---
    start_step = 0
    best_val = float("inf")
    bad_vals = 0
    tokens_seen = 0
    run_history = 0.0
    last_val_loss = None
    last_val_ppl = None
    resumed = False
    if args.resume and latest_v2_path().exists():
        payload = torch.load(latest_v2_path(), map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        if payload.get("optimizer"):
            optimizer.load_state_dict(payload["optimizer"])
        if payload.get("scheduler"):
            scheduler.load_state_dict(payload["scheduler"])
        st = payload.get("state", {})
        start_step = st.get("step", 0)
        best_val = st.get("best_val_loss", float("inf"))
        tokens_seen = st.get("tokens_seen", 0)
        run_history = st.get("total_train_seconds", 0.0)
        train_ds.set_state(st.get("epoch", 0), st.get("data_pos", 0))
        bad_vals = st.get("bad_vals", 0)
        last_val_loss = st.get("val_loss")
        last_val_ppl = st.get("val_ppl")
        restore_rng(st.get("rng", {}))
        if st.get("max_steps"):
            cfg.max_steps = max(cfg.max_steps, st["max_steps"])
        resumed = True
        print(f"RESUME v2 dari step {start_step} (best_val={best_val:.4f})")

    if not resumed and start_step == 0:
        # run v2 pertama: pisahkan riwayat grafik v1 agar dashboard bersih
        archive_v1_history()

    # --- kontrol stop rapi ---
    stop_requested = {"flag": False}

    def request_stop(signum, frame):
        stop_requested["flag"] = True
        print(f"\n[v2] sinyal stop diterima ({signum}); menyimpan checkpoint ...")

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
            "preset": cfg.preset,
            "step": start_step,
            "max_steps": cfg.max_steps,
            "params": n_params,
            "vocab_size": 50257,
            "context_len": cfg.context_len,
            "batch_size": cfg.batch_size,
            "layers": model.config.n_layer,
            "heads": model.config.n_head,
            "embed_dim": model.config.n_embd,
            "corpus_tokens": meta["train_tokens"],
            "val_tokens": meta["val_tokens"],
            "message": "continued pretraining v2 (GPT-2 124M + korpus sendiri)",
            "started_at": now_iso(),
        }
    )

    log_file = open(LOG_DIR / "train_console.log", "a", encoding="utf-8")

    def cprint(msg: str) -> None:
        log_file.write(msg + "\n")
        log_file.flush()

    cprint(
        f"[{now_iso()}] DZECK-1 v2 mulai: step {start_step} -> {cfg.max_steps} "
        f"| backbone GPT-2 Indonesian 124M (MIT) | batch={cfg.batch_size} ctx={cfg.context_len}"
    )

    # --- baseline val step 0: titik awal model merge sebelum dilatih lanjut ---
    if start_step == 0:
        v0, p0 = validate(model, val_ds, cfg.val_batches)
        last_val_loss, last_val_ppl = round(v0, 4), round(p0, 2)
        append_jsonl(METRICS_FILE, {"type": "val", "t": now_iso(), "step": 0,
                                    "val_loss": last_val_loss, "val_ppl": last_val_ppl,
                                    "ram_mb": rss_mb()})
        cprint(f"  >> BASELINE v2 step 0: loss {v0:.4f} | ppl {p0:.2f} (backbone sebelum continued training)")

    # --- loop ---
    model.train()
    t_last = time.time()
    tok_last = tokens_seen
    loss_acc = 0.0
    n_acc = 0
    started_at = time.time()
    step = start_step

    while step < cfg.max_steps:
        if stop_requested["flag"] or check_stop_file():
            break

        x, _y = train_ds.next_batch()
        # label = x (bukan y yang sudah digeser) — lihat catatan di validate().
        out = model(input_ids=x, labels=x)
        loss = out.loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        step += 1
        tokens_seen += x.numel()
        loss_acc += loss.item()
        n_acc += 1

        if step % cfg.log_interval == 0:
            now = time.time()
            dt = now - t_last
            tps = (tokens_seen - tok_last) / dt if dt > 0 else 0.0
            mean_loss = loss_acc / max(1, n_acc)
            lr_now = optimizer.param_groups[0]["lr"]
            append_jsonl(
                METRICS_FILE,
                {
                    "type": "train", "t": now_iso(), "step": step,
                    "epoch": train_ds.state.epoch, "loss": round(mean_loss, 4),
                    "lr": round(lr_now, 8), "tps": round(tps, 1),
                    "ram_mb": rss_mb(), "tokens_seen": tokens_seen,
                    "sec_per_step": round(dt / max(1, n_acc), 3),
                },
            )
            eta = (cfg.max_steps - step) * (dt / max(1, n_acc))
            write_status(
                {
                    "state": "training", "step": step, "max_steps": cfg.max_steps,
                    "epoch": train_ds.state.epoch, "loss": round(mean_loss, 4),
                    "lr": round(lr_now, 8), "tps": round(tps, 1),
                    "ram_mb": rss_mb(), "tokens_seen": tokens_seen,
                    "eta_seconds": round(eta),
                    "run_seconds": round(now - started_at + run_history),
                    "params": n_params, "vocab_size": 50257,
                    "val_loss": last_val_loss, "val_ppl": last_val_ppl,
                    "best_val_loss": round(best_val, 4) if math.isfinite(best_val) else None,
                    "message": "continued pretraining v2 berjalan",
                }
            )
            cprint(
                f"v2 step {step:>6}/{cfg.max_steps} | loss {mean_loss:.4f} "
                f"| lr {lr_now:.2e} | {tps:,.0f} tok/s | {round(dt / max(1, n_acc), 2)}s/step "
                f"| RSS {rss_mb()}MB"
            )
            loss_acc, n_acc = 0.0, 0
            t_last, tok_last = now, tokens_seen

        if step % cfg.val_interval == 0 or step == cfg.max_steps:
            val_loss, val_ppl = validate(model, val_ds, cfg.val_batches)
            last_val_loss = round(val_loss, 4)
            last_val_ppl = round(val_ppl, 2)
            append_jsonl(
                METRICS_FILE,
                {"type": "val", "t": now_iso(), "step": step,
                 "val_loss": last_val_loss, "val_ppl": last_val_ppl,
                 "ram_mb": rss_mb()},
            )
            cprint(f"  >> VAL v2 step {step}: loss {val_loss:.4f} | ppl {val_ppl:.2f}")

            improved = val_loss < best_val - cfg.min_val_improve
            if improved:
                best_val = val_loss
                bad_vals = 0
            else:
                bad_vals += 1

            sample = sample_text(model, tokenizer, cfg.sample_prompt, cfg)
            append_jsonl(
                SAMPLES_FILE,
                {"t": now_iso(), "step": step, "prompt": cfg.sample_prompt,
                 "output": sample, "val_loss": last_val_loss, "val_ppl": last_val_ppl},
            )
            cprint(f"  >> SAMPLE v2 step {step}: {sample!r}")

            state = {
                "step": step, "epoch": train_ds.state.epoch,
                "data_pos": train_ds.state.pos, "max_steps": cfg.max_steps,
                "best_val_loss": best_val, "bad_vals": bad_vals,
                "tokens_seen": tokens_seen,
                "total_train_seconds": time.time() - started_at + run_history,
                "val_loss": val_loss, "val_ppl": val_ppl,
                "rng": capture_rng(), "params": n_params,
            }
            # latest: lengkap (optimizer) untuk resume; best/step: model saja (hemat disk)
            save_ckpt(model, optimizer, scheduler, state, latest_v2_path(), with_optimizer=True)
            if step % cfg.ckpt_interval == 0:
                save_ckpt(model, optimizer, scheduler, state, step_v2_path(step), with_optimizer=False)
                rotate_step_ckpts(keep=2)
            if improved:
                save_ckpt(model, optimizer, scheduler, state, best_v2_path(), with_optimizer=False)

            if bad_vals >= cfg.early_stop_patience:
                cprint(f"EARLY STOP v2: val loss stagnan {bad_vals}x (best={best_val:.4f})")
                final_save(model, optimizer, scheduler, tokenizer, cfg, state, n_params,
                           tokens_seen, best_val, early=True)
                return 0

    final_save(
        model, optimizer, scheduler, tokenizer, cfg,
        {
            "step": step, "epoch": train_ds.state.epoch,
            "data_pos": train_ds.state.pos, "max_steps": cfg.max_steps,
            "best_val_loss": best_val, "bad_vals": bad_vals,
            "tokens_seen": tokens_seen,
            "total_train_seconds": time.time() - started_at + run_history,
            "val_loss": None, "val_ppl": None, "rng": capture_rng(),
            "params": n_params,
        },
        n_params, tokens_seen, best_val, early=False,
        stopped=stop_requested["flag"],
    )
    return 0


def final_save(model, optimizer, scheduler, tokenizer, cfg: GPT2TrainConfig, state: dict,
               n_params: int, tokens_seen: int, best_val: float, early: bool,
               stopped: bool = False):
    # checkpoint resume terakhir:
    # - dihentikan (stop manual / limit mesin) -> SIMPAN optimizer agar resume mulus
    # - selesai (target / early stop)              -> model saja (hemat disk 1 GB)
    save_ckpt(model, optimizer, scheduler, state, latest_v2_path(),
              with_optimizer=stopped)
    # simpan model utuh untuk serving (satu model DZECK-1 v2, siap dipakai)
    DZECK_V2_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(DZECK_V2_DIR))
    tokenizer.save_pretrained(str(DZECK_V2_DIR))
    (DZECK_V2_DIR / "meta.json").write_text(
        json.dumps(
            {
                "step": state["step"],
                "best_val_loss": round(best_val, 4) if math.isfinite(best_val) else None,
                "params": n_params,
                "tokens_seen": tokens_seen,
                "finished_at": now_iso(),
                "backbone": "cahya/gpt2-small-indonesian-522M (MIT)",
                "corpus": "Wikipedia Bahasa Indonesia (CC BY-SA 4.0) — korpus DZECK-1",
            },
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    completed = not stopped
    write_status(
        {
            "state": "completed" if completed else "stopped",
            "step": state["step"], "max_steps": state["max_steps"],
            "best_val_loss": round(best_val, 4) if math.isfinite(best_val) else None,
            "tokens_seen": tokens_seen, "params": n_params,
            "model_dir": str(DZECK_V2_DIR),
            "message": (
                "continued pretraining v2 selesai — model tersimpan di models/dzeck1-v2"
                if completed
                else "v2 dihentikan; checkpoint tersimpan, bisa di-resume"
            ),
        }
    )
    cmsg = (
        f"[{now_iso()}] DZECK-1 v2 {'selesai' if completed else 'berhenti'} "
        f"di step {state['step']}; best_val={best_val:.4f}; model -> {DZECK_V2_DIR}"
    )
    with (LOG_DIR / "train_console.log").open("a", encoding="utf-8") as f:
        f.write(cmsg + "\n")
    print(cmsg)


def main() -> int:
    ap = argparse.ArgumentParser(description="DZECK-1 v2 continued pretraining (GPT-2 merge)")
    ap.add_argument("--resume", action="store_true", help="lanjutkan dari checkpoint v2 terakhir")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--skip-bins-if-done", action="store_true", default=True)
    args = ap.parse_args()
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
