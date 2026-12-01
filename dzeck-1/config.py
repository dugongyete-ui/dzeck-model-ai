"""
DZECK-1 — Konfigurasi global.

Semua hyperparameter proyek DZECK-1 didefinisikan di sini.
Model: decoder-only Transformer kecil untuk Bahasa Indonesia, CPU-only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
LOG_DIR = PROJECT_ROOT / "logs"
CONTROL_DIR = PROJECT_ROOT / "control"

TOKENIZER_PREFIX = PROCESSED_DIR / "dzeck_bpe"
TRAIN_BIN = PROCESSED_DIR / "train.bin"
VAL_BIN = PROCESSED_DIR / "val.bin"
BIN_META = PROCESSED_DIR / "bin_meta.json"

STATUS_FILE = LOG_DIR / "status.json"
METRICS_FILE = LOG_DIR / "metrics.jsonl"
SAMPLES_FILE = LOG_DIR / "samples.jsonl"
EVAL_FILE = LOG_DIR / "eval.json"

STOP_FILE = CONTROL_DIR / "stop"


@dataclass
class ModelConfig:
    """Arsitektur decoder-only Transformer."""

    name: str = "dzeck-1"
    vocab_size: int = 8000
    embed_dim: int = 192
    num_layers: int = 4
    num_heads: int = 4
    ff_mult: int = 4
    context_len: int = 256
    tied_embeddings: bool = True
    dropout: float = 0.0  # model kecil + data terbatas: dropout 0 demi throughput CPU


@dataclass
class TrainConfig:
    """Konfigurasi training pretraining next-token prediction."""

    preset: str = "base"
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 200
    max_steps: int = 10000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    val_interval: int = 500
    val_batches: int = 16
    log_interval: int = 20
    ckpt_interval: int = 500
    sample_interval: int = 500
    early_stop_patience: int = 6  # jumlah validasi tanpa perbaikan sebelum stop
    min_val_improve: float = 0.01
    sample_prompt: str = "Indonesia adalah negara"
    sample_tokens: int = 64
    seed: int = 1337
    num_threads: int = 3  # maksimal 3 thread sesuai spesifikasi


@dataclass
class DataConfig:
    """Konfigurasi pipeline dataset."""

    target_docs: int = 8000
    max_requests: int = 600
    min_doc_chars: int = 600
    min_sentences: int = 8
    max_doc_tokens: int = 8192
    val_ratio: float = 0.05
    source_name: str = "Wikipedia Bahasa Indonesia"
    source_url: str = "https://id.wikipedia.org/w/api.php"
    source_license: str = "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self) -> dict:
        return {
            "model": asdict(self.model),
            "train": asdict(self.train),
            "data": asdict(self.data),
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))

    @staticmethod
    def load(path: Path) -> "ExperimentConfig":
        raw = json.loads(path.read_text())
        cfg = ExperimentConfig()
        for section, klass in (
            ("model", ModelConfig),
            ("train", TrainConfig),
            ("data", DataConfig),
        ):
            if section in raw:
                for k, v in raw[section].items():
                    if hasattr(klass, k) or k in klass.__dataclass_fields__:
                        setattr(getattr(cfg, section), k, v)
        return cfg


def smoke_preset() -> ExperimentConfig:
    """Preset eksperimen awal (smoke test) — kecil dan cepat, batch 4."""
    cfg = ExperimentConfig()
    cfg.train.preset = "smoke"
    cfg.train.batch_size = 4
    cfg.train.max_steps = 40
    cfg.train.warmup_steps = 10
    cfg.train.val_interval = 20
    cfg.train.ckpt_interval = 20
    cfg.train.log_interval = 5
    cfg.train.sample_interval = 20
    cfg.train.early_stop_patience = 100
    return cfg


def base_preset(max_steps: int | None = None) -> ExperimentConfig:
    """Preset training produksi (base)."""
    cfg = ExperimentConfig()
    cfg.train.preset = "base"
    if max_steps:
        cfg.train.max_steps = max_steps
    return cfg


def ensure_dirs() -> None:
    for d in (
        RAW_DIR,
        PROCESSED_DIR,
        CHECKPOINT_DIR,
        LOG_DIR,
        CONTROL_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
