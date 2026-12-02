"""
DZECK-1 — Dataset & data loader.

- build_bins(): tokenisasi seluruh korpus (train & val terpisah per DOKUMEN,
  anti data-leakage) menjadi array uint16 memory-mapped.
- TokenDataset: loader sekuensial dengan permutasi per-epoch yang deterministik
  dan pointer yang bisa disimpan/dilanjutkan (resume training).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from config import BIN_META, PROCESSED_DIR, TRAIN_BIN, VAL_BIN
from src.tokenizer import DzeckTokenizer


def build_bins(tokenizer: DzeckTokenizer, max_doc_tokens: int = 8192) -> dict:
    """Tokenisasi jsonl -> train.bin / val.bin (uint16) + metadata."""
    stats = {}
    for split, bin_path in (("train", TRAIN_BIN), ("val", VAL_BIN)):
        jsonl = PROCESSED_DIR / f"{split}.jsonl"
        if not jsonl.exists():
            raise FileNotFoundError(f"{jsonl} tidak ditemukan — jalankan prepare_data.py")
        ids_all = []
        n_docs = 0
        with jsonl.open(encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                text = f"{doc['title']}. {doc['text']}"
                ids = tokenizer.encode(text, add_bos=True, add_eos=True)
                ids = ids[:max_doc_tokens]
                ids_all.extend(ids)
                n_docs += 1
        arr = np.asarray(ids_all, dtype=np.uint16)
        arr.tofile(bin_path)
        stats[split] = {"tokens": int(arr.size), "docs": n_docs}
    meta = {
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": stats["train"]["tokens"],
        "train_docs": stats["train"]["docs"],
        "val_tokens": stats["val"]["tokens"],
        "val_docs": stats["val"]["docs"],
    }
    BIN_META.write_text(json.dumps(meta, indent=2))
    return meta


@dataclass
class LoaderState:
    epoch: int = 0
    pos: int = 0  # posisi (indeks chunk) di dalam permutasi epoch berjalan


class TokenDataset:
    """
    Loader sekuensial anti-leakage:
    - chunk = jendela context_len token non-overlapping
    - tiap epoch: urutan chunk diacak deterministik (seed + epoch)
    - next_batch() mengembalikan (x, y) untuk next-token prediction
    - state (epoch, pos) bisa disimpan ke checkpoint untuk resume persis
    """

    def __init__(
        self,
        bin_path: Path,
        context_len: int,
        batch_size: int,
        seed: int = 1337,
    ):
        self.tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.ctx = context_len
        self.batch_size = batch_size
        self.seed = seed
        # butuh ctx + 1 token (input & target bergeser 1)
        self.n_chunks = max(0, (len(self.tokens) - context_len - 1) // context_len + 1)
        self.state = LoaderState()
        self._perm = self._permutation(self.state.epoch)

    def _permutation(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + epoch)
        return rng.permutation(self.n_chunks)

    def set_state(self, epoch: int, pos: int) -> None:
        self.state = LoaderState(epoch=epoch, pos=pos)
        self._perm = self._permutation(epoch)

    @property
    def steps_per_epoch(self) -> int:
        return max(1, self.n_chunks // self.batch_size)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.state.pos + self.batch_size > self.n_chunks:
            self.state.epoch += 1
            self.state.pos = 0
            self._perm = self._permutation(self.state.epoch)
        idx = self._perm[self.state.pos : self.state.pos + self.batch_size]
        self.state.pos += self.batch_size
        starts = np.asarray(idx, dtype=np.int64) * self.ctx
        offs = np.arange(self.ctx, dtype=np.int64)
        ix = starts[:, None] + offs[None, :]
        x = np.asarray(self.tokens[ix], dtype=np.int64)
        y = np.asarray(self.tokens[ix + 1], dtype=np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


def build_bins_gpt2(tokenizer, max_doc_tokens: int = 8192) -> dict:
    """Tokenisasi korpus memakai tokenizer GPT-2 (byte-BPE, vocab 50257).

    Dipakai DZECK-1 v2 (merge GPT-2 Indonesian). Tiap dokumen diformat
    'title. text' lalu diakhiri EOS (50256) sebagai pemisah antar dokumen.
    Hasil: train_gpt2.bin / val_gpt2.bin (uint16) + bin_gpt2_meta.json.
    """
    from config import BIN_GPT2_META, TRAIN_GPT2_BIN, VAL_GPT2_BIN

    eos = tokenizer.eos_token_id
    stats = {}
    for split, bin_path in (("train", TRAIN_GPT2_BIN), ("val", VAL_GPT2_BIN)):
        jsonl = PROCESSED_DIR / f"{split}.jsonl"
        if not jsonl.exists():
            raise FileNotFoundError(f"{jsonl} tidak ditemukan — jalankan prepare_data.py")
        ids_all = []
        n_docs = 0
        with jsonl.open(encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                text = f"{doc['title']}. {doc['text']}"
                ids = tokenizer.encode(text)
                ids = ids[:max_doc_tokens] + [eos]
                ids_all.extend(ids)
                n_docs += 1
        arr = np.asarray(ids_all, dtype=np.uint16)
        arr.tofile(bin_path)
        stats[split] = {"tokens": int(arr.size), "docs": n_docs}
    meta = {
        "tokenizer": "gpt2-byte-bpe-50257",
        "vocab_size": 50257,
        "train_tokens": stats["train"]["tokens"],
        "train_docs": stats["train"]["docs"],
        "val_tokens": stats["val"]["tokens"],
        "val_docs": stats["val"]["docs"],
    }
    BIN_GPT2_META.write_text(json.dumps(meta, indent=2))
    return meta


def load_bin_gpt2_meta() -> dict:
    from config import BIN_GPT2_META

    if BIN_GPT2_META.exists():
        return json.loads(BIN_GPT2_META.read_text())
    return {}


def load_bin_meta() -> dict:
    if BIN_META.exists():
        return json.loads(BIN_META.read_text())
    return {}
