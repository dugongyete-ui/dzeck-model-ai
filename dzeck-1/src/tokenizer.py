"""
DZECK-1 — Tokenizer.

Tokenizer BPE dilatih sendiri dari korpus Bahasa Indonesia milik proyek
memakai SentencePiece. Tidak memakai tokenizer pihak ketiga.
"""

from __future__ import annotations

import sys
from pathlib import Path

import sentencepiece as spm

from config import PROCESSED_DIR, TOKENIZER_PREFIX


class DzeckTokenizer:
    """Wrapper SentencePiece untuk DZECK-1."""

    def __init__(self, model_path: Path | str | None = None):
        self.sp = spm.SentencePieceProcessor()
        if model_path is None:
            model_path = str(TOKENIZER_PREFIX) + ".model"
        model_path = Path(model_path)
        if model_path.exists():
            self.sp.load(str(model_path))
        self.model_path = model_path

    # --- properti dasar ---
    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    @property
    def bos_id(self) -> int:
        return self.sp.bos_id()

    @property
    def eos_id(self) -> int:
        return self.sp.eos_id()

    @property
    def unk_id(self) -> int:
        return self.sp.unk_id()

    @property
    def is_trained(self) -> bool:
        return self.model_path.exists() and self.vocab_size > 0

    # --- encode / decode ---
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self.sp.encode(text, out_type=int)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode([int(i) for i in ids])

    def decode_stream(self, ids: list[int]) -> str:
        """Decode dengan menampilkan potongan yang sudah lengkap saja."""
        return self.sp.decode([int(i) for i in ids])

    # --- training tokenizer baru ---
    @staticmethod
    def train(
        input_files: list[Path | str],
        vocab_size: int = 8000,
        model_prefix: Path | str | None = None,
    ) -> "DzeckTokenizer":
        if model_prefix is None:
            model_prefix = str(TOKENIZER_PREFIX)
        spm.SentencePieceTrainer.train(
            input=",".join(str(f) for f in input_files),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            input_sentence_size=200000,
            shuffle_input_sentence=True,
            train_extremely_large_corpus=False,
            hard_vocab_limit=False,
        )
        return DzeckTokenizer(model_prefix)


def main() -> int:
    """CLI: latih tokenizer dari korpus train."""
    args = sys.argv[1:]
    vocab_size = int(args[0]) if args else 8000
    text_path = PROCESSED_DIR / "train_text.txt"
    if not text_path.exists():
        print(f"ERROR: korpus {text_path} belum ada. Jalankan prepare_data.py dulu.")
        return 1
    print(f"Melatih tokenizer BPE vocab={vocab_size} dari {text_path} ...")
    tok = DzeckTokenizer.train([text_path], vocab_size=vocab_size)
    print(f"OK vocab_size={tok.vocab_size}")
    # uji encode/decode
    sample = "Indonesia adalah negara kepulauan di Asia Tenggara."
    ids = tok.encode(sample)
    back = tok.decode(ids)
    print(f"encode({sample!r}) -> {ids[:12]} ... ({len(ids)} token)")
    print(f"decode -> {back!r}")
    assert back == sample, "roundtrip encode/decode gagal!"
    print("Roundtrip encode/decode: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
