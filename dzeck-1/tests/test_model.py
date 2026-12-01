"""
DZECK-1 — Unit test arsitektur & pipeline.

Jalankan: ./venv/bin/python -m pytest tests/ -v
(pytest opsional; unittest bawaan juga bisa: ./venv/bin/python -m unittest discover tests)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ModelConfig  # noqa: E402
from src.model import build_model  # noqa: E402


def tiny_cfg(**kw) -> ModelConfig:
    cfg = ModelConfig(vocab_size=256, embed_dim=64, num_layers=2, num_heads=4,
                      context_len=32, ff_mult=4)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


class TestArchitecture(unittest.TestCase):
    def test_forward_shape_and_loss(self):
        model = build_model(tiny_cfg())
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 256))
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss).item())

    def test_param_count_formula(self):
        cfg = tiny_cfg()
        model = build_model(cfg)
        total, trainable = model.count_params()
        # rumus manual (tied embeddings):
        # tok_emb 256*64 + pos_emb 32*64
        # per blok: LN 2*2*64 + qkv 64*192+192 + proj 64*64+64 + ffn 64*256+256 + 256*64+64
        # final LN 2*64
        expect = (
            256 * 64 + 32 * 64
            + 2 * (4 * 64 + (64 * 192 + 192) + (64 * 64 + 64)
                   + (64 * 256 + 256) + (256 * 64 + 64))
            + 2 * 64
        )
        self.assertEqual(total, expect)
        self.assertEqual(total, trainable)

    def test_causal_masking(self):
        """Token masa depan TIDAK boleh memengaruhi logits masa lalu."""
        model = build_model(tiny_cfg(dropout=0.0))
        model.eval()
        x1 = torch.randint(0, 256, (1, 16))
        x2 = x1.clone()
        x2[0, -1] = (x2[0, -1] + 7) % 256  # ubah token TERAKHIR saja
        with torch.no_grad():
            l1, _ = model(x1)
            l2, _ = model(x2)
        # logits posisi 0..14 harus identik
        self.assertTrue(torch.allclose(l1[0, :15], l2[0, :15], atol=1e-5))
        # logits posisi terakhir pasti berbeda
        self.assertFalse(torch.allclose(l1[0, 15], l2[0, 15], atol=1e-5))

    def test_random_init_no_pretrained(self):
        """Dua model baru harus punya bobot berbeda (bukan bobot beku/pretrained)."""
        m1, m2 = build_model(tiny_cfg()), build_model(tiny_cfg())
        w1 = m1.tok_emb.weight
        w2 = m2.tok_emb.weight
        self.assertFalse(torch.allclose(w1, w2))
        self.assertTrue(w1.std().item() > 0.005)  # benar-benar acak, bukan nol

    def test_generation_valid_ids(self):
        model = build_model(tiny_cfg())
        x = torch.randint(0, 256, (1, 4))
        out = model.generate(x, max_new_tokens=8, temperature=1.0, top_k=10)
        self.assertEqual(out.shape, (1, 12))
        self.assertTrue((out >= 0).all() and (out < 256).all())

    def test_context_crop(self):
        model = build_model(tiny_cfg())
        x = torch.randint(0, 256, (1, 40))  # lebih panjang dari ctx=32
        out = model.generate(x, max_new_tokens=4, temperature=1.0)
        self.assertEqual(out.shape, (1, 44))  # tidak crash, di-crop internal


class TestLearning(unittest.TestCase):
    def test_loss_decreases_on_tiny_overfit(self):
        """Bukti gradien + AdamW bekerja: loss harus turun pada 1 batch kecil."""
        torch.manual_seed(0)
        model = build_model(tiny_cfg())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        first = last = None
        for i in range(30):
            _, loss = model(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if i == 0:
                first = loss.item()
            last = loss.item()
        self.assertLess(last, first - 0.5, f"loss tidak turun cukup: {first:.3f} -> {last:.3f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
