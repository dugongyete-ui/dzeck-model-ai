"""
DZECK-1 — Arsitektur model.

Decoder-only Transformer yang diimplementasikan sendiri dari nol
(tanpa model pretrained pihak ketiga):
  - Token embedding + positional embedding (learned, random init)
  - Causal self-attention multi-head (masked, token hanya melihat masa lalu)
  - Feed-forward network (GELU)
  - Pre-LayerNorm residual blocks
  - Weight tying: head prediksi token memakai bobot token embedding
  - Inisialisasi acak GPT-2 style (normal std=0.02, residual scaled)

Seluruh bobot diinisialisasi acak dan dipelajari lewat pretraining sendiri.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (token tidak boleh melihat masa depan)."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0, "embed_dim harus habis dibagi num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)  # (B, T, 3C)
        q, k, v = qkv.split(self.dim, dim=2)
        # (B, nh, T, hd)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # attention kausal: token t hanya menghitung bobot terhadap token <= t
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class FeedForward(nn.Module):
    """FFN dua lapis dengan aktivasi GELU: dim -> 4*dim -> dim."""

    def __init__(self, dim: int, ff_mult: int):
        super().__init__()
        hidden = ff_mult * dim
        self.fc = nn.Linear(dim, hidden)
        self.proj = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    """Satu blok Transformer pre-LayerNorm: x + Attn(LN(x)) lalu x + FFN(LN(x))."""

    def __init__(self, dim: int, num_heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, num_heads)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ff_mult)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


class DzeckModel(nn.Module):
    """Model bahasa DZECK-1: decoder-only Transformer."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.pos_emb = nn.Embedding(cfg.context_len, cfg.embed_dim)
        self.blocks = nn.ModuleList(
            [
                Block(cfg.embed_dim, cfg.num_heads, cfg.ff_mult, cfg.dropout)
                for _ in range(cfg.num_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)
        if cfg.tied_embeddings:
            # weight tying: head memakai bobot token embedding
            self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)  # inisialisasi acak per-modul
        # skala khusus untuk proyeksi residual (GPT-2), diterapkan sekali
        residual_std = 0.02 / math.sqrt(2 * cfg.num_layers)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") and p.dim() > 1:
                nn.init.normal_(p, mean=0.0, std=residual_std)

    def _init_weights(self, m: nn.Module) -> None:
        """Inisialisasi acak GPT-2 style. TIDAK ada bobot pretrained."""
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        assert T <= self.cfg.context_len, (
            f"panjang sequence {T} melebihi context_len {self.cfg.context_len}"
        )
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling: temperature, top-k, dan top-p (nucleus)."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.context_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k > 0:
                kth = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, kth)
                logits[logits < v[:, [-1]]] = -float("inf")
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                mask = cum - probs > top_p
                sorted_logits[mask] = -float("inf")
                logits = torch.full_like(logits, -float("inf")).scatter(
                    1, sorted_idx, sorted_logits
                )
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            if eos_id is not None and (next_tok == eos_id).all():
                break
            idx = torch.cat([idx, next_tok], dim=1)
        return idx

    def count_params(self) -> tuple[int, int]:
        """Kembalikan (total, trainable) jumlah parameter."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def param_size_mb(self) -> float:
        total, _ = self.count_params()
        return total * 4 / (1024 * 1024)  # FP32


def build_model(cfg: ModelConfig) -> DzeckModel:
    return DzeckModel(cfg)
