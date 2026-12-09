"""Transformer building blocks written from scratch in PyTorch.

No nn.Transformer / nn.MultiheadAttention / HuggingFace modules are used.
References (cited as the handout requires):
  - Vaswani et al., "Attention Is All You Need", NeurIPS 2017 (sinusoidal PE, scaled dot-product attention).
  - Rush et al., "The Annotated Transformer", Harvard NLP (multi-head split/merge, sublayer structure).
  - Karpathy, minGPT (lower-triangular causal mask, pre-LayerNorm blocks, weight tying).

Shape legend used in every comment:
  B = batch size, T = query length, S = key/value length,
  D = d_model, H = number of heads, Dh = D // H, F = FFN hidden size, V = vocab size.
Mask convention: boolean, True = "may attend", False = "blocked".
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_padding_mask(ids, pad_id):
    """Block attention TO padding keys. ids: (B, S) -> (B, 1, 1, S), broadcast over heads and queries."""
    return (ids != pad_id)[:, None, None, :]                                  # (B, 1, 1, S)


def make_causal_mask(T, device):
    """Query position t may only attend to key positions <= t (no look-ahead)."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]   # (1, 1, T, T)


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, pad_id):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # std = D^-0.5 so that emb * sqrt(D) has unit variance (same scale as the PE). PyTorch's default std=1
        # made the tied output logits ~sqrt(D) too large: first-epoch LM loss was 29 instead of ~ln(V) = 8.7.
        nn.init.normal_(self.emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.emb.weight[pad_id].zero_()      # <pad> embedding stays zero
        self.scale = math.sqrt(d_model)          # as in Vaswani et al.: keeps embeddings on the scale of the PE

    def forward(self, ids):                      # ids: (B, T)
        return self.emb(ids) * self.scale        # (B, T, D)


class SinusoidalPositionalEncoding(nn.Module):
    """PE[pos, 2i] = sin(pos / 10000^(2i/D)),  PE[pos, 2i+1] = cos(pos / 10000^(2i/D))."""

    def __init__(self, d_model, max_len, dropout):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)                              # (L, 1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))   # (D/2,)
        pe = torch.zeros(max_len, d_model)                                    # (L, D)
        pe[:, 0::2] = torch.sin(pos * div)                                    # (L, D/2) even dims
        pe[:, 1::2] = torch.cos(pos * div)                                    # (L, D/2) odd dims
        self.register_buffer("pe", pe.unsqueeze(0))                           # (1, L, D), not a parameter
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                                     # x: (B, T, D)
        return self.dropout(x + self.pe[:, : x.size(1)])                      # (B, T, D)


def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """softmax(Q K^T / sqrt(Dh)) V.
    q: (B, H, T, Dh)  k, v: (B, H, S, Dh)  mask: broadcastable to (B, H, T, S)."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))                  # (B, H, T, S)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)    # (B, H, T, S) blocked -> ~ -inf
    weights = F.softmax(scores, dim=-1)                                       # (B, H, T, S), rows sum to 1
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights                                               # (B, H, T, Dh), (B, H, T, S)


class MultiHeadAttention(nn.Module):
    """Self-attention when x_q is x_kv; cross-attention when x_kv is the encoder output."""

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.dh = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.last_weights = None                  # kept for attention visualisation in sanity_checks.py

    def split_heads(self, x):                     # x: (B, T, D)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dh).transpose(1, 2)                  # (B, H, T, Dh)

    def forward(self, x_q, x_kv, mask=None):      # x_q: (B, T, D)  x_kv: (B, S, D)
        q = self.split_heads(self.w_q(x_q))       # (B, H, T, Dh)
        k = self.split_heads(self.w_k(x_kv))      # (B, H, S, Dh)
        v = self.split_heads(self.w_v(x_kv))      # (B, H, S, Dh)
        out, weights = scaled_dot_product_attention(q, k, v, mask, self.attn_dropout)   # (B, H, T, Dh)
        self.last_weights = weights.detach()      # (B, H, T, S)
        B, H, T, Dh = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, H * Dh)             # (B, T, D) heads concatenated
        return self.w_o(out)                                                  # (B, T, D)


class FeedForward(nn.Module):
    """Position-wise FFN: Linear(D->F) -> GELU -> Linear(F->D), applied to every token independently."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                                     # x: (B, T, D)
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))                    # (B, T, F) -> (B, T, D)


class EncoderLayer(nn.Module):
    """Pre-LN block (minGPT style): x + SelfAttn(LN(x)), then x + FFN(LN(x)).
    Pre-LN trains stably without learning-rate warm-up, which matters for short CPU runs."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):                                               # x: (B, S, D)  mask: (B, 1, 1, S)
        h = self.norm1(x)                                                     # (B, S, D)
        x = x + self.dropout(self.self_attn(h, h, mask))                      # (B, S, D) residual
        x = x + self.dropout(self.ffn(self.norm2(x)))                         # (B, S, D) residual
        return x


class DecoderLayer(nn.Module):
    """Masked self-attention, optional cross-attention to the encoder, then FFN (all Pre-LN + residual).
    cross_attention=False gives a GPT block; True gives a T5/BART-style decoder block."""

    def __init__(self, d_model, n_heads, d_ff, dropout, cross_attention):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout) if cross_attention else None
        self.norm2 = nn.LayerNorm(d_model) if cross_attention else None
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, self_mask, memory=None, memory_mask=None):
        # x: (B, T, D)  self_mask: (B, 1, T, T)  memory: (B, S, D)  memory_mask: (B, 1, 1, S)
        h = self.norm1(x)                                                     # (B, T, D)
        x = x + self.dropout(self.self_attn(h, h, self_mask))                 # (B, T, D) causal self-attention
        if self.cross_attn is not None:
            h = self.norm2(x)                                                 # (B, T, D)
            # queries from the decoder (T positions), keys/values from the encoder output (S positions)
            x = x + self.dropout(self.cross_attn(h, memory, memory_mask))     # (B, T, D)
        x = x + self.dropout(self.ffn(self.norm3(x)))                         # (B, T, D)
        return x
