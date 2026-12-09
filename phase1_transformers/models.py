"""The three Phase 1 models, assembled from the blocks in layers.py.

  EncoderClassifier  (BERT-style)      : clause text -> one of 6 clause categories
  DecoderLM          (GPT-style)       : next-token language model on clause text
  Seq2SeqTransformer (T5/BART-style)   : dense clause -> plain-English rewrite
Shape legend: B batch, S source length, T target length, D d_model, C classes, V vocab.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase1_transformers.layers import (DecoderLayer, EncoderLayer, SinusoidalPositionalEncoding,
                                        TokenEmbedding, make_causal_mask, make_padding_mask)


class Encoder(nn.Module):
    """Embeddings + positional encoding + N encoder layers + final LayerNorm."""

    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, max_len, dropout, pad_id):
        super().__init__()
        self.pad_id = pad_id
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src):                                         # src: (B, S) token ids
        mask = make_padding_mask(src, self.pad_id)                  # (B, 1, 1, S)
        x = self.pos(self.embed(src))                               # (B, S, D)
        for layer in self.layers:
            x = layer(x, mask)                                      # (B, S, D)
        return self.norm(x), mask                                   # (B, S, D), (B, 1, 1, S)


class EncoderClassifier(nn.Module):
    """BERT-style: a <cls> token is prepended; its final hidden state is the sentence representation."""

    def __init__(self, vocab_size, n_classes, d_model, n_heads, n_layers, d_ff, max_len, dropout, pad_id):
        super().__init__()
        self.encoder = Encoder(vocab_size, d_model, n_heads, n_layers, d_ff, max_len, dropout, pad_id)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, src):                                         # src: (B, S), src[:, 0] == <cls>
        h, _ = self.encoder(src)                                    # (B, S, D)
        return self.head(self.dropout(h[:, 0]))                     # (B, D) -> (B, C) logits


class DecoderLM(nn.Module):
    """GPT-style decoder-only LM: causal self-attention, no cross-attention, tied input/output embeddings."""

    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, max_len, dropout, pad_id):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.embed = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, dropout, cross_attention=False)
                                    for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.emb.weight                 # weight tying (minGPT / GPT-2): (V, D)

    def forward(self, ids):                                         # ids: (B, T)
        T = ids.size(1)
        mask = make_causal_mask(T, ids.device) & make_padding_mask(ids, self.pad_id)   # (1,1,T,T)&(B,1,1,T) -> (B, 1, T, T)
        x = self.pos(self.embed(ids))                               # (B, T, D)
        for layer in self.layers:
            x = layer(x, mask)                                      # (B, T, D)
        return self.lm_head(self.norm(x))                           # (B, T, V) next-token logits

    @torch.no_grad()
    def generate(self, ids, max_new_tokens, eos_id, temperature=1.0, top_k=None):
        """ids: (1, T0). Greedy if temperature == 0, otherwise top-k sampling."""
        for _ in range(max_new_tokens):
            context = ids[:, -self.max_len:]                        # (1, <=max_len) crop to the PE length
            logits = self(context)[:, -1, :]                        # (1, V) logits for the next token
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)       # (1, 1)
            else:
                logits = logits / temperature                       # (1, V)
                if top_k is not None:
                    kth = torch.topk(logits, top_k).values[:, -1:]  # (1, 1) k-th largest logit
                    logits = logits.masked_fill(logits < kth, float("-inf"))   # (1, V)
                next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)      # (1, 1)
            ids = torch.cat([ids, next_id], dim=1)                  # (1, T+1)
            if next_id.item() == eos_id:
                break
        return ids


class Seq2SeqTransformer(nn.Module):
    """T5/BART-style encoder-decoder. Decoder layers use causal self-attention + cross-attention."""

    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, max_len, dropout, pad_id):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.encoder = Encoder(vocab_size, d_model, n_heads, n_layers, d_ff, max_len, dropout, pad_id)
        self.tgt_embed = self.encoder.embed                         # shared source/target vocabulary
        self.tgt_pos = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, dropout, cross_attention=True)
                                    for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tgt_embed.emb.weight             # tied: (V, D)

    def decode(self, tgt, memory, memory_mask):                     # tgt: (B, T)  memory: (B, S, D)
        T = tgt.size(1)
        self_mask = make_causal_mask(T, tgt.device) & make_padding_mask(tgt, self.pad_id)   # (B, 1, T, T)
        x = self.tgt_pos(self.tgt_embed(tgt))                       # (B, T, D)
        for layer in self.layers:
            x = layer(x, self_mask, memory, memory_mask)            # (B, T, D)
        return self.lm_head(self.norm(x))                           # (B, T, V)

    def forward(self, src, tgt_in):                                 # src: (B, S)  tgt_in: (B, T) starts with <bos>
        memory, memory_mask = self.encoder(src)                     # (B, S, D), (B, 1, 1, S)
        return self.decode(tgt_in, memory, memory_mask)             # (B, T, V)

    @torch.no_grad()
    def greedy_generate(self, src, bos_id, eos_id, max_new_tokens=60):
        """src: (1, S). Encode once, then feed the growing target back in, one token at a time."""
        memory, memory_mask = self.encoder(src)                     # (1, S, D), (1, 1, 1, S)
        out = torch.full((1, 1), bos_id, dtype=torch.long, device=src.device)   # (1, 1)
        for _ in range(min(max_new_tokens, self.max_len - 1)):
            logits = self.decode(out, memory, memory_mask)[:, -1, :]            # (1, V)
            next_id = logits.argmax(dim=-1, keepdim=True)                       # (1, 1)
            out = torch.cat([out, next_id], dim=1)                              # (1, T+1)
            if next_id.item() == eos_id:
                break
        return out
