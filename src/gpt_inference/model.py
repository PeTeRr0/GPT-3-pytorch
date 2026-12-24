"""A decoder-only Transformer with the architecture of GPT-2.

Corrected and changed from the first version of this repository; docs/audit.md lists what was wrong. It can load OpenAI's
GPT-2 weights (checkpoint.py). It is not GPT-3: that model has other sizes and sparse attention in every other layer.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .cache import Cache
from .config import GPTConfig


def causal_mask(queries: int, keys: int, device: torch.device | str | None = None) -> torch.Tensor:
    """True where a query may look. With a cache there are more keys than queries, and the queries are the newest tokens."""
    if queries > keys:
        raise ValueError(f"more queries ({queries}) than keys ({keys})")
    newest = torch.arange(keys - queries, keys, device=device)
    return torch.arange(keys, device=device) <= newest[:, None]


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout: float = 0.0) -> torch.Tensor:
    """softmax(q k^T / sqrt(head size)) v, where no token sees a later one. The same call for all three ways to generate."""
    queries, keys = q.shape[-2], k.shape[-2]
    if queries == 1:  # the newest token may look at everything before it
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
    if queries == keys:
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask(queries, keys, q.device), dropout_p=dropout)


class MultiHeadAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.heads, self.head_size = config.heads, config.head_size
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.output = nn.Linear(config.width, config.width)

    def forward(self, x: torch.Tensor, cache: Cache | None = None, layer: int = 0) -> torch.Tensor:
        batch, tokens, width = x.shape
        q, k, v = self.qkv(x).view(batch, tokens, 3, self.heads, self.head_size).permute(2, 0, 3, 1, 4)  # each (batch, heads, tokens, head size)
        if cache is not None:
            k, v = cache.append(layer, k, v)  # from here on, the keys and values of all tokens so far
        out = attention(q, k, v, self.dropout if self.training else 0.0)
        return self.output(out.transpose(1, 2).reshape(batch, tokens, width))


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.linear1 = nn.Linear(config.width, config.mlp_width)
        self.linear2 = nn.Linear(config.mlp_width, config.width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.gelu(self.linear1(x), approximate="tanh"))  # the form that GPT-2 was trained with


class DecoderBlock(nn.Module):
    """LayerNorm before each part, and a residual connection around it."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.width, eps=config.layer_norm_eps)
        self.attention = MultiHeadAttention(config)
        self.norm2 = nn.LayerNorm(config.width, eps=config.layer_norm_eps)
        self.mlp = FeedForward(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, cache: Cache | None = None, layer: int = 0) -> torch.Tensor:
        x = x + self.dropout(self.attention(self.norm1(x), cache, layer))
        return x + self.dropout(self.mlp(self.norm2(x)))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)  # also the output layer
        self.position_embedding = nn.Embedding(config.context, config.width)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.depth))
        self.final_norm = nn.LayerNorm(config.width, eps=config.layer_norm_eps)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """As in GPT-2: a small spread, and a smaller one where a block adds to the residual path."""
        std = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=std)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)
        for block in self.blocks:
            for last in (block.attention.output, block.mlp.linear2):
                nn.init.normal_(last.weight, std=std / math.sqrt(2 * self.config.depth))

    def embed(self, tokens: torch.Tensor, start: int) -> torch.Tensor:
        """``start`` is the position of the first token: 0 without a cache, and the number of cached tokens with one."""
        positions = torch.arange(start, start + tokens.shape[1], device=tokens.device)
        return self.token_embedding(tokens) + self.position_embedding(positions)

    def to_logits(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.token_embedding.weight)

    def forward(self, tokens: torch.Tensor, cache: Cache | None = None, *, last_only: bool = False) -> torch.Tensor:
        """Logits for the token after each input token, or only after the last one. With a cache, ``tokens`` are the new ones."""
        if tokens.dim() != 2 or tokens.shape[1] == 0:
            raise ValueError(f"tokens must have the shape (batch, tokens) with at least one token, got {tuple(tokens.shape)}")
        if tokens.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"tokens must be integers of type int32 or int64, got {tokens.dtype}")
        if cache is not None and cache.depth not in (None, self.config.depth):
            raise ValueError(f"the cache has {cache.depth} layers, and the model has {self.config.depth}")
        start = 0 if cache is None else cache.length
        if start + tokens.shape[1] > self.config.context:
            raise ValueError(f"{start + tokens.shape[1]} tokens do not fit into the context of {self.config.context}")
        x = self.dropout(self.embed(tokens, start))
        for layer, block in enumerate(self.blocks):
            x = block(x, cache, layer)
        logits = self.to_logits(self.final_norm(x[:, -1:] if last_only else x))
        if cache is not None:  # at the very end, so that a step that broke off does not count
            cache.advance(tokens.shape[1])
        return logits


def check_tokens(tokens: torch.Tensor, config: GPTConfig) -> None:
    """Refuse tokens outside the vocabulary. On the Apple GPU, an embedding reports them only later, when a result is read. This waits for the device."""
    if tokens.numel() and (int(tokens.min()) < 0 or int(tokens.max()) >= config.vocab_size):
        raise ValueError(f"tokens from {int(tokens.min())} to {int(tokens.max())} do not belong to a vocabulary of {config.vocab_size}")


def next_token_loss(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy between the logits after each token and the token that really follows. Every token counts."""
    if tokens.shape[1] < 2:
        raise ValueError("a loss needs at least two tokens per sequence")
    return F.cross_entropy(logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
