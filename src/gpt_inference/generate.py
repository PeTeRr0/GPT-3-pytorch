"""Autoregressive generation in three ways that give the same text: without a cache, with a growing one, and with a fixed one.

All sequences of a batch have the same length. There is no padding.
"""
from __future__ import annotations

import torch

from .cache import Cache, DynamicCache, StaticCache
from .config import GPTConfig
from .model import GPT, check_tokens

METHODS = {"none": "No cache", "dynamic": "Dynamic cache", "static": "Static cache"}


def make_cache(method: str, config: GPTConfig, batch: int, capacity: int, *, dtype: torch.dtype, device: torch.device | str) -> Cache | None:
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, got {method!r}")
    if method == "static":
        return StaticCache(config, batch, capacity, dtype=dtype, device=device)
    return DynamicCache() if method == "dynamic" else None


def next_logits(model: GPT, sequence: torch.Tensor, cache: Cache | None) -> torch.Tensor:
    """(batch, vocabulary): logits for the token after ``sequence``, which always holds all tokens so far.

    Without a cache, the model calculates the whole sequence. With one, only the tokens that are not in the cache yet: the
    whole prompt in the first step, one token in every later step. All methods calculate logits for the last position only.
    """
    new = sequence if cache is None else sequence[:, cache.length :]
    return model(new, cache, last_only=True)[:, -1]


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Minus infinity for every token outside the ``k`` best, so that its probability is exactly 0."""
    values, indices = torch.topk(logits, k)
    return torch.full_like(logits, float("-inf")).scatter(-1, indices, values)


def choose(logits: torch.Tensor, *, temperature: float = 0.0, top_k: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
    """One token per sequence: the best one if the temperature is 0, otherwise a random one."""
    if temperature == 0:
        return logits.argmax(-1)
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    return torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1, generator=generator)[:, 0]


@torch.inference_mode()
def generate(
    model: GPT, prompt: torch.Tensor, new_tokens: int, *, method: str = "static", capacity: int | None = None,
    temperature: float = 0.0, top_k: int | None = None, generator: torch.Generator | None = None, stop_token: int | None = None,
) -> torch.Tensor:
    """The prompt and up to ``new_tokens`` tokens after it. Everything is checked before the first calculation.

    ``capacity`` is the size of the static cache in tokens. Without it, the cache is exactly as large as the finished text.
    With a ``stop_token``, a sequence that has ended is filled with it, and the generation ends when all sequences have.
    """
    config, vocabulary = model.config, model.config.vocab_size
    if model.training:
        raise ValueError("the model is in training mode, where dropout is active; call model.eval()")
    if type(new_tokens) is not int or new_tokens < 1:
        raise ValueError(f"new_tokens must be a positive integer, got {new_tokens!r}")
    if prompt.dim() != 2 or prompt.shape[1] == 0:
        raise ValueError(f"prompt must have the shape (batch, tokens) with at least one token, got {tuple(prompt.shape)}")
    if not temperature >= 0:
        raise ValueError(f"temperature must be at least 0, got {temperature!r}")
    if top_k is not None and temperature == 0:
        raise ValueError("top_k needs a temperature above 0; at 0 the best token is always taken")
    if top_k is not None and not 1 <= top_k <= vocabulary:
        raise ValueError(f"top_k must be between 1 and {vocabulary}, got {top_k!r}")
    if stop_token is not None and not 0 <= stop_token < vocabulary:
        raise ValueError(f"stop_token must be between 0 and {vocabulary - 1}, got {stop_token!r}")
    batch, length = prompt.shape
    total = length + new_tokens
    if total > config.context:
        raise ValueError(f"{total} tokens do not fit into the context of {config.context}")
    if capacity is not None and method != "static":
        raise ValueError("only the static cache has a capacity")
    if capacity is not None and capacity < total:
        raise ValueError(f"{total} tokens do not fit into a cache for {capacity}")
    check_tokens(prompt, config)
    weights = model.token_embedding.weight
    cache = make_cache(method, config, batch, capacity or total, dtype=weights.dtype, device=weights.device)

    text = torch.empty(batch, total, dtype=prompt.dtype, device=prompt.device)  # the same place for the tokens in all methods
    text[:, :length] = prompt
    ended = torch.zeros(batch, dtype=torch.bool, device=prompt.device)
    for end in range(length, total):
        token = choose(next_logits(model, text[:, :end], cache), temperature=temperature, top_k=top_k, generator=generator)
        if stop_token is not None:
            token = torch.where(ended, stop_token, token.to(prompt.device))
            ended |= token == stop_token
        text[:, end] = token
        if stop_token is not None and bool(ended.all()):
            return text[:, : end + 1].clone()
    return text
