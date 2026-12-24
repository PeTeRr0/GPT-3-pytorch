"""Keys and values of all tokens so far, for every layer. The two caches hold the same numbers and differ only in memory.

``DynamicCache`` grows by one piece per step. torch.cat takes a new block of memory for it and copies everything into it.
``StaticCache`` reserves its full size once and writes each new piece into its place.

Both return exactly the tokens seen so far. Nothing is ever dropped: when there is no room, they say so.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .config import GPTConfig


def kv_bytes(config: GPTConfig, batch: int, tokens: int, dtype: torch.dtype = torch.float32) -> int:
    """2 (keys and values) x layers x batch x tokens x heads x head size x bytes per number."""
    return 2 * config.depth * batch * tokens * config.heads * config.head_size * dtype.itemsize


class Cache(ABC):
    """``append`` is called once per layer with the new keys and values, (batch, heads, new tokens, head size). ``advance`` ends the step."""

    length: int  # tokens in the cache

    @property
    @abstractmethod
    def depth(self) -> int | None:
        """The number of layers, or None if nothing is stored yet."""

    @abstractmethod
    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store the new keys and values, and return those of all tokens so far."""

    def advance(self, tokens: int) -> None:
        self.length += tokens

    @abstractmethod
    def reset(self) -> None:
        """Forget all tokens. The next sequence may be shorter or longer."""

    @property
    @abstractmethod
    def used_bytes(self) -> int:
        """Memory of the tokens in the cache."""

    @property
    @abstractmethod
    def allocated_bytes(self) -> int:
        """Memory of the tensors, used or not."""


def _check(k: torch.Tensor, v: torch.Tensor, like: torch.Tensor) -> None:
    """New keys and values must fit to ``like``, a tensor of the cache, in everything but the number of tokens."""
    if torch.is_grad_enabled() and (k.requires_grad or v.requires_grad):
        raise ValueError("a cache is for generation and not for training; use torch.inference_mode()")
    if k.shape != v.shape:
        raise ValueError(f"keys and values differ in shape: {tuple(k.shape)} and {tuple(v.shape)}")
    for name, found, expected in (
        ("batch size {}", k.shape[0], like.shape[0]), ("{} heads", k.shape[1], like.shape[1]), ("head size {}", k.shape[3], like.shape[3]),
        ("{}", k.dtype, like.dtype), ("{}", v.dtype, like.dtype), ("device {}", k.device, like.device), ("device {}", v.device, like.device),
    ):
        if found != expected:
            raise ValueError(f"this cache was made for {name.format(expected)}, not for {name.format(found)}")


def _own(x: torch.Tensor) -> torch.Tensor:
    """A copy in plain order. The new keys and values are views into a tensor that also holds the queries, which would stay in
    memory with them. And torch.cat is slow on the Apple GPU if the numbers of a view do not lie next to each other."""
    return x.clone(memory_format=torch.contiguous_format)


class DynamicCache(Cache):
    def __init__(self):
        self.reset()

    @property
    def depth(self) -> int | None:
        return len(self.layers) or None

    def reset(self) -> None:
        self.layers: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.length = 0

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _check(k, v, self.layers[0][0] if self.layers else k)
        if layer == len(self.layers) and self.length == 0:
            self.layers.append((_own(k), _own(v)))
        elif layer < len(self.layers) and self.layers[layer][0].shape[2] == self.length:
            old_k, old_v = self.layers[layer]
            self.layers[layer] = (torch.cat((old_k, _own(k)), dim=2), torch.cat((old_v, _own(v)), dim=2))
        else:
            raise ValueError("the last step was not completed; call reset()")
        return self.layers[layer]

    @property
    def used_bytes(self) -> int:
        return self.allocated_bytes

    @property
    def allocated_bytes(self) -> int:
        return sum(t.nbytes for pair in self.layers for t in pair)


class StaticCache(Cache):
    def __init__(self, config: GPTConfig, batch: int, capacity: int, *, dtype: torch.dtype = torch.float32, device: torch.device | str = "cpu"):
        for name, value in (("batch", batch), ("capacity", capacity)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if capacity > config.context:
            raise ValueError(f"a capacity of {capacity} tokens is more than the model's context of {config.context}")
        self.capacity, self.length = capacity, 0
        with torch.inference_mode(False):  # an ordinary tensor, which can be written to inside and outside of inference mode
            self.data = torch.zeros(config.depth, 2, batch, config.heads, capacity, config.head_size, dtype=dtype, device=device)

    @property
    def depth(self) -> int:
        return self.data.shape[0]

    def reset(self) -> None:
        """The old numbers stay in memory. ``append`` returns only places that were written since."""
        self.length = 0

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        keys, values = self.data[layer]
        _check(k, v, keys)
        end = self.length + k.shape[2]
        if end > self.capacity:
            raise ValueError(f"the cache holds {self.length} of {self.capacity} tokens, so {k.shape[2]} more do not fit")
        keys[:, :, self.length : end] = k
        values[:, :, self.length : end] = v
        return keys[:, :, :end], values[:, :, :end]

    @property
    def used_bytes(self) -> int:
        return self.data.nbytes // self.capacity * self.length

    @property
    def allocated_bytes(self) -> int:
        return self.data.nbytes
