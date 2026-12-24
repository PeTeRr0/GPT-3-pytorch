"""What is measured, and in which order. docs/protocol.md explains the choices."""
from __future__ import annotations

import itertools
from typing import NamedTuple

import torch

from gpt_inference.cache import Cache
from gpt_inference.generate import METHODS, make_cache
from gpt_inference.model import GPT

NEW_TOKENS = 64  # the results for 16 and 32 tokens come from the same runs
COUNTS = (16, 32, 64)
THREADS, ROUNDS, REPEATS = 4, 6, 3
DEVICES = ("cpu", "mps")
LABELS = {**METHODS, "static-full": "Static cache, 1,024 places"}


class Group(NamedTuple):
    """One process measures all cells of a group with one method. Then the next method follows, so that they are close in time."""

    name: str
    cells: tuple[tuple[int, int], ...]  # (batch, prompt tokens)
    methods: tuple[str, ...]


MAIN = (
    Group("batch 1", ((1, 32), (1, 128), (1, 256), (1, 512), (1, 960)), tuple(METHODS)),
    Group("batch 2", ((2, 128), (2, 512)), tuple(METHODS)),
    Group("batch 4", ((4, 128), (4, 512), (4, 960)), tuple(METHODS)),
)
# A second, separate question: what does it cost to reserve the whole context for a short text?
CAPACITY = Group("capacity", ((1, 32), (4, 128)), ("static", "static-full"))
MEMORY_CELLS = ((1, 128), (1, 512), (1, 960), (4, 128), (4, 512), (4, 960))


def order(group: Group, number: int) -> tuple[str, ...]:
    """The methods in round ``number``. Six rounds contain every order once, or three times if there are only two."""
    orders = list(itertools.permutations(group.methods))
    return orders[(0, 3, 4, 1, 2, 5)[number % 6]] if len(orders) == 6 else orders[number % len(orders)]


def sequence(batch: int, tokens: int, vocabulary: int) -> torch.Tensor:
    """Prompt and continuation, chosen beforehand: random, but the same for all methods and rounds. The time does not depend on the words."""
    return torch.randint(0, vocabulary, (batch, tokens), generator=torch.Generator().manual_seed(batch))


def new_cache(method: str, model: GPT, batch: int, tokens: int) -> Cache | None:
    """A static cache has exactly the size of the finished text, except in the question about the whole context."""
    weights = model.token_embedding.weight
    capacity = model.config.context if method == "static-full" else tokens
    return make_cache(method.removesuffix("-full"), model.config, batch, capacity, dtype=weights.dtype, device=weights.device)


def wait_for(device: str) -> None:
    if device != "cpu":
        getattr(torch, device).synchronize()
