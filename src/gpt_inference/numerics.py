"""How far two calculations of the same thing may differ. The limits were fixed before the first comparison.

The measure is the relative error of each token's vector: the length of the difference, divided by the length of the
reference. An absolute limit would be meaningless here, because GPT-2's hidden values reach from below 1 to some thousands.
Logits are centred first: a constant added to all logits of a token changes no probability, and in GPT-2 this constant is large.

Where the numbers come from: a float32 result is rounded with a relative error of up to 6e-8. A sum over about 1,000
products collects sqrt(1,000) of them, about 2e-6, and 12 blocks with two parts each collect sqrt(24) of these: 1e-5.
float64 rounds 2**29 times finer, which gives 2e-14. There the limit leaves a factor of 5, and in float32 it leaves none. The
estimate depends only on the number format, so the same limit holds on every device. A gradient passes through the model
twice and divides by small numbers, so it may differ by ten times as much.

On the real weights of GPT-2, some stages miss these limits (docs/results). They were not raised for that.
"""
from __future__ import annotations

import math

import torch

OUTPUT = {torch.float64: 1e-13, torch.float32: 1e-5}
GRADIENT = {torch.float64: 1e-12, torch.float32: 1e-4}


def relative_error(found: torch.Tensor, reference: torch.Tensor, *, logits: bool = False) -> float:
    """The largest relative error of all vectors along the last dimension."""
    if found.shape != reference.shape:
        raise ValueError(f"shapes differ: {tuple(found.shape)} and {tuple(reference.shape)}")
    found, reference = found.detach().cpu().double(), reference.detach().cpu().double()
    if logits:
        found, reference = (x - x.mean(-1, keepdim=True) for x in (found, reference))
    error = (found - reference).norm(dim=-1) / reference.norm(dim=-1).clamp_min(1e-300)
    return error.max().item() if error.isfinite().all() else math.inf  # a comparison with NaN is never true, and would hide it


def token_agreement(found: torch.Tensor, reference: torch.Tensor, limit: float) -> dict[str, int | float]:
    """Do both logits choose the same token?

    An error within ``limit`` can turn the order of two tokens only if their logits are closer than sqrt(2) x limit x the
    length of the reference vector. Such a position is a close call. A different token anywhere else is an error.
    The measured difference must not be used for this: whenever the token differs, it is large enough to explain it.
    """
    found, reference = found.detach().cpu().double(), reference.detach().cpu().double()
    found, reference = (x - x.mean(-1, keepdim=True) for x in (found, reference))
    best = reference.topk(2, dim=-1).values
    margin, allowed = best[..., 0] - best[..., 1], math.sqrt(2) * limit * reference.norm(dim=-1)
    differs, close = found.argmax(-1) != reference.argmax(-1), margin <= allowed
    return {"positions": differs.numel(), "close_calls": int(close.sum()), "different_in_close_calls": int((differs & close).sum()),
            "errors": int((differs & ~close).sum()), "smallest_margin": margin.min().item(), "largest_difference": (found - reference).abs().max().item()}
