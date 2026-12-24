"""The same numbers on a GPU. On the virtual Macs of GitHub Actions these tests are skipped, because PyTorch itself is wrong there."""
import copy

import pytest
import torch
from torch import nn

from gpt_inference.cache import DynamicCache, StaticCache
from gpt_inference.generate import METHODS, generate
from gpt_inference.model import check_tokens
from gpt_inference.numerics import OUTPUT, relative_error

from .conftest import TINY

LIMIT = OUTPUT[torch.float32]


def available(device):
    """Skip without the device, and also if PyTorch's own basic operations are wrong on it."""
    if not (torch.backends.mps if device == "mps" else torch.cuda).is_available():
        pytest.skip(f"no {device} device here")
    generator = torch.Generator().manual_seed(0)
    x, weight, bias = (torch.randn(shape, generator=generator) for shape in ((8, 65, 96), (288, 96), (288,)))
    operations = {
        "linear": lambda x, w, b: nn.functional.linear(x, w, b), "matmul": lambda x, w, b: x @ x.transpose(1, 2), "softmax": lambda x, w, b: torch.softmax(x, -1)}
    wrong = {}
    for name, operation in operations.items():
        difference = (operation(x.to(device), weight.to(device), bias.to(device)).cpu() - operation(x, weight, bias)).abs().max().item()
        if difference > 0.01:
            wrong[name] = round(difference, 1)
    if wrong:
        pytest.skip(f"PyTorch itself calculates wrongly on this {device} device, by up to {wrong}")
    return device


@pytest.fixture(params=["mps", "cuda"])
def moved(request, tiny):
    """The small model in float64 on the CPU, and in float32 on the other device."""
    return tiny, copy.deepcopy(tiny).to(available(request.param), torch.float32), request.param


def test_logits_agree_with_the_cpu(moved, tokens):
    exact, model, device = moved
    assert relative_error(model(tokens.to(device)), exact(tokens), logits=True) < LIMIT


@pytest.mark.parametrize("kind", ["dynamic", "static"])
@pytest.mark.parametrize("pieces", [[8] + [1] * 12, [5, 7, 1, 6, 1]], ids=["prompt and many", "mixed"])
def test_cached_logits_agree_with_the_cpu_and_ignore_unwritten_places(moved, tokens, kind, pieces):
    exact, model, device = moved
    cache = DynamicCache() if kind == "dynamic" else StaticCache(TINY, 2, 32, device=device)
    if kind == "static":
        cache.data.fill_(float("nan"))
    found, start = [], 0
    with torch.inference_mode():
        for size in pieces:
            found.append(model(tokens[:, start : start + size].to(device), cache).cpu())
            start += size
    assert relative_error(torch.cat(found, 1), exact(tokens), logits=True) < LIMIT


@pytest.mark.parametrize("method", METHODS)
def test_text_agrees_with_the_cpu(moved, tokens, method):
    exact, model, device = moved
    assert torch.equal(generate(model, tokens.to(device), 12, method=method).cpu(), generate(exact, tokens, 12))


def test_a_cache_on_another_device_is_refused(moved, tokens):
    _, model, device = moved
    with torch.inference_mode(), pytest.raises(ValueError, match="made for device cpu, not for device"):
        model(tokens.to(device), StaticCache(TINY, 2, 32))


def test_unknown_tokens_are_noticed_there_too(moved):
    with pytest.raises(ValueError, match="vocabulary of 97"):
        check_tokens(torch.tensor([[97]], device=moved[2]), TINY)
