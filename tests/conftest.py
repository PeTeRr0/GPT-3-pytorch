import pytest
import torch

from gpt_inference.config import GPTConfig
from gpt_inference.model import GPT

TINY = GPTConfig(vocab_size=97, context=32, width=24, depth=3, heads=4, mlp_width=96, dropout=0.1)


@pytest.fixture
def tiny():
    """A small model with random weights in float64, so that rounding is far below every effect that a test looks for."""
    torch.manual_seed(0)
    return GPT(TINY).double().eval()


@pytest.fixture
def tokens():
    return torch.randint(0, TINY.vocab_size, (2, 20), generator=torch.Generator().manual_seed(1))
