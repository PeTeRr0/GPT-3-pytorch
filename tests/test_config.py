import dataclasses

import pytest

from gpt_inference.config import GPT2_SMALL, GPTConfig


def test_the_default_is_gpt2_small():
    assert GPT2_SMALL == GPTConfig(vocab_size=50257, context=1024, width=768, depth=12, heads=12, mlp_width=3072)
    assert GPT2_SMALL.head_size == 64


@pytest.mark.parametrize("change, message", [
    ({"width": 50, "heads": 4}, "not divisible"), ({"depth": 0}, "depth must be a positive integer"), ({"heads": 2.0}, "heads must be a positive integer"),
    ({"context": True}, "context must be"), ({"dropout": 1.0}, "dropout"), ({"layer_norm_eps": 0.0}, "layer_norm_eps"),
])
def test_impossible_settings_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        GPTConfig(**change)


def test_a_misspelled_setting_is_refused():
    with pytest.raises(TypeError):
        GPTConfig(n_layers=12)
    with pytest.raises(dataclasses.FrozenInstanceError):
        GPT2_SMALL.depth = 3
