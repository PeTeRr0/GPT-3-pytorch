"""The public GPT-2 checkpoint. Not part of the ordinary tests: it needs the download of 550 MB and about 3 GB of memory.

    python -m pytest tests/external
"""
import pytest
import torch

pytest.importorskip("transformers", reason='needs the "reference" extra')

from gpt_inference import hub  # noqa: E402
from gpt_inference.checkpoint import load_gpt2  # noqa: E402
from gpt_inference.config import GPT2_SMALL  # noqa: E402
from gpt_inference.numerics import OUTPUT  # noqa: E402
from gpt_inference.text import Text  # noqa: E402
from tools.verify_checkpoint import (  # noqa: E402
    CASES,
    against_hugging_face,
    between_methods,
    exact_stages,
    hugging_face,
    sequences,
    written_text,
)


@pytest.fixture(scope="module", params=["cpu", "mps"])
def models(request):
    if request.param == "mps" and not torch.backends.mps.is_available():
        pytest.skip("no Apple GPU here")
    folder = hub.fetch()
    return load_gpt2(folder, device=request.param), hugging_face(folder, request.param, torch.float32), request.param


def test_the_file_is_gpt2_small(models):
    model = models[0]
    assert model.config == GPT2_SMALL and sum(p.numel() for p in model.parameters()) == 124_439_808
    assert Text(hub.fetch() / "tokenizer.json").vocab_size == model.config.vocab_size


def test_this_model_is_as_exact_as_hugging_face(models):
    """In float32, some stages miss the limit that was fixed before: GPT-2 has values near 3,000 that almost cancel each other.
    The fair question is then how far each model is from the same calculation in float64."""
    model, reference, device = models
    tokens = sequences(1, 256)
    result = against_hugging_face(model, reference, tokens.to(device), exact_stages(tokens))
    ours, theirs = (max(result[f"{who}_against_float64"].values()) for who in ("this_model", "hugging_face"))
    assert ours < 2 * theirs and result["tokens"]["errors"] == 0


@pytest.mark.parametrize("case", list(CASES)[1:])
def test_all_methods_choose_the_same_tokens(models, case):
    result = between_methods(models[0], *CASES[case])
    for method in ("dynamic", "static"):
        assert result[method]["tokens"]["errors"] == 0 and result[method]["relative_error"] < 10 * OUTPUT[torch.float32]


def test_greedy_text_is_the_text_of_hugging_face(models):
    model, reference, _ = models
    assert all(all(r["same_as_hugging_face"].values()) for r in written_text(model, reference, Text(hub.fetch() / "tokenizer.json"), 32))
