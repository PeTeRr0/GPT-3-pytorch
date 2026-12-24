import pytest
import torch

from gpt_inference.numerics import relative_error, token_agreement


def test_the_error_is_relative_and_the_worst_token_counts():
    reference = torch.tensor([[3.0, 4.0], [300.0, 400.0]], dtype=torch.float64)
    assert relative_error(reference + torch.tensor([[0.0, 0.05], [0.0, 0.05]]), reference) == pytest.approx(0.01, rel=1e-5)
    with pytest.raises(ValueError, match="shapes differ"):
        relative_error(reference[:1], reference)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_result_that_is_no_number_is_an_infinite_error(bad):
    reference = torch.ones(3, 4)
    for logits in (False, True):
        broken = reference.clone()
        broken[1, 2] = bad
        assert relative_error(broken, reference, logits=logits) == float("inf")


def test_a_constant_in_the_logits_changes_nothing_and_hides_nothing():
    reference = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    assert relative_error(reference + 1000, reference, logits=True) < 1e-12
    wrong = reference - 1000 + torch.tensor([[0.0, 0.0, 0.1]])
    assert relative_error(wrong, reference, logits=True) > 0.04


def test_only_a_close_call_may_choose_another_token():
    """Position 0 is almost a tie, position 1 has a clear winner. Both are turned around."""
    reference = torch.tensor([[0.0, 1.0, 1.00001], [0.0, 1.0, 1.01]], dtype=torch.float64)
    found = reference + torch.tensor([[0.0, 0.00002, 0.0], [0.0, 0.02, 0.0]])
    result = token_agreement(found, reference, limit=1e-5)
    assert (result["positions"], result["close_calls"], result["different_in_close_calls"], result["errors"]) == (2, 1, 1, 1)
    assert result["smallest_margin"] == pytest.approx(0.00001) and result["largest_difference"] == pytest.approx(0.02 * 2 / 3)
    assert token_agreement(reference, reference, limit=1e-5)["errors"] == 0


def test_an_error_within_the_limit_never_counts_as_a_wrong_token():
    """The bound itself: the smallest error that swaps two tokens, spread evenly over both."""
    reference = torch.tensor([[-1.0, 0.0, 1.0]], dtype=torch.float64)
    swap = torch.tensor([[0.0, 0.5000001, -0.5000001]], dtype=torch.float64)
    needed = relative_error(reference + swap, reference, logits=True)
    assert token_agreement(reference + swap, reference, limit=needed)["errors"] == 0
    assert token_agreement(reference + swap, reference, limit=0.999 * needed)["errors"] == 1
