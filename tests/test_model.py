"""The model itself: every part against its formula, and no look into the future."""
import dataclasses
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from gpt_inference.config import GPT2_SMALL
from gpt_inference.model import GPT, attention, causal_mask, check_tokens, next_token_loss
from gpt_inference.numerics import OUTPUT, relative_error

from .conftest import TINY

EXACT = OUTPUT[torch.float64]


def written_out(q, k, v):
    """Attention as in the paper, one query at a time. Query i belongs to the position i + (number of keys - number of queries)."""
    out = torch.empty_like(q)
    offset = k.shape[-2] - q.shape[-2]
    for i in range(q.shape[-2]):
        seen = offset + i + 1
        scores = (q[..., i : i + 1, :] @ k[..., :seen, :].transpose(-1, -2)) / math.sqrt(q.shape[-1])
        out[..., i : i + 1, :] = torch.softmax(scores, dim=-1) @ v[..., :seen, :]
    return out


@pytest.mark.parametrize("queries, keys", [(1, 1), (1, 9), (7, 7), (3, 9)])
def test_attention_follows_the_formula(queries, keys):
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 4, queries, 6).double(), torch.randn(2, 4, keys, 6).double(), torch.randn(2, 4, keys, 6).double()
    assert relative_error(attention(q, k, v), written_out(q, k, v)) < EXACT


def test_the_mask_moves_with_the_cached_tokens():
    assert causal_mask(2, 4).tolist() == [[True, True, True, False], [True, True, True, True]]
    assert causal_mask(3, 3).tolist() == torch.ones(3, 3).tril().bool().tolist()
    with pytest.raises(ValueError, match="more queries"):
        causal_mask(3, 2)


def test_one_block_follows_the_equations(tiny):
    x = torch.randn(2, 5, TINY.width).double()
    block = tiny.blocks[0]
    middle = x + block.attention(block.norm1(x))
    expected = middle + block.mlp.linear2(F.gelu(block.mlp.linear1(block.norm2(middle)), approximate="tanh"))
    assert torch.equal(block(x), expected)


def test_the_whole_model_follows_the_equations(tiny, tokens):
    x = tiny.token_embedding.weight[tokens] + tiny.position_embedding.weight[: tokens.shape[1]]
    for block in tiny.blocks:
        x = block(x)
    expected = tiny.final_norm(x) @ tiny.token_embedding.weight.T
    assert relative_error(tiny(tokens), expected, logits=True) < EXACT
    assert torch.equal(tiny(tokens, last_only=True), tiny(tokens)[:, -1:]) or relative_error(tiny(tokens, last_only=True), expected[:, -1:], logits=True) < EXACT


def test_later_tokens_never_change_earlier_logits(tiny, tokens):
    before = tiny(tokens)
    for start in range(1, tokens.shape[1]):
        other = tokens.clone()
        other[:, start:] = (other[:, start:] + 1) % TINY.vocab_size
        after = tiny(other)
        assert torch.equal(before[:, :start], after[:, :start])
        assert not torch.equal(before[:, start], after[:, start])


def test_no_gradient_comes_from_the_future(tiny, tokens):
    x = tiny.embed(tokens, 0).detach().requires_grad_()
    h = x
    for block in tiny.blocks:
        h = block(h)
    h[:, 7].sum().backward()
    assert x.grad[:, :8].abs().sum() > 0 and x.grad[:, 8:].abs().sum() == 0


def test_the_output_layer_is_the_token_embedding(tiny):
    names = [n for n, _ in tiny.named_parameters()]
    assert len(names) == 2 + 3 * 12 + 2 and not [n for n in names if "head" in n]
    with torch.device("meta"):
        assert sum(p.numel() for p in GPT(GPT2_SMALL).parameters()) == 124_439_808


def test_the_loss_compares_each_token_with_the_next_one(tiny, tokens):
    logits = tiny(tokens)
    expected = -torch.stack([torch.log_softmax(logits[b, i], -1)[tokens[b, i + 1]] for b in range(2) for i in range(19)]).mean()
    assert next_token_loss(logits, tokens).item() == pytest.approx(expected.item(), rel=1e-13)
    with pytest.raises(ValueError, match="at least two"):
        next_token_loss(logits[:, :1], tokens[:, :1])


def test_token_zero_counts_in_the_loss(tiny):
    """The original code left it out: ignore_index=0."""
    tokens = torch.tensor([[5, 0, 0, 7]])
    logits = tiny(tokens)
    each = F.cross_entropy(logits[0, :-1], tokens[0, 1:], reduction="none")
    assert next_token_loss(logits, tokens).item() == pytest.approx(each.mean().item(), rel=1e-13)


def test_the_initial_spread_is_that_of_gpt2():
    torch.manual_seed(0)
    model = GPT(dataclasses.replace(TINY, width=240, mlp_width=960, vocab_size=5000))
    spread = {n: p.std().item() for n, p in model.named_parameters() if p.dim() == 2}
    for name, found in spread.items():
        last = name.endswith(("attention.output.weight", "mlp.linear2.weight"))
        assert found == pytest.approx(0.02 / math.sqrt(2 * 3) if last else 0.02, rel=0.05), name


def test_dropout_works_in_all_three_places(tiny, tokens, monkeypatch):
    """GPT-2 drops parts of the embedding, of the attention weights, and of what each part adds to the residual path."""
    seen = []
    monkeypatch.setattr("gpt_inference.model.attention", lambda q, k, v, dropout=0.0: seen.append(dropout) or attention(q, k, v, dropout))
    tiny(tokens)
    assert set(seen) == {0.0}
    seen.clear()
    calls = []
    for module in tiny.modules():
        if isinstance(module, nn.Dropout):
            module.register_forward_hook(lambda m, _, __: calls.append(m.p))
    tiny.train()(tokens)
    assert seen == [0.1] * 3 and calls == [0.1] * (1 + 2 * 3)


def test_evaluation_repeats_exactly_and_training_does_not(tiny, tokens):
    assert torch.equal(tiny(tokens), tiny(tokens))
    tiny.train()
    assert not torch.equal(tiny(tokens), tiny(tokens))


@pytest.mark.parametrize("wrong, message", [
    (torch.zeros(4, dtype=torch.long), "batch, tokens"), (torch.zeros(1, 0, dtype=torch.long), "at least one token"), (torch.zeros(1, 4), "integers"), (torch.zeros(1, 4, dtype=torch.uint8), "int32 or int64"),
    (torch.zeros(1, 33, dtype=torch.long), "33 tokens do not fit into the context of 32"),
])
def test_input_of_another_kind_is_refused(tiny, wrong, message):
    with pytest.raises(ValueError, match=message):
        tiny(wrong)


@pytest.mark.parametrize("bad", [97, -1])
def test_unknown_tokens_are_refused_and_not_replaced(tiny, bad):
    with pytest.raises(ValueError, match="vocabulary of 97"):
        check_tokens(torch.tensor([[3, bad]]), tiny.config)


# --- The defects of the original model, put back one by one. Each must be noticed. -------------


def test_a_missing_mask_is_noticed(tiny, tokens, monkeypatch):
    monkeypatch.setattr("gpt_inference.model.attention", lambda q, k, v, dropout=0.0: F.scaled_dot_product_attention(q, k, v))
    other = tokens.clone()
    other[:, 10:] = 0
    assert (tiny(tokens) - tiny(other))[:, :10].abs().max() > 1e-3


@pytest.mark.parametrize("defect", ["norm after", "exact GELU", "no final norm", "scaled embedding", "own output layer"])
def test_other_defects_change_the_result(tiny, tokens, defect, monkeypatch):
    right = tiny(tokens)
    if defect == "norm after":
        def after(self, x, cache=None, layer=0):
            x = self.norm1(x + self.attention(x))
            return self.norm2(x + self.mlp(x))
        monkeypatch.setattr(type(tiny.blocks[0]), "forward", after)
    elif defect == "exact GELU":
        monkeypatch.setattr(type(tiny.blocks[0].mlp), "forward", lambda self, x: self.linear2(F.gelu(self.linear1(x))))
    elif defect == "no final norm":
        tiny.final_norm = nn.Identity()
    elif defect == "scaled embedding":
        embed = tiny.token_embedding.weight.detach().clone()
        monkeypatch.setattr(type(tiny), "embed", lambda self, t, start: embed[t] * math.sqrt(24) + self.position_embedding.weight[: t.shape[1]])
    else:
        other = torch.randn_like(tiny.token_embedding.weight) * 0.02
        monkeypatch.setattr(type(tiny), "to_logits", lambda self, x: x @ other.T)
    assert relative_error(tiny(tokens), right, logits=True) > 1e6 * EXACT
