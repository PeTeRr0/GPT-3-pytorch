"""Generation: three ways to the same text."""
import pytest
import torch

from gpt_inference import generate as g
from gpt_inference.generate import METHODS, choose, generate, top_k_filter

from .conftest import TINY


def by_hand(model, prompt, new):
    tokens = prompt.clone()
    for _ in range(new):
        tokens = torch.cat((tokens, model(tokens)[:, -1].argmax(-1, keepdim=True)), dim=1)
    return tokens


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("batch, length, new", [(1, 1, 31), (2, 20, 12), (3, 7, 1), (1, 31, 1)])
def test_greedy_text_equals_the_simplest_loop(tiny, method, batch, length, new):
    prompt = torch.randint(0, TINY.vocab_size, (batch, length), generator=torch.Generator().manual_seed(length))
    found = generate(tiny, prompt, new, method=method)
    assert torch.equal(found, by_hand(tiny, prompt, new)) and torch.equal(found[:, :length], prompt)
    assert torch.equal(found, generate(tiny, prompt, new, method=method))  # and again


def test_each_method_calculates_what_it_should(tiny, tokens, monkeypatch):
    """The number of tokens that the model receives in each step. Without a cache it is always the whole sequence."""
    seen, forward = [], type(tiny).forward

    def watched(self, new, cache=None, **options):
        seen.append(new.shape[1])
        assert options == {"last_only": True}  # no method calculates logits that nobody needs
        return forward(self, new, cache, **options)

    monkeypatch.setattr(type(tiny), "forward", watched)
    for method, expected in (("none", [20, 21, 22, 23]), ("dynamic", [20, 1, 1, 1]), ("static", [20, 1, 1, 1])):
        seen.clear()
        generate(tiny, tokens, 4, method=method)
        assert seen == expected


def test_sampling_repeats_with_the_same_seed_and_agrees_between_methods(tiny, tokens):
    def text(method, seed):
        return generate(tiny, tokens, 10, method=method, temperature=1.5, top_k=20, generator=torch.Generator().manual_seed(seed))

    assert torch.equal(text("none", 3), text("dynamic", 3)) and torch.equal(text("none", 3), text("static", 3))
    assert not torch.equal(text("static", 3), text("static", 4))


def test_top_k_never_chooses_another_token():
    logits = torch.randn(4, 500, generator=torch.Generator().manual_seed(0)) - 3
    chance = torch.softmax(top_k_filter(logits, 5), -1)
    inside = torch.zeros_like(chance, dtype=torch.bool).scatter(1, logits.topk(5).indices, True)
    assert (chance[~inside] == 0).all() and (chance[inside] > 0).all()
    before = torch.softmax(logits, -1)
    assert torch.allclose(chance[inside].view(4, 5), (before[inside].view(4, 5) / before[inside].view(4, 5).sum(1, keepdim=True)))


@pytest.mark.parametrize("temperature, top_k", [(1.0, None), (0.5, 10), (2.0, 5)])
def test_the_frequencies_of_sampled_tokens_are_right(temperature, top_k):
    logits, n = torch.randn(1, 30, generator=torch.Generator().manual_seed(0)), 200_000
    found = choose(logits.expand(n, -1), temperature=temperature, top_k=top_k, generator=torch.Generator().manual_seed(1)).bincount(minlength=30) / n
    best = logits[0].topk(top_k or 30)
    expected = torch.zeros(30).scatter(0, best.indices, torch.softmax(best.values / temperature, -1))
    assert (found - expected).abs().max() < 0.006 and found[expected == 0].sum() == 0


def test_the_original_filter_would_be_noticed():
    """It set the excluded scores to 0, which is not the same as a probability of 0."""
    logits = torch.randn(1, 500, generator=torch.Generator().manual_seed(0)) - 3
    values, indices = torch.topk(logits, 5)
    old = torch.softmax(torch.zeros_like(logits).scatter_(1, indices, values), -1)
    assert 1 - old[0, indices[0]].sum() > 0.9


def test_generation_stops_when_every_sequence_has_ended(tiny, tokens, monkeypatch):
    """Sequence 0 ends with its second token, sequence 1 with its fourth. After its end a sequence is filled with the stop token."""
    script = iter([[5, 6], [9, 7], [1, 8], [2, 9], [3, 3]])
    monkeypatch.setattr(g, "choose", lambda logits, **_: torch.tensor(next(script)))
    found = generate(tiny, tokens, 12, stop_token=9)
    assert found[:, 20:].tolist() == [[5, 9, 9, 9], [6, 7, 8, 9]]


def test_a_given_capacity_is_used_and_checked(tiny, tokens, monkeypatch):
    made, real = [], g.make_cache
    monkeypatch.setattr(g, "make_cache", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    for capacity, expected in ((None, 25), (32, 32)):
        generate(tiny, tokens, 5, method="static", capacity=capacity)
        assert made[-1].capacity == expected
    assert torch.equal(generate(tiny, tokens, 5, method="static", capacity=32), generate(tiny, tokens, 5, method="static"))
    with pytest.raises(ValueError, match="25 tokens do not fit into a cache for 24"):
        generate(tiny, tokens, 5, method="static", capacity=24)
    with pytest.raises(ValueError, match="only the static cache"):
        generate(tiny, tokens, 5, method="dynamic", capacity=32)


@pytest.mark.parametrize("change, message", [
    ({"new_tokens": 13}, "33 tokens do not fit into the context of 32"), ({"new_tokens": 0}, "new_tokens"), ({"method": "paged"}, "none, dynamic, static"),
    ({"temperature": 0.0, "top_k": 3}, "top_k needs a temperature"), ({"temperature": -1.0}, "temperature"), ({"temperature": 1.0, "top_k": 0}, "top_k"),
    ({"temperature": 1.0, "top_k": 98}, "top_k"), ({"stop_token": 97}, "stop_token"),
])
def test_wrong_requests_are_refused_before_anything_is_calculated(tiny, tokens, change, message, monkeypatch):
    monkeypatch.setattr(type(tiny), "forward", lambda *_, **__: pytest.fail("the model was called"))
    with pytest.raises(ValueError, match=message):
        generate(tiny, tokens, **{"new_tokens": 4, **change})


def test_unknown_tokens_and_a_model_in_training_are_refused(tiny, tokens):
    with pytest.raises(ValueError, match="vocabulary of 97"):
        generate(tiny, torch.tensor([[97]]), 2)
    tiny.train()
    with pytest.raises(ValueError, match="eval"):
        generate(tiny, tokens, 2)
