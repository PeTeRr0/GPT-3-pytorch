"""Both caches against the calculation of the whole sequence, and everything they have to refuse."""
import dataclasses
import math

import pytest
import torch

from gpt_inference.cache import DynamicCache, StaticCache, kv_bytes
from gpt_inference.config import GPT2_SMALL
from gpt_inference.model import GPT
from gpt_inference.numerics import OUTPUT, relative_error

from .conftest import TINY

EXACT = OUTPUT[torch.float64]
KINDS = ("dynamic", "static")


def new_cache(kind, batch=2, capacity=TINY.context, dtype=torch.float64):
    return DynamicCache() if kind == "dynamic" else StaticCache(TINY, batch, capacity, dtype=dtype)


def in_pieces(model, tokens, cache, pieces):
    """Feed the sequence piece by piece and put the logits together again."""
    found, start = [], 0
    with torch.inference_mode():
        for size in pieces:
            found.append(model(tokens[:, start : start + size], cache))
            start += size
            assert cache.length == start
    assert start == tokens.shape[1]
    return torch.cat(found, dim=1)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("batch", [1, 2, 5])
@pytest.mark.parametrize("pieces", [[32], [1] * 32, [31, 1], [8] + [1] * 24, [5, 7, 1, 1, 11, 7]], ids=["prefill", "single", "prompt and one", "prompt and many", "mixed"])
def test_cached_logits_equal_those_of_the_whole_sequence(tiny, kind, batch, pieces):
    """The sequence fills the context completely: 32 of 32 positions."""
    tokens = torch.randint(0, TINY.vocab_size, (batch, 32), generator=torch.Generator().manual_seed(batch))
    assert relative_error(in_pieces(tiny, tokens, new_cache(kind, batch), pieces), tiny(tokens), logits=True) < EXACT


def test_unwritten_places_never_take_part(tiny, tokens):
    cache = new_cache("static")
    cache.data.fill_(math.nan)
    found = in_pieces(tiny, tokens, cache, [6, 1, 1, 5, 1, 6])
    assert relative_error(found, tiny(tokens), logits=True) < EXACT
    assert cache.data[..., :20, :].isfinite().all() and cache.data[..., 20:, :].isnan().all()


def test_a_cache_that_shows_unwritten_places_would_be_noticed(tiny, tokens, monkeypatch):
    def everything(self, layer, k, v):
        self.data[layer, 0, :, :, self.length : self.length + k.shape[2]] = k
        self.data[layer, 1, :, :, self.length : self.length + k.shape[2]] = v
        return self.data[layer, 0], self.data[layer, 1]

    monkeypatch.setattr(StaticCache, "append", everything)
    with torch.inference_mode():
        cache = new_cache("static")
        tiny(tokens[:, :8], cache)
        assert relative_error(tiny(tokens[:, 8:9], cache), tiny(tokens[:, :9])[:, -1:], logits=True) > 1e-3


@pytest.mark.parametrize("kind", KINDS)
def test_positions_that_start_again_would_be_noticed(tiny, tokens, kind, monkeypatch):
    whole, embed = tiny(tokens[:, :9]), GPT.embed
    monkeypatch.setattr(GPT, "embed", lambda self, t, start: embed(self, t, 0))
    assert relative_error(in_pieces(tiny, tokens[:, :9], new_cache(kind), [8, 1])[:, -1:], whole[:, -1:], logits=True) > 1e-3


@pytest.mark.parametrize("kind", KINDS)
def test_after_a_reset_nothing_is_left_of_the_earlier_sequence(tiny, tokens, kind):
    used, other = new_cache(kind), torch.flip(tokens, [1])[:, :11]
    in_pieces(tiny, tokens, used, [12, 8])
    used.reset()
    assert used.length == 0
    assert torch.equal(in_pieces(tiny, other, used, [4, 1, 6]), in_pieces(tiny, other, new_cache(kind), [4, 1, 6]))


def test_the_static_cache_never_moves_and_the_dynamic_one_grows(tiny, tokens):
    static, dynamic = new_cache("static", capacity=24), new_cache("dynamic")
    place, size = static.data.data_ptr(), static.allocated_bytes
    with torch.inference_mode():
        for i in range(20):
            for cache in (static, dynamic):
                tiny(tokens[:, i : i + 1], cache)
            assert static.data.data_ptr() == place and static.allocated_bytes == size
            assert dynamic.allocated_bytes == dynamic.used_bytes == static.used_bytes == kv_bytes(TINY, 2, i + 1, torch.float64)


@pytest.mark.parametrize("batch, prompt", [(1, 1), (1, 9), (3, 9)])
def test_a_dynamic_cache_owns_exactly_its_numbers(tiny, batch, prompt):
    """The keys arrive as views into a tensor that also holds the queries. Kept like that, a third more memory stays in use,
    and on the Apple GPU torch.cat takes about twice as long, because the numbers of one head do not lie next to each other."""
    cache = new_cache("dynamic")
    with torch.inference_mode():
        for tokens in (torch.zeros(batch, prompt, dtype=torch.long), torch.zeros(batch, 1, dtype=torch.long)):
            tiny(tokens, cache)
            storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for pair in cache.layers for t in pair}
            assert sum(storages.values()) == cache.allocated_bytes and all(t.is_contiguous() for pair in cache.layers for t in pair)


def test_new_keys_are_put_in_order_before_they_are_joined(tiny, tokens, monkeypatch):
    seen, cat = [], torch.cat
    monkeypatch.setattr("gpt_inference.cache.torch.cat", lambda parts, dim: seen.extend(p.is_contiguous() for p in parts) or cat(parts, dim))
    with torch.inference_mode():
        cache = new_cache("dynamic")
        tiny(tokens[:, :5], cache)
        tiny(tokens[:, 5:6], cache)
    assert seen and all(seen)


def test_a_cache_of_another_model_is_refused(tiny, tokens):
    other = GPT(dataclasses.replace(TINY, depth=2)).double().eval()
    with torch.inference_mode():
        for cache in (new_cache("dynamic"), new_cache("static")):
            tiny(tokens[:, :3], cache)
            with pytest.raises(ValueError, match="3 layers, and the model has 2"):
                other(tokens[:, 3:4], cache)


@pytest.mark.parametrize("dtype, size", [(torch.float64, 8), (torch.float32, 4), (torch.float16, 2)])
def test_the_formula_gives_the_real_number_of_bytes(dtype, size):
    cache = StaticCache(TINY, 3, 17, dtype=dtype)
    assert kv_bytes(TINY, 3, 17, dtype) == 2 * 3 * 3 * 17 * 4 * 6 * size == cache.data.nbytes == cache.allocated_bytes and cache.used_bytes == 0
    assert kv_bytes(GPT2_SMALL, 1, 1024, torch.float32) == 75_497_472


# --- What a cache refuses ---------------------------------------------------------------------


def test_a_full_cache_says_so_and_stays_usable(tiny, tokens):
    cache = new_cache("static", capacity=10)
    with torch.inference_mode():
        tiny(tokens[:, :9], cache)
        with pytest.raises(ValueError, match="holds 9 of 10 tokens, so 2 more do not fit"):
            tiny(tokens[:, 9:11], cache)
        assert cache.length == 9
        assert relative_error(tiny(tokens[:, 9:10], cache), tiny(tokens[:, :10])[:, -1:], logits=True) < EXACT


@pytest.mark.parametrize("kind", KINDS)
def test_nothing_is_dropped_at_the_end_of_the_context(tiny, kind):
    cache = new_cache(kind)
    with torch.inference_mode():
        tiny(torch.zeros(2, 32, dtype=torch.long), cache)
        with pytest.raises(ValueError, match="33 tokens do not fit into the context of 32"):
            tiny(torch.zeros(2, 1, dtype=torch.long), cache)
    assert cache.length == 32


@pytest.mark.parametrize("capacity, message", [(0, "positive"), (33, "context of 32"), (8.0, "positive integer")])
def test_an_impossible_capacity_is_refused(capacity, message):
    with pytest.raises(ValueError, match=message):
        StaticCache(TINY, 1, capacity)


@pytest.mark.parametrize("kind", KINDS)
def test_other_batches_types_devices_and_shapes_are_refused(kind):
    cache = new_cache(kind)
    good = torch.zeros(2, 4, 3, 6, dtype=torch.float64)
    with torch.inference_mode():
        cache.append(0, good, good)
        for wrong, message in ((torch.zeros(3, 4, 3, 6).double(), "batch size 3"), (good.float(), "float32"), (good.to("meta"), "meta"), (torch.zeros(2, 4, 3, 5).double(), "head size 5"),
                               (torch.zeros(2, 2, 3, 6).double(), "2 heads")):
            with pytest.raises(ValueError, match=message):
                cache.append(1, wrong, wrong)
        with pytest.raises(ValueError, match="keys and values"):
            cache.append(1, good, good[:, :, :2])


@pytest.mark.parametrize("kind", KINDS)
def test_a_cache_is_not_for_training(tiny, tokens, kind):
    with pytest.raises(ValueError, match="inference_mode"):
        tiny(tokens, new_cache(kind))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("where", ["block", "final norm", "logits"])
def test_a_step_that_broke_off_leaves_no_wrong_result(tiny, tokens, kind, where, monkeypatch):
    """One part fails once, for example because memory is full. After that, the same step either gives the right result or
    is refused until a reset."""
    cache, right = new_cache(kind), tiny(tokens[:, :6])

    def broken(*_):
        raise RuntimeError("out of memory")

    with torch.inference_mode():
        tiny(tokens[:, :5], cache)
        with monkeypatch.context() as patch:
            part, name = {"block": (tiny.blocks[1], "forward"), "final norm": (tiny.final_norm, "forward"), "logits": (tiny, "to_logits")}[where]
            patch.setattr(part, name, broken)
            with pytest.raises(RuntimeError):
                tiny(tokens[:, 5:6], cache)
        assert cache.length == 5
        if kind == "static":
            assert relative_error(tiny(tokens[:, 5:6], cache), right[:, -1:], logits=True) < EXACT
        else:
            with pytest.raises(ValueError, match="not completed; call reset"):
                tiny(tokens[:, 5:6], cache)
            cache.reset()
            assert relative_error(tiny(tokens[:, :6], cache), right, logits=True) < EXACT


def test_a_static_cache_works_in_and_outside_of_inference_mode(tiny, tokens):
    with torch.inference_mode():
        cache = new_cache("static")
        tiny(tokens[:, :4], cache)
    with torch.no_grad():
        assert relative_error(tiny(tokens[:, 4:5], cache), tiny(tokens[:, :5])[:, -1:], logits=True) < EXACT
