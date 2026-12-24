"""The weight mapping, and the model against Hugging Face's GPT-2 with identical weights."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors", reason='needs the "checkpoint" extra')
from safetensors.torch import save_file  # noqa: E402

from gpt_inference import checkpoint, hub  # noqa: E402
from gpt_inference.checkpoint import convert, load_gpt2, read_config  # noqa: E402
from gpt_inference.config import GPT2_SMALL  # noqa: E402
from gpt_inference.generate import METHODS, generate  # noqa: E402
from gpt_inference.numerics import GRADIENT, OUTPUT, relative_error  # noqa: E402

from .conftest import TINY  # noqa: E402
from .reference import file_layout, hugging_face, reference_stages, same_weights, stages  # noqa: E402

SETTINGS = {
    "model_type": "gpt2", "activation_function": "gelu_new", "vocab_size": 97, "n_positions": 32, "n_ctx": 32, "n_embd": 24, "n_layer": 3, "n_head": 4, "n_inner": 72,
    "attn_pdrop": 0.1, "embd_pdrop": 0.1, "resid_pdrop": 0.1, "layer_norm_epsilon": 1e-3, "initializer_range": 0.02,
}


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_every_stage_agrees_with_hugging_face(tokens, dtype):
    reference = hugging_face(TINY).to(dtype)
    model = same_weights(reference, TINY)
    expected, found = reference_stages(reference, tokens), stages(model, tokens)
    assert set(expected) == set(found) and len(found) == 5 + 2 * TINY.depth
    errors = {name: relative_error(found[name], expected[name], logits=name == "logits") for name in expected}
    assert max(errors.values()) < OUTPUT[dtype], errors


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_gradients_agree_with_hugging_face(tokens, dtype):
    reference = hugging_face(TINY).to(dtype)
    model = same_weights(reference, TINY)
    reference_stages(reference, tokens)["loss"].sum().backward()
    stages(model, tokens)["loss"].sum().backward()
    expected = convert({n.removeprefix("transformer."): p.grad for n, p in reference.named_parameters()}, TINY)
    errors = {n: relative_error(p.grad.flatten(), expected[n].flatten()) for n, p in model.named_parameters()}
    assert len(errors) == 2 + 12 * TINY.depth + 2 and max(errors.values()) < GRADIENT[dtype], errors


@pytest.mark.parametrize("method", METHODS)
def test_greedy_text_agrees_with_hugging_face(tokens, method):
    reference = hugging_face(TINY).double()
    expected = reference.generate(tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=12, min_new_tokens=12, do_sample=False, pad_token_id=0)
    assert torch.equal(generate(same_weights(reference, TINY), tokens, 12, method=method), expected)


def test_one_wrong_mapping_would_be_noticed(tokens):
    """The query matrix is square, so a forgotten transpose raises no error. Only the numbers show it."""
    reference = hugging_face(TINY).double()
    model = same_weights(reference, TINY)
    with torch.no_grad():
        q = model.blocks[1].attention.output.weight
        q.copy_(q.T.clone())
    assert relative_error(model(tokens), reference(tokens).logits, logits=True) > 1e-3


# --- Reading a checkpoint ---------------------------------------------------------------------


def test_a_folder_is_loaded_completely(tmp_path, tokens):
    reference = hugging_face(TINY)
    (tmp_path / "config.json").write_text(json.dumps(SETTINGS))
    tensors = {n: t.clone().contiguous() for n, t in file_layout(reference).items() if n != "lm_head.weight"}
    for i in range(3):  # OpenAI's file also contains the causal mask of every layer
        tensors[f"h.{i}.attn.bias"] = torch.ones(32, 32).tril()[None, None]
    save_file(tensors, tmp_path / "model.safetensors")
    model = load_gpt2(tmp_path, dtype=torch.float64)
    assert all(p.is_contiguous() for p in model.parameters())
    assert model.config == TINY and not model.training and {p.dtype for p in model.parameters()} == {torch.float64}
    assert relative_error(model(tokens), reference.double()(tokens).logits, logits=True) < OUTPUT[torch.float64]


@pytest.mark.parametrize("damage, message", [
    (lambda t: t.pop("h.1.mlp.c_fc.bias"), "missing: h.1.mlp.c_fc.bias"), (lambda t: t.pop("wte.weight"), "missing: wte.weight"), (lambda t: t.update({"h.3.ln_1.bias": torch.zeros(24)}), "unknown: h.3.ln_1.bias"),
    (lambda t: t.update({"wpe.weight": torch.zeros(31, 24)}), r"wpe.weight has the shape \(31, 24\)"), (lambda t: t.update({"lm_head.weight": torch.zeros(97, 24)}), "not tied"),
    (lambda t: t.update({"h.0.attn.bias": torch.ones(1, 1, 32, 32)}), "not a causal mask"),
])
def test_a_checkpoint_that_does_not_fit_is_refused(damage, message):
    tensors = file_layout(hugging_face(TINY))
    damage(tensors)
    with pytest.raises(ValueError, match=message):
        convert(tensors, TINY)


@pytest.mark.parametrize("change, message", [
    ({"model_type": "gpt_neo"}, "model_type"), ({"activation_function": "relu"}, "activation_function"), ({"scale_attn_by_inverse_layer_idx": True}, "scale_attn_by_inverse"),
    ({"attn_pdrop": 0.2}, "one dropout"), ({"tie_word_embeddings": False}, "tie_word_embeddings"), ({"scale_attn_weights": False}, "scale_attn_weights"),
   
])
def test_settings_that_this_model_cannot_follow_are_refused(tmp_path, change, message):
    (tmp_path / "config.json").write_text(json.dumps({**SETTINGS, **change}))
    with pytest.raises(ValueError, match=message):
        read_config(tmp_path / "config.json")


def test_the_settings_of_gpt2_small_are_the_default(tmp_path):
    settings = {**SETTINGS, "vocab_size": 50257, "n_positions": 1024, "n_ctx": 1024, "n_embd": 768, "n_layer": 12, "n_head": 12, "n_inner": None, "layer_norm_epsilon": 1e-5}
    (tmp_path / "config.json").write_text(json.dumps(settings))
    assert read_config(tmp_path / "config.json") == GPT2_SMALL


def test_only_safetensors_is_read():
    code = "".join(Path(m.__file__).read_text(encoding="utf-8") for m in (checkpoint, hub))
    assert "torch.load" not in code and "import pickle" not in code and "safe_open" in code
    assert set(hub.GPT2.files) == {"config.json", "tokenizer.json", "model.safetensors"}


@pytest.mark.parametrize("changed", ["config.json", "tokenizer.json", "model.safetensors"])
def test_every_file_of_a_download_is_checked(tmp_path, monkeypatch, changed):
    names = ("config.json", "tokenizer.json", "model.safetensors")
    for name in names:
        (tmp_path / name).write_text(name)
    source = hub.Source("some/model", "1", {name: hashlib.sha256(name.encode()).hexdigest() for name in names})
    monkeypatch.setattr(hub, "_download", lambda _, name: tmp_path / name)
    assert hub.fetch(source) == tmp_path
    (tmp_path / changed).write_text("other")
    with pytest.raises(ValueError, match=f"{changed} of some/model has changed"):
        hub.fetch(source)
