"""Load OpenAI's GPT-2 weights into this model. Every tensor of the file has to be accounted for, and no other may be needed.

GPT-2 was published with weight matrices for x W, stored as (inputs, outputs). nn.Linear calculates x W^T and stores (outputs, inputs), so
every matrix of a linear layer is transposed. Embeddings, biases and LayerNorm stay as they are. The output layer is the token embedding.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch

from .config import GPTConfig
from .model import GPT

TOP = {"wte.weight": "token_embedding.weight", "wpe.weight": "position_embedding.weight", "ln_f.weight": "final_norm.weight", "ln_f.bias": "final_norm.bias"}
BLOCK = {"ln_1": "norm1", "attn.c_attn": "attention.qkv", "attn.c_proj": "attention.output", "ln_2": "norm2", "mlp.c_fc": "mlp.linear1", "mlp.c_proj": "mlp.linear2"}
# Settings of Transformers that would change the calculation, with the only value that this model follows
FIXED = {
    "model_type": "gpt2", "activation_function": "gelu_new", "scale_attn_weights": True, "scale_attn_by_inverse_layer_idx": False,
    "reorder_and_upcast_attn": False, "add_cross_attention": False, "tie_word_embeddings": True,
}


def read_config(path: str | Path) -> GPTConfig:
    found = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, needed in FIXED.items():
        if found.get(name, needed) != needed:
            raise ValueError(f"{name} is {found[name]!r}, and this model only follows {needed!r}")
    dropout = {found.get(name, 0.1) for name in ("embd_pdrop", "attn_pdrop", "resid_pdrop")}
    if len(dropout) != 1:
        raise ValueError(f"this model has one dropout for all places, found {sorted(dropout)}")
    return GPTConfig(
        vocab_size=found["vocab_size"], context=found["n_positions"], width=found["n_embd"], depth=found["n_layer"], heads=found["n_head"],
        mlp_width=found.get("n_inner") or 4 * found["n_embd"], dropout=dropout.pop(), layer_norm_eps=found["layer_norm_epsilon"], initializer_range=found["initializer_range"])


def names(config: GPTConfig) -> dict[str, tuple[str, bool]]:
    """{name in the file: (name in this model, transposed)}"""
    found = {theirs: (ours, False) for theirs, ours in TOP.items()}
    for i in range(config.depth):
        for theirs, ours in BLOCK.items():
            found[f"h.{i}.{theirs}.weight"] = (f"blocks.{i}.{ours}.weight", not theirs.startswith("ln"))
            found[f"h.{i}.{theirs}.bias"] = (f"blocks.{i}.{ours}.bias", False)
    return found


def convert(tensors: Mapping[str, torch.Tensor], config: GPTConfig) -> dict[str, torch.Tensor]:
    """The tensors of a GPT-2 file under the names, and in the layout, of this model."""
    left, wanted = dict(tensors), names(config)
    for i in range(config.depth):  # the file stores the causal mask of every layer; it is no weight
        mask = left.pop(f"h.{i}.attn.bias", None)
        if mask is not None and not torch.equal(mask.bool().view(mask.shape[-2:]), torch.ones(config.context, config.context, dtype=torch.bool, device=mask.device).tril()):
            raise ValueError(f"h.{i}.attn.bias is not a causal mask")
    head = left.pop("lm_head.weight", None)
    if head is not None and "wte.weight" in left and not torch.equal(head, left["wte.weight"]):
        raise ValueError("the output layer of this checkpoint is not tied to the token embedding")
    if missing := sorted(wanted.keys() - left.keys()):
        raise ValueError(f"missing: {', '.join(missing)}")
    if unknown := sorted(left.keys() - wanted.keys()):
        raise ValueError(f"unknown: {', '.join(unknown)}")
    with torch.device("meta"):
        shapes = {name: tuple(p.shape) for name, p in GPT(config).named_parameters()}
    found = {}
    for theirs, (ours, transposed) in wanted.items():
        tensor = left[theirs].T if transposed else left[theirs]
        if tuple(tensor.shape) != shapes[ours]:
            raise ValueError(f"{theirs} has the shape {tuple(left[theirs].shape)}, which does not fit to {ours} {shapes[ours]}")
        found[ours] = tensor
    return found


def load_gpt2(folder: str | Path, *, dtype: torch.dtype = torch.float32, device: torch.device | str = "cpu") -> GPT:
    """The model in evaluation mode, from a folder with ``config.json`` and ``model.safetensors``. A pickle file is never read."""
    from safetensors import safe_open

    config = read_config(Path(folder) / "config.json")
    with torch.device("meta"):  # no memory for random weights that are replaced at once
        model = GPT(config)
    with safe_open(Path(folder) / "model.safetensors", framework="pt") as f:
        weights = convert({name: f.get_tensor(name) for name in f.keys()}, config)
        # A copy of its own for every tensor, in plain row order, and not a view into the file
        model.load_state_dict({name: torch.empty(t.shape, dtype=dtype, device=device).copy_(t) for name, t in weights.items()}, strict=True, assign=True)
    return model.eval()
