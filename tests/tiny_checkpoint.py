"""A tiny random checkpoint in the layout of OpenAI's file. No number measured with it says anything about GPT-2."""
import json

import torch

from gpt_inference.checkpoint import names
from gpt_inference.config import GPTConfig
from gpt_inference.model import GPT

LONG = GPTConfig(vocab_size=97, context=1024, width=24, depth=2, heads=4, mlp_width=96)


def write(folder, config=LONG):
    from safetensors.torch import save_file

    torch.manual_seed(0)
    ours = GPT(config).state_dict()
    save_file({theirs: (ours[name].T if transposed else ours[name]).contiguous().clone() for theirs, (name, transposed) in names(config).items()}, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps({
        "model_type": "gpt2", "activation_function": "gelu_new", "vocab_size": config.vocab_size, "n_positions": config.context, "n_embd": config.width,
        "n_layer": config.depth, "n_head": config.heads, "n_inner": config.mlp_width, "layer_norm_epsilon": config.layer_norm_eps, "initializer_range": config.initializer_range}))
    return folder
