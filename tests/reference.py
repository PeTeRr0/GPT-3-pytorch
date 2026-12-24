"""Hugging Face's GPT-2 as an independent reference: the same weights, compared at every stage."""
import pytest
import torch
from torch import nn

from gpt_inference.checkpoint import convert
from gpt_inference.config import GPTConfig
from gpt_inference.model import GPT, next_token_loss


def hugging_face(config: GPTConfig):
    """A small random GPT-2 of Transformers, with its plain written-out attention."""
    transformers = pytest.importorskip("transformers", reason='needs the "reference" extra')
    settings = transformers.GPT2Config(
        vocab_size=config.vocab_size, n_positions=config.context, n_embd=config.width, n_layer=config.depth, n_head=config.heads, n_inner=config.mlp_width,
        layer_norm_epsilon=config.layer_norm_eps, attn_implementation="eager", bos_token_id=None, eos_token_id=None)
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(settings).eval()
    with torch.no_grad():
        for p in model.parameters():  # any values that training could reach, also in LayerNorm and biases
            p.add_(0.1 * torch.randn_like(p))
    return model


def file_layout(model) -> dict[str, torch.Tensor]:
    """The names in OpenAI's checkpoint have no prefix."""
    return {name.removeprefix("transformer."): tensor.detach() for name, tensor in model.state_dict().items()}


def same_weights(reference, config: GPTConfig) -> GPT:
    first = next(reference.parameters())
    model = GPT(config).to(first.device, first.dtype).eval()
    model.load_state_dict(convert(file_layout(reference), config), strict=True)
    return model


def _watch(parts: dict[str, nn.Module], run) -> dict[str, torch.Tensor]:
    found, handles = {}, []
    for name, part in parts.items():
        handles.append(part.register_forward_hook(lambda _, __, out, name=name: found.update({name: out[0] if isinstance(out, tuple) else out})))
    try:
        found["logits"] = run()
    finally:
        for h in handles:
            h.remove()
    return found


def stages(model: GPT, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    parts = {"token embedding": model.token_embedding, "position embedding": model.position_embedding, "final state": model.final_norm}
    for i, block in enumerate(model.blocks):
        parts |= {f"attention {i}": block.attention, f"block {i}": block}
    found = _watch(parts, lambda: model(tokens))
    found["position embedding"] = found["position embedding"][None]
    return found | {"loss": next_token_loss(found["logits"], tokens)[None]}


def reference_stages(model, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    """The loss is Transformers' own in float32. Its function turns every input into float32, so for float64 the
    formula is written out here, on the logits of Transformers."""
    inner = model.transformer
    parts = {"token embedding": inner.wte, "position embedding": inner.wpe, "final state": inner.ln_f}
    for i, block in enumerate(inner.h):
        parts |= {f"attention {i}": block.attn, f"block {i}": block}
    kept = {}
    found = _watch(parts, lambda: kept.setdefault("output", model(tokens, labels=tokens, use_cache=False)).logits)
    loss = kept["output"].loss
    if found["logits"].dtype == torch.float64:
        chances = found["logits"][:, :-1] - torch.logsumexp(found["logits"][:, :-1], -1, keepdim=True)
        loss = -chances.gather(-1, tokens[:, 1:, None]).mean()
    return found | {"loss": loss[None]}
