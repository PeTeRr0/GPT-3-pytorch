"""Compare this model with Hugging Face's GPT-2 on the public checkpoint, and the three ways to generate with each other.

    python -m tools.verify_checkpoint --out artifacts/parity.json

Needs the "checkpoint", "reference" and "test" extras, the checkpoint (550 MB), and about 3 GB of free memory. The limits are in
src/gpt_inference/numerics.py and were fixed before the first comparison. A missed limit is recorded and not hidden.
As a yardstick, both models are also compared with Hugging Face's calculation in float64.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import torch

from gpt_inference import hub, machine
from gpt_inference.cache import Cache
from gpt_inference.checkpoint import load_gpt2
from gpt_inference.generate import METHODS, generate, make_cache
from gpt_inference.numerics import OUTPUT, relative_error, token_agreement
from gpt_inference.text import Text
from tests.reference import reference_stages, stages

TEXT = Path(__file__).with_name("text.txt")  # more than 1,024 tokens of ordinary English, written for this project
KINDS = (("cpu", torch.float64), ("cpu", torch.float32), ("mps", torch.float32))
# (batch, tokens, how the sequence is fed to a cache): one prompt and single tokens, several tokens at once, and the whole context
CASES = {
    "1 x 1,024, prompt 960, then single tokens": (1, 1024, [960] + [1] * 64), "4 x 192, prompt 128, then single tokens": (4, 192, [128] + [1] * 64),
    "2 x 300, pieces of different size": (2, 300, [1, 7, 120, 1, 1, 64, 106]), "1 x 64, only single tokens": (1, 64, [1] * 64),
}
PROMPTS = (
    "The memory of a computer is", "A wafer is a thin slice of", "In the year 2050, people will", "The most important thing about writing software is",
    "Once upon a time, there was a small", "The difference between a cache and main memory is that",
)


def sequences(batch: int, tokens: int) -> torch.Tensor:
    """Row 0 is ordinary text. The other rows are random tokens, which the model finds much harder to predict."""
    text = Text(hub.fetch() / "tokenizer.json").encode(TEXT.read_text(encoding="utf-8"))
    rows = torch.randint(0, 50257, (batch, tokens), generator=torch.Generator().manual_seed(batch))
    rows[0] = text[0, :tokens]
    return rows


def hugging_face(folder: Path, device: str, dtype: torch.dtype):
    from transformers import GPT2LMHeadModel

    return GPT2LMHeadModel.from_pretrained(folder, dtype=dtype, attn_implementation="eager").to(device).eval()


@torch.inference_mode()
def exact_stages(tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    """Hugging Face's model in float64. Its rounding is 2**29 times finer, so next to float32 it counts as exact."""
    return reference_stages(hugging_face(hub.fetch(), "cpu", torch.float64), tokens)


@torch.inference_mode()
def against_hugging_face(model, reference, tokens: torch.Tensor, exact: dict[str, torch.Tensor] | None = None) -> dict:
    expected, found = reference_stages(reference, tokens), stages(model, tokens)
    limit = OUTPUT[found["logits"].dtype]
    errors = {name: relative_error(found[name], expected[name], logits=name == "logits") for name in expected}
    result = {} if exact is None else {f"{who}_against_float64": {n: relative_error(values[n], exact[n], logits=n == "logits") for n in exact}
                                       for who, values in (("this_model", found), ("hugging_face", expected))}
    return {**result, "limit": limit, "relative_error": errors, "missed": sorted(n for n, e in errors.items() if not e < limit),
            "largest_value": {n: expected[n].abs().max().item() for n in expected}, "tokens": token_agreement(found["logits"], expected["logits"], limit)}


@torch.inference_mode()
def in_pieces(model, tokens: torch.Tensor, cache: Cache, pieces: list[int]) -> torch.Tensor:
    found, start = [], 0
    for size in pieces:
        found.append(model(tokens[:, start : start + size], cache).cpu())
        start += size
    assert start == tokens.shape[1] == cache.length
    return torch.cat(found, dim=1)


@torch.inference_mode()
def between_methods(model, batch: int, tokens: int, pieces: list[int], exact: torch.Tensor | None = None) -> dict:
    """``exact``: the logits in float64, to see whether a cache adds an error of its own. That is judged only behind the first
    piece, because all methods calculate the first piece in the same way."""
    weights = model.token_embedding.weight
    sequence = sequences(batch, tokens).to(weights.device)
    whole, limit, found = model(sequence).cpu(), OUTPUT[weights.dtype], {}
    for method in ("dynamic", "static"):
        cache = make_cache(method, model.config, batch, tokens, dtype=weights.dtype, device=weights.device)
        logits = in_pieces(model, sequence, cache, pieces)
        found[method] = {"relative_error": relative_error(logits, whole, logits=True), "tokens": token_agreement(logits, whole, limit)}
        if method == "static":
            assert cache.used_bytes == cache.allocated_bytes
        found[method]["cache_bytes"] = cache.used_bytes
        found[method]["missed"] = not found[method]["relative_error"] < limit
        if exact is not None:
            found[method]["error_against_float64"] = relative_error(logits[:, pieces[0] :], exact[:, pieces[0] :], logits=True)
    if exact is not None:
        found["whole_sequence_against_float64"] = relative_error(whole[:, pieces[0] :], exact[:, pieces[0] :], logits=True)
    return {"limit": limit, **found}


def first_difference(found: torch.Tensor, expected: torch.Tensor) -> int | None:
    different = (found != expected).nonzero()
    return int(different[0]) if len(different) else None


@torch.inference_mode()
def written_text(model, reference, text: Text, new_tokens: int = 64) -> list[dict]:
    """Greedy text of every method and of Hugging Face. If one differs, only its first different token is judged: is it a close call?
    After that token the texts go separate ways."""
    rows, limit = [], OUTPUT[model.token_embedding.weight.dtype]
    for prompt in PROMPTS:
        tokens = text.encode(prompt).to(model.token_embedding.weight.device)
        start = tokens.shape[1]
        expected = reference.generate(tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False, pad_token_id=50256)[0, start:]
        found = {m: generate(model, tokens, new_tokens, method=m)[0, start:] for m in METHODS}
        logits = model(torch.cat((tokens[0], expected))[None])[0, start - 1 : -1].cpu().double()
        logits -= logits.mean(-1, keepdim=True)
        best, allowed = logits.topk(2, dim=-1).values, math.sqrt(2) * limit * logits.norm(dim=-1)
        margin = best[:, 0] - best[:, 1]
        first = {m: first_difference(t, expected) for m, t in found.items()}
        rows.append({
            "prompt": prompt, "text": text.decode(expected), "new_tokens": new_tokens, "first_different_token": first,
            "errors": sum(i is not None and bool(margin[i] > allowed[i]) for i in first.values()),
            "smallest_margin": margin.min().item(), "at_new_token": int(margin.argmin()) + 1, "close_calls": int((margin <= allowed).sum())})
    return rows


def verify(device: str, dtype: torch.dtype, exact: dict[str, torch.Tensor] | None) -> dict:
    folder = hub.fetch()
    model, reference = load_gpt2(folder, dtype=dtype, device=device), hugging_face(folder, device, dtype)
    result = {
        "against_hugging_face": {f"{b} x {t:,}": against_hugging_face(model, reference, sequences(b, t).to(device), exact if t == 1024 and dtype == torch.float32 else None) for b, t in ((1, 1024), (2, 256))},
        "cache_against_whole_sequence": {name: between_methods(model, *case, exact["logits"] if case[:2] == (1, 1024) and dtype == torch.float32 else None) for name, case in CASES.items()},
        "greedy_text": written_text(model, reference, Text(folder / "tokenizer.json")),
    }
    del model, reference
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results, exact = {}, exact_stages(sequences(1, 1024))
    for device, dtype in KINDS:
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        name = f"{device}, {str(dtype).removeprefix('torch.')}"
        results[name] = found = verify(device, dtype, exact)
        for case, r in found["against_hugging_face"].items():
            print(f"{name:14} against Hugging Face, {case}: {max(r['relative_error'].values()):.1e} (limit {r['limit']:.0e}), missed {r['missed']}, {r['tokens']}")
            if "this_model_against_float64" in r:
                print(f"{name:14} largest error against float64: this model {max(r['this_model_against_float64'].values()):.1e}, Hugging Face {max(r['hugging_face_against_float64'].values()):.1e}")
        for case, r in found["cache_against_whole_sequence"].items():
            for m in ("dynamic", "static"):
                print(f"{name:14} {m:8}{case}: {r[m]['relative_error']:.1e}, missed {r[m]['missed']}, {r[m]['tokens']}")
            if "whole_sequence_against_float64" in r:
                print(f"{name:14} against float64, behind the prompt: whole sequence {r['whole_sequence_against_float64']:.1e}, " + ", ".join(f"{m} {r[m]['error_against_float64']:.1e}" for m in ("dynamic", "static")))
        print(f"{name:14} greedy text, first different token: {[r['first_different_token'] for r in found['greedy_text']]}, smallest margin {min(r['smallest_margin'] for r in found['greedy_text']):.1e}", flush=True)
    record = {"commit": machine.commit(), "environment": machine.environment(), "checkpoint": {"repo": hub.GPT2.repo, "revision": hub.GPT2.revision, "sha256": hub.GPT2.files},
              "text_sha256": hashlib.sha256(TEXT.read_bytes()).hexdigest(), "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
