"""Two unexpected values of the main measurement on the CPU, and where they come from. Measured afterwards, and not part of the plan.

    python -m benchmarks.explain --out artifacts/my-mac

1. Why does a batch of 2 take as long as a batch of 4? The time of all matrix products of one step, with 1 to 8 rows.
2. Why does the dynamic cache become so much slower for large batches? The page faults of every step: how often macOS has to give
   new memory to the process. Needs the checkpoint, macOS, and about half a minute.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import resource
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from gpt_inference import hub, machine
from gpt_inference.checkpoint import load_gpt2
from gpt_inference.config import GPTConfig
from gpt_inference.generate import next_logits
from gpt_inference.model import GPT

from . import plan

ROWS, WARMUP, SAMPLES = (1, 2, 3, 4, 8), 5, 60
FAULT_CELLS, STEPS = ((1, 960), (4, 512), (4, 960)), 40


@torch.inference_mode()
def matrix_products(model: GPT, rows: int) -> dict[str, list[float]]:
    """Milliseconds for one step, by kind of matrix. All weights of the model are used one after the other, as in a real step: a
    single matrix that is repeated would stay in the processor's cache."""
    x, wide, found = torch.randn(rows, 1, model.config.width), torch.randn(rows, 1, model.config.mlp_width), {}
    kinds = {"attention input": [(b.attention.qkv, x) for b in model.blocks], "attention output": [(b.attention.output, x) for b in model.blocks],
             "MLP, first layer": [(b.mlp.linear1, x) for b in model.blocks], "MLP, second layer": [(b.mlp.linear2, wide) for b in model.blocks]}
    for sample in range(WARMUP + SAMPLES):
        spent = dict.fromkeys((*kinds, "output layer"), 0.0)
        for layer in range(model.config.depth):
            for name, products in kinds.items():
                part, y = products[layer]
                start = time.perf_counter()
                F.linear(y, part.weight, part.bias)
                spent[name] += time.perf_counter() - start
        start = time.perf_counter()
        F.linear(x, model.token_embedding.weight)
        spent["output layer"] = time.perf_counter() - start
        if sample >= WARMUP:
            for name, seconds in spent.items():
                found.setdefault(name, []).append(round(1000 * seconds, 4))
    return found


def pages(config: GPTConfig, batch: int, tokens: int, page_bytes: int | None = None) -> int:
    """Memory pages for the keys, or the values, of one layer in float32. For published values, give the page size of that machine."""
    return math.ceil(4 * batch * config.heads * tokens * config.head_size / (page_bytes or resource.getpagesize()))


@torch.inference_mode()
def page_faults(model: GPT, method: str, batch: int, prompt: int) -> list[dict]:
    """One entry per step. ``fits``: the block that the step before left behind has enough pages for the new, longer tensor."""
    sequence, steps = plan.sequence(batch, prompt + STEPS + 1, model.config.vocab_size), []
    cache = plan.new_cache(method, model, batch, prompt + STEPS + 1)
    next_logits(model, sequence[:, :prompt], cache)
    for tokens in range(prompt + 1, prompt + STEPS + 1):
        before, start = resource.getrusage(resource.RUSAGE_SELF).ru_minflt, time.perf_counter()
        next_logits(model, sequence[:, :tokens], cache).argmax(-1).tolist()
        spent = 1000 * (time.perf_counter() - start)
        steps.append({"tokens": tokens, "ms": round(spent, 3), "faults": resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before,
                      "pages": pages(model.config, batch, tokens), "fits": pages(model.config, batch, tokens - 1) == pages(model.config, batch, tokens)})
    return steps[4:]  # the first steps find many blocks that the prompt has left behind; for 4 x 512 this lasts longer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(plan.THREADS)
    torch.manual_seed(0)
    model = load_gpt2(hub.fetch())
    gc.disable()
    products = {str(rows): matrix_products(model, rows) for rows in ROWS}
    faults = {f"{b} x {p}": {method: page_faults(model, method, b, p) for method in ("dynamic", "static")} for b, p in FAULT_CELLS}
    args.out.mkdir(parents=True, exist_ok=True)
    record = {"commit": machine.commit(), "environment": machine.environment(), "threads": torch.get_num_threads(), "page_bytes": resource.getpagesize(),
              "matrix_products_ms": products, "page_faults": faults}
    (args.out / "explain.json").write_text(json.dumps(record) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
