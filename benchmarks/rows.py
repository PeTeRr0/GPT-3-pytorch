"""Why a batch of 2 takes as long as a batch of 4 on the CPU: the time of one matrix product for 1 to 8 rows.

    python -m benchmarks.rows --out artifacts/my-mac

A decoding step with a cache multiplies one row per sequence with every weight matrix. Takes a few seconds and needs no checkpoint.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from gpt_inference import machine
from gpt_inference.config import GPT2_SMALL

from . import plan

ROWS, WARMUP, SAMPLES = (1, 2, 3, 4, 8), 30, 300
MATRICES = {"attention input": (GPT2_SMALL.width, 3 * GPT2_SMALL.width), "attention output": (GPT2_SMALL.width, GPT2_SMALL.width),
            "MLP, first layer": (GPT2_SMALL.width, GPT2_SMALL.mlp_width), "MLP, second layer": (GPT2_SMALL.mlp_width, GPT2_SMALL.width)}


@torch.inference_mode()
def microseconds(inputs: int, outputs: int, rows: int) -> list[float]:
    weight, bias, x = torch.randn(outputs, inputs), torch.randn(outputs), torch.randn(rows, 1, inputs)
    times = []
    for i in range(WARMUP + SAMPLES):
        start = time.perf_counter()
        F.linear(x, weight, bias)
        if i >= WARMUP:
            times.append(round(1e6 * (time.perf_counter() - start), 2))
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(plan.THREADS)
    torch.manual_seed(0)
    found = {name: {str(rows): microseconds(*shape, rows) for rows in ROWS} for name, shape in MATRICES.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rows.json").write_text(json.dumps({"commit": machine.commit(), "environment": machine.environment(), "threads": torch.get_num_threads(), "microseconds": found}) + "\n", encoding="utf-8")
    for name, r in found.items():
        print(f"{name:18}", {rows: round(statistics.median(t)) for rows, t in r.items()})


if __name__ == "__main__":
    main()
