"""Memory of all methods, each in processes of their own, as described in docs/protocol.md and docs/protocol_addition.md.

    python -m benchmarks.memory --out artifacts/my-mac

Needs the checkpoint and macOS. Other programs hardly change these numbers, so the Mac may be used meanwhile.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gpt_inference import hub, machine
from gpt_inference.checkpoint import load_gpt2
from gpt_inference.generate import next_logits

from . import plan
from .conditions import bytes_in_use, footprint_mb, reset_peak

ROOT = Path(__file__).resolve().parents[1]


class Highest(TorchDispatchMode):
    """Reads a counter of memory in use after every operation, because neither counter knows its own peak: PyTorch's for the Apple GPU,
    and that of the memory allocator for the CPU. Memory that one operation takes and returns inside itself is not seen."""

    def __init__(self, counter):
        super().__init__()
        self.counter, self.peak = counter, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.peak = max(self.peak, self.counter())
        return out


@torch.inference_mode()
def worker(device: str, method: str, batch: int, prompt: int, folder: Path) -> None:
    """Writes one text of ``prompt`` + 64 tokens in this process and prints one line with every kind of memory.

    The highest values are kept apart for the prefill and for the 63 steps after it: only the second one belongs to the full cache.
    """
    torch.set_num_threads(plan.THREADS)
    model, gpu = load_gpt2(folder, device=device), device == "mps"
    found = {"device": device, "method": method, "batch": batch, "prompt": prompt, "new_tokens": plan.NEW_TOKENS, "threads": torch.get_num_threads(),
             "weights_bytes": sum(p.nbytes for p in model.parameters())}

    def text(total: int, start: int, after_prefill=lambda: None):
        sequence = plan.sequence(batch, total, model.config.vocab_size).to(device)
        cache = plan.new_cache(method, model, batch, total)
        for end in range(start, total):
            next_logits(model, sequence[:, :end], cache).argmax(-1).tolist()
            if end == start:
                after_prefill()
        return cache

    counter = torch.mps.current_allocated_memory if gpu else bytes_in_use
    with Highest(counter):  # buffers and modules that the libraries, and the counting itself, take once and keep
        text(prompt + 4, prompt)
    gc.collect()
    if gpu:
        torch.mps.empty_cache()
    highest = Highest(counter)
    found |= {"before_bytes": counter(), "footprint_before_mb": round(footprint_mb()["now"], 1)}

    def read(phase: str) -> None:
        found[f"footprint_{phase}_peak_mb"] = round(footprint_mb()["peak"], 1)
        reset_peak()
        found[f"{phase}_peak_bytes"], highest.peak = highest.peak, 0

    reset_peak()
    with highest:
        cache = text(prompt + plan.NEW_TOKENS, prompt, lambda: read("prefill"))
    read("decode")
    found["after_bytes"] = counter()
    if gpu:
        found["gpu_driver_bytes"] = torch.mps.driver_allocated_memory()
    print(json.dumps({**found, "cache_used_bytes": cache.used_bytes if cache else 0, "cache_allocated_bytes": cache.allocated_bytes if cache else 0}), flush=True)


def start_worker(device: str, method: str, batch: int, prompt: int, folder: Path) -> dict:
    """``worker`` in a new process. macOS normally keeps large freed blocks and charges them to the process, which would hide what
    a method really needs. MallocLargeCache=0 stops that. It is used only here and never for the measurement of time."""
    command = [sys.executable, "-m", "benchmarks.memory", "--worker", device, method, str(batch), str(prompt), "--folder", str(folder)]
    done = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True, env={**os.environ, "MallocLargeCache": "0"})
    return json.loads(done.stdout)


def planned(devices: tuple[str, ...]) -> list[tuple[int, str, str, int, int]]:
    cells = [(m, *c) for c in plan.MEMORY_CELLS for m in plan.MAIN[0].methods] + [("static-full", *c) for c in plan.CAPACITY.cells] + [("static", *plan.CAPACITY.cells[0])]
    return [(repeat, device, *cell) for repeat in range(plan.REPEATS) for device in devices for cell in cells]


def run(out: Path, folder: Path, devices: tuple[str, ...]) -> None:
    target = out / "memory.json"
    if target.exists():
        raise FileExistsError(f"{target} exists; choose another folder")
    out.mkdir(parents=True, exist_ok=True)
    start, runs = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": machine.commit()}, []
    for repeat, device, method, batch, prompt in planned(devices):
        runs.append({"repeat": repeat, **start_worker(device, method, batch, prompt, folder)})
        r = runs[-1]
        print(f"repeat {repeat + 1}, {device}, {batch} x {prompt}, {method}: process {r['footprint_before_mb']:.0f} MB, prefill {r['footprint_prefill_peak_mb']:.0f}, decode {r['footprint_decode_peak_mb']:.0f}; "
              f"in use +{(r['prefill_peak_bytes'] - r['before_bytes']) / 2**20:.0f}, +{(r['decode_peak_bytes'] - r['before_bytes']) / 2**20:.0f}, cache {r['cache_allocated_bytes'] / 2**20:.0f}", flush=True)
    target.write_text(json.dumps({**start, "environment": machine.environment(), "variables": {"MallocLargeCache": "0"}, "checkpoint": {"repo": hub.GPT2.repo, "revision": hub.GPT2.revision},
                                  "runs": runs}, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--devices", nargs="+", default=list(plan.DEVICES), choices=plan.DEVICES)
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", nargs=4, metavar=("DEVICE", "METHOD", "BATCH", "PROMPT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        device, method, batch, prompt = args.worker
        worker(device, method, int(batch), int(prompt), args.folder)
    elif args.out:
        run(args.out, args.folder or hub.fetch(), tuple(args.devices))
    else:
        parser.error("--out is needed")


if __name__ == "__main__":
    main()
