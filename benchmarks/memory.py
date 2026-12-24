"""Memory of all methods, each in processes of their own, as described in docs/protocol.md.

    python -m benchmarks.memory --out artifacts/my-mac

Needs the checkpoint and macOS. Other programs change the time but not these numbers, so the Mac may be used meanwhile.
"""
from __future__ import annotations

import argparse
import json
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
from .conditions import footprint_mb, reset_peak

ROOT = Path(__file__).resolve().parents[1]
MB = 2**20


class HighestTensorMemory(TorchDispatchMode):
    """Reads PyTorch's counter of the Apple GPU after every operation. The counter knows no peak of its own."""

    peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.peak = max(self.peak, torch.mps.current_allocated_memory())
        return out


@torch.inference_mode()
def worker(device: str, method: str, batch: int, prompt: int, folder: Path) -> None:
    """Writes one text of ``prompt`` + 64 tokens in this process and prints one line with every kind of memory."""
    torch.set_num_threads(plan.THREADS)
    model = load_gpt2(folder, device=device)
    weights = sum(p.nbytes for p in model.parameters())

    def text(total: int, start: int):
        sequence = plan.sequence(batch, total, model.config.vocab_size).to(device)
        cache = plan.new_cache(method, model, batch, total)
        for end in range(start, total):
            next_logits(model, sequence[:, :end], cache).argmax(-1).tolist()
        return cache

    text(12, 8)  # memory that every library takes once, at its first use
    if device == "mps":
        torch.mps.empty_cache()
    before = footprint_mb()["now"]
    reset_peak()
    found = {"device": device, "method": method, "batch": batch, "prompt": prompt, "new_tokens": plan.NEW_TOKENS, "weights_bytes": weights}
    if device == "mps":
        start = torch.mps.current_allocated_memory()
        with HighestTensorMemory() as highest:
            cache = text(prompt + plan.NEW_TOKENS, prompt)
        found |= {"gpu_before_bytes": start, "gpu_peak_bytes": highest.peak, "gpu_after_bytes": torch.mps.current_allocated_memory(), "gpu_driver_bytes": torch.mps.driver_allocated_memory()}
    else:
        cache = text(prompt + plan.NEW_TOKENS, prompt)
    after = footprint_mb()
    print(json.dumps({**found, "cache_used_bytes": cache.used_bytes if cache else 0, "cache_allocated_bytes": cache.allocated_bytes if cache else 0,
                      "footprint_before_mb": round(before, 1), "footprint_peak_mb": round(after["peak"], 1), "footprint_after_mb": round(after["now"], 1)}), flush=True)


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
        done = subprocess.run([sys.executable, "-m", "benchmarks.memory", "--worker", device, method, str(batch), str(prompt), "--folder", str(folder)],
                              cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
        runs.append({"repeat": repeat, **json.loads(done.stdout)})
        print(f"repeat {repeat + 1}, {device}, {batch} x {prompt}, {method}: peak {runs[-1]['footprint_peak_mb']:.0f} MB", flush=True)
    target.write_text(json.dumps({**start, "environment": machine.environment(), "threads": plan.THREADS, "checkpoint": {"repo": hub.GPT2.repo, "revision": hub.GPT2.revision},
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
