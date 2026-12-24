"""Time of prefill and of every single token for all methods, as described in docs/protocol.md.

    python -m benchmarks.latency --out artifacts/my-mac

Needs the checkpoint (python -m gpt_inference.hub), mains power, and a Mac that does nothing else. Each measurement is
written to the file at once, and rejected ones stay there. After an interruption the same command continues with what is missing.
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from gpt_inference import hub, machine
from gpt_inference.checkpoint import load_gpt2
from gpt_inference.generate import next_logits
from gpt_inference.model import GPT

from . import plan
from .conditions import Conditions, cpu_times, no_rule_for, problems, read_conditions, share

ROOT = Path(__file__).resolve().parents[1]
WARMUP_TOKENS, REST_SECONDS, ATTEMPTS = 4, 20, 4


@torch.inference_mode()
def measure(model: GPT, sequence: torch.Tensor, prompt: int, method: str) -> dict:
    """Milliseconds for one text. Each step ends when the chosen token has arrived in Python, so all work of the device is included.

    ``setup``: reserve the cache. ``prefill``: the prompt, up to the first new token. ``decode``: every further token.
    The chosen tokens are not used. The next token of ``sequence`` follows instead, so that all methods do the same work.
    """
    device, batch, total = sequence.device.type, *sequence.shape
    plan.wait_for(device)
    start = time.perf_counter()
    cache = plan.new_cache(method, model, batch, total)
    plan.wait_for(device)
    setup, steps = time.perf_counter() - start, []
    for end in range(prompt, total):
        start = time.perf_counter()
        next_logits(model, sequence[:, :end], cache).argmax(-1).tolist()
        steps.append(1000 * (time.perf_counter() - start))
    return {"setup_ms": round(1000 * setup, 4), "prefill_ms": round(steps[0], 4), "decode_ms": [round(t, 4) for t in steps[1:]]}


def wait_until_ready(name: str, *, repeat: bool = False) -> Conditions:
    """Waits for the thermal state "nominal", as long as it takes, and returns the conditions at that moment.

    A measurement starts only on mains power. A repeated one without mains power is rejected afterwards.
    """
    told = False
    while True:
        now = read_conditions(1.0)  # nothing was measured yet
        if stop := no_rule_for(now):
            raise SystemExit(stop)
        if not now.mains and not repeat:
            raise SystemExit(f"stopped before {name}: the Mac is not on mains power")
        if now.thermal == 0:
            return now
        if not told:
            print(f"{name}: waiting until the Mac is cool", file=sys.stderr, flush=True)
            told = True
        time.sleep(REST_SECONDS)


def block(device: str, group: str, number: int, position: int, method: str, cells: list[tuple[int, int]], folder: Path, check: bool) -> None:
    """All cells of one group with one method, in this process. Prints one line per measurement."""
    torch.set_num_threads(plan.THREADS)
    model = load_gpt2(folder, device=device)
    vocabulary = model.config.vocab_size
    gc.disable()
    for batch, prompt in cells:
        sequence = plan.sequence(batch, prompt + plan.NEW_TOKENS, vocabulary).to(device)
        for attempt in range(1, ATTEMPTS + 1):
            before = wait_until_ready(f"{method}, {batch} x {prompt}", repeat=attempt > 1) if check else None
            measure(model, sequence[:, : prompt + WARMUP_TOKENS], prompt, method)  # not recorded
            spent = cpu_times()
            result = measure(model, sequence, prompt, method)
            now = read_conditions(share(tuple(b - a for a, b in zip(spent, cpu_times()))))
            stop = no_rule_for(now) if check else None
            found = [stop] if stop else problems(now, device) if check else []
            print(json.dumps({
                "device": device, "group": group, "round": number, "position": position, "method": method, "batch": batch, "prompt": prompt, "attempt": attempt,
                "threads": torch.get_num_threads(), "accepted": not found, "problems": found, "before": before and {k: v for k, v in before._asdict().items() if k != "performance_share"},
                "conditions": now._asdict(), **result}), flush=True)
            gc.collect()
            if stop:
                raise SystemExit(stop)
            if not found:
                break
            time.sleep(REST_SECONDS)
        else:
            raise SystemExit(f"stopped: {ATTEMPTS} attempts for {method} were rejected")
    gc.enable()


def start_block(device: str, group: str, number: int, position: int, method: str, cells: list[tuple[int, int]], folder: Path, check: bool, target: Path) -> tuple[int, list[dict]]:
    """``block`` in a new process: its return code and its measurements. Each one is in the file ``target`` before the next one starts."""
    command = [sys.executable, "-m", "benchmarks.latency", "--block", device, group, str(number), str(position), method, ",".join(f"{b}x{p}" for b, p in cells),
               "--folder", str(folder), *([] if check else ["--no-check"])]
    rows = []
    with target.open("a", encoding="utf-8") as f, subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as child:
        for line in child.stdout:
            f.write(line)
            f.flush()
            rows.append(json.loads(line))
    return child.returncode, rows


def planned(devices: tuple[str, ...], rows: list[dict]) -> list[tuple]:
    """Everything that is not in ``rows`` yet: round by round, and in each round device by device and group by group."""
    done = {(r["device"], r["group"], r["round"], r["method"], r["batch"], r["prompt"]) for r in rows if r["accepted"]}
    found = []
    for number in range(plan.ROUNDS):
        for device in devices:
            for group in (*plan.MAIN, plan.CAPACITY):
                for position, method in enumerate(plan.order(group, number)):
                    cells = group.cells if number % 2 == 0 else group.cells[::-1]
                    left = tuple(c for c in cells if (device, group.name, number, method, *c) not in done)
                    if left:
                        found.append((device, group.name, number, position, method, left))
    return found


def run(out: Path, folder: Path, devices: tuple[str, ...] = plan.DEVICES, *, check: bool = True, rest: float = 5) -> None:
    target, record = out / "latency.jsonl", out / "latency_environment.json"
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()] if target.exists() else []
    left = planned(devices, rows)
    if not left:
        raise FileExistsError(f"{target.name} is complete; choose another folder")
    out.mkdir(parents=True, exist_ok=True)
    facts = {"environment": machine.environment(), "devices": list(devices), "threads": plan.THREADS, "dtype": "float32", "rounds": plan.ROUNDS, "new_tokens": plan.NEW_TOKENS,
             "warmup_tokens": WARMUP_TOKENS, "conditions_checked": check, "checkpoint": {"repo": hub.GPT2.repo, "revision": hub.GPT2.revision}}
    starts = []
    if record.exists():
        earlier = json.loads(record.read_text(encoding="utf-8"))
        starts = earlier.pop("starts")
        if earlier != facts:
            raise ValueError(f"{record.name} describes another machine, other software or another plan; choose another folder")
    starts.append({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": machine.commit()})
    record.write_text(json.dumps({**facts, "starts": starts}, indent=2) + "\n", encoding="utf-8")
    for i, (device, group, number, position, method, cells) in enumerate(left):
        time.sleep(rest)
        code, new = start_block(device, group, number, position, method, cells, folder, check, target)
        accepted = sum(r["accepted"] for r in new)
        print(f"{i + 1} of {len(left)}: round {number + 1}, {device}, {group}, {method}: {accepted} accepted, {len(new) - accepted} rejected", flush=True)
        if code:
            raise SystemExit(f"{method} stopped in round {number + 1}. The same command continues.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--devices", nargs="+", default=list(plan.DEVICES), choices=("cpu", "mps", "cuda"))
    parser.add_argument("--no-check", action="store_true", help="measure without looking at power, heat and cores, for example on Linux")
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--block", nargs=6, metavar=("DEVICE", "GROUP", "ROUND", "POSITION", "METHOD", "CELLS"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.block:
        device, group, number, position, method, cells = args.block
        block(device, group, int(number), int(position), method, [tuple(map(int, c.split("x"))) for c in cells.split(",")], args.folder, not args.no_check)
    elif args.out:
        run(args.out, args.folder or hub.fetch(), tuple(args.devices), check=not args.no_check)
    else:
        parser.error("--out is needed")


if __name__ == "__main__":
    main()
