"""Statistics of the raw samples. Rejected measurements are never used."""
from __future__ import annotations

import math
import statistics

import numpy as np

from . import plan

SMALLEST_EFFECT = 1.02  # a ratio closer to 1 is not called faster or slower


def _chosen(rows: list[dict], which: str) -> list[dict]:
    """The main experiment, or the separate question about the capacity. Both contain the static cache and are not mixed."""
    return [r for r in rows if r["accepted"] and (r["group"] == "capacity") == (which == "capacity")]


def total_ms(row: dict, tokens: int) -> float:
    """From an empty cache to the last of ``tokens`` new tokens. The first one comes from the prefill."""
    return math.fsum((row["setup_ms"], row["prefill_ms"], *row["decode_ms"][: tokens - 1]))  # the same last digit in every version of Python


def cells(rows: list[dict], which: str = "main") -> dict[tuple[str, int, int, str], dict]:
    """{(device, batch, prompt, method): values}. Medians over the rounds; the time per token is taken over all single tokens."""
    found: dict = {}
    for r in _chosen(rows, which):
        found.setdefault((r["device"], r["batch"], r["prompt"], r["method"]), []).append(r)
    result = {}
    for key, runs in found.items():
        tokens = [t for r in runs for t in r["decode_ms"]]
        low, middle, high, late = np.percentile(tokens, [25, 50, 75, 95])
        result[key] = {
            "rounds": len(runs), "samples": len(tokens), "setup_ms": statistics.median(r["setup_ms"] for r in runs), "prefill_ms": statistics.median(r["prefill_ms"] for r in runs),
            "first_token_ms": statistics.median(total_ms(r, 1) for r in runs), "token_ms": float(middle), "token_p25_ms": float(low), "token_p75_ms": float(high), "token_p95_ms": float(late),
            "total_ms": {n: statistics.median(total_ms(r, n) for r in runs) for n in plan.COUNTS},
            "tokens_per_second": statistics.median(1000 * r["batch"] * len(r["decode_ms"]) / math.fsum(r["decode_ms"]) for r in runs),
        }
    return result


def compare(rows: list[dict], slow: str, fast: str, rounds: int, which: str = "main") -> dict[tuple[str, int, int], dict]:
    """How many times faster ``fast`` is than ``slow``, judged round by round: per token, for the first token, and for the whole text of 64 tokens."""
    values: dict = {}
    for r in _chosen(rows, which):
        values[r["device"], r["batch"], r["prompt"], r["method"], r["round"]] = {
            "token": statistics.median(r["decode_ms"]), "first_token": total_ms(r, 1), "total": total_ms(r, plan.NEW_TOKENS)}
    found = {}
    for cell in dict.fromkeys(k[:3] for k in values):
        for method in (slow, fast):
            if {k[4] for k in values if k[:4] == (*cell, method)} != set(range(rounds)):
                raise ValueError(f"{method} was not measured in all {rounds} rounds for {cell}")
        found[cell] = {}
        for name in ("token", "first_token", "total"):
            ratios = [values[(*cell, slow, r)][name] / values[(*cell, fast, r)][name] for r in range(rounds)]
            verdict = "faster" if min(ratios) > SMALLEST_EFFECT else "slower" if max(ratios) < 1 / SMALLEST_EFFECT else "no clear difference"
            found[cell][name] = {"ratio": statistics.median(ratios), "lowest": min(ratios), "highest": max(ratios), "verdict": verdict}
    return found


def memory(runs: list[dict]) -> dict[tuple[str, int, int, str], dict]:
    """Medians of the repeats, and the lowest and highest value of each."""
    found: dict = {}
    for r in runs:
        found.setdefault((r["device"], r["batch"], r["prompt"], r["method"]), []).append(r)
    result = {}
    for key, same in found.items():
        names = [n for n, v in same[0].items() if isinstance(v, (int, float)) and n not in ("repeat", "batch", "prompt", "new_tokens")]
        result[key] = {n: statistics.median(r[n] for r in same) for n in names} | {"range": {n: (min(r[n] for r in same), max(r[n] for r in same)) for n in names}, "repeats": len(same)}
    return result
