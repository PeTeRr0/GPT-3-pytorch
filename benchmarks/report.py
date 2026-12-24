"""Tables and figures from the raw results. Nothing here contains a measured number.

    python -m benchmarks.report              # rewrites the figures and the tables in the documentation
    python -m benchmarks.report --check      # fails if a table does not match the raw results
    python -m benchmarks.report --results artifacts/my-mac    # own results: writes tables.md and figures there
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

from gpt_inference.cache import kv_bytes
from gpt_inference.config import GPT2_SMALL

from . import plan, stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
PAGES = ("README.md", "docs/results/README.md")
FILES = {"latency": "latency.jsonl", "latency_environment": "latency_environment.json", "memory": "memory.json", "parity": "parity.json", "explain": "explain.json"}
METHODS, DEVICES = plan.MAIN[0].methods, {"cpu": "CPU", "mps": "Apple GPU"}
LABELS = plan.LABELS
CELLS = [c for g in plan.MAIN for c in g.cells]
PAIRS = (("none", "dynamic"), ("none", "static"), ("dynamic", "static"))
# Checked for colour-blind readers in all pairs. Markers and labels carry the same information.
COLOURS = {"none": "#257de0", "dynamic": "#f47230", "static": "#8e2f8f"}
MARKERS = {"none": "o", "dynamic": "s", "static": "D"}
PARTS = {"cache": "#0a8f6b", "temporary": "#c77f00"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MB = 2**20


# --- Raw results ----------------------------------------------------------------------------


def load(results: Path = RESULTS) -> dict:
    """All raw results. What an own folder does not contain is taken from the published ones and named under "published"."""
    data = {"published": [name for name in FILES.values() if not (results / name).exists()]}
    for key, name in FILES.items():
        text = ((RESULTS if name in data["published"] else results) / name).read_text(encoding="utf-8")
        data[key] = [json.loads(line) for line in text.splitlines()] if name.endswith(".jsonl") else json.loads(text)
    rows, rounds = data["latency"], data["latency_environment"]["rounds"]
    data["cells"], data["capacity"] = stats.cells(rows), stats.cells(rows, "capacity")
    data["ratios"] = {pair: stats.compare(rows, *pair, rounds) for pair in PAIRS}
    data["capacity_ratio"] = stats.compare(rows, "static-full", "static", rounds, "capacity")
    data["bytes"] = stats.memory(data["memory"]["runs"])
    return data


# --- Tables ---------------------------------------------------------------------------------


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in (header, ["---"] * len(header), *rows)])


def ms(value: float) -> str:
    return f"{value:,.0f} ms" if value >= 100 else f"{value:.1f} ms"


def mb(value: float) -> str:
    return f"{value / MB:,.0f} MB" if value >= 10 * MB else f"{value / MB:.1f} MB"


def cell_name(batch: int, prompt: int) -> str:
    return f"{batch} x {prompt}"


def judged(entry: dict) -> str:
    """How many times faster the second method of a pair is, with the lowest and highest round."""
    return f"{entry['ratio']:.2f} ({entry['lowest']:.2f} to {entry['highest']:.2f}), {entry['verdict']}"


def overview_table(data: dict) -> str:
    rows = []
    for device, name in DEVICES.items():
        for batch, prompt in ((1, 32), (1, 960), (4, 960)):
            v = {m: data["cells"][device, batch, prompt, m] for m in METHODS}
            gain = data["ratios"]["none", "static"][device, batch, prompt]["token"]
            rows.append([name, str(batch), str(prompt), *(ms(v[m]["token_ms"]) for m in METHODS), f"**{gain['ratio']:.1f} times as fast**" if gain["verdict"] == "faster" else gain["verdict"],
                         mb(kv_bytes(GPT2_SMALL, batch, prompt + plan.NEW_TOKENS))])
    return table(["Device", "Batch", "Prompt tokens", *(f"{LABELS[m]}, per token" for m in METHODS), "Static cache against no cache", "Memory of the static cache"], rows)


def tokens_table(data: dict) -> str:
    rows = [[DEVICES[d], cell_name(b, p), *(f"{v['token_ms']:.2f} ({v['token_p25_ms']:.2f} to {v['token_p75_ms']:.2f}), {v['token_p95_ms']:.2f}" for v in (data["cells"][d, b, p, m] for m in METHODS))]
            for d in DEVICES for b, p in CELLS]
    return table(["Device", "Batch x prompt", *(f"{LABELS[m]}, ms: median (middle half), 95th percentile" for m in METHODS)], rows)


def first_token_table(data: dict) -> str:
    rows = [[DEVICES[d], cell_name(b, p), *(f"{data['cells'][d, b, p, m]['setup_ms']:.1f} + {data['cells'][d, b, p, m]['prefill_ms']:.1f}" for m in METHODS)] for d in DEVICES for b, p in CELLS]
    return table(["Device", "Batch x prompt", *(f"{LABELS[m]}, ms: setup + prefill" for m in METHODS)], rows)


def totals_table(data: dict) -> str:
    rows = [[DEVICES[d], cell_name(b, p), *(" / ".join(f"{data['cells'][d, b, p, m]['total_ms'][n] / 1000:.2f}" for n in plan.COUNTS) for m in METHODS)] for d in DEVICES for b, p in CELLS]
    return table(["Device", "Batch x prompt", *(f"{LABELS[m]}, seconds for {', '.join(map(str, plan.COUNTS[:-1]))} and {plan.COUNTS[-1]} new tokens" for m in METHODS)], rows)


def throughput_table(data: dict) -> str:
    rows = [[DEVICES[d], cell_name(b, p), *(f"{data['cells'][d, b, p, m]['tokens_per_second']:.1f}" for m in METHODS)] for d in DEVICES for b, p in CELLS]
    return table(["Device", "Batch x prompt", *(f"{LABELS[m]}, tokens per second" for m in METHODS)], rows)


def _ratios(data: dict, what: str) -> str:
    rows = [[DEVICES[d], cell_name(b, p), *(judged(data["ratios"][pair][d, b, p][what]) for pair in PAIRS)] for d in DEVICES for b, p in CELLS]
    return table(["Device", "Batch x prompt", *(f"{LABELS[fast]} against {LABELS[slow].lower()}" for slow, fast in PAIRS)], rows)


def ratios_table(data: dict) -> str:
    return _ratios(data, "token")


def total_ratios_table(data: dict) -> str:
    return _ratios(data, "total")


def copies_table(data: dict) -> str:
    """Calculated from the shapes: what a cache copies or writes for one more token. Next to it the measured difference in time."""
    rows = []
    for b, p in ((1, 32), (1, 960), (4, 128), (4, 512), (4, 960)):
        copied = kv_bytes(GPT2_SMALL, b, p + plan.NEW_TOKENS // 2)
        difference = [data["cells"][d, b, p, "dynamic"]["token_ms"] - data["cells"][d, b, p, "static"]["token_ms"] for d in DEVICES]
        rows.append([cell_name(b, p), mb(copied), f"{kv_bytes(GPT2_SMALL, b, 1) / 1024:.0f} KB", *(f"{x:+.2f} ms" for x in difference)])
    return table(["Batch x prompt", "Copied per token by the dynamic cache (calculated)", "Written per token by the static cache (calculated)",
                  *(f"Dynamic minus static, {n} (measured)" for n in DEVICES.values())], rows)


def parts(data: dict, device: str, batch: int, prompt: int, method: str, phase: str) -> dict[str, float]:
    """The highest memory in use during one phase, above what the process held before: the cache, and the rest. In the prefill, a dynamic cache holds the prompt only."""
    v = data["bytes"][device, batch, prompt, method]
    cache = kv_bytes(GPT2_SMALL, batch, prompt) if (method, phase) == ("dynamic", "prefill") else v["cache_allocated_bytes"]
    return {"cache": cache, "temporary": v[f"{phase}_peak_bytes"] - v["before_bytes"] - cache}


def memory_table(data: dict) -> str:
    rows = []
    for d in DEVICES:
        for b, p in plan.MEMORY_CELLS:
            for m in METHODS:
                v, first, later = data["bytes"][d, b, p, m], parts(data, d, b, p, m, "prefill"), parts(data, d, b, p, m, "decode")
                rows.append([DEVICES[d], cell_name(b, p), LABELS[m], mb(v["cache_used_bytes"]), mb(v["cache_allocated_bytes"]),
                             f"{mb(sum(first.values()))}, {mb(first['temporary'])}", f"{mb(sum(later.values()))}, {mb(later['temporary'])}"])
    return table(["Device", "Batch x prompt", "Method", "Cache, used", "Cache, allocated", "Highest above the weights during the prompt, of it temporary", "Highest above the weights during 63 more tokens, of it temporary"], rows)


def process_table(data: dict) -> str:
    rows = []
    for b, p in plan.MEMORY_CELLS:
        for m in METHODS:
            v, shown = data["bytes"]["cpu", b, p, m], []
            for phase in ("prefill", "decode"):
                low, high = v["range"][f"footprint_{phase}_peak_mb"]
                shown.append(f"{v[f'footprint_{phase}_peak_mb']:,.0f} MB ({low:,.0f} to {high:,.0f})")
            rows.append([cell_name(b, p), LABELS[m], f"{v['footprint_before_mb']:,.0f} MB", *shown])
    return table(["Batch x prompt", "Method", "Process before the text", "Highest during the prompt (lowest to highest of three runs)", "Highest during 63 more tokens"], rows)


def cache_size_table(data: dict) -> str:
    lengths = (128, 512, 1024)
    rows = [[str(b), *(mb(kv_bytes(GPT2_SMALL, b, n)) for n in lengths), f"{kv_bytes(GPT2_SMALL, b, 1024) / data['bytes']['cpu', 1, 128, 'none']['weights_bytes']:.0%}"] for b in (1, 2, 4)]
    return table(["Batch", *(f"{n:,} tokens" for n in lengths), "1,024 tokens, compared with the weights"], rows)


def capacity_table(data: dict) -> str:
    rows = []
    for d in DEVICES:
        for b, p in plan.CAPACITY.cells:
            exact, full = data["capacity"][d, b, p, "static"], data["capacity"][d, b, p, "static-full"]
            small, large = data["bytes"][d, b, p, "static"], data["bytes"][d, b, p, "static-full"]
            ratio = data["capacity_ratio"][d, b, p]["token"]
            rows.append([DEVICES[d], cell_name(b, p), f"{mb(small['cache_allocated_bytes'])} / {mb(large['cache_allocated_bytes'])}", f"{large['cache_used_bytes'] / large['cache_allocated_bytes']:.0%}",
                         f"{exact['setup_ms']:.1f} / {full['setup_ms']:.1f} ms", f"{exact['token_ms']:.2f} / {full['token_ms']:.2f} ms", f"{ratio['ratio']:.3f}, {ratio['verdict'] if ratio['verdict'] != 'faster' else 'exact size is faster'}"])
    return table(["Device", "Batch x prompt", "Allocated: exact size / 1,024 places", "Used of 1,024 places", "Setup", "Time per token", "Time ratio"], rows)


def parity_table(data: dict) -> str:
    rows = []
    for kind, r in data["parity"]["results"].items():
        hf, methods = r["against_hugging_face"], r["cache_against_whole_sequence"]
        limit = next(iter(hf.values()))["limit"]
        worst = max((e, n) for c in hf.values() for n, e in c["relative_error"].items())
        logits = max(c["relative_error"]["logits"] for c in hf.values())
        cached = max(c[m]["relative_error"] for c in methods.values() for m in ("dynamic", "static"))
        wrong = sum(c["tokens"]["errors"] for c in hf.values()) + sum(c[m]["tokens"]["errors"] for c in methods.values() for m in ("dynamic", "static"))
        positions = sum(c["tokens"]["positions"] for c in hf.values()) + sum(c[m]["tokens"]["positions"] for c in methods.values() for m in ("dynamic", "static"))
        same = sum(all(i is None for i in t["first_different_token"].values()) for t in r["greedy_text"])
        device, dtype = kind.split(", ")
        rows.append([f"{DEVICES[device]}, {dtype}", f"{limit:.0e}", f"{worst[0]:.1e} ({worst[1]})", f"{logits:.1e}", f"{cached:.1e}", f"{wrong} of {positions:,}", f"{same} of {len(r['greedy_text'])}"])
    return table(["Device and number type", "Limit, set before", "Largest error against Hugging Face, any stage", "Logits against Hugging Face", "Logits, cache against no cache", "Wrong tokens", "Greedy texts equal to Hugging Face"], rows)


def yardstick_table(data: dict) -> str:
    rows = []
    for kind, r in data["parity"]["results"].items():
        whole = next((c for c in r["against_hugging_face"].values() if "this_model_against_float64" in c), None)
        cached = next((c for c in r["cache_against_whole_sequence"].values() if "whole_sequence_against_float64" in c), None)
        if whole and cached:
            ours, theirs = whole["this_model_against_float64"], whole["hugging_face_against_float64"]
            rows.append([f"{DEVICES[kind.split(', ')[0]]}, float32", f"{max(ours.values()):.1e}", f"{max(theirs.values()):.1e}", f"{ours['logits']:.1e}", f"{theirs['logits']:.1e}",
                         *(f"{cached[m]['error_against_float64']:.1e}" for m in ("dynamic", "static"))])
    return table(["Relative error against float64, 1,024 tokens", "This model, worst stage", "Hugging Face, worst stage", "This model, logits", "Hugging Face, logits", "Logits with the dynamic cache", "Logits with the static cache"], rows)


def missed_table(data: dict) -> str:
    rows = []
    for kind, r in data["parity"]["results"].items():
        for case, c in r["against_hugging_face"].items():
            rows.append([kind.replace("mps", "Apple GPU").replace("cpu", "CPU"), f"{case} tokens, against Hugging Face", f"{max(c['relative_error'].values()):.1e}", f"{c['limit']:.0e}", ", ".join(c["missed"]) or "none"])
        for case, c in r["cache_against_whole_sequence"].items():
            worst = max(c[m]["relative_error"] for m in ("dynamic", "static"))
            rows.append([kind.replace("mps", "Apple GPU").replace("cpu", "CPU"), f"{case}, cache against no cache", f"{worst:.1e}", f"{c['limit']:.0e}", "logits" if c["dynamic"]["missed"] or c["static"]["missed"] else "none"])
    return table(["Device and number type", "Comparison", "Largest relative error", "Limit", "Limit missed by"], rows)


def rows_table(data: dict) -> str:
    found = {n: {kind: statistics.median(times) for kind, times in r.items()} for n, r in data["explain"]["matrix_products_ms"].items()}
    kinds = list(next(iter(found.values())))
    rows = [[kind + ("" if kind == "output layer" else ", 12 times"), *(f"{r[kind]:.1f} ms" for r in found.values())] for kind in kinds]
    rows.append(["**All matrix products of one step**", *(f"**{sum(r.values()):.1f} ms**" for r in found.values())])
    return table(["Matrix products of one step on the CPU, median", *(f"{n} row" + "s" * (n != "1") for n in found)], rows)


def faults_table(data: dict) -> str:
    """Steps of the dynamic cache where the freed block has enough pages for the new tensor, against those where it has not."""
    rows = []
    for cell, found in data["explain"]["page_faults"].items():
        shown = [cell, f"{4 * int(cell.split(' x ')[0]) * GPT2_SMALL.width * (found['dynamic'][0]['tokens']) / MB:.1f} MB"]
        for steps in ([s for s in found["dynamic"] if not s["fits"]], [s for s in found["dynamic"] if s["fits"]], found["static"]):
            shown.append(f"{statistics.median(s['faults'] for s in steps):,.0f} page faults, {statistics.median(s['ms'] for s in steps):.1f} ms")
        rows.append(shown)
    return table(["Batch x prompt", "One tensor of the cache", "Dynamic cache, the new tensor needs one page more", "Dynamic cache, the same number of pages", "Static cache"], rows)


def rejected_table(data: dict) -> str:
    rows = []
    for d in DEVICES:
        for m in LABELS:
            mine = [r for r in data["latency"] if r["method"] == m and r["device"] == d]
            rows.append([DEVICES[d], LABELS[m], str(sum(r["accepted"] for r in mine)), str(sum(not r["accepted"] for r in mine)), "; ".join(sorted({p for r in mine for p in r["problems"]})) or "none"])
    return table(["Device", "Method", "Measurements used", "Rejected and repeated", "Reasons"], rows)


def texts_table(data: dict) -> str:
    rows = [[t["prompt"], t["text"].replace("\n", " ").replace("|", "\\|")[:170].strip() + " ..."] for t in data["parity"]["results"]["cpu, float32"]["greedy_text"]]
    return table(["Prompt", "Beginning of the text that GPT-2 writes, the same with all methods"], rows)


TABLES = {n.removesuffix("_table"): f for n, f in list(globals().items()) if n.endswith("_table")}


def fill_tables(text: str, data: dict) -> str:
    """Replace what stands between ``<!-- name -->`` and ``<!-- end -->``."""
    def replace(match):
        if match[1] not in TABLES:
            raise ValueError(f"unknown table {match[1]!r}")
        return f"<!-- {match[1]} -->\n{TABLES[match[1]](data)}\n<!-- end -->"

    return re.sub(r"<!-- (?!end -->)(\w+) -->\n.*?<!-- end -->", replace, text, flags=re.S)


# --- Figures --------------------------------------------------------------------------------


def _style(ax, *, grid="y"):
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0, which="both")
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)


def _save(fig, title, note, path):
    fig.suptitle(title, fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.supxlabel(note, fontsize=7.5, color=MUTED, x=0.01, ha="left")
    fig.savefig(path, dpi=160)


def _numbers(axis):
    from matplotlib.ticker import FuncFormatter, NullFormatter

    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def draw(data: dict, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Time per token over the length of the prompt
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), layout="constrained", facecolor="white", sharey=True, sharex=True)
    for row, batch in zip(axes, (1, 4)):
        for ax, (device, name) in zip(row, DEVICES.items()):
            _style(ax)
            ax.set_yscale("log")
            prompts = [p for b, p in CELLS if b == batch]
            for m in METHODS:
                y = [data["cells"][device, batch, p, m]["token_ms"] for p in prompts]
                ax.plot(prompts, y, "-", color=COLOURS[m], linewidth=1.8, marker=MARKERS[m], markersize=6, markeredgecolor="white", label=LABELS[m])
                ax.annotate(f"{y[-1]:.0f}" if y[-1] >= 10 else f"{y[-1]:.1f}", (prompts[-1], y[-1]), xytext=(8, {"none": 0, "dynamic": 5, "static": -5}[m]), textcoords="offset points", va="center", fontsize=8.5, color=INK)
            ax.set_title(f"{name}, batch {batch}", fontsize=9.5, color=INK, loc="left")
            ax.set_xticks([32, 128, 256, 512, 960])
            ax.set_xlim(0, 1060)
            _numbers(ax.yaxis)
    for ax in axes[1]:
        ax.set_xlabel("Tokens in the prompt", fontsize=8.5, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("ms per new token (log scale)", fontsize=8.5, color=MUTED)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=3, frameon=False, fontsize=9, labelcolor=INK)
    _save(fig, "Time for one new token", f"Median of 378 single steps in six rounds. GPT-2 small, float32, {data['latency_environment']['environment']['processor']}.", out / "time.png")

    # Tokens per second over the batch size
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), layout="constrained", facecolor="white")
    for ax, (device, name) in zip(axes, DEVICES.items()):
        _style(ax)
        for i, m in enumerate(METHODS):
            y = [data["cells"][device, b, 512, m]["tokens_per_second"] for b in (1, 2, 4)]
            bars = ax.bar([x + (i - 1) * 0.27 for x in range(3)], y, 0.25, color=COLOURS[m], label=LABELS[m])
            ax.bar_label(bars, [f"{v:.0f}" for v in y], fontsize=8, color=INK, padding=2)
        ax.set_xticks(range(3), ["Batch 1", "Batch 2", "Batch 4"])
        ax.set_title(name, fontsize=9.5, color=INK, loc="left")
    axes[0].set_ylabel("New tokens per second", fontsize=8.5, color=MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncols=3, frameon=False, fontsize=9, labelcolor=INK)
    _save(fig, "Throughput after a prompt of 512 tokens", "All sequences of the batch together, without the prefill. Median of six rounds. The two scales differ.", out / "throughput.png")

    # Memory in use with batch 4, by what it is used for
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6), layout="constrained", facecolor="white", sharey=True)
    for row, (device, name) in zip(axes, DEVICES.items()):
        for ax, phase in zip(row, ("prefill", "decode")):
            _style(ax)
            ticks, names = [], []
            for g, (b, p) in enumerate(c for c in plan.MEMORY_CELLS if c[0] == 4):
                for i, m in enumerate(METHODS):
                    heights, x, bottom = parts(data, device, b, p, m, phase), g * 3.7 + i, 0.0
                    for part, colour in PARTS.items():
                        ax.bar(x, heights[part] / MB, 0.88, bottom=bottom, color=colour, edgecolor="white", linewidth=0.8, label=part.capitalize() if g == i == 0 else None)
                        bottom += heights[part] / MB
                    ax.text(x, bottom + 6, f"{bottom:,.0f}", ha="center", fontsize=7.5, color=INK)
                    ticks.append(x)
                    names.append({"none": "no", "dynamic": "dynamic", "static": "static"}[m])
                ax.text(g * 3.7 + 1, -0.17, f"prompt of {p}", ha="center", fontsize=8.5, color=INK, transform=ax.get_xaxis_transform())
            ax.set_xticks(ticks, names, fontsize=7)
            ax.set_title(f"{name}: " + {"prefill": "while the prompt is calculated", "decode": "during the 63 tokens after it"}[phase], fontsize=9.5, color=INK, loc="left")
        row[0].set_ylabel("MB above the weights", fontsize=8.5, color=MUTED)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2, frameon=False, fontsize=9, labelcolor=INK)
    _save(fig, "Highest memory in use, batch 4", "\nWith no, a dynamic and a static cache. Read after every operation. Median of three runs.", out / "memory.png")
    plt.close("all")
    return ["time.png", "throughput.png", "memory.png"]


def source_hashes(results: Path = RESULTS) -> dict[str, str]:
    return {name: hashlib.sha256((results / name).read_bytes()).hexdigest() for name in (FILES["latency"], FILES["memory"])}


def figure_hashes(folder: Path, names) -> dict[str, str]:
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names}


def write_csv(data: dict, path: Path) -> None:
    """The values of every cell, for a spreadsheet."""
    keys = ("setup_ms", "prefill_ms", "first_token_ms", "token_ms", "token_p25_ms", "token_p75_ms", "token_p95_ms", "tokens_per_second")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["experiment", "device", "batch", "prompt", "method", *keys, *(f"total_{n}_ms" for n in plan.COUNTS), "rounds"])
        for name, cells in (("main", data["cells"]), ("capacity", data["capacity"])):
            for (d, b, p, m), v in sorted(cells.items()):
                writer.writerow([name, d, b, p, m, *(round(v[k], 4) for k in keys), *(round(v["total_ms"][n], 4) for n in plan.COUNTS), v["rounds"]])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    own, data = args.results.resolve() != RESULTS, load(args.results)
    if own:
        note = f"Not measured here, but taken from the published results: {', '.join(data['published'])}.\n\n" if data["published"] else ""
        (args.results / "tables.md").write_text(note + "\n".join(f"## {n}\n\n{make(data)}\n" for n, make in TABLES.items()), encoding="utf-8")
    else:
        for name in PAGES:
            page = ROOT / name
            text = page.read_text(encoding="utf-8")
            expected = fill_tables(text, data)
            if args.check and text != expected:
                raise SystemExit(f"{name} does not match the raw results; run: python -m benchmarks.report")
            page.write_text(expected, encoding="utf-8")
    if args.check:
        return
    if "latency.jsonl" not in data["published"]:
        write_csv(data, args.results / "latency.csv")
    if not {"latency.jsonl", "memory.json"} & set(data["published"]):
        record = {"figures": figure_hashes(args.results, draw(data, args.results)), "drawn_from": source_hashes(args.results)}
        (args.results / "figures.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
