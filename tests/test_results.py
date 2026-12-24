"""The published results are complete, follow the rules, agree with the pages that quote them, and are anonymous."""
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

import pytest

from benchmarks import explain, plan, report, stats
from benchmarks.conditions import Conditions, no_rule_for, problems
from gpt_inference import hub
from gpt_inference.cache import kv_bytes
from gpt_inference.config import GPT2_SMALL
from gpt_inference.numerics import OUTPUT

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
MB = 2**20
PRIVATE = re.compile(r"/Users/|/home/|/private/|[\w.+-]+@[\w-]+\.\w{2,}|\b[\w-]+\.(local|lan)\b")


@pytest.fixture(scope="module")
def data():
    return report.load()


# --- The rules ------------------------------------------------------------------------------


def test_the_rules_are_the_ones_from_before_the_measurements():
    assert hashlib.sha256((ROOT / "docs/protocol.md").read_bytes()).hexdigest() == "7e8370d2d9cb3b8ba3ad5434ebac05e2319517f51aea64746d762c46936f5860"


def test_the_latency_run_is_complete_and_followed_the_rules(data):
    facts, rows = data["latency_environment"], data["latency"]
    assert (facts["threads"], facts["rounds"], facts["new_tokens"], facts["warmup_tokens"], facts["dtype"]) == (4, 6, 64, 4, "float32") and facts["conditions_checked"]
    assert (facts["environment"]["processor"], facts["environment"]["memory_gb"]) == ("Apple M2", 8) and facts["checkpoint"]["revision"] == hub.GPT2.revision
    assert facts["starts"] and not [s for s in facts["starts"] if "local changes" in s["commit"]]
    expected = {(d, g.name, r, m, *c) for d in plan.DEVICES for g in (*plan.MAIN, plan.CAPACITY) for r in range(6) for m in g.methods for c in g.cells}
    accepted = [(r["device"], r["group"], r["round"], r["method"], r["batch"], r["prompt"]) for r in rows if r["accepted"]]
    assert len(accepted) == len(expected) == 408 and set(accepted) == expected
    for r in rows:
        now = Conditions(**r["conditions"])
        assert r["problems"] == ([no_rule_for(now)] if no_rule_for(now) else problems(now, r["device"])) and r["accepted"] == (not r["problems"])
        assert r["before"] == {"mains": True, "low_power": False, "thermal": 0} and r["threads"] == 4 and len(r["decode_ms"]) == 63
    for group in (*plan.MAIN, plan.CAPACITY):
        for number in range(6):
            for device in plan.DEVICES:
                order = {r["position"]: r["method"] for r in rows if (r["group"], r["round"], r["device"]) == (group.name, number, device)}
                assert tuple(order[i] for i in sorted(order)) == plan.order(group, number)


def test_the_memory_run_is_complete_and_agrees_with_the_formula(data):
    runs, weights = data["memory"]["runs"], 4 * 124_439_808
    assert "local changes" not in data["memory"]["commit"] and data["memory"]["variables"] == {"MallocLargeCache": "0"} and len(runs) == 126
    assert {v["repeats"] for v in data["bytes"].values()} == {3}
    for r in runs:
        places = {"none": 0, "dynamic": r["prompt"] + 63, "static": r["prompt"] + 64, "static-full": 1024}[r["method"]]
        assert r["cache_allocated_bytes"] == kv_bytes(GPT2_SMALL, r["batch"], places) and r["weights_bytes"] == weights
        assert r["cache_used_bytes"] == (kv_bytes(GPT2_SMALL, r["batch"], r["prompt"] + 63) if places else 0)
        assert -MB < r["after_bytes"] - r["before_bytes"] - r["cache_allocated_bytes"] < 8 * MB


def test_the_numerical_comparison_is_complete(data):
    parity = data["parity"]
    assert parity["checkpoint"] == {"repo": hub.GPT2.repo, "revision": hub.GPT2.revision, "sha256": hub.GPT2.files} and "local changes" not in parity["commit"]
    assert parity["text_sha256"] == hashlib.sha256((ROOT / "tools/text.txt").read_bytes()).hexdigest() and set(parity["results"]) == {"cpu, float64", "cpu, float32", "mps, float32"}
    for kind, r in parity["results"].items():
        limit = {str(k).removeprefix("torch."): v for k, v in OUTPUT.items()}[kind.split(", ")[1]]
        for c in r["against_hugging_face"].values():
            assert c["limit"] == limit and c["missed"] == sorted(n for n, e in c["relative_error"].items() if not e < limit) and c["tokens"]["errors"] == 0
        for c in r["cache_against_whole_sequence"].values():
            assert c["limit"] == limit and all(c[m]["missed"] == (not c[m]["relative_error"] < limit) and c[m]["tokens"]["errors"] == 0 for m in ("dynamic", "static"))


def test_the_figures_and_the_csv_were_made_from_these_results(data, tmp_path):
    record = json.loads((RESULTS / "figures.json").read_text(encoding="utf-8"))
    assert record["drawn_from"] == report.source_hashes() and record["figures"] == report.figure_hashes(RESULTS, record["figures"])
    assert set(record["figures"]) == {p.name for p in RESULTS.glob("*.png")} and len(record["figures"]) == 3
    report.write_csv(data, tmp_path / "latency.csv")
    assert (tmp_path / "latency.csv").read_bytes() == (RESULTS / "latency.csv").read_bytes()


# --- The pages ------------------------------------------------------------------------------

README_TABLES = {"overview", "cache_size", "parity", "copies", "capacity"}
PAGES = {"README.md": README_TABLES, "docs/results/README.md": set(report.TABLES) - README_TABLES}


@pytest.mark.parametrize("page", PAGES)
def test_tables_in_the_documentation_match_the_raw_results(data, page):
    text = (ROOT / page).read_text(encoding="utf-8")
    blocks = re.findall(r"<!-- (\w+) -->\n(.*?)<!-- end -->", text, flags=re.S)
    assert {name for name, _ in blocks} == PAGES[page] and all(body.startswith("| ") for _, body in blocks) and report.fill_tables(text, data) == text


def numbers_in_the_text(data) -> dict[str, list[str]]:
    """Sentences of the pages, written with the numbers that follow from the raw results."""
    cells, ratios, used = data["cells"], data["ratios"], data["bytes"]
    gain, copying = ratios["none", "static"], ratios["dynamic", "static"]
    total = [v["total"]["ratio"] for v in gain.values()]
    slower = [100 * (v["token"]["ratio"] - 1) for v in copying.values()]
    either = [v["token"]["ratio"] for pair in (("none", "dynamic"), ("none", "static")) for v in ratios[pair].values()]
    products = data["explain"]["matrix_product_microseconds"]
    one, two = (max(statistics.median(r[n]) for r in products.values()) for n in ("1", "2"))
    float32 = {k.split(",")[0]: r for k, r in data["parity"]["results"].items() if "float32" in k}
    ours, theirs, whole, cached = {}, {}, {}, {}
    for device, r in float32.items():
        c = next(c for c in r["against_hugging_face"].values() if "this_model_against_float64" in c)
        ours[device], theirs[device] = max(c["this_model_against_float64"].values()), max(c["hugging_face_against_float64"].values())
        c = next(c for c in r["cache_against_whole_sequence"].values() if "whole_sequence_against_float64" in c)
        whole[device], cached[device] = c["whole_sequence_against_float64"], c["static"]["error_against_float64"]
    extra = {k: (v["decode_peak_bytes"] - v["before_bytes"] - v["cache_allocated_bytes"]) / MB for k, v in used.items()}
    prompt = [report.parts(data, d, b, p, m, "prefill")["temporary"] / MB for d in plan.DEVICES for b, p in plan.MEMORY_CELLS for m in report.METHODS]
    left = [(v["after_bytes"] - v["before_bytes"] - v["cache_allocated_bytes"]) / MB for k, v in used.items() if k[0] == "cpu" and k[3] != "none"]
    big = ("cpu", 4, 960)
    above = {m: (used[(*big, m)]["decode_peak_bytes"] - used[(*big, m)]["before_bytes"]) / MB for m in ("none", "static")}
    weights = used["cpu", 1, 128, "none"]["weights_bytes"]
    steps = {True: [], False: []}  # of the main run: has the freed block enough pages for the new tensor?
    for r in data["latency"]:
        if (r["device"], r["batch"], r["prompt"], r["method"]) == (*big, "dynamic"):
            for i, t in enumerate(r["decode_ms"][4:], 4):
                steps[explain.pages(GPT2_SMALL, 4, 960 + i) == explain.pages(GPT2_SMALL, 4, 961 + i)].append(t)
    fits, needs = statistics.median(steps[True]), statistics.median(steps[False])
    faults = data["explain"]["page_faults"]["4 x 960"]["dynamic"]
    tidy = lambda x: f"{x:.1e}".replace("e-0", "e-")  # noqa: E731

    # What the sentences say without a number
    assert {v["token"]["verdict"] for pair in ratios.values() for v in pair.values()} == {"faster"}  # every cache is faster in every cell, and the static one is the fastest
    assert not [k for k, v in gain.items() if v["first_token"]["verdict"] == "faster"] and max(abs(1 - v["first_token"]["ratio"]) for v in gain.values()) < 0.06
    assert cells["cpu", 2, 512, "static"]["tokens_per_second"] < cells["cpu", 1, 512, "static"]["tokens_per_second"]
    assert cells["cpu", 2, 128, "static"]["tokens_per_second"] < cells["cpu", 1, 128, "static"]["tokens_per_second"]
    assert not sum(c[key]["different_in_close_calls"] for r in data["parity"]["results"].values() for c in [*r["against_hugging_face"].values(), *(x[m] for x in r["cache_against_whole_sequence"].values() for m in ("dynamic", "static"))] for key in ("tokens",))
    assert max(cached.values()) < min(whole.values()) and max(statistics.median(r["8"]) / statistics.median(r["2"]) for r in products.values()) < 1.2
    assert {v["token"]["verdict"] for v in data["capacity_ratio"].values()} == {"no clear difference"}
    assert all(abs(data["capacity"][d, b, p, "static"]["token_ms"] / cells[d, b, p, "static"]["token_ms"] - 1) < 0.005 for d in plan.DEVICES for b, p in plan.CAPACITY.cells)
    assert statistics.median(s["faults"] / (24 * s["pages"]) for s in faults if not s["fits"]) > 0.95 and max(s["faults"] for s in faults if s["fits"]) < 0.1 * 24 * faults[0]["pages"]
    static = cells[(*big, "static")]["token_ms"]
    assert 0.8 < (needs - fits) / (fits - static) < 1.25 and data["explain"]["page_bytes"] == 16384 and kv_bytes(GPT2_SMALL, 4, 1) / 24 / 16384 == 0.75
    assert not sum(s["faults"] for c in data["explain"]["page_faults"].values() for s in c["static"])

    return {
        "README.md": [
            f"each new token comes {min(either):.0f} to {max(either):.0f} times as fast",
            f"With the dynamic cache, a token takes {min(slower):.0f}% to {max(slower):.0f}% longer than with the static one.",
            f"{kv_bytes(GPT2_SMALL, 4, 1024) / MB:.0f} MB for four sequences of 1,024 tokens, which is {kv_bytes(GPT2_SMALL, 4, 1024) / weights:.0%} of the size of the model",
            f"after a prompt of 32 tokens, a new token comes {gain['cpu', 1, 32]['token']['ratio']:.1f} times as fast on the CPU and {gain['mps', 1, 32]['token']['ratio']:.1f} times as fast on the GPU. "
            f"For four sequences with 960 tokens it is {gain['cpu', 4, 960]['token']['ratio']:.0f} and {gain['mps', 4, 960]['token']['ratio']:.0f} times.",
            f"the static cache is {min(total):.1f} to {max(total):.1f} times as fast",
            f"{kv_bytes(GPT2_SMALL, 4, 992) / MB:.0f} MB per token (calculated), and each token takes {slower[list(copying).index(big)]:.0f}% longer than with the static cache.",
            f"= {kv_bytes(GPT2_SMALL, 1, 1):,} bytes for every token of every sequence",
            f"{tidy(ours['cpu'])} and {tidy(theirs['cpu'])} on the CPU, and {tidy(ours['mps'])} for both on the GPU", f"{tidy(cached['cpu'])} against {tidy(whole['cpu'])} on the CPU",
            f"one token takes {cells['cpu', 1, 32, 'none']['token_ms']:.0f} ms after a prompt of 32 tokens and {cells['cpu', 1, 960, 'none']['token_ms']:.0f} ms after 960. "
            f"With the static cache it is {cells['cpu', 1, 32, 'static']['token_ms']:.1f} ms and {cells['cpu', 1, 960, 'static']['token_ms']:.1f} ms.",
            f"three of four steps take {needs:.0f} ms and every fourth one {fits:.0f} ms", f"The static cache needs {cells[(*big, 'static')]['token_ms']:.0f} ms",
            f"about {round(statistics.median(s['faults'] for s in faults if not s['fits']), -3):,.0f} new pages",
            f"{cells['mps', 1, 512, 'none']['tokens_per_second']:.0f} to {cells['mps', 4, 512, 'none']['tokens_per_second']:.0f} tokens per second on the GPU, for one sequence and for four",
            f"four sequences on the GPU get {cells['mps', 4, 512, 'static']['tokens_per_second'] / cells['mps', 1, 512, 'static']['tokens_per_second']:.1f} times as many tokens per second as one",
            f"{cells['cpu', 2, 512, 'static']['tokens_per_second']:.0f} tokens per second instead of {cells['cpu', 1, 512, 'static']['tokens_per_second']:.0f}. "
            f"One matrix product with a single row takes up to {one:.0f} microseconds there, and with two rows up to {two:.0f}.",
            f"at most {max(left):.1f} MB more when the text was finished", f"needs up to {max(prompt):.0f} MB of temporary memory",
            f"The dynamic cache needs up to {max(v for k, v in extra.items() if k[3] == 'dynamic'):.0f} MB more than its size", f"at most {max(v for k, v in extra.items() if k[3].startswith('static')):.0f} MB more.",
            f"{above['none']:.0f} MB instead of {above['static']:.0f} MB in the largest case",
            f"therefore takes {100 * (cells['cpu', 1, 960, 'static']['token_ms'] / cells['cpu', 1, 32, 'static']['token_ms'] - 1):.0f}% longer on the CPU and "
            f"{100 * (cells['mps', 1, 960, 'static']['token_ms'] / cells['mps', 1, 32, 'static']['token_ms'] - 1):.0f}% longer on the GPU",
            f"Even in the smallest case this takes {cells['cpu', 1, 32, 'static']['token_ms']:.1f} ms on the CPU and {cells['mps', 1, 32, 'static']['token_ms']:.1f} ms on the GPU",
            f"for a text of 96 tokens, {1 - 95 / 1024:.0%} of the cache stays empty",
        ],
        "docs/results/README.md": [
            f"macOS {data['latency_environment']['environment']['macos']}, PyTorch {data['latency_environment']['environment']['packages']['torch']}",
            f"has an error of {tidy(whole['cpu'])} on both devices" if tidy(whole["cpu"]) == tidy(whole["mps"]) else "the two devices differ",
            f"All {len(data['memory']['runs'])} memory measurements", f"the median is {fits:.0f} ms for steps of the first kind and {needs:.0f} ms for the others",
        ],
    }


@pytest.mark.parametrize("page", PAGES)
def test_numbers_in_the_text_follow_from_the_raw_results(data, page):
    text = (ROOT / page).read_text(encoding="utf-8")
    missing = [s for s in numbers_in_the_text(data)[page] if s not in text]
    assert not missing


def tracked():
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode or not listed.stdout:
        pytest.skip("not a Git repository")
    return [ROOT / name for name in listed.stdout.splitlines() if (ROOT / name).exists()]


def test_no_page_has_a_broken_link():
    for page in (p for p in tracked() if p.suffix == ".md"):
        text = page.read_text(encoding="utf-8")
        for link in re.findall(r"\]\((?!https?://|mailto:)([^)\s]+)\)", text):
            path, _, anchor = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            assert target.exists(), f"{page.name}: {link}"
            if anchor:
                titles = [re.sub(r"[^\w\- ]", "", t.lower()).strip().replace(" ", "-") for t in re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)]
                assert anchor in titles, f"{page.name}: {link}"


def test_nothing_private_is_published():
    for path in tracked():
        if path.suffix != ".png" and path != Path(__file__):
            found = {m[0] for m in PRIVATE.finditer(path.read_text(encoding="utf-8"))}
            assert not found, f"{path.name}: {found}"


def test_no_page_is_unfinished():
    assert not [p.name for p in tracked() if p.suffix == ".md" and "@@" in p.read_text(encoding="utf-8")]


def test_stats_and_plan_were_not_changed_after_the_measurement():
    assert (stats.SMALLEST_EFFECT, plan.NEW_TOKENS, plan.ROUNDS, plan.REPEATS) == (1.02, 64, 6, 3)
