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
    expected = {"protocol.md": "7e8370d2d9cb3b8ba3ad5434ebac05e2319517f51aea64746d762c46936f5860", "protocol_addition.md": "67c2467185d6ac36f6c3966f94ebde153ef945efa8efe39ad8e4589115dfb0de"}
    assert {name: hashlib.sha256((ROOT / "docs" / name).read_bytes()).hexdigest() for name in expected} == expected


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
        # protocol_addition.md allows 4 MB. One case missed it, and docs/results says so.
        missed = (r["device"], r["batch"], r["prompt"], r["method"]) == ("mps", 4, 128, "dynamic")
        assert (4 if missed else -1) * MB < r["after_bytes"] - r["before_bytes"] - r["cache_allocated_bytes"] < (8 if missed else 4) * MB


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
        assert len(r["greedy_text"]) == 6 and all(set(t["first_different_token"].values()) == {None} and t["errors"] == 0 for t in r["greedy_text"])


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
    products = {int(n): sum(statistics.median(times) for times in r.values()) for n, r in data["explain"]["matrix_products_ms"].items()}
    page = data["explain"]["page_bytes"]
    float32 = {k.split(",")[0]: r for k, r in data["parity"]["results"].items() if "float32" in k}
    ours, theirs, whole, cached = {}, {}, {}, {}
    for device, r in float32.items():
        c = next(c for c in r["against_hugging_face"].values() if "this_model_against_float64" in c)
        ours[device], theirs[device] = max(c["this_model_against_float64"].values()), max(c["hugging_face_against_float64"].values())
        c = next(c for c in r["cache_against_whole_sequence"].values() if "whole_sequence_against_float64" in c)
        whole[device], cached[device] = c["whole_sequence_against_float64"], c["static"]["error_against_float64"]
    extra = {k: (v["decode_peak_bytes"] - v["before_bytes"] - v["cache_allocated_bytes"]) / MB for k, v in used.items()}
    prompt = [report.parts(data, d, b, p, m, "prefill")["temporary"] / MB for d in plan.DEVICES for b, p in plan.MEMORY_CELLS for m in report.METHODS]
    left = {d: sorted((v["after_bytes"] - v["before_bytes"] - v["cache_allocated_bytes"]) / MB for k, v in used.items() if k[0] == d and k[3] != "none") for d in plan.DEVICES}
    big = ("cpu", 4, 960)
    peak = {k: {phase: (v[f"{phase}_peak_bytes"] - v["before_bytes"]) / MB for phase in ("prefill", "decode")} for k, v in used.items()}
    above = {m: max(peak[(*big, m)].values()) for m in report.METHODS}
    weights = used["cpu", 1, 128, "none"]["weights_bytes"]

    def by_pages(batch, prompt):
        """Median step of the dynamic cache in the main run: the freed block has enough pages for the new tensor, or not."""
        steps = {True: [], False: []}
        for r in data["latency"]:
            if (r["device"], r["batch"], r["prompt"], r["method"]) == ("cpu", batch, prompt, "dynamic"):
                for i, t in enumerate(r["decode_ms"][4:], 4):
                    steps[explain.pages(GPT2_SMALL, batch, prompt + i, page) == explain.pages(GPT2_SMALL, batch, prompt + i + 1, page)].append(t)
        return statistics.median(steps[True]), statistics.median(steps[False])

    (fits, needs), (half_fits, half_needs) = by_pages(4, 960), by_pages(4, 512)
    faults, half = (data["explain"]["page_faults"][c]["dynamic"] for c in ("4 x 960", "4 x 512"))
    half = [s["faults"] for s in half if not s["fits"]]
    runs = [r for r in data["latency"] if (r["device"], r["batch"], r["prompt"], r["method"]) == (*big, "none")]
    first, tenth = (statistics.median(r["decode_ms"][i] for r in runs) for i in (0, 9))
    late = {m: sorted(100 * (1 / v["first_token"]["ratio"] - 1) for v in ratios["none", m].values() if v["first_token"]["verdict"] == "slower") for m in ("dynamic", "static")}
    after_cache = sum(b * (t - pieces[0]) for b, t, pieces in ((1, 1024, [960]), (4, 192, [128]), (2, 300, [1]), (1, 64, [1])))
    driver = {k: v["gpu_driver_bytes"] / 2**30 for k, v in used.items() if k[0] == "mps"}
    tidy = lambda x: f"{x:.1e}".replace("e-0", "e-")  # noqa: E731

    # What the sentences say without a number
    assert {v["token"]["verdict"] for pair in ratios.values() for v in pair.values()} == {"faster"}  # every cache is faster in every cell, and the static one is the fastest
    assert not [k for pair in (("none", "dynamic"), ("none", "static")) for k, v in ratios[pair].items() if v["first_token"]["verdict"] == "faster"]
    for pair in (("none", "dynamic"), ("none", "static")):
        for d in plan.DEVICES:
            for b, prompts in ((1, (32, 128, 256, 512, 960)), (2, (128, 512)), (4, (128, 512, 960))):  # longer texts gain more
                found = [ratios[pair][d, b, p]["token"]["ratio"] for p in prompts]
                assert found == sorted(found)
            assert all(ratios[pair][d, 4, p]["token"]["ratio"] > ratios[pair][d, 1, p]["token"]["ratio"] for p in (128, 512, 960))  # and four texts more than one
    assert sum(v["total"]["ratio"] < v["token"]["ratio"] for pair in (("none", "dynamic"), ("none", "static")) for v in ratios[pair].values()) >= 0.9 * 40  # "usually"
    for (d, b, p, m), v in peak.items():  # with a cache the prompt is the highest point, except for the dynamic one after 128 tokens
        assert (v["prefill"] > v["decode"]) == (m != "none" and (m, p) != ("dynamic", 128)), (d, b, p, m)
    assert [round(v) for k, v in driver.items() if k != ("mps", 4, 960, "dynamic")] == [1] * (len(driver) - 1) and round(driver["mps", 4, 960, "dynamic"]) == 2
    assert 2.8 < above["static"] / above["none"] < 3.2 and 2.8 < above["dynamic"] / above["none"] < 3.2
    assert tidy(ours["mps"]) == tidy(theirs["mps"]) and {r["conditions"]["thermal"] for r in runs} == {1}
    for b, p in ((1, 960), (2, 512)):
        assert by_pages(b, p)[1] > 1.05 * by_pages(b, p)[0]
    for b, p in ((1, 32), (1, 128), (1, 256), (1, 512), (2, 128), (4, 128)):
        assert abs(by_pages(b, p)[1] / by_pages(b, p)[0] - 1) < 0.02
    assert max(products[n] / products[2] for n in (3, 4, 8)) < 1.1 and min(products[n] / products[2] for n in (3, 4, 8)) > 0.9
    assert cells["cpu", 2, 512, "static"]["tokens_per_second"] < cells["cpu", 1, 512, "static"]["tokens_per_second"]
    assert cells["cpu", 2, 128, "static"]["tokens_per_second"] < cells["cpu", 1, 128, "static"]["tokens_per_second"]
    assert not sum(c[key]["different_in_close_calls"] for r in data["parity"]["results"].values() for c in [*r["against_hugging_face"].values(), *(x[m] for x in r["cache_against_whole_sequence"].values() for m in ("dynamic", "static"))] for key in ("tokens",))
    assert max(cached.values()) < min(whole.values())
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
            f"the cache for four sequences of 1,024 tokens takes {kv_bytes(GPT2_SMALL, 4, 1024) / MB:.0f} MB, which is {kv_bytes(GPT2_SMALL, 4, 1024) / weights:.0%} of the size of the model",
            f"macOS {data['latency_environment']['environment']['macos']}, PyTorch {data['latency_environment']['environment']['packages']['torch']}, float32, {data['latency_environment']['threads']} threads on the CPU",
            f"The first token comes up to {max(max(v) for v in late.values()):.0f}% later with a cache.", f"Of the 6,448 positions, {2 * after_cache:,} use keys and values from a cache",
            f"after a prompt of 32 tokens, a new token comes {gain['cpu', 1, 32]['token']['ratio']:.1f} times as fast on the CPU and {gain['mps', 1, 32]['token']['ratio']:.1f} times as fast on the GPU. "
            f"For four sequences with 960 tokens it is {gain['cpu', 4, 960]['token']['ratio']:.0f} and {gain['mps', 4, 960]['token']['ratio']:.0f} times.",
            f"the static cache is {min(total):.1f} to {max(total):.1f} times as fast",
            f"{kv_bytes(GPT2_SMALL, 4, 992) / MB:.0f} MB per token (calculated), and each token takes {slower[list(copying).index(big)]:.0f}% longer than with the static cache.",
            f"= {kv_bytes(GPT2_SMALL, 1, 1):,} bytes for every token of every sequence",
            f"{tidy(ours['cpu'])} and {tidy(theirs['cpu'])} on the CPU, and {tidy(ours['mps'])} for both on the GPU", f"{tidy(cached['cpu'])} against {tidy(whole['cpu'])} on the CPU",
            f"one token takes {cells['cpu', 1, 32, 'none']['token_ms']:.0f} ms after a prompt of 32 tokens and {cells['cpu', 1, 960, 'none']['token_ms']:.0f} ms after 960. "
            f"With the static cache it is {cells['cpu', 1, 32, 'static']['token_ms']:.1f} ms and {cells['cpu', 1, 960, 'static']['token_ms']:.1f} ms.",
            f"Three of four steps take {needs:.0f} ms and every fourth one {fits:.0f} ms", f"The static cache needs {cells[(*big, 'static')]['token_ms']:.0f} ms",
            f"about {round(statistics.median(s['faults'] for s in faults if not s['fits']), -3):,.0f} new pages",
            f"{cells['mps', 1, 512, 'none']['tokens_per_second']:.0f} to {cells['mps', 4, 512, 'none']['tokens_per_second']:.0f} tokens per second on the GPU, for one sequence and for four",
            f"four sequences on the GPU get {cells['mps', 4, 512, 'static']['tokens_per_second'] / cells['mps', 1, 512, 'static']['tokens_per_second']:.1f} times as many tokens per second as one",
            f"{cells['cpu', 2, 512, 'static']['tokens_per_second']:.0f} tokens per second instead of {cells['cpu', 1, 512, 'static']['tokens_per_second']:.0f}. "
            f"All matrix products of one step take {products[1]:.0f} ms with one row and {products[2]:.0f} ms with two",
            f"on the CPU at most {left['cpu'][-1]:.1f} MB, and on the GPU at most {left['mps'][-2]:.0f} MB, with one exception of {left['mps'][-1]:.1f} MB", f"needs up to {max(prompt):.0f} MB of temporary memory",
            f"The dynamic cache needs up to {max(v for k, v in extra.items() if k[3] == 'dynamic'):.0f} MB more than its size", f"at most {max(v for k, v in extra.items() if k[3].startswith('static')):.0f} MB more.",
            f"at most {above['none']:.0f} MB in the largest case, against {above['static']:.0f} MB with the static cache and {above['dynamic']:.0f} MB with the dynamic one. "
            f"This is the trade: about three times the memory above the weights for {gain[big]['token']['ratio']:.0f} times the speed on the CPU.",
            f"therefore takes {100 * (cells['cpu', 1, 960, 'static']['token_ms'] / cells['cpu', 1, 32, 'static']['token_ms'] - 1):.0f}% longer on the CPU and "
            f"{100 * (cells['mps', 1, 960, 'static']['token_ms'] / cells['mps', 1, 32, 'static']['token_ms'] - 1):.0f}% longer on the GPU",
            f"Even in the smallest case this takes {cells['cpu', 1, 32, 'static']['token_ms']:.1f} ms on the CPU and {cells['mps', 1, 32, 'static']['token_ms']:.1f} ms on the GPU",
            f"for a text of 96 tokens, {1 - 95 / 1024:.0%} of the cache stays empty",
        ],
        "docs/results/README.md": [
            f"macOS {data['latency_environment']['environment']['macos']}, PyTorch {data['latency_environment']['environment']['packages']['torch']}",
            f"has an error of {tidy(whole['cpu'])} on both devices" if tidy(whole["cpu"]) == tidy(whole["mps"]) else "the two devices differ",
            f"All {len(data['memory']['runs'])} memory measurements", f"the median is {fits:.0f} ms for steps of the first kind and {needs:.0f} ms for the others",
            f"For 4 x 512 both kinds of steps take {half_fits:.0f} ms there, and in the table above, {sum(f < 500 for f in half)} of the {len(half)} steps" if round(half_fits) == round(half_needs) else "they differ",
            f"all products together take {products[2] - products[1]:.0f} ms longer. The whole step takes {cells['cpu', 2, 128, 'static']['token_ms'] - cells['cpu', 1, 128, 'static']['token_ms']:.0f} ms longer",
            f"With the static cache, the first token is {late['static'][0]:.0f}% to {late['static'][-1]:.0f}% slower in {len(late['static'])} of 20 cells, "
            f"and with the dynamic cache {late['dynamic'][0]:.0f}% to {late['dynamic'][-1]:.0f}% in {len(late['dynamic'])} of 20.",
            f"The tenth step was already {100 * (tenth / first - 1):.0f}% slower than the first, although the text was only {100 * 9 / 961:.0f}% longer. "
            f"Compared with the first step, the static cache would be {first / cells[(*big, 'static')]['token_ms']:.0f} times as fast and not {gain[big]['token']['ratio']:.0f} times.",
            f"it grew by {left['mps'][-1]:.1f} MB more than the dynamic cache for 4 x 128", f"the dynamic cache for 1 x 512 holds {used['cpu', 1, 512, 'dynamic']['cache_allocated_bytes'] / MB:.0f} MB",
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
