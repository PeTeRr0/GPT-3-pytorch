"""The benchmark tools and their statistics. Speed itself is never tested."""
import json
import subprocess
import sys

import pytest
import torch

from benchmarks import conditions, latency, memory, plan, stats
from benchmarks.conditions import Conditions
from gpt_inference.cache import kv_bytes
from gpt_inference.config import GPT2_SMALL, GPTConfig
from gpt_inference.generate import METHODS
from gpt_inference.model import GPT

from .conftest import TINY

GOOD = Conditions(mains=True, low_power=False, thermal=0, performance_share=0.99)


# --- The plan ---------------------------------------------------------------------------------


def test_every_order_of_the_methods_occurs_once():
    orders = [plan.order(plan.MAIN[0], r) for r in range(plan.ROUNDS)]
    assert len(set(orders)) == 6 and all(set(o) == set(METHODS) for o in orders)
    assert all(a[0] != b[0] for a, b in zip(orders, orders[1:]))  # neighbouring rounds start differently
    halves = [plan.order(plan.CAPACITY, r) for r in range(plan.ROUNDS)]
    assert halves.count(("static", "static-full")) == halves.count(("static-full", "static")) == 3


def test_every_cell_fits_into_the_context_and_is_measured_once():
    cells = [c for g in plan.MAIN for c in g.cells]
    assert len(cells) == len(set(cells)) == 10 and max(p for _, p in cells) + plan.NEW_TOKENS == GPT2_SMALL.context
    assert {c for c in plan.MEMORY_CELLS} <= set(cells)


# --- One measurement --------------------------------------------------------------------------


@pytest.mark.parametrize("method", [*METHODS, "static-full"])
def test_a_measurement_runs_the_same_work_for_every_method(method, monkeypatch):
    model, seen = GPT(TINY).eval(), []
    real = latency.next_logits
    monkeypatch.setattr(latency, "next_logits", lambda m, sequence, cache: seen.append((sequence.shape[1], type(cache).__name__)) or real(m, sequence, cache))
    sequence = plan.sequence(2, 12, TINY.vocab_size)
    result = latency.measure(model, sequence, 7, method)
    assert [n for n, _ in seen] == [7, 8, 9, 10, 11] and len(result["decode_ms"]) == 4 and result["prefill_ms"] > 0 and result["setup_ms"] >= 0
    assert {c for _, c in seen} == {{"none": "NoneType", "dynamic": "DynamicCache"}.get(method, "StaticCache")}


def test_the_continuation_is_the_same_for_every_method_and_round():
    assert torch.equal(plan.sequence(4, 100, 50257), plan.sequence(4, 100, 50257)) and int(plan.sequence(4, 100, 97).max()) < 97


def test_the_full_cache_reserves_the_whole_context():
    model = GPT(TINY).eval()
    assert plan.new_cache("static", model, 2, 12).allocated_bytes == kv_bytes(TINY, 2, 12)
    assert plan.new_cache("static-full", model, 2, 12).allocated_bytes == kv_bytes(TINY, 2, TINY.context)


# --- Conditions -------------------------------------------------------------------------------


def test_only_the_reasons_of_the_protocol_reject_a_measurement():
    assert conditions.problems(GOOD, "cpu") == [] == conditions.problems(GOOD._replace(thermal=1), "cpu") == conditions.problems(GOOD._replace(performance_share=0.9), "cpu")
    for change in ({"mains": False}, {"thermal": 2}, {"performance_share": 0.8996}):
        assert len(conditions.problems(GOOD._replace(**change), "cpu")) == 1
    assert conditions.problems(GOOD._replace(performance_share=0.2), "mps") == []  # the GPU does the work there


def test_conditions_without_a_rule_stop_the_benchmark():
    assert conditions.no_rule_for(GOOD) is None
    for change in ({"low_power": True}, {"thermal": None}, {"mains": None}):
        assert conditions.no_rule_for(GOOD._replace(**change)).startswith("stopped")


def test_a_measurement_waits_until_the_mac_is_cool_and_never_gives_up(monkeypatch, capsys):
    states, naps = iter([2, *[1] * 300, 0]), []
    monkeypatch.setattr(latency, "read_conditions", lambda _: GOOD._replace(thermal=next(states)))
    monkeypatch.setattr(latency.time, "sleep", naps.append)
    assert latency.wait_until_ready("cnn").thermal == 0 and len(naps) == 301
    assert capsys.readouterr().err.count("waiting until the Mac is cool") == 1
    monkeypatch.setattr(latency, "read_conditions", lambda _: GOOD._replace(mains=False))
    with pytest.raises(SystemExit, match="mains power"):
        latency.wait_until_ready("x")


# --- The whole benchmark, on a tiny model -----------------------------------------------------


@pytest.fixture
def folder(tmp_path):
    pytest.importorskip("safetensors", reason='needs the "checkpoint" extra')
    from .tiny_checkpoint import write

    (tmp_path / "checkpoint").mkdir()
    return write(tmp_path / "checkpoint")


@pytest.fixture
def small_plan(monkeypatch):
    monkeypatch.setattr(plan, "MAIN", (plan.Group("a", ((1, 32), (2, 128)), tuple(METHODS)),))
    monkeypatch.setattr(plan, "CAPACITY", plan.Group("capacity", ((1, 32),), ("static", "static-full")))
    monkeypatch.setattr(plan, "ROUNDS", 1)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_benchmark_writes_every_sample_and_never_overwrites(folder, tmp_path, small_plan):
    out = tmp_path / "out"
    latency.run(out, folder, ("cpu",), check=False, rest=0)
    rows = read(out / "latency.jsonl")
    assert len(rows) == 3 * 2 + 2 and all(len(r["decode_ms"]) == 63 and r["accepted"] and r["threads"] == 4 for r in rows)
    assert {(r["group"], r["method"], r["batch"], r["prompt"]) for r in rows if r["group"] == "capacity"} == {("capacity", "static", 1, 32), ("capacity", "static-full", 1, 32)}
    facts = json.loads((out / "latency_environment.json").read_text())
    assert len(facts["starts"]) == 1 and facts["threads"] == 4 and facts["dtype"] == "float32"
    with pytest.raises(FileExistsError, match="complete"):
        latency.run(out, folder, ("cpu",), check=False, rest=0)


def test_a_stopped_benchmark_keeps_everything_and_continues(folder, tmp_path, small_plan, monkeypatch):
    """The second process writes one accepted and one rejected measurement, and dies."""
    started, out = [], tmp_path / "out"

    def child(device, group, number, position, method, cells, _folder, _check, target):
        started.append((group, method, tuple(cells)))
        rows = [{"device": device, "group": group, "round": number, "method": method, "batch": b, "prompt": p, "accepted": not (len(started) == 2 and i == 1)} for i, (b, p) in enumerate(cells)]
        with target.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        return int(len(started) == 2), rows

    monkeypatch.setattr(latency, "start_block", child)
    with pytest.raises(SystemExit, match="The same command continues"):
        latency.run(out, folder, ("cpu",), check=False, rest=0)
    latency.run(out, folder, ("cpu",), check=False, rest=0)
    first, second, third = plan.order(plan.MAIN[0], 0)
    assert started == [("a", first, ((1, 32), (2, 128))), ("a", second, ((1, 32), (2, 128))), ("a", second, ((2, 128),)), ("a", third, ((1, 32), (2, 128))),
                       ("capacity", "static", ((1, 32),)), ("capacity", "static-full", ((1, 32),))]
    rows = read(out / "latency.jsonl")
    assert sum(r["accepted"] for r in rows) == 8 and sum(not r["accepted"] for r in rows) == 1
    assert len(json.loads((out / "latency_environment.json").read_text())["starts"]) == 2


def test_every_measurement_is_in_the_file_before_the_next_one_starts(tmp_path, monkeypatch):
    """The child of this test prints one measurement, waits until it can read it in the file, and then prints the next."""
    target, child = tmp_path / "latency.jsonl", tmp_path / "child"
    child.write_text(f"""#!{sys.executable}
import json, pathlib, time
print(json.dumps({{"accepted": False}}), flush=True)
target, end = pathlib.Path({str(target)!r}), time.time() + 10
while time.time() < end and not (target.exists() and target.read_text().endswith("\\\\n")):
    time.sleep(0.01)
print(json.dumps({{"accepted": True, "first": target.read_text() if target.exists() else ""}}), flush=True)
raise SystemExit(3)
""")
    child.chmod(0o755)
    monkeypatch.setattr(latency.sys, "executable", str(child))
    code, rows = latency.start_block("cpu", "a", 0, 0, "none", [(1, 32)], tmp_path, False, target)
    assert code == 3 and [r["accepted"] for r in rows] == [False, True] and rows == read(target) and rows[1]["first"] == '{"accepted": false}\n'


def test_a_rejected_measurement_is_repeated_after_cooling_down(folder, monkeypatch, capsys):
    states = iter([0, 2, 1, 0, 1])  # before; after the first try; twice while waiting; after the second try
    monkeypatch.setattr(latency, "read_conditions", lambda _: GOOD._replace(thermal=next(states)))
    monkeypatch.setattr(latency.time, "sleep", lambda _: None)
    latency.block("cpu", "a", 0, 0, "static", [(1, 32)], folder, check=True)
    first, second = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [first["accepted"], second["accepted"]] == [False, True] and [first["before"]["thermal"], second["before"]["thermal"]] == [0, 0]


@pytest.fixture(scope="module")
def medium(tmp_path_factory):
    """Large enough for caches of many MB: 128 MB for the whole context and a batch of 4."""
    pytest.importorskip("safetensors", reason='needs the "checkpoint" extra')
    from .tiny_checkpoint import write

    return write(tmp_path_factory.mktemp("medium"), GPTConfig(vocab_size=97, context=1024, width=512, depth=8, heads=8, mlp_width=512))


macos = pytest.mark.skipif(sys.platform != "darwin", reason="the counters exist only on macOS")


@macos
@pytest.mark.parametrize("method", METHODS)
def test_a_memory_measurement_names_every_kind_of_memory(folder, method):
    from .tiny_checkpoint import LONG

    found = memory.start_worker("cpu", method, 2, 128, folder)
    one_place = kv_bytes(LONG, 2, 1)  # 128 tokens and 64 new ones: the last one is never fed to the model
    assert found["cache_used_bytes"] == {"none": 0, "dynamic": 191, "static": 191}[method] * one_place
    assert found["cache_allocated_bytes"] == {"none": 0, "dynamic": 191, "static": 192}[method] * one_place
    assert found["weights_bytes"] == sum(p.numel() for p in GPT(LONG).parameters()) * 4 and found["threads"] == plan.THREADS
    assert min(found["footprint_prefill_peak_mb"], found["footprint_decode_peak_mb"], found["footprint_before_mb"]) > 0


@macos
def test_the_counter_of_the_cpu_sees_every_tensor():
    """In a process of its own, because leftovers of other tests are freed at any time."""
    code = """
import torch
from benchmarks.conditions import bytes_in_use
torch.ones(10 * 2**18)  # the first large tensor starts PyTorch's threads, which take memory of their own
before = bytes_in_use()
x = torch.ones(10 * 2**18)
with_x = bytes_in_use()
del x
print(with_x - before, bytes_in_use() - before)
"""
    grown, left = map(int, subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=latency.ROOT).stdout.split())
    assert grown == pytest.approx(10 * 2**20, rel=0.02) and abs(left) < 2**20


@macos
@pytest.mark.parametrize("method", [*METHODS, "static-full"])
def test_memory_in_use_grows_by_the_cache(medium, method):
    """At the end of the text, hardly anything but the cache may be left. Process memory does not show this: small tensors go into blocks that macOS
    already keeps for the process."""
    found = memory.start_worker("cpu", method, 4, 128, medium)
    left = found["after_bytes"] - found["before_bytes"]
    assert left == pytest.approx(found["cache_allocated_bytes"], abs=4 * 2**20)  # the libraries keep a few MB more for longer texts
    assert min(found["prefill_peak_bytes"], found["decode_peak_bytes"]) > found["before_bytes"] and found["decode_peak_bytes"] >= found["after_bytes"] - 2**20


@macos
def test_process_memory_shows_what_a_cache_reserves(medium):
    """macOS keeps freed blocks for later. Then a cache of 128 MB seems to cost nothing, and no cache at all seems to cost most.
    MallocLargeCache=0 stops this. It is not documented, so this test has to notice if a later macOS ignores it."""
    found = {m: memory.start_worker("cpu", m, 4, 128, medium) for m in ("none", "static", "static-full")}
    growth = {m: max(r["footprint_prefill_peak_mb"], r["footprint_decode_peak_mb"]) - r["footprint_before_mb"] for m, r in found.items()}
    before = [r["footprint_before_mb"] for r in found.values()]
    assert found["static-full"]["cache_allocated_bytes"] == 128 * 2**20 <= growth["static-full"] * 2**20 * 1.01
    assert growth["none"] < growth["static"] < growth["static-full"] / 2 and max(before) - min(before) < 10


@pytest.mark.skipif(sys.platform == "win32", reason="needs the resource module")
def test_the_pages_of_a_growing_tensor_are_calculated_right(monkeypatch):
    """For a batch of 4, one more token means 12,288 bytes more for the keys of a layer, or three quarters of a page of macOS."""
    from benchmarks import explain

    from .tiny_checkpoint import LONG

    monkeypatch.setattr(explain.resource, "getpagesize", lambda: 16384)
    assert [explain.pages(GPT2_SMALL, 4, n) for n in range(963, 970)] == [723, 723, 724, 725, 726, 726, 727]
    assert explain.pages(GPT2_SMALL, 4, 964, page_bytes=4096) == 4 * 723
    products = explain.matrix_products(GPT(LONG).eval(), 2)
    assert len(products) == 5 and all(len(t) == explain.SAMPLES and min(t) > 0 for t in products.values())
    steps = explain.page_faults(GPT(LONG).eval(), "dynamic", 1, 8)
    assert len(steps) == explain.STEPS - 4 and [s["tokens"] for s in steps] == list(range(13, 13 + len(steps))) and all(s["faults"] >= 0 for s in steps)


# --- Statistics -------------------------------------------------------------------------------


def row(method, number, decode, *, prefill=10.0, setup=0.0, accepted=True, batch=1, prompt=32, group="a"):
    return {"device": "cpu", "group": group, "method": method, "round": number, "batch": batch, "prompt": prompt, "accepted": accepted,
            "setup_ms": setup, "prefill_ms": prefill, "decode_ms": [float(decode)] * 63}


def test_the_values_of_a_cell_follow_from_its_samples():
    rows = [row("static", 0, 2, setup=1.0, batch=2), row("static", 1, 4, prefill=12.0, setup=1.0, batch=2), row("static", 1, 900, accepted=False, batch=2)]
    c = stats.cells(rows)["cpu", 2, 32, "static"]
    assert (c["rounds"], c["samples"], c["prefill_ms"], c["first_token_ms"]) == (2, 126, 11.0, 12.0)  # the rejected one is not used
    assert (c["token_ms"], c["token_p95_ms"]) == (3.0, 4.0)
    # 16 tokens are the first one and 15 steps: 1 + 10 + 30 and 1 + 12 + 60
    assert c["total_ms"] == {16: (41 + 73) / 2, 32: (1 + 10 + 62 + 1 + 12 + 124) / 2, 64: (1 + 10 + 126 + 1 + 12 + 252) / 2}
    assert c["tokens_per_second"] == pytest.approx((2 * 63 / 0.126 + 2 * 63 / 0.252) / 2)


def test_faster_needs_every_round():
    rows = [row("none", r, 30) for r in range(6)] + [row("static", r, 10) for r in range(6)]
    found = stats.compare(rows, "none", "static", 6)["cpu", 1, 32]
    assert found["token"] == {"ratio": 3.0, "lowest": 3.0, "highest": 3.0, "verdict": "faster"} and found["total"]["ratio"] == pytest.approx((10 + 63 * 30) / (10 + 630))
    assert stats.compare(rows, "static", "none", 6)["cpu", 1, 32]["token"]["verdict"] == "slower"
    rows[7] = row("static", 1, 31)
    assert stats.compare(rows, "none", "static", 6)["cpu", 1, 32]["token"]["verdict"] == "no clear difference"
    with pytest.raises(ValueError, match="all 6 rounds"):
        stats.compare(rows[1:], "none", "static", 6)


@pytest.mark.parametrize("other, verdict", [(1.03, "faster"), (1.015, "no clear difference"), (0.985, "no clear difference"), (0.97, "slower")])
def test_a_difference_below_two_percent_is_never_called_faster(other, verdict):
    rows = [row("none", r, 10 * other) for r in range(6)] + [row("static", r, 10) for r in range(6)]
    found = stats.compare(rows, "none", "static", 6)["cpu", 1, 32]["token"]
    assert found["verdict"] == verdict and found["ratio"] == pytest.approx(other)


def test_groups_are_not_mixed():
    rows = [row("static", 0, 10), row("static", 0, 99, group="capacity"), row("static-full", 0, 12, group="capacity")]
    assert stats.cells(rows, "main")["cpu", 1, 32, "static"]["token_ms"] == 10 and stats.cells(rows, "capacity")["cpu", 1, 32, "static"]["token_ms"] == 99
