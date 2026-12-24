"""The way from raw files to tables and figures, on made-up numbers. No number here was measured."""
import json
import re
import shutil

import pytest

pytest.importorskip("matplotlib", reason='needs the "report" extra')

from benchmarks import plan, report  # noqa: E402
from gpt_inference.cache import kv_bytes  # noqa: E402
from gpt_inference.config import GPT2_SMALL  # noqa: E402

MS = {"none": 40.0, "dynamic": 8.0, "static": 5.0, "static-full": 5.0}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    rows = []
    for number in range(plan.ROUNDS):
        for device in plan.DEVICES:
            for group in (*plan.MAIN, plan.CAPACITY):
                for method in group.methods:
                    for batch, prompt in group.cells:
                        step = MS[method] * batch * (1 + prompt / 1000) + number / 100
                        rows.append({"device": device, "group": group.name, "round": number, "method": method, "batch": batch, "prompt": prompt, "accepted": True, "problems": [],
                                     "setup_ms": 1.0 if "static" in method else 0.0, "prefill_ms": 50.0 * batch, "decode_ms": [step] * 63})
    rows.append({**rows[0], "accepted": False, "problems": ["thermal state 2"], "decode_ms": [9999.0] * 63})
    (out / "latency.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "latency_environment.json").write_text(json.dumps({"rounds": plan.ROUNDS, "environment": {"processor": "Made-up chip"}}))
    runs = []
    weights = 500 * 2**20
    for repeat in range(plan.REPEATS):
        for device in plan.DEVICES:
            for method, batch, prompt in [(m, *c) for c in plan.MEMORY_CELLS for m in plan.MAIN[0].methods] + [(m, *c) for c in plan.CAPACITY.cells for m in plan.CAPACITY.methods]:
                cache = {"none": 0, "dynamic": prompt + 63, "static": prompt + 64, "static-full": 1024}[method]
                allocated = kv_bytes(GPT2_SMALL, batch, cache)
                run = {"repeat": repeat, "device": device, "method": method, "batch": batch, "prompt": prompt, "new_tokens": 64, "threads": 4, "weights_bytes": weights,
                       "cache_allocated_bytes": allocated, "cache_used_bytes": kv_bytes(GPT2_SMALL, batch, prompt + 63) if cache else 0,
                       "footprint_before_mb": 660.0, "footprint_prefill_peak_mb": 900.0 + repeat, "footprint_decode_peak_mb": 800.0, "before_bytes": weights,
                       "prefill_peak_bytes": weights + allocated + 7 * 2**20, "decode_peak_bytes": weights + allocated + 3 * 2**20, "after_bytes": weights + allocated}
                runs.append(run)
    (out / "memory.json").write_text(json.dumps({"runs": runs}))
    shutil.copyfile(report.RESULTS / "parity.json", out / "parity.json")
    steps = [{"tokens": 964, "ms": 47.0, "faults": 10, "fits": True}, {"tokens": 965, "ms": 58.0, "faults": 17000, "fits": False}]
    (out / "explain.json").write_text(json.dumps({"matrix_products_ms": {"1": {"MLP": [4, 5, 6], "output layer": [2, 3, 4]}, "2": {"MLP": [24, 25, 26], "output layer": [6, 7, 8]}}, "page_faults": {"4 x 960": {"dynamic": steps, "static": steps[:1]}}}))
    report.main(["--results", str(out)])
    return out


def cells(text, *first):
    """The cells of the table row that starts with ``first``."""
    row, = (line for line in text.splitlines() if line.startswith("| " + " | ".join(first) + " |"))
    return [c.strip() for c in row.strip("|").split("|")][len(first) :]


def test_every_table_is_written_from_the_raw_results(results):
    data, text = report.load(results), (results / "tables.md").read_text()
    assert re.findall(r"^## (\w+)$", text, re.M) == list(report.TABLES)
    row = cells(report.TABLES["overview"](data), "CPU", "4", "960")
    assert row[0] == "314 ms" and row[3].startswith("**8.0 times as fast**") and row[4] == "288 MB"
    assert cells(report.TABLES["ratios"](data), "Apple GPU", "1 x 32")[2].startswith("1.60 (") and "faster" in cells(report.TABLES["ratios"](data), "Apple GPU", "1 x 32")[2]
    assert cells(report.TABLES["capacity"](data), "CPU", "1 x 32")[1] == "9%"
    assert cells(report.TABLES["rows"](data), "MLP, 12 times") == ["5.0 ms", "25.0 ms"] and cells(report.TABLES["rows"](data), "**All matrix products of one step**") == ["**8.0 ms**", "**32.0 ms**"]
    assert cells(report.TABLES["faults"](data), "4 x 960") == ["11.3 MB", "17,000 page faults, 58.0 ms", "10 page faults, 47.0 ms", "10 page faults, 47.0 ms"]
    assert cells(report.TABLES["memory"](data), "Apple GPU", "4 x 960", "Static cache") == ["288 MB", "288 MB", "295 MB, 7.0 MB", "291 MB, 3.0 MB"]


def test_a_rejected_measurement_is_named_and_not_used(results):
    data = report.load(results)
    first = data["latency"][0]
    row = cells(report.TABLES["rejected"](data), report.DEVICES[first["device"]], report.LABELS[first["method"]])
    assert row[1:] == ["1", "thermal state 2"] and max(c["token_ms"] for c in data["cells"].values()) < 1000


def test_figures_belong_to_the_results_they_were_drawn_from(results):
    record = json.loads((results / "figures.json").read_text())
    assert record["drawn_from"] == report.source_hashes(results) and record["figures"] == report.figure_hashes(results, record["figures"])
    assert all((results / name).stat().st_size > 10_000 for name in record["figures"])


def test_every_line_and_bar_shows_the_method_of_its_label(results, tmp_path, monkeypatch):
    data, figures = report.load(results), {}
    monkeypatch.setattr(report, "_save", lambda fig, title, note, path: figures.update({path.name: (fig, note)}))
    report.draw(data, tmp_path)
    name_of = {label: m for m, label in report.LABELS.items()}
    fig, note = figures["time.png"]
    assert "Made-up chip" in note and len(fig.axes) == 4
    for ax, (batch, device) in zip(fig.axes, ((1, "cpu"), (1, "mps"), (4, "cpu"), (4, "mps"))):
        assert len(ax.lines) == 3
        for line in ax.lines:
            assert list(line.get_ydata()) == [data["cells"][device, batch, p, name_of[line.get_label()]]["token_ms"] for p in line.get_xdata()]
    for ax, device in zip(figures["throughput.png"][0].axes, report.DEVICES):
        for bars in ax.containers:
            assert [b.get_height() for b in bars] == [data["cells"][device, b, 512, name_of[bars.get_label()]]["tokens_per_second"] for b in (1, 2, 4)]


def test_only_marked_places_of_a_page_are_replaced(results):
    data = report.load(results)
    page = "Before\n<!-- capacity -->\nold\n<!-- end -->\nAfter <!-- a remark -->"
    filled = report.fill_tables(page, data)
    assert filled.startswith("Before\n<!-- capacity -->\n| Device") and filled.endswith("<!-- end -->\nAfter <!-- a remark -->") and report.fill_tables(filled, data) == filled
    with pytest.raises(ValueError, match="unknown table 'capasity'"):
        report.fill_tables(page.replace("capacity", "capasity"), data)


def test_own_results_name_what_they_take_from_the_published_ones(results, tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", results)
    shutil.copyfile(results / "memory.json", tmp_path / "memory.json")
    report.main(["--results", str(tmp_path)])
    assert (tmp_path / "tables.md").read_text().startswith("Not measured here, but taken from the published results: latency.jsonl, latency_environment.json, parity.json, explain.json.")
    assert not (tmp_path / "figures.json").exists() and not (tmp_path / "latency.csv").exists()
