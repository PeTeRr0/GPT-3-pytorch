"""The examples of the README, run exactly as they are printed there.

The first one needs no download and is run by CI after the README's install command, with the newest version of every package.
The second one needs the checkpoint: python -m pytest tests/external
"""
import contextlib
import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), flags=re.S)


def check(code: str) -> None:
    expected = [line.removeprefix("# ") for line in code.splitlines() if line.startswith("# ")]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "README.md", "exec"), {})
    assert expected and printed.getvalue().splitlines() == expected


def test_the_example_without_a_download_prints_what_the_readme_says():
    assert len(EXAMPLES) == 2 and "hub" not in EXAMPLES[0]
    check(EXAMPLES[0])
