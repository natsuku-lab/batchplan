"""Every Python block in the docs runs, from the repository's root as the guides assume."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
PAGES = [ROOT / "README.md", ROOT / "docs/python.md", ROOT / "docs/oracle.md"]
BLOCKS = [
    pytest.param(page, code, id=f"{page.name}:{i}")
    for page in PAGES
    for i, code in enumerate(BLOCK.findall(page.read_text()))
]


@pytest.mark.parametrize("page,code", BLOCKS)
def test_block_runs(page, code, monkeypatch):
    if page.name == "oracle.md":
        pytest.importorskip("mujoco")
        # Load the oracle from the checkout and batchplan from the installed wheel.
        monkeypatch.setattr(sys, "path", [*sys.path, str(ROOT / "python")])
    monkeypatch.chdir(ROOT)
    exec(compile(code, str(page), "exec"), {"__name__": "__docs__"})


def test_every_page_has_blocks():
    for page in PAGES:
        assert BLOCK.search(page.read_text()), f"{page.name} has a runnable Python example"
