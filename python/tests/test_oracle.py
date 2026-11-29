"""The oracle still runs: a reach of both hands and a pick-and-place, in MuJoCo, on one seed.

The oracle itself is the test of the library (`python -m oracle`, a release check); this only
notices when the oracle breaks. It needs MuJoCo: `uv run --with mujoco pytest`.
"""

import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

# The oracle sits beside the package source, outside the wheel. Its folder goes last on the path,
# so `batchplan` still resolves to the installed package (a wheel under test has no source tree's
# native module), and only `oracle` comes from here.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from oracle import duo
from oracle.oracle import Oracle
from oracle.tasks import TASKS, run


@pytest.mark.parametrize("key", ["a", "b"])
def test_the_oracle_runs_a_task(key):
    name, scene, task = TASKS[key]
    result = run(Oracle(scene, duo.DUO, "cpu"), name, task, 0, "cpu")
    assert result.success, result
    assert result.steps > 0 and result.planning_ms > 0.0, "it planned and ran in the simulator"
