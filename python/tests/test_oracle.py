"""The oracle still runs: a reach of both hands and a pick-and-place, in MuJoCo, on one seed.

The oracle itself is the test of the library (`python -m oracle`, a release check); this only
notices when the oracle breaks. It needs MuJoCo: `uv run --with mujoco pytest`.
"""

import pytest

pytest.importorskip("mujoco")

from oracle import duo  # noqa: E402 - only once MuJoCo is known to be there
from oracle.oracle import Oracle  # noqa: E402
from oracle.tasks import TASKS, run  # noqa: E402


@pytest.mark.parametrize("key", ["a", "b"])
def test_the_oracle_runs_a_task(key):
    oracle = Oracle(TASKS[key][1], duo.DUO, "cpu")
    result = run(oracle, key, 0, "cpu")
    assert result.success, result
    assert result.steps > 0 and result.planning_ms > 0.0, "it planned and ran in the simulator"
