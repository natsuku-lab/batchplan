"""Runs the oracle's tasks and prints what the simulator measured.

    cd python && uv run --with mujoco python -m oracle [--task a b ...] [--seed S] [--seeds N]
        [--device cpu|gpu|both] [--json results.json]

One line per task and run, then a summary table. Tasks are named by letter or by name; `j` is
`b` over 20 seeds. A task that fails for a reason the library owns is marked expected to fail in
the summary, with the finding's name (`EXPECTED`); the exit status is non-zero on any failure.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from oracle import duo
from oracle.description import Description
from oracle.oracle import Oracle
from oracle.tasks import TASKS, Result, Task, run

# Tasks that fail for a reason in the library: the finding's name, as the report names it.
EXPECTED: dict[str, str] = {}


def line(result: Result) -> str:
    """One run, on one line."""
    verdict = "ok  " if result.success else ("XFAIL" if result.expected else "FAIL")
    parts = [f"{verdict} {result.task:18} seed {result.seed:3} {result.device}"]
    if result.position_error is not None:
        parts.append(f"off {result.position_error * 1e3:6.1f} mm")
    if result.rotation_error is not None:
        parts.append(f"{result.rotation_error:.3f} rad")
    parts.append(f"track {result.tracking * 1e3:5.1f} mrad")
    parts.append(f"plan {result.planning_ms:7.0f} ms")
    parts.append(f"{result.steps} steps")
    if result.touched:
        parts.append(
            "touched " + ", ".join(f"{k} {v * 1e3:.1f} mm" for k, v in result.touched.items())
        )
    if result.error:
        parts.append(f"\n      {result.error}")
    for key, value in result.notes.items():
        if key != "trace":
            parts.append(f"{key}: {value}")
    return "  ".join(parts)


def summary(results: list[Result]) -> str:
    """Successes, measured numbers and planning time per task and device."""
    rows = [
        f"{'task':18} {'device':6} {'ok':>6} {'off (mm)':>9} {'track':>7} {'plan (ms)':>10}  note"
    ]
    groups: dict[tuple[str, str], list[Result]] = {}
    for result in results:
        groups.setdefault((result.task, result.device), []).append(result)
    for (task, device), runs in groups.items():
        ok = sum(r.success for r in runs)
        errors = [r.position_error for r in runs if r.position_error is not None]
        off = f"{1e3 * sum(errors) / len(errors):9.1f}" if errors else f"{'-':>9}"
        track = max(r.tracking for r in runs) * 1e3
        plan = sum(r.planning_ms for r in runs) / len(runs)
        note = f"expected: {runs[0].expected}" if runs[0].expected and ok < len(runs) else ""
        rows.append(
            f"{task:18} {device:6} {ok:>3}/{len(runs):<2} {off} {track:7.1f} {plan:10.0f}  {note}"
        )
    return "\n".join(rows)


def main(
    tasks: dict[str, tuple[str, Path, Task]],
    description: Description,
    expected: dict[str, str],
    alias: dict[str, tuple[str, int]] | None = None,
) -> int:
    """Runs the tasks asked for; non-zero when any run fails.

    `tasks` maps a key to a task's name, its scene and its function, as `oracle.tasks.TASKS`
    does; `expected` a key to the finding its task fails by; `alias` a key to another task's key
    and its seeds, as `j` is `b` over 20.
    """
    alias = alias or {}
    parser = argparse.ArgumentParser(description="Runs the oracle's tasks in MuJoCo.")
    names = {name: key for key, (name, _, _) in tasks.items()}
    parser.add_argument("--task", nargs="*", default=None, help="letters or names; all if none")
    parser.add_argument("--seed", type=int, default=0, help="the first seed")
    parser.add_argument("--seeds", type=int, default=None, help="seeds per task (1)")
    parser.add_argument("--device", choices=("cpu", "gpu", "both"), default="cpu")
    parser.add_argument("--json", default=None, help="write the results here")
    args = parser.parse_args()

    asked = args.task or list(tasks)
    plan: list[tuple[str, int]] = []
    for given in asked:
        key = names.get(given, given)
        if key in alias:
            plan.append((alias[key][0], args.seeds or alias[key][1]))
        elif key in tasks:
            plan.append((key, args.seeds or 1))
        else:
            parser.error(
                f"no task {given!r}: {', '.join(f'{k} ({n})' for k, (n, _, _) in tasks.items())}"
            )
    devices = ("cpu", "gpu") if args.device == "both" else (args.device,)

    robot = description.load()
    results: list[Result] = []
    for device in devices:
        oracles: dict[Path, Oracle] = {}
        for key, seeds in plan:
            scene = tasks[key][1]
            if scene not in oracles:
                oracles[scene] = Oracle(scene, description, device, robot)
            for seed in range(args.seed, args.seed + seeds):
                name, _, task = tasks[key]
                result = run(oracles[scene], name, task, seed, device)
                result.expected = expected.get(key)
                results.append(result)
                print(line(result), flush=True)
    print()
    print(summary(results))
    if args.json:
        with Path(args.json).open("w") as out:
            json.dump([asdict(r) for r in results], out, indent=2)
    return 0 if all(r.success for r in results) else 1


if __name__ == "__main__":
    sys.exit(main(TASKS, duo.DUO, EXPECTED, {"j": ("b", 20)}))
