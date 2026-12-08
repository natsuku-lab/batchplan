"""Motions joined without a stop, and planner output as training data written to NumPy arrays."""

import json

import numpy as np
import pytest

import batchplan as bp
from conftest import devices

TABLE = bp.Obstacle.cuboid((0.4, 0.0, -0.02), (0.7, 0.8, 0.02))


def test_two_motions_join_without_stopping_between_them(tasks_robot):
    first = np.array(tasks_robot.default_q)
    first[0] = -1.0
    middle = np.array(tasks_robot.default_q)
    last = middle.copy()
    last[0], last[3] = 1.0, -2.0
    for device in devices(tasks_robot):
        worlds = device.upload([bp.World([TABLE])])
        problems = [bp.PlanProblem(0, first, middle), bp.PlanProblem(0, middle, last)]
        planned = list(bp.plan(device, worlds, problems))
        assert not any(isinstance(p, bp.PlanFailure) for p in planned), f"both plan on {device}"
        paths = [p.path for p in planned]
        (joined,) = bp.join(device, worlds, [bp.Sequence(0, paths, [0.1])])
        stretches = joined.paths
        assert len(stretches) == 1, f"one stretch, the join blended, on {device}"
        (radius,) = joined.blends
        assert radius is not None and 0 < radius <= 0.1, radius
        trajectory = bp.Trajectory(tasks_robot, stretches[0])
        apart = sum(bp.Trajectory(tasks_robot, p).duration for p in paths)
        assert trajectory.duration < apart, "sooner than with a stop between"
        samples = trajectory.sample(100.0)
        np.testing.assert_allclose(samples.positions[0], first, atol=1e-5)
        np.testing.assert_allclose(samples.positions[-1], last, atol=1e-5)
        # Where it passes the join, nearest the middle, it is moving.
        seam = np.argmin(np.linalg.norm(samples.positions - middle, axis=1))
        assert np.linalg.norm(samples.velocities[seam]) > 0.05, "it stops at the join"
        q = samples.positions
        assert not any(device.contacts(worlds, [0] * len(q), q, 0.0)), "it stays clear"


def test_independent_paths_keep_their_dwells_and_report_colliding_parts(tasks_robot):
    device = bp.Device.cpu(tasks_robot)
    start = tasks_robot.default_q
    goal = start.copy()
    goal[0] += 0.2
    path = np.stack([start, start, start, (start + goal) / 2, goal, goal, goal])
    worlds = device.upload([bp.World(), bp.World([bp.Obstacle.sphere((0, 0, 0), 2.0)])])
    steps = [bp.PathStep(path), bp.PathStep(path[::-1], 0.7)]
    good = bp.Together.from_steps([steps])
    blocked = bp.Together([path], world=1)
    motion, conflict = bp.together(device, worlds, [good, blocked])
    assert isinstance(motion, bp.Coordinated)
    assert motion.starts[0][1] >= motion.finishes[0][0] + 0.7 - 1e-5
    np.testing.assert_allclose(motion.trajectory.end, start, atol=1e-5)
    assert isinstance(conflict, bp.Conflict) and conflict.contacts
    assert isinstance(conflict.contacts[0], bp.Contact.World)
    with pytest.raises(bp.InputError):
        bp.together(device, worlds, [bp.Together([path, path])])


def test_demonstrations_and_their_recoveries_export_as_arrays(tasks_robot, tmp_path):
    down = (1.0, 0.0, 0.0, 0.0)
    goals = [bp.IkProblem(0, bp.Pose((0.5, y, 0.25), down)) for y in (-0.2, 0.0, 0.2)]
    options = bp.datagen.DemoOptions(recovery=bp.datagen.RecoveryOptions(per_trajectory=2))
    for k, device in enumerate(devices(tasks_robot)):
        exported(device, goals, options, tmp_path / str(k))


def exported(device, goals, options, root):
    """Demonstrations of `goals` on `device`, written under `root` and read back."""
    robot = device.robot
    worlds = device.upload([bp.World([TABLE])])
    demos = bp.datagen.demonstrations(device, worlds, goals, options)
    nominal = [d for d in demos if isinstance(d.origin, bp.datagen.Origin.Nominal)]
    recoveries = [d for d in demos if isinstance(d.origin, bp.datagen.Origin.Recovery)]
    assert len(nominal) == len(goals) and recoveries, demos
    for r in recoveries:
        parent = demos[r.origin.parent]
        assert isinstance(parent.origin, bp.datagen.Origin.Nominal)
        # It starts off the nominal path, which it then rejoins at the goal.
        off = np.linalg.norm(parent.trajectory.positions - r.trajectory.positions[0], axis=1)
        assert off.min() > 0.05, f"a recovery starts {off.min()} rad from its parent's path"
        assert r.goal == parent.goal

    bp.npy.export(root, robot, worlds, demos, bp.npy.ExportOptions(metadata={"seed": 7}))
    episodes, dof = len(demos), robot.dof
    steps = max(len(d.trajectory) for d in demos)
    shapes = {
        "positions": (episodes, steps, dof),
        "velocities": (episodes, steps, dof),
        "gripper": (episodes, steps, robot.hands),
        "carried": (episodes,),
        "carried_pose": (episodes, steps, 7),
        "task": (episodes,),
        "length": (episodes,),
        "kind": (episodes,),
        "parent": (episodes,),
        "world": (episodes,),
        "goal_pose": (episodes, 7),
    }
    for name, shape in shapes.items():
        assert np.load(root / f"{name}.npy").shape == shape, name
    kind, parent = np.load(root / "kind.npy"), np.load(root / "parent.npy")
    recovering = [isinstance(d.origin, bp.datagen.Origin.Recovery) for d in demos]
    np.testing.assert_array_equal(kind, recovering)
    np.testing.assert_array_equal(parent[kind == 1], [r.origin.parent for r in recoveries])
    first = np.load(root / "positions.npy")[:, 0]
    np.testing.assert_allclose(first, [d.trajectory.positions[0] for d in demos])
    assert json.loads((root / "meta.json").read_text())["seed"] == 7


def test_sequence_finishes_iterating_before_checking_path_shapes():
    def paths():
        yield [0]
        raise RuntimeError("no second path")

    with pytest.raises(RuntimeError, match="no second path"):
        bp.Sequence(0, paths(), [])
