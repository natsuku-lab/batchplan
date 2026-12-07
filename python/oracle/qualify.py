"""Qualifies the oracle's robot as `AGENTS.md` tells a user to, and checks it against MuJoCo.

    cd python && uv run --with mujoco python -m oracle.qualify [--write]

It fits the spheres afresh and prints, in order: which way the fingers point in each hand's frame
with the tool sites as the hands and with the turned frames the oracle uses; each link's spheres
as `qualify` measures them; what the default configuration touches in each scene; the hands'
poses against MuJoCo's sites; and every pair of links MuJoCo finds in contact, over random
configurations, that batchplan's spheres find clear. `--write` saves the spheres to
`oracle/assets/duo_collision.json`, which the oracle loads.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

import batchplan as bp
from oracle import duo
from oracle.description import Description

SAMPLES = 2000


def directions(robot: bp.Robot) -> str:
    """Each hand's finger direction, rounded, or `none` for a hand with no fingers to measure."""
    found = robot.qualify().finger_directions
    each = ("none" if d is None else f"({', '.join(f'{c:+.2f}' for c in d)})" for d in found)
    return ", ".join(each)


def scene_world(robot: bp.Robot, scene: Path) -> bp.World:
    """A scene as its file has it, with the links that always touch something."""
    world = bp.World.load(scene)
    for body in bp.World.bodies(scene):
        world.add_body(body, body.pose)
    world.add_always_touching(robot)
    return world


def mujoco_pairs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q: np.ndarray,
    qpos: np.ndarray,
    fingers: dict[str, float],
) -> set[frozenset[str]]:
    """The pairs of the robot's bodies MuJoCo finds touching at `q`, the fingers open."""
    data.qpos[:] = model.qpos0
    data.qpos[qpos] = q
    for name, value in fingers.items():
        data.qpos[model.joint(name).qposadr[0]] = value
    mujoco.mj_forward(model, data)
    pairs: set[frozenset[str]] = set()
    for k in range(data.ncon):
        contact = data.contact[k]
        if contact.dist < 0.0:
            a, b = (model.body(model.geom_bodyid[g]).name for g in (contact.geom1, contact.geom2))
            pairs.add(frozenset((a, b)))
    return pairs


def qualify(description: Description, scenes: list[Path], write: bool) -> None:  # noqa: FBT001
    """Prints a robot's qualification against MuJoCo, and writes its spheres if `write`."""
    options = description.options(fitted=False)
    sited = bp.Robot.load(
        description.robot,
        options.replace(ee_links=[hand.at for hand in description.hands], frames=[]),
    )
    print(f"fingers in the sites' frames: {directions(sited)}")

    robot = bp.Robot.load(description.robot, options)
    qualification = robot.qualify()
    print(f"fingers in the turned frames: {directions(robot)}")
    print(f"tips: {', '.join(f'{t * 1e3:.1f} mm' for t in qualification.tips)}")
    print(f"{'link':16} spheres tolerance overhang uncovered    gap thickness")
    for link in qualification.links:
        tolerance = "-" if link.tolerance is None else f"{link.tolerance * 1e3:.1f} mm"
        print(
            f"{link.link:16} {link.spheres:7} {tolerance:>9} {link.overhang * 1e3:5.1f} mm"
            f" {link.uncovered:9.1%} {link.gap * 1e3:4.1f} mm {link.thickness * 1e3:6.1f} mm"
        )
    model = robot.collision_model
    total = sum(len(s) for s in model.spheres.values())
    pairs = [(a, b) for a, others in model.self_collision_ignore.items() for b in others]
    print(f"{total} spheres; {len(pairs)} pairs of links never checked")

    device = bp.Device.cpu(robot)
    for scene in scenes:
        world = scene_world(robot, scene)
        worlds = device.upload([world])
        free, *_ = device.contacts(worlds, [0], [robot.default_q], 0.0)
        print(f"{scene.name} at the default configuration: {free or 'touches nothing'}")
    against_mujoco(description, robot, device)
    if write and description.collision_model is not None:
        model.save(description.collision_model)
        print(f"wrote {description.collision_model.name}")


def against_mujoco(description: Description, robot: bp.Robot, device: bp.Device) -> None:
    """Prints the hands' frames and the links' contacts against MuJoCo's.

    How far the hands' frames are from MuJoCo's sites, and the pairs of links MuJoCo finds in
    contact, over random configurations, that batchplan's spheres find clear.
    """
    fingers = {name: v for hand in description.hands for name, v in hand.joints.items()}
    mj = mujoco.MjModel.from_xml_path(str(description.robot))
    data = mujoco.MjData(mj)
    qpos = np.array([mj.joint(n).qposadr[0] for n in robot.joint_names])
    rng = np.random.default_rng(0)
    lower, upper = np.asarray(robot.lower), np.asarray(robot.upper)
    samples = rng.uniform(lower, upper, size=(SAMPLES, robot.dof)).astype(np.float32)

    worst = 0.0
    for q in samples[:200]:
        mujoco_pairs(mj, data, q, qpos, fingers)
        for hand, described in enumerate(description.hands):
            site = mj.site(described.at).id
            rotation = np.zeros(4)
            mujoco.mju_mat2Quat(rotation, data.site_xmat[site])
            sim = bp.Pose(data.site_xpos[site], rotation, scalar_first=True)
            sim = sim.mul_pose(described.frame.pose)
            ours = robot.ee_pose(q, hand)
            worst = max(worst, float(np.linalg.norm(np.subtract(sim.position, ours.position))))
    print(f"hand frames against MuJoCo's sites: {worst * 1e3:.3f} mm at most")

    worlds = device.upload([bp.World()])
    ours = device.contacts(worlds, [0] * SAMPLES, samples, 0.0)
    missed: dict[frozenset[str], int] = {}
    seen: dict[frozenset[str], int] = {}
    ignores = robot.collision_model.self_collision_ignore
    ignored = {frozenset((a, b)) for a, others in ignores.items() for b in others}
    for q, contacts in zip(samples, ours, strict=True):
        pairs = [c.parts for c in contacts if isinstance(c, bp.Contact.SelfCollision)]
        found = {frozenset(str(part) for part in parts) for parts in pairs}
        for pair in mujoco_pairs(mj, data, q, qpos, fingers):
            seen[pair] = seen.get(pair, 0) + 1
            if pair not in found:
                missed[pair] = missed.get(pair, 0) + 1
    print(f"MuJoCo finds {len(seen)} pairs of links in contact over {SAMPLES} configurations")
    for pair, count in sorted(missed.items(), key=lambda item: -item[1]):
        why = "ignored by the model" if pair in ignored else "checked, spheres clear"
        names = " / ".join(sorted(pair))
        print(f"  missed {names}: {count} of {seen[pair]} ({why})")
    if not missed:
        print("  batchplan finds every one")


def main() -> None:
    """Qualifies the oracle's robot, and writes its spheres with `--write`."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--write", action="store_true", help="save the fitted spheres")
    args = parser.parse_args()
    qualify(duo.DUO, [duo.TABLETOP, duo.ASSEMBLY], write=args.write)


if __name__ == "__main__":
    main()
