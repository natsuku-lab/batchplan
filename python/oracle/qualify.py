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

import mujoco
import numpy as np

import batchplan as bp
from oracle import robot as duo

SAMPLES = 2000


def directions(robot: bp.Robot) -> str:
    """Each hand's finger direction, rounded."""
    found = robot.qualify().finger_directions
    return ", ".join(f"({', '.join(f'{c:+.2f}' for c in d)})" for d in found)


def scene_world(robot: bp.Robot, scene) -> bp.World:
    """A scene as its file has it: the fixed obstacles, the bodies where the file puts them, and
    the links that always touch something."""
    world = bp.World.load(scene)
    shapes = [s for body in bp.World.bodies(scene) for s in body.at(body.pose)]
    world = world.replace(obstacles=[*world.obstacles, *shapes])
    return world.replace(touch=world.always_touching(robot))


def mujoco_pairs(model, data, q: np.ndarray, qpos: np.ndarray) -> set[frozenset]:
    """The pairs of the robot's bodies MuJoCo finds touching at `q`, the fingers open."""
    data.qpos[:] = model.qpos0
    data.qpos[qpos] = q
    for name, value in duo.FINGERS.items():
        data.qpos[model.joint(name).qposadr[0]] = value
    mujoco.mj_forward(model, data)
    pairs = set()
    for k in range(data.ncon):
        contact = data.contact[k]
        if contact.dist < 0.0:
            a, b = (model.body(model.geom_bodyid[g]).name for g in (contact.geom1, contact.geom2))
            pairs.add(frozenset((a, b)))
    return pairs


def main() -> None:
    """Prints the qualification, and writes the spheres with `--write`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="save the fitted spheres")
    args = parser.parse_args()

    sited = bp.Robot.load(
        duo.ROBOT,
        bp.RobotOptions(
            ee_links=[f"{side}_tcp" for side in duo.SIDES],
            lock_joints=duo.FINGERS,
            spheres=duo.SPHERES,
            sphere_tolerances=duo.TOLERANCES,
        ),
    )
    print(f"fingers in the sites' frames: {directions(sited)}")

    robot = duo.load(fitted=False)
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
    print(f"{total} spheres; {sum(len(v) for v in model.self_collision_ignore.values())} pairs ignored")

    pairs = [(a, b) for a, others in model.self_collision_ignore.items() for b in others]
    for side in duo.SIDES:
        within = [p for p in pairs if all(n.startswith(side) for n in p)]
        print(f"pairs of the {side} arm never checked: {len(within)}")
    across = [p for p in pairs if p[0].split("_")[0] != p[1].split("_")[0] and "base" not in p]
    print(f"pairs across the arms never checked: {len(across)} {across}")

    device = bp.Device.cpu(robot)
    for scene in (duo.TABLETOP, duo.ASSEMBLY):
        world = scene_world(robot, scene)
        worlds = device.upload([world])
        free, *_ = device.contacts(worlds, [0], [robot.default_q], 0.0)
        print(f"{scene.name} at the default configuration: {free or 'touches nothing'}")

    mj = mujoco.MjModel.from_xml_path(str(duo.ROBOT))
    data = mujoco.MjData(mj)
    qpos = np.array([mj.joint(n).qposadr[0] for n in robot.joint_names])
    rng = np.random.default_rng(0)
    lower, upper = np.asarray(robot.lower), np.asarray(robot.upper)
    samples = rng.uniform(lower, upper, size=(SAMPLES, robot.dof)).astype(np.float32)

    worst = 0.0
    for q in samples[:200]:
        mujoco_pairs(mj, data, q, qpos)
        for hand, side in enumerate(duo.SIDES):
            site = mj.site(f"{side}_tcp").id
            rotation = np.zeros(4)
            mujoco.mju_mat2Quat(rotation, data.site_xmat[site])
            sim = bp.Pose(data.site_xpos[site], rotation, scalar_first=True)
            sim = sim.mul_pose(duo.QUARTER_ABOUT_Y)
            ours = robot.ee_pose(q, hand)
            worst = max(worst, float(np.linalg.norm(np.subtract(sim.position, ours.position))))
    print(f"hand frames against MuJoCo's sites: {worst * 1e3:.3f} mm at most")

    worlds = device.upload([bp.World()])
    ours = device.contacts(worlds, [0] * SAMPLES, samples, 0.0)
    missed: dict[frozenset, int] = {}
    seen: dict[frozenset, int] = {}
    ignored = {
        frozenset((a, b)) for a, others in model.self_collision_ignore.items() for b in others
    }
    for q, contacts in zip(samples, ours):
        found = {frozenset(c.links) for c in contacts if isinstance(c, bp.Contact.SelfCollision)}
        for pair in mujoco_pairs(mj, data, q, qpos):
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
    if args.write:
        model.save(duo.COLLISION_MODEL)
        print(f"wrote {duo.COLLISION_MODEL.name}")


if __name__ == "__main__":
    main()
