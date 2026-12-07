# Planning

Planning in batchplan is three steps. IK and planning are batched calls on a [`Device`](devices.md); timing runs on each path:

1. **IK** (`solve_ik`) turns target poses into joint configurations. `plan` runs it itself for a goal given as a pose.
2. **Planning** (`plan`) finds a collision-free path from a start to a goal, a configuration or the hand's pose (the straight line, bent if an obstacle only grazes it, else RRT-Connect), then shortens and smooths it into a B-spline. Trajectory optimization can polish it further.
3. **Timing** (`Trajectory::try_new`) turns the path into a trajectory a controller can run, within the robot's velocity, acceleration and jerk limits.

Every call takes many problems, each naming its world, so one call can cover thousands of scenes.

```rust,no_run
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    Device, Error, PlanOptions, PlanProblem, Pose, Robot, RobotOptions, Trajectory, World,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load(
        "assets/ur5e/ur_description/urdf/ur5e.urdf",
        &RobotOptions::default(),
    )?;
    let device = Device::cpu(&robot)?;
    let worlds = device.upload(&[World::default()])?;

    // Several targets in one call; each problem names its world.
    let down = Quat::from_rotation_x(std::f32::consts::PI);
    let targets = [Vec3::new(0.4, 0.2, 0.3), Vec3::new(0.3, -0.3, 0.4)];
    let problems: Vec<PlanProblem> = targets
        .iter()
        .map(|&p| PlanProblem::new(robot.default_q(), Pose::new(p, down)))
        .collect();
    let result = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default())?;

    // One answer per problem, in its place in the batch: its path, or why it has none.
    for (i, planned) in result.iter().enumerate() {
        match planned {
            Ok(planned) => {
                let trajectory = Trajectory::try_new(&robot, planned.path, 1.0)?;
                println!("problem {i}: {:.2} s", trajectory.duration());
            }
            Err(why) => println!("problem {i}: {why}"),
        }
    }
    Ok(())
}
```

## Inverse kinematics

`solve_ik` runs damped least squares from many seeds per target (64 by default, 30 steps at most), with the collision gradient projected into the Jacobian's null space so seeds slide away from obstacles without leaving the target. Every seed takes the first `screening` steps (8); then only `kept` of each problem's (4) take the rest: the seeds not yet at their targets, the nearest first, then seeds that have arrived, most of which stay at rest. Collision-free seeds go before the others where the steps push away from collisions; with `collision_step: 0`, or a robot without collision spheres, whether a seed collides after the screening says little about where it ends, and the seeds go by their errors alone. Most seeds that will arrive have by then, so the remaining steps go where they still matter, and the others are returned as the screening left them. On a GPU all of it is one round trip, and a small call of up to 64 steps one submission. `screening: 0` gives every seed every step, as more than 32,768 seeds per problem get. A step that would move no joint by more than 1e-6 rad is not taken, so a seed that has come to rest stays exactly there, and CPU threads skip the rest of its steps. A seed succeeds when it is within `position_tolerance` (1 mm) and `rotation_tolerance` (0.01 rad) of the target and collision-free. A target past the hand's reach bound by more than those tolerances ([what a hand can reach](robots.md#kinematics)) takes no steps at all, so a pose out of reach costs `solve_ik` little more than drawing its seeds: no configuration reaches it, its seeds come back where they start, measured there as with `iterations: 0`, and the call's other problems solve to the bit as they would beside it solved in full. With a tool offset (`IkProblem::tool_offsets`, `for_held`), the tolerances are read at the tool while the steps drive the hand's IK frame, so a tool pose an arm can reach may still be missed ([tool offsets](#moving-the-hand-along-a-path)).

- `IkProblem::new(world, target)` targets a one-handed robot's hand from the default pose; the fields below cover the rest.
- `ik.at(problem)` is the problem's answer: its solutions (`IkSolutions`), or `None` where no seed reached the targets collision-free. `best()` is the solution with the most obstacle clearance; `ik.seeds(problem)` says how each seed ended, solution or not (`IkSeed`, its `success` set for each solution). `at` panics past the last problem.
- `IkProblem::seed` starts seed 0 from a configuration you give (the robot's current state, say) instead of the default pose, and `solutions.nearest(&q)` returns the solution nearest `q`. Together they keep short moves on the same IK branch, as `pick` and `place` do at the grasp and where the hand lets go.
- `ik::failures(&device, &worlds, &problems, &ik, &options)` says why each problem has no solution, `None` for solved problems. Where no seed reached the targets, diagnosis solves again without the collision push. This costs another solve of those problems only when diagnosis is called. A target past the reach bound, which took no steps, is solved there too, whatever `collision_step`, to measure how near each hand comes.
  - `Unreachable { hands }` means no seed reached the targets even without the push. A target may be beyond the arm's reach or a joint limit, or need more seeds or iterations. Each hand gives its target, position and rotation errors, and whether it converged. Of the hands that missed, the one with the largest error is measured at the seed nearest all targets. The others missed at every seed.
  - `Collides { contacts }` names what the reaching seed with the most clearance collides with.
  - `ReachedWithoutPush { hands, configuration }` gives the original hand errors and the free joint configuration found without the push. Use it as a joint goal or IK seed, or lower `collision_step` or the collision margin.
- `IkProblem::targets` gives each of the robot's hands (`RobotOptions::ee_links`) a target pose, or `None`. Each step solves every targeted hand's damped least squares and pushes the collision gradient out of their Jacobians' row spaces. Hands that share joints, such as two arms on a mobile base or a torso, solve as one system; solved alone, each would move the shared joints for itself in full. A hand without a target holds its arm: in every seed, the joints only that hand moves stay where the seed has them. So one arm can reach while the other waits, or both can reach at once and keep clear of each other. `IkProblem::hold` holds named joints the same way, even where a targeted hand moves on them: a mobile base placed beside a table stays there while its arms reach, as `PlanProblem::hold` keeps the arms still while the base drives.

## Planning a path

`PlanProblem::new(world, start, goal)` plans from rest with every joint free to move; set the other fields on top of it (`PlanProblem { hold, ..PlanProblem::new(world, start, goal) }`). `holding` plans with an object in a hand, each problem its own ([holding objects](robots.md#holding-objects)); `IkProblem` and `ToolPath` take it too.

A goal (`Goal`) is a configuration or the hands' poses. `PlanProblem::new` takes a `Pose` for a one-handed robot, and `Goal::Poses` takes a pose or `None` per hand (`RobotOptions::ee_links`); for `None`, the joints only that hand moves stay where `start` has them. `plan` solves IK for every pose goal of the call in one batch, seeded from each start and around it, keeping its `hold`, its `holding` and its `constraints` (`PlanOptions::goal_ik` sets the seeds, iterations and tolerances): seed `s` of `n` draws each joint the targets move within `s / (n - 1)` of its range of the start, so the spreads grow evenly to the whole range, as `solve_ik` draws every seed. Where the seed at the start falls short of the poses, as against a joint limit, seeds near it still come to solutions near it, and an arm whose hand is at its pose already stays about where it is. The path ends at the collision-free solution nearest the start, counting each solution at its nearest whole turn, as the path reaches it ([goals a turn away](#goals-a-turn-away)). Poses no seed reaches collision-free are solved again with four times the seeds, up to sixteen times: in clutter, more seeds reach what the first miss. If no seed of the last round reaches a problem's poses and its diagnostic retry without the collision push finds free solutions, the same constraints and distance to the start decide which one to plan to. The first round counts toward a `time_budget` and always runs; later rounds do not start once the budget has passed, and their problems fail as `OutOfTime`. `PlanResult::problems` keeps the goals as given. To choose among the solutions yourself, by clearance or by branch, solve IK ([above](#inverse-kinematics)) and plan to the configuration.

A plan into a grasp ends with the fingers around the object: let the hand touch it ([allowed contacts](perception.md#allowed-contacts)), and the rest of the arm still keeps clear of it.

`PlanProblem::hold` lists joints that stay where `start` has them, such as the other arm of a two-armed robot while one arm moves (`robot.hand_joints(hand)` lists an arm's); `goal` must have the same values there. The search samples and bends only the other joints, no goal equivalent turns a held joint, and optimized paths are put back on the held values before they are checked, so every control point keeps them.

`plan` runs every problem as its own search, whole on one CPU thread, with the searches in parallel on either device, as VAMP does (Thomason, Kingston and Kavraki, 2024):

1. **The straight line** to each of the goal's equivalents (below) is tried first.
2. **A bent line.** If every straight line collides, the one to the nearest goal is bent: the stretch from where it first collides to where it last does moves 0.05 rad aside, across the line along each joint's axis in turn, both ways, then 0.1, 0.2 and 0.4 rad. The first bend whose edges are free is the path. So a line that an obstacle only grazes keeps its route instead of taking the detour a search would find. Bending costs no measurable time.
3. **RRT-Connect** grows a tree from the start and one from the goals, in turn, toward Halton samples. The first samples lie in a tube around the straight line to the nearest goal: 0.4 rad across it (along each axis across it) and past its ends, doubling every 64 samples until it spans the joint ranges. So the route found stays near the straight line where such a route exists, as cuRobo's roadmap does by sampling an ellipsoid around it; samples from the whole space find detours that shortcuts cannot undo. Extensions step at most `rrt.range` (1 rad), and dynamic domains skip samples far from any node that recently failed. A search gives up after up to 500 samples from the joint ranges keeping its clearance and `rrt.max_iterations` (10,000) more without it (see Clearance, below); the tube's samples come on top.
4. **Shortcutting and smoothing** run for up to `shortcut.passes` passes (3). Each pass replaces waypoints with the longest free edge, splits every edge, and moves each waypoint a quarter of the way toward its neighbours where both new edges stay free. With `shortcut.straighten` (on), after the first pass's shortcuts each joint in turn is straightened where that shortens the path by at least `shortcut.min_change`: it changes at one rate along the whole path while the other joints keep theirs, as in HPP's partial shortcut. That removes a joint's swing out and back (a wrist's, say), which shortcuts between whole configurations keep.
5. **A B-spline** follows the path, with `control_points` control points (24). The first and last three are pinned to the start and goal, so it starts and ends at rest. The others spread along the smoothed path by arc length, so the curve is smooth and cuts the path's corners. Where it fails, it is made to pass through the waypoints nearest the failures, each eased into the widest blend around its corner that keeps the curve valid (as in OpenRAVE's smoother); a corner no blend clears keeps a stop there. A spline that still fails is repaired by up to ten steps of trajectory optimization, and a path that still has none, too long or winding for its control points, is fitted again with twice as many. So a searched path in `PlanResult::paths` may have more than `control_points`. Optimized seeds keep `control_points`, and a problem whose spline grew is optimized even near the straight line. [Architecture](architecture.md#planning-a-path) gives the steps in full.

**Checking edges.** An edge is collision-checked at evenly spaced states, `rrt.resolution` (1/32 rad; at least 1e-4) apart, eight at once in SIMD lanes: spread over the edge, then stepping back, so a collision anywhere is found early. [Architecture](architecture.md#searches) describes the cheaper tests that skip most of the work.

**Clearance.** A path that only just clears the spheres can graze the meshes where the spheres leave them uncovered. So RRT-Connect keeps `rrt.clearance` (1.5 cm) from obstacles, and shortcuts keep `shortcut.clearance` (1 cm). Both shrink to zero within `clearance_ramp` (0.5 rad) of the start and the goals, since paths often start or end in contact, as at a grasp. The search's wider clearance finds routes through open space, which clear the meshes more often; the shortcuts' narrower one lets the path pull tight. If RRT-Connect finds no path within 500 samples, it continues from the same trees without its clearance for up to `rrt.max_iterations` samples more, so narrow passages stay passable. Splines keep the shortcuts' clearance first, then a 2 mm margin (or the shortcuts' clearance, if smaller), so the curve cannot graze an obstacle between the samples it is checked at. They keep 2 mm between the robot's links too, ramped from the ends alike, which the searches and the shortcuts keep none of: a curve cutting a corner past what the other hand holds would otherwise pass into it between its samples. A last round keeps nothing there, so a path the shortcuts pulled tight against the robot itself, or a moving start's curve, still has its spline; such a spline can dip micrometres into the robot or what it holds between its samples.

**Validation.** Each spline candidate is sampled at least `validate_substeps` times per span, no farther apart than `shortcut.resolution`, and checked for world and self-collision and joint limits. `result.at(problem)` is the problem's answer: the shortest valid path (`Planned { path, valid, length }`), or why it has none; `result.seeds(problem)` gives every seed's path, the searched one first.

### Trajectory optimization (optional)

`PlanOptions::seeds` (0 by default) adds trajectory optimization of that many seeds per problem, batched on the device:
- **Seeds.** The first starts from the searched spline, the second from the straight line to the goal, as cuRobo's first attempt does. Further seeds run straight to the goal's equivalents, or bend through random via points. Problems searched to within 2% of the straight line are not optimized, since no seed could be much shorter; their seeds stay invalid.
- **Cost.** Length and smoothness, as squared differences of the control points (weighted `velocity_weight`, 10) and squared second differences (`acceleration_weight`, 5), plus a collision cost for the world and for self-collision, sampled along the curve (`samples_per_span` points per span) and active within `collision.margin` (1.2 cm) of an obstacle and `collision.self_margin` (1 cm) between links.
- **Optimizer.** L-BFGS (`iterations`, 100, remembering `history` steps). Each iteration prices four step sizes along the L-BFGS direction in one batched pass and keeps the cheapest.

Repairing a stuck spline (above) uses the same optimizer with its own settings, whatever these options say: ten steps, smoothness weighted over length (`acceleration_weight` 50, `velocity_weight` 2) and a 2 cm margin. These repair more splines than the length-favouring weights do.

Optimized seeds are validated as the searched path's spline is checked: at the same samples, keeping the margin from the world it keeps away from its ends (2 mm, or `shortcut.clearance` if less) and 2 mm between links; unlike the searched spline, they have no last round that keeps nothing between links, and their lengths are measured at those samples too. `best` picks the shortest valid one of all. Optimization trades additional solve time for shorter paths; measure it on the intended workload with `PlanOptions::seeds` and the [benchmark commands](benchmarks.md#reproducing).

### Goals a turn away

Continuous joints are unbounded, and joints whose range spans more than a turn (the UR5e's ±2π) reach the same pose at angles a turn apart. Goals are reached at whichever equivalent is nearest or free: the search takes them all as its goal set, and continuous joints step and measure the short way round. On the UR5e, a goal whose shoulder has turned past the table below is reached the long way round when the short way is blocked.

### Measured starts at joint limits

Starts outside the joint limits are input errors by default. A measured state just past a stop can opt into correction with `PlanOptions { start_limit_tolerance: 0.001, ..Default::default() }`: each bounded joint at most that far outside its limits is clamped to the nearest limit, in radians or meters for prismatic joints. A larger violation is an `Error::Input` naming the joint and value. The tolerance must be finite and nonnegative; zero keeps strict validation. Continuous joints keep their values, including whole turns, and a nonfinite start is always refused.

Correction happens before IK, collision and constraint checks. Goals, held-joint rules and start velocities and accelerations remain unchanged: a joint goal still needs to be within its limits and to agree with the corrected start on held joints, and a moving start still needs a feasible path. The caller's inputs stay intact; the path starts from the corrected start. `ToolPathOptions::start_limit_tolerance` does the same for `follow`, whose hand path starts at the corrected configuration. `pick`, `place` and `handover` use `TaskOptions::plan.start_limit_tolerance` for their initial states, even when a task omits its transit. Python uses the same options, for example `bp.PlanOptions(start_limit_tolerance=0.001)`.

### Time budgets and determinism

`PlanOptions::time_budget` stops every search and the optimization once it passes, and returns the valid paths found so far. Without a budget nothing checks the clock, and two runs give bit-identical results, on either device. A plan to a pose ends where IK solves it, and a GPU rounds IK unlike the CPU, and by the batch's size, so its plan there can end slightly away from the CPU's and from the same problem's in another batch.

### Why a problem failed

Where a problem has no valid path, `result.at(problem)` is why (`PlanFailure`): the first thing that stopped it. It prints as a sentence (`Display`), and a `match` names each case:

| `PlanFailure` | What stopped it | What to try |
|---|---|---|
| `StartCollides { contacts }` | the start collides, with what `contacts` lists | plan from a free state; a link that always touches the table needs a [touch](perception.md#allowed-contacts) |
| `GoalCollides { contacts }` | the goal collides, and so does every equivalent a turn away; for a pose goal, IK reaches the poses only in collision | another IK solution or goal |
| `GoalUnreachable { hands }` | no IK seed reaches the goal's poses within the tolerances, keeping the held joints and constraints; `hands` gives each targeted hand as the nearest seed left it | a pose within reach of the hands not `converged`, or more `goal_ik` iterations; with every hand converged, constraints a solution can keep |
| `NoPath` | the search drew `rrt.max_iterations` samples without joining start and goal | more samples, or the way is blocked |
| `NoSpline` | a path was found, but no spline along it checked valid or followed the start's motion | more `control_points`, or a start moving slower |
| `OutOfTime` | the `time_budget` ran out first | a longer budget |

Each contact (`Contact`) names a part of the robot (`RobotPart`: a link by name, or what a hand holds) and what it comes near (`WorldPart`: an obstacle, or in a task's stop the object it sets down or hands over, or what rides on it), or two parts of the robot, with the signed distance between them; it prints as a sentence. `device.contacts(&worlds, &item_world, &q, within)` lists them for any batch of configurations, nearest first, as the checks see them: touches, links no joint moves and ignored pairs are left out. Both devices compute them exactly on the CPU, so they list the same. `pick` and `place` report a candidate's contacts too (below), and `follow` the contacts of a straight move's step that collides (`ToolPathStop::Collision { contacts, .. }`). `device.contacts_holding(.., &holding)` lists them for configurations that hold objects (a `Held` or `None` per item), on the device that holds nothing: what a held object comes near is under `RobotPart::Held(Hand(0))`.

## Constraints along the path

A `HandConstraint` bounds where a hand may be at every point of a plan, as a cup or a tray must be carried: its z axis within a cone (its tilt), its turn about that axis (its twist), and its origin within a box, in the world or in another hand's frame. `HandConstraint::new(hand, pose)` leaves all three free; set the ones that matter. `PlanProblem::constraints` takes any number of them, on any hands. For a vertical grasp descent with a selected wrist orientation, [`PlanProblem::with_vertical_approach`](oracle.md#replanning-a-vertical-approach) bounds each targeted hand at once.

```rust,no_run
use std::f32::consts::PI;

use batchplan::glam::{Quat, Vec3};
use batchplan::{
    Device, Error, Hand, HandConstraint, IkOptions, IkProblem, PlanOptions, PlanProblem, Pose,
    Robot, RobotOptions, World,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load("assets/franka/franka_panda.urdf", &RobotOptions::default())?;
    let device = Device::cpu(&robot)?;
    let worlds = device.upload(&[World::default()])?;
    let o = IkOptions::default();
    // The gripper pointing straight down, then 40 cm across, by IK from where it starts.
    let down = Quat::from_rotation_x(PI);
    let here = IkProblem::new(Pose::new(Vec3::new(0.4, -0.2, 0.3), down));
    let ik = batchplan::solve_ik(&device, &worlds, &[here], &o)?;
    let Some(start) = ik.at(0).map(|solutions| solutions.best().to_vec()) else {
        return Ok(());
    };
    let there = IkProblem {
        seed: Some(start.clone()),
        ..IkProblem::new(Pose::new(Vec3::new(0.4, 0.2, 0.3), down))
    };
    let ik = batchplan::solve_ik(&device, &worlds, &[there], &o)?;
    let Some(goal) = ik.at(0).map(|solutions| solutions.nearest(&start).to_vec()) else {
        return Ok(());
    };
    // Within 5° of straight down all the way, turning freely about the vertical.
    let level = HandConstraint {
        tilt: 5f32.to_radians(),
        ..HandConstraint::new(Hand(0), Pose::new(Vec3::ZERO, down))
    };
    let problem = PlanProblem {
        constraints: vec![level],
        ..PlanProblem::new(start, goal)
    };
    let result = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default())?;
    println!("carried level: {}", result.at(0).is_ok());
    Ok(())
}
```

- **What it bounds.** Each bound is measured from `pose`, in the world. `tilt` is the angle between the hand's z axis and `pose`'s: a cone, which "within 5° of upright" means, rather than a box on roll and pitch, which allows 7.07° at its corners and is singular at a pitch of ±90°. `twist` is how far the hand turns about its z axis once its tilt is taken out (the swing-twist decomposition); a hand tilted half a turn has no such turn, so a bounded twist needs a tilt bound of at most π/2. `position` is how far the hand's origin may be from `pose.position` along each world axis. Infinity leaves an axis of the box free, and π or more an angle. Bounds below what IK solves to (1 mm, 0.01 rad) count as those, so a goal IK solved for the pose keeps a constraint pinned to it.
- **Relative to another hand.** With `relative_to: Some(other)`, `pose` and the bounds are in that hand's frame and move with it, the box along its axes, as MoveIt's constraints take a link's frame. Two hands holding one tray pin the second hand where it holds it in the first's frame, `HandConstraint { relative_to: Some(0), position: Vec3::ZERO, tilt: 0.0, twist: 0.0, ..HandConstraint::new(1, place) }` with `place` the first hand's pose inverted times the second's at the start, and keep the first upright to carry the tray level. The floors double (2 mm, 0.02 rad): both hands' IK errors add. A problem that holds the tray with both hands (`Held::also`) keeps this pin by itself, with the tray as a collision body ([holding objects](robots.md#holding-objects)).
- **The ends.** The start and the goal must keep their constraints; an input error names the bound broken and by how much. `Robot::breach(constraints, q)` runs the same test, to drop IK goals that break them before planning. Take them from one IK branch: on the example's reaches, a start IK placed with the Panda's third joint at its limit, the arm wound the other way round its base, reaches only a few of the goals inside the zone even with 100,000 samples, since unwinding the arm with the gripper upright leaves the zone; from the solution nearest the ready pose, all 53.
- **How it plans.** As CBiRRT does, by projection. RRT-Connect's extensions and connections walk toward their targets in hops of eight `rrt.resolution` steps (0.25 rad), one SIMD pass each. Each hop is projected back inside the bounds by damped least squares on the bounds it breaks, through the Jacobians of the hand and of the hand it is relative to. Projection lands a little inside (half the bound, up to 1 cm and 2°), so the edges between hops have room to bulge. The straight line comes first, then its projected walk, before any sampling. Shortcuts and smoothing keep the constraints too, and a smoothed waypoint is projected back inside before it is checked. Under a bound below 2 cm or 4°, twice that room, as for a hand pinned in another's frame, straight shortcuts mostly leave it: from a waypoint whose straight shortcuts stop short of the end, shortcutting walks projected toward farther waypoints, the end first, halving a hop whose edge bulges out at its middle, and keeps a walk that arrives shorter.
- **The guarantee.** Every state a search, a shortcut or a spline is checked at is tested against the bounds as given, in the SIMD lanes beside the collision test, so the returned path keeps them wherever it is checked: at `shortcut.resolution` along searched paths, their splines and optimized seeds (and at least `validate_substeps` per span along a spline). Between those states a path may stray past a bound by a hair.
- **The spline.** The spline's control points are fitted so that the curve passes through points along the path rather than near them, clamped to the joint limits: its gap from the path falls with the fourth power of their spacing rather than the square. Under a bound below 2 cm or 4°, each point is projected inside the bounds first, since one on a straight edge between waypoints can leave them. So the usual 24 control points follow a long, curved constrained path within 1°, and a long carry with one hand pinned in the other's frame. A path too long for them gets more (step 5 above).
- **Optimization.** With `seeds`, trajectory optimization keeps the constraints as a cost, as cuRobo and TrajOpt do: the squared distance past each bound projection lands within, at every optimizer sample, on the CPU and the GPU alike. An optimized seed is kept only where every validation sample keeps the bounds as given. On the upright reaches below, 4 seeds shorten 25 of 53 paths and their mean length by 2.5%; on two arms carrying a tray, the mean length by 4%. Splines too short to follow a path are repaired the same way. On a GPU, the first constrained optimization a device runs builds its kernels (0.7 s on the M4 Pro the first time, 5 ms once the driver has cached them), which a time budget does not cover.
- **Everywhere a path is planned.** `join` keeps a `Sequence`'s constraints in every blend, and a join whose blends all break them stops. `pick` and `place` keep theirs along the transit, as MTC's Connect stage takes path constraints; a candidate whose move in begins where they break stops at the transit. `Follower` keeps `FollowerOptions::constraints` in its replans, and stops where a replan would start outside them. `follow` and `servo` set the hand's path themselves and take none.
- **What it costs.** A constrained problem takes longer than a free one alone, and a batch of them longer still, since constrained searches take no help from idle threads ([Benchmarks](benchmarks.md#constraints-along-the-path), on upright reaches past a pillar and two arms carrying a tray).

## Moving the hand along a path

`follow(&device, &worlds, &[ToolPath], &ToolPathOptions)` moves a hand through poses: in a straight line from each to the next, turning by the shortest rotation. Each `ToolPath` names its world, its start configuration, the hand, and the `waypoints` after the start; only the joints that move that hand move, and of those, `hold` keeps where the start has them: on a robot whose arms share joints (a torso), the other arm's, as it holds what this hand reaches for. The hand follows with the joints left, and stops where they cannot keep it on the path. It is what an approach, a lift or a pour asks for, where a planned path would take any route.

```rust,no_run
use batchplan::glam::Vec3;
use batchplan::{
    Device, Error, Hand, HandSpeed, Pose, Robot, RobotOptions, ToolPath, ToolPathOptions,
    Trajectory, World, WorldId,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load("assets/franka/franka_panda.urdf", &RobotOptions::default())?;
    let device = Device::cpu(&robot)?;
    let worlds = device.upload(&[World::default()])?;
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, Hand(0));
    // Lower the hand 10 cm straight down, keeping its rotation.
    let down = Pose::new(hand.position - Vec3::new(0.0, 0.0, 0.1), hand.rotation);
    let path = ToolPath {
        world: WorldId(0),
        start,
        hand: Hand(0),
        waypoints: vec![down],
        hold: vec![],
        holding: None,
        also: vec![],
        tool_offset: None,
        tolerance: None,
    };
    let result = batchplan::follow(&device, &worlds, &[path], &ToolPathOptions::default())?;
    let followed = &result[0];
    if let Some(why) = &followed.stopped {
        println!("{:.0}% of the way: {why}", 100.0 * followed.fraction);
    }
    if !followed.path.is_empty() {
        // At 5 cm/s, turning as fast as the joints allow.
        let speed = HandSpeed {
            hand: Hand(0),
            linear: 0.05,
            angular: f32::INFINITY,
            near: None,
            tool_offset: None,
        };
        let descent = Trajectory::with_hand_speed(&robot, &followed.path, &[speed])?;
        println!("lowered in {:.2} s", descent.duration());
    }
    Ok(())
}
```

- **Steps.** The hand moves at most `step` (5 mm) or `rotation_step` (0.05 rad) between configurations, each solved by damped least squares from the one before, in at most `iterations` (30) and to a tenth of the precision. Where those steps fail at a pose after one was clamped to a joint's limit, the pose is solved again from the configuration before, each step holding the joints it would carry past their limits there and solving the others for what they leave of the hand's motion, as `servo` holds a joint at its bound: a redundant arm swings its elbow on where one joint has run out of range. A path that has taken that retry solves its later poses that way too; a path that the first solve keeps to is followed as it was. Where the joints' straight motion between two configurations would take the hand more than `precision` (1 mm) or `rotation_precision` (0.01 rad) off the path at its middle, the step is halved, up to 8 times.
- **The motion.** A cubic B-spline fits the IK steps and rests at both ends. Its control points stay within joint limits, so one joint can reach its limit while the others continue moving. When successive endpoint poses accept the same configuration, the spline starts or finishes there without a dwell. The fitter checks any displaced knot against its requested pose. It inserts an interior stop when the fitted motion would otherwise leave the path tolerance, for example at a sharp corner. It is checked for collision at the planner's resolution, honouring [allowed contacts](perception.md#allowed-contacts), so an approach can end with the fingers around what they grasp.
- **How far it got.** A motion that cannot finish goes as far as it can. `fraction` says how much of the path it covers, by its steps, and `stopped` why it ended there: `Unreachable` (beyond reach, at joint limits the other joints cannot make up for, as on an arm of six joints, at a singularity IK cannot step through, or where the joints left by `hold` cannot keep the hand on the path), `Collision`, or `Jump` (configurations either side, but no motion between them keeps the hand on the path, as when IK leaps to another branch). Near a singularity, IK given more `iterations` may instead carry the arm through, swinging the wrist on the way while the hand keeps to the path. Each names the pose it stopped before. A start that collides stops the motion before it moves, however short the path, even one that does not move the hand: `Collision` at `fraction` 0, with what it collides with in `contacts`, as `plan` fails with `StartCollides`. `paths` holds the motion that does run, ready for timing.
- **Which hand missed.** For an `Unreachable` step, `waypoint` is the zero-based index of the input waypoint being approached. Each entry in `hands` gives the hand index, its interpolated `target` and the errors measured where its own solve of the step left it: hands that share no joint are each solved for the step even after one misses, and hands that share a joint are solved together, so a hand that `converged` could have taken the step. `position_error` is the full distance in meters and `rotation_error` is the full angle in radians at the tracked frame, including its tool offset. `converged` checks only the constrained axes against the step's IK tolerances. What the two errors of a hand under a `PoseTolerance` count is in `HandResidual`'s doc. The entries follow the requested order, then any hands sharing the grasp. `at` gives the first target outside tolerance, or the primary target if all final residuals meet tolerance. Several hands can miss at once; hands sharing the grasp are solved only once every tracked hand reached its pose. When a task's IK at the grasp or release misses its poses, `waypoint` is absent, `at` is the task's hand's grasp or release pose, and `hands` gives each hand that IK targeted as its nearest seed left it, as `IkFailure::Unreachable` does.
- **Timing.** `Trajectory::with_hand_speed` times the motion as fast as the joints' limits allow with the hand under caps on its speed and on how fast it turns ([below](#executable-trajectories)); `Trajectory::try_new` times it by the joints alone.
- **Held by two hands.** A path whose hand holds its object with other hands (`holding`, a `Held` with `also`) takes them along, the object rigid between them as the start holds it. The start must have every hand at its grasp, to what a pin allows ([two hands](robots.md#holding-objects)); each then keeps the place in the path's hand's frame it has there: at every step it is moved to it, on the joints of its own chain that the path's hand does not move and the path does not `hold`, and between steps and along the spline it keeps within `precision` and `rotation_precision` of it, the step halved until it does. The motion stops where one cannot reach its place (`Unreachable`) or keep to it between steps (`Jump`). Either hand's path will do. A hand that does not hold the object follows no path on joints that move one that does, unless the path holds them: an input error.
- **Independent simultaneous hands (`ToolPath::also`).** Additional hands (`HandPath { hand, waypoints, tool_offset, tolerance }`) follow independent synchronized waypoints in lockstep with the primary hand, waypoint by waypoint, in a single collision-checked full-robot trajectory (checking world collisions and inter-arm self-collision along the whole spline). Disjoint arms solve simultaneously on their own joints; hands that share joints (a torso or mobile base) solve as one coupled damped-least-squares system.
- **Custom TCP / held-object offsets (`tool_offset`, `tool_offsets`, `for_held`).** `ToolPath::tool_offset` (and `HandPath::tool_offset`) specifies a frame fixed in the hand's IK frame (such as a held object's frame via `Held::object_offset`, or a mug's spout or brush's tip via `Held::offset_in_hand`). Waypoints, straight-line interpolation, rotations, precisions and tolerances are tracked at that offset frame (e.g. rotating about a mug spout keeps the spout stationary while the hand arcs around it). `ToolPath::for_held` / `for_held_offset`, `PlanProblem::for_held` / `for_held_offset` and `IkProblem::for_held` / `for_held_offset` (plus `PlanProblem::tool_offsets` / `IkProblem::tool_offsets`) target a held object or custom offset directly, and IK meets its position and rotation tolerances at that offset frame. Its steps still drive the hand's IK frame toward the target moved back by the offset, so a tool pose met only with the IK frame off that target, as where a joint limit keeps the hand turned, can be missed.
- **Partial-DoF and per-axis tolerances (`PoseTolerance`).** `ToolPath::tolerance` (and `HandPath::tolerance`) relaxes unconstrained or slack axes in `follow`: `PoseTolerance::axis_aligned(pos, tilt)` constrains position and the tool's z axis while letting the hand spin freely about z (preventing `Unreachable` near wrist limits during descents, pours or sweeps); `PoseTolerance::position_only(pos)` constrains position alone; finite per-axis tolerances `(px, py, pz)` and `(rx, ry, rz)` allow free motion inside each slack band. Keep the default path precisions tight enough for contact. A hand can allow yaw while requiring tight pitch and position in the same call.
- **Speed.** Paths are searches, run in parallel on the device's threads like plans. One 10 cm move takes 0.041 ms on one of the Ryzen's threads and 0.035 ms on the M4 Pro's; 64 take 0.28 ms on 32 threads and 0.37 ms on 14 ([Benchmarks](benchmarks.md#tool-paths)).

## Picking up and setting down

`pick(&device, &worlds, &[Pick], &TaskOptions)` and `place(&device, &worlds, &[Place], &TaskOptions)` each do a whole task in one call: three motions from rest to rest, or the last two alone for a task that leaves its transit out. The `transit` is a planned path from the start to where the hand begins to move in, the `approach` a straight move in (to the grasp, or down to where the object goes), and the `depart` a straight move away (lifting the object, or backing off from it). Close or open the gripper between the approach and the departure. Every motion is checked with the fingers where the start has them, so open them first.

```rust,no_run
use std::collections::HashMap;

use batchplan::glam::{Quat, Vec3};
use batchplan::{
    CollisionModel, Device, Error, GripperCalibration, Hand, Obstacle, Pick, Place, Pose, Robot,
    RobotOptions, ShapeGraspOptions, TaskOptions, World,
};

fn main() -> Result<(), Error> {
    // IK targets the grasp point between the open fingers, as `grasps` expects.
    let fingers = [
        ("panda_finger_joint1".to_string(), 0.04),
        ("panda_finger_joint2".to_string(), 0.04),
    ];
    let options = RobotOptions {
        ee_links: vec!["ee_link".into()],
        lock_joints: fingers.into_iter().collect(),
        collision_model: Some(CollisionModel::load("assets/franka/panda_collision.json")?),
        ..Default::default()
    };
    let robot = Robot::load("assets/franka/franka_panda.urdf", &options)?;
    let device = Device::cpu(&robot)?;
    let mut world = World::default();
    let table = Obstacle::cuboid(Vec3::new(0.4, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02));
    let table = world.add(table.named("table"));
    let block = Obstacle::cuboid(Vec3::new(0.45, 0.2, 0.03), Vec3::new(0.02, 0.03, 0.03));
    let block = world.add(block.named("block"));
    let o = TaskOptions::default();
    // By any grasp that fits the fingers, lifting the block off the table. The pads stand 8 cm
    // apart as loaded, and touch closed.
    let hand = robot.gripper(Hand(0), &GripperCalibration::new(0.08, 0.0, HashMap::new()))?;
    let shape = world[block].placed(Pose::IDENTITY);
    let grasps = batchplan::grasps(&shape, &hand, &ShapeGraspOptions::default())?;
    let pick = Pick {
        support: vec![table],
        ..Pick::new(robot.default_q(), block, grasps)
    };
    let worlds = device.upload(std::slice::from_ref(&world))?;
    let picked = match batchplan::pick(&device, &worlds, &[pick], &o)?.remove(0) {
        Ok(mut plans) => plans.remove(0),
        Err(why) => {
            println!("no pick: {why}");
            return Ok(());
        }
    };
    // Run the transit and the approach, close the gripper, run the departure. Then set the block
    // down 40 cm to the right, at any of its turns there, on the table it has left (which keeps
    // its id).
    world.remove(block)?;
    let worlds = device.upload(&[world])?;
    let to = Pose::new(Vec3::new(0.45, -0.2, 0.03), Quat::from_rotation_z(0.5));
    let held = picked.held.clone().expect("a pick holds what it picked up");
    let place = Place {
        support: vec![table],
        ..Place::new(picked.end(), held, batchplan::place_poses(&shape, to, 8))
    };
    match &batchplan::place(&device, &worlds, &[place], &o)?[0] {
        Ok(plans) => println!("{:.1} s up, {:.1} s down", picked.duration(), plans[0].duration()),
        Err(why) => println!("no place: {why}"),
    }
    Ok(())
}
```

- **Candidates.** Each of a task's grasps or releases is a candidate, and every task's candidates run together, step by step, one batch per step:
  1. The start, checked for collision.
  2. IK at the grasp, or where the hand lets go, taking the solution nearest the start (for a place with `idle`, the start with the other arms where they wait). If the seeds miss and `ik::failures` finds a free configuration without the collision push, the candidate uses it here. A place still checks that the object it holds is clear.
  3. The straight move in, followed backward from there so it ends exactly there: from `approach` back along the hand's z axis to a grasp, or along `lower` to where a place lets go.
  4. The straight move away: `lift` in the world's frame, or `retreat` back along the hand's z axis.
  5. A planned path from the start to where the move in begins.

  Every candidate that passes every step comes back, least cost first and the quickest among equals (`TaskPlan::candidate` says which, `TaskPlan::cost` what it costs; [costs and how many will do](#costs-and-how-many-will-do)). The straight moves keep the hand under `TaskOptions::tool_speed` (10 cm/s), all along or, with `tool_speed_near`, only within that distance of the grasp or release, the rest of each move as fast as the joints allow; and they must make `min_fraction` of their length (all of it): less lets an obstacle shorten a move in or away rather than rule the candidate out, while a move stopped short by anything else (out of reach, a jump) still rules it out.
- **What may touch.** At the grasp and moving in, the fingers (`Robot::finger_links`, or the whole hand where it has no links with collision spheres below its palm) may touch the object; the palm may not, so a grasp set too deep fails. The held object may touch what it rests on as it leaves (`Pick::support`) and what it is set on as it arrives (`Place::support`, or `Place::onto` for [what another hand holds](#onto-what-another-hand-holds)). Backing off, the fingers may touch the object where it now stands. Everything else collides.
- **What the hand holds.** A pick's plan holds a `Held` (`TaskPlan::held`): the object in its own frame and the grasp. `place` takes it and attaches the object itself, to the device without it, and so do `plan`, `solve_ik` and `follow` for a problem's `holding` ([holding objects](robots.md#holding-objects)); `device.holding(&[held])` gives a device that holds it ([an object in each hand](robots.md#holding-objects)). A place's plan gives the object where it is expected to stand (`TaskPlan::placed`), to add to the world, with what rode on it (`TaskPlan::carried`), and `TaskPlan::end` is where the next task starts. `World::remove` takes the object out of its world for the place, every other obstacle keeping its id.
- **Proposals.** `grasps(&obstacle, &gripper, &ShapeGraspOptions)` proposes grasps for a box, ball, cylinder or capsule, in its frame: the hand facing each side, closing across what the gripper grasps (`Gripper::capacity`), `depth` (2 cm) in from the surface. They suit a parallel gripper whose IK frame lies between its fingertips, its z axis pointing out of the hand and its y axis along the closing direction, as the Panda's `ee_link`. Where no grasp fits, `grasps` says why: the object is wider than the gripper grasps every way, or a floor rules out every grasp. `place_poses(&obstacle, pose, turns)` gives an object's symmetric turns at one spot: 2 for a box (4 with a square footprint), `turns` for a round object.
- **Near a support.** A small object on a table puts the fingertips in the table at the full depth. Give `ShapeGraspOptions::floor` the height they keep above, such as the table's top and a few millimeters, and pass the obstacle as it stands in the world; the fingers reach the gripper's `tip` past the frame (`Gripper::tip`, `robot.tip(hand)` when the gripper was built), or what `tip: Some(..)` says: grasps from above then hold the object as deep as keeps the fingertips over the floor, the frame above it where the object is flatter than the fingertips' reach and the floor's clearance, and grasps that come from below are left out. The floor holds the open fingers too, the gripper's loaded gap apart (`Gripper::opening`): tilted about a bar lying over a support, as a drawer's handle, one finger swings down, so the grasp holds the bar as far out as keeps it over the floor, and a grasp from the side that closes upright on an object standing on the table, its lower finger below the table's top, is left out. Leave room in the floor for the fingers' thickness. Every grasp from above keeps at least `overlap` of the fingers in the object (1 cm, as MoveIt Grasps' minimum depth for the Panda), so one whose top is less than that over the floor has no grasp from above, and with a `tip` under 1 cm grasps the floor alone would allow can be left out too.
- **Turned.** `ShapeGraspOptions::tilt` turns each grasp about its closing line, once each way, its frame and closing line kept: an upright mug's side grasps come pitched down and pitched up. Give it where the hand reaches a low object only pitched, as arms whose shoulders stand high over the table, or where the hand that takes an object in a handover must set it down upright again; for several angles, call `grasps` once per angle. Over a floor a turned grasp keeps its depth, left out where the fingers or the hand would go under the floor rather than drawn back. Drake's manipulation course samples antipodal grasps the same way, rolling the hand about the closing axis either side of straight down, and `grasps_on` turns its pairs about their line ([what comes back](grasps.md#what-comes-back)).
- **Why it failed.** When no candidate gets through, the task's `TaskFailure` holds each candidate's step and reason (`CandidateStop`: a pose out of reach, a collision or a jump, or no path), and says it in a sentence: "none of 24 candidates got through: 20 at the grasp or release (1 out of reach, 19 colliding), 4 moving away (4 colliding)". If IK still misses without the collision push, `Unreachable { hands, .. }` lists the targeted hands in hand order, each entry naming its hand (a handover's giver and taker among them), how near it came and whether it converged. A candidate stopped by a collision carries what collides (`ToolPathStop::Collision { contacts, .. }` as its `why`): at the start, at the IK solution with the most clearance, holding the object where a place lets go, or at the straight move's next step. Obstacles are named by their ids in the task's world, the picked object included; the object a place sets down or a handover passes, where it stands, is `WorldPart::Object` (its parts by `part`), and what rides on it `WorldPart::Rider`.
- **Speed.** Grasp IK is most of a pick's time, so it grows with the grasps a pick tries (`enough` stops it sooner), and a GPU gains from batching many tasks ([Benchmarks](benchmarks.md#picking-and-placing)).

Three pages go further:
- [Grasps](grasps.md): the gripper, grasps of any shape from what cameras see (`grasps_on`), and the fingers' openings.
- [Placing](placing.md): releases, where a held object rests on what cameras see (`rests_on`), and where to let it go to fall into a container (`falls_into`).
- [Turning and pulling](turning.md): turning a knob, a cap, a lever or a door about an axis (`turn`), and drawing a drawer by its handle (`pull`).

### Costs and how many will do

- **What a candidate costs.** A pick's, a turn's or a pull's grasps are `Hold`s: the hand's `pose` in the object's frame, the fingers' `locked` values and a `cost` (0 by default), what the caller holds against it in any unit. A place's are `Release`s: the object's `pose`, how far it `drop`s from there and a `cost` ([releases](placing.md#releases)). A plain `Pose` is either, at cost 0, as loaded and set down there. A task's plans come least cost first, the quickest among equals (`TaskPlan::cost`); the order candidates are given in is the order they are tried, and a cost does not change it. A preferred group is a lower cost on its members, given first, in the same batch: the rest's plans come after the preferred ones rather than not at all. [Grasps](grasps.md#using-them-in-a-pick) gives the costs for grasps of what cameras see.
- **How many will do.** A pick with hundreds of grasps, as `grasps_on` gives, spends nearly all its time on the IK of grasps it will not use: `Pick::enough` says how many plans will do, and the grasps are then tried in their order, 32 and then twice as many each time, until that many have got through. Its plans are the first that many in the grasps' order to get through, as trying every grasp gives them, so put the grasps worth having first: with the preferred ones first, a wave that yields enough stops there and the candidates after it are never tried. A pick none gets through has tried every one and says where each stopped. So a place batched over each surviving grasp's `end` and `held` finds the quickest pick and place together, in two calls. A place with many releases, as every spot of a table, does likewise with `Place::enough`; where none gets through, every release has been tried, a few at a time, which takes about a fifth longer than trying them at once.

### Worlds, bodies and other arms

- **A world per step.** A task's `world` is the one the hand grasps or lets go in, and each other step's unless that names its own: `transit_world` for the start and the planned path, `depart_world` for the move away. Each holds the task's obstacles, in the same order, shaped or touched (`World::touch`) otherwise, so a hand that may lean on the bin an object stands in at the grasp plans its way there touching nothing, or around the bin as measured where the grasp sees it as a box. Several ways of allowing a task are several tasks of one call, and the first of them with a plan is the one to run.
- **Picking one part of a body.** When the world represents a movable object in pieces, give `Pick::object` the part the fingers may touch. Express each grasp in that part's frame. In `Pick::body`, give the shape of the entire body in world coordinates and the other pieces that move with it. They still block the hand on approach. Once the gripper closes, the returned `Held` uses the body's frame and the departure checks that shape against the remaining world. An enclosing box or cylinder for a hollow body also fills its interior during the lift. Call `pick.lift_world(&departure_world)` to reproduce the departure checks with that hold attached. A failure's contacts name obstacles by their indices before the pieces were removed.
- **An object of several shapes.** A cap of a disk and a ring of walls, a mug and its handle: give `Pick::object` one of its obstacles, whose frame the grasps are in and the hold is of, and `Pick::parts` the rest (`world.named("cap")` finds them all, as `World::load` names them for their body). Unlike a body's other parts, the fingers may touch them, so a grasp may close across two walls, and the hold has them as they are (`Held::parts`), in its frame: every call that holds it checks them, a place sets them down with it (`TaskPlan::carried`), what is set on it (`Place::onto`) may touch them as it may the object, and nothing fills the space between them, so a peg goes into the held cap. Grasps across the shapes come from `grasps_on` of `Surface::from_shapes(&shapes, spacing)` with `shell: None`, each pose moved into the object's frame. Rests and falls are found for `Held::object` alone: a release that rests the object with a part sunk into a support (a lid on its top disk, its rim hanging into the table) is stopped at `TaskStep::Reach`, the part's depth in each support it is in among the contacts, where it goes deeper than the hold's spheres reach past it (`SphereOptions::tolerance`).
- **The carried object's sphere fit.** `TaskOptions::held_spheres` controls the cover used during lift and during a turn that carries the object. For a narrow gap, decrease the tolerance: the cover reaches it however many spheres that takes, which the budget does not cap. Keeping `max_overhang: None` leaves the spheres untrimmed. Pass the pick's returned `Held` to the follower and to `place` so they use the same cover.
- **Other arms.** A pick or place moves its hand's joints alone, or both hands' where two pick up or hold the object ([two hands](#two-hands)); the joints only other hands move wait where the start has them. A place's transit can take them elsewhere at the same time (`Place::idle`), as another arm going home while this one carries the object, and they wait there through the moves in and away: IK at the release starts from there.

### A program of tasks

A task with `transit: false` runs steps 2 to 4 alone and keeps every candidate that passes them: its plans hold the two straight moves (`TaskPlan::transit` is `None`, `TaskPlan::motions` gives what there is in order), `TaskPlan::begin` is where a way to them must end and `TaskPlan::end` where the next begins. Its start is not checked for collision, and its constraints, which are the transit's, are not applied: the start only says which solution of a grasp or release is nearest and where the joints other hands move wait (a place's `idle` still says the latter where it is given). So a program of many tasks need not plan them one after another: every pick's moves solve in one call and every place's in a second (each holding what its pick's grasp holds, in the world its step of the program leaves), and every way between them is one `plan`, the carries `holding` their objects. `join` then runs each way on into the move in after it, a carry with its `holding`:

```rust,no_run
# use batchplan::{Device, Error, JoinOptions, Pick, PlanOptions, PlanProblem, Sequence, TaskOptions, Worlds};
# fn run(device: &Device, worlds: &Worlds, picks: Vec<Pick>) -> Result<(), Error> {
// Every pick's moves in one call, none planning its way from its start.
let picks: Vec<Pick> = picks.into_iter().map(|p| Pick { transit: false, ..p }).collect();
let moves = batchplan::pick(device, worlds, &picks, &TaskOptions::default())?;
// The way to each task's quickest moves, in one more.
let mut quickest = vec![];
let mut ways = vec![];
for (task, outcome) in picks.iter().zip(moves.iter()) {
    if let Ok(plans) = outcome {
        let world = task.transit_world.unwrap_or(task.world);
        ways.push(PlanProblem {
            world,
            ..PlanProblem::new(task.start.clone(), plans[0].begin())
        });
        quickest.push(&plans[0]);
    }
}
let planned = batchplan::plan(device, worlds, &ways, &PlanOptions::default())?;
// Each way found runs on into its move in without stopping, where that is sooner.
let sequences: Vec<Sequence> = (ways.iter().zip(planned.iter()).zip(quickest))
    .filter_map(|((way, planned), quickest)| {
        Some(Sequence {
            world: way.world,
            paths: vec![planned.ok()?.path.to_vec(), quickest.approach.control_points.clone()],
            blends: vec![0.05],
            constraints: vec![],
            holding: None,
        })
    })
    .collect();
let joined = batchplan::join(device, worlds, &sequences, &JoinOptions::default())?;
# let _ = joined;
# Ok(())
# }
```

### Two hands

A pick by two hands gives `Pick::also` the second hand and its grasps (`HandGrasps`), in the object's frame as `grasps` are. The two lists go together entry by entry, as long as each other: candidate `k` is the pair of `grasps[k]` and `also.grasps[k]`, its cost the sum of the two holds' and its locked joints both holds' (a joint both name at different values is an input error). Which pairs are worth trying, in what order and at what cost is the caller's to say, as a pair's hold depends on both grasps together: for every combination, write the product, best first, and `enough` takes the first that many pairs in that order. Each hand needs its own end: `ShapeGraspOptions::along` gives grasps toward each end.

1. IK solves both hands at once at the grasp, where each hand's fingers may touch the object.
2. The move in is the first hand's straight move in while the second waits where its own begins, then the second's while the first waits at its grasp: one trajectory with a rest between. Close both grippers at its end. It is followed backward from the grasp, the second hand backing out first: each hand's leg holds the other's joints still (`ToolPath::hold`).
3. The lift is the first hand's straight move, the second kept at its grasp ([tool paths](#moving-the-hand-along-a-path)), the object held by both.
4. The transit holds still only the joints neither hand moves.

The plan's `held` names the second hand in `Held::also`. `place` takes such a `Held` as it is: IK solves both hands where the object is let go of, the transit keeps both at their grasps, and the lower is `held.hand`'s straight move with the other kept at its grasp. Open both grippers at its end. The move away is `held.hand` backing off `retreat` along its z axis while the other waits, then the other backing off along its own, one trajectory with a rest between, and the fingers of both may touch the object where it now stands. The start must have both hands at their grasps. Each hand keeps under `tool_speed` on every straight move.

```rust,no_run
use batchplan::{
    Device, Error, Hand, HandGrasps, Hold, ObstacleId, Pick, Place, Pose, TaskOptions, WorldId,
    Worlds,
};

/// Hands 0 and 1 pick up obstacle 1 of world 0 off obstacle 0, by each of hand 0's grasps with
/// each of hand 1's, and set it down at `to` in world 1, which lacks it, on its obstacle 0.
fn together(
    device: &Device,
    worlds: &Worlds,
    start: &[f32],
    left: &[Hold],
    right: &[Hold],
    to: Pose,
) -> Result<(), Error> {
    let pairs = left.iter().flat_map(|l| right.iter().map(move |r| (l.clone(), r.clone())));
    let (firsts, seconds): (Vec<Hold>, Vec<Hold>) = pairs.unzip();
    let pick = Pick {
        also: Some(HandGrasps { hand: Hand(1), grasps: seconds }),
        support: vec![ObstacleId(0)],
        ..Pick::new(start, ObstacleId(1), firsts)
    };
    let o = TaskOptions::default();
    let Ok(picked) = batchplan::pick(device, worlds, &[pick], &o)?.remove(0) else {
        return Ok(());
    };
    let held = picked[0].held.clone().expect("a pick holds what it picked up");
    let place = Place {
        support: vec![ObstacleId(0)],
        world: WorldId(1),
        ..Place::new(picked[0].end(), held, [to])
    };
    let placed = batchplan::place(device, worlds, &[place], &o)?;
    println!("{} plans set it down", placed[0].as_ref().map_or(0, Vec::len));
    Ok(())
}
```

### Onto what another hand holds

A place sets its object on or into what another hand holds with `Place::onto`, that hand's `Held`: a peg into a socket the other hand holds, a lid onto a held pot. The device is the robot's without either object, and the start has the other hand holding its own where it is to stay. MoveIt's place names a support surface and the objects the placed one may touch, attached to the robot or not; here the support is named by its hold.

- **Where the object may touch it:** where the hand lets go and on the move in, and where it lies once let go, on the move away. Not on the transit, which goes around what the other hand holds, and not at the start.
- **What stays still:** every joint that moves a hand that holds the support stays where the start has it through the whole place, whatever `idle` says of it. On a robot whose arms hang from one torso, the torso does not move, and the place is made with the joints the placing hand has to itself.
- **Releases** are poses in the world's frame, as in any place: `support_pose = robot.ee_pose(&start, onto.hand).mul_pose(onto.grasp.inverse())` is where the support is.
- **Releases from what cameras saw** are rests or falls (`rests_on`, `falls_into`) on the support's surface where the other hand has it at the start: what was seen of it, moved there with `Surface::moved`. The optional crate `batchplan-miru` gives that surface from a look, of the support seen standing and carried by the hold, or seen in the hand ([its grips page](../miru/docs/grips.md#onto-what-a-hand-holds)).
- **Following the plan.** The transit and the move in run with the robot holding both, the object allowed to touch the support only on the move in (a device that holds the support, the object's hold naming the support, `RobotPart::Held(onto.hand)`, in its `touch_links` for that move alone). The move away runs as it was planned: the robot holds the support as it was before the place, without the new object, and the world has the object where it lies (`TaskPlan::placed`, or `TaskPlan::falling` where the release has a drop), which the releasing fingers and the support may touch, `Touch::held(onto.hand)` on the support. Take up the new hold (below) only once the hand has backed off: a robot that already holds the support carrying the object meets the object's own sweep in the world.
- **Afterwards** the object rides on what the other hand holds. `TaskPlan::held` is that hand's hold as it is now: `onto` with the object, and its parts (`Held::parts`), appended to its `carries` ([what rides on it](robots.md#holding-objects)), placed in the support's frame where the plan sets it down (where the hand lets go, less the release's drop). Hold that from then on, and leave the object out of the world (where the hold you keep has changed since the place was planned, as its `locked` fingers read once the hand closed, keep yours and take the plan's `carries`: `Held { carries: plan_held.carries.clone(), ..yours }`): every plan, IK, straight move, join and follower that holds it carries the object along and checks it, and a place of it sets the object down with it (below). `TaskPlan::placed` is still the object where it lies in the world's frame.
- **Onto a hold that carries already.** Set another object on it the same way, with the returned hold as `onto`; the plan's hold carries both. The object may touch the support and its parts (`Held::parts`) but not what rides on it: where the hand lets go, on the move in and on the move away, each rider stands where the start has it, an obstacle nothing may touch, each named `WorldPart::OntoRider` in a stop's contacts. An object set through one is refused there.
- **Setting down what carries.** A place of a hold that carries (`Held::carries`) sets everything on it down with it: the move away's world has each where it then stands, which no hand may touch, and `TaskPlan::carried` says where, in the world's frame and in `carries`' order, to add to the world with `TaskPlan::placed`. A candidate stopped against one of them names it `WorldPart::Rider` ([why it failed](#picking-up-and-setting-down)).

Input errors: the placing hand holding the support too, an object two hands hold, an object that carries others, a support that is malformed as a hold, and worlds that let the placing hand's object touch obstacles by `Touch::held` (name those with `Place::support`, which carries). On a GPU three robots have kernels of their own, each built by the first call that needs it and kept: the robot holding the support, the robot holding both, and the robot holding both with the object let touch the support, which a place builds once a candidate gets past its start.

```rust,no_run
use batchplan::{Device, Error, Held, Place, Pose, TaskOptions, TaskPlan, Worlds};

/// The plans that set what one hand holds (`peg`) at `at`, on what another holds (`socket`), and
/// the first's hold of the socket with the peg in it, to hold from then on.
fn onto_held(
    device: &Device,
    worlds: &Worlds,
    start: &[f32],
    peg: Held,
    socket: Held,
    at: Pose,
) -> Result<(Vec<TaskPlan>, Option<Held>), Error> {
    let place = Place {
        onto: Some(socket),
        ..Place::new(start, peg, [at])
    };
    let placed = batchplan::place(device, worlds, &[place], &TaskOptions::default())?;
    let plans = placed.into_iter().next().and_then(Result::ok).unwrap_or_default();
    let carrying = plans.first().and_then(|plan| plan.held.clone());
    Ok((plans, carrying))
}
```

### Handing over

`handover(&device, &worlds, &[Handover], &TaskOptions)` passes what one hand holds to another hand of the same robot, as a pick leaves it: `Handover::new(&robot, world, start, held, to)` with the giver's `Held`. Its candidates are each meeting (the object's pose as it changes hands) with each of the taker's grasps, and run through the same steps:
1. The start, clear holding the object.
2. IK for both hands at once at the meeting, the object standing there as an obstacle that the giver's hand and the taker's fingers may touch and no other link.
3. The taker's move in, its last `approach` run backward from its grasp, with the giver's joints held still (`ToolPath::hold`): on a robot whose arms share a torso, the other arm does not move.
4. The giver's move away, `retreat` back along its z axis, with the taker's held still.
5. The way from the start to the meeting, the object in the giver's hand.

Run the transit and the approach, close the taker's gripper, open the giver's, then run the departure. Each plan names its `meeting` and the taker's `held`. `handover_poses(&robot, start, &held, to, &MeetingOptions::default())` proposes meetings where both arms reach, in front of and halfway between their shoulders, the object at its tilt in the giver's hand with its held end toward the giver; `handover_grasps(&held)` turns the giver's grasp to the object's other end, from the same side and from the other. Each hand needs its own end: pick the object toward one with `ShapeGraspOptions::along` (0.75 holds it three quarters of the way to an end). A bar too short for both hands leaves them no room, and the failure names the links of both arms that collide.

Those meetings keep the object as the giver holds it. After a pick from above, the giver's hand points straight down at every one of them and the taker's straight up under it: where the arms cannot reach that, as over a table as high as their shoulders, every candidate stops at `TaskStep::Reach`. `MeetingOptions::tilts` adds meetings that turn the object as well: for each angle, the giver's hand points that far from straight down toward the taker's side, however the object was picked up, at eight turns about its own z axis at each position, since which turn an arm reaches depends on its wrist. A quarter turn has the hands side on, each reaching in level from its own side:

```rust,no_run
# use std::f32::consts::FRAC_PI_2;
# use batchplan::{Hand, Handover, Held, MeetingOptions, Robot};
# fn side_on(robot: &Robot, start: Vec<f32>, held: Held) -> Handover {
let side_on = MeetingOptions { tilts: vec![FRAC_PI_2] };
Handover {
    meetings: batchplan::handover_poses(robot, &start, &held, Hand(1), &side_on),
    ..Handover::new(robot, start, held, Hand(1))
}
# }
```

The tilted meetings come after those that keep the tilt, eight at each position for each angle, and every meeting is tried with every grasp, so a call takes longer with them. The grasps `handover_grasps` gives hold the end the giver does not: of an object picked from above, its underside, and the taker can then set it down only the other way up. For a taker that holds it by a side, add the shape's grasps toward that end: those of `grasps(&held.object, &gripper, &ShapeGraspOptions { along: 0.5, .. })` with `grasp.position.dot(held.grasp.position) < 0.0`, and the same turned (`tilt`) for a taker that sets the object down upright where its hand reaches only pitched.

Once the taker holds it, the giver's hand is still at the object, its hand links inside the object's spheres (on two Pandas, its palm reads about a centimeter in): a plan or a straight move of the giver from there, holding the object by the taker, is `StartCollides` (for `follow`, `ToolPathStop::Collision` at `fraction` 0), its contacts naming one of the giver's hand links and `RobotPart::Held(Hand(1))`. Name the giver's hand links in the taker's hold, its `Held::touch_links` ([holding objects](robots.md#holding-objects)), and they may touch the object while the giver backs off. `start_limit_tolerance` is no help here: it forgives joint limits, not contacts. The giver backing straight off what the taker now holds, then going home:

```rust,no_run
use batchplan::{
    Device, Error, Followed, Hand, Held, PlanOptions, PlanProblem, PlanResult, Pose, RobotPart,
    ToolPath, ToolPathOptions, WorldId, Worlds,
};

/// Hand `giver` from `start` straight to `away`, then its arm to `home`, in world `world`, while
/// the taker holds the object by its hold `taker` (a handover's `TaskPlan::held`) and its arm
/// stays still: `home` keeps the taker's joints where `start` has them.
fn back_off(
    device: &Device,
    worlds: &Worlds,
    world: WorldId,
    start: &[f32],
    taker: &Held,
    giver: Hand,
    away: Pose,
    home: &[f32],
) -> Result<(Followed, Option<PlanResult>), Error> {
    let robot = device.robot();
    let held = Held {
        touch_links: robot.hand_links(giver).into_iter().map(RobotPart::from).collect(),
        ..taker.clone()
    };
    let still = robot.hand_joints(taker.hand);
    let retreat = ToolPath {
        world,
        start: start.to_vec(),
        hand: giver,
        waypoints: vec![away],
        hold: still.clone(),
        holding: Some(held.clone()),
        also: vec![],
        tool_offset: None,
        tolerance: None,
    };
    let o = ToolPathOptions::default();
    let followed = batchplan::follow(device, worlds, &[retreat], &o)?.remove(0);
    if followed.stopped.is_some() {
        return Ok((followed, None));
    }
    let end = followed.path[followed.path.len() - robot.dof()..].to_vec();
    let going_home = PlanProblem {
        hold: still,
        holding: Some(held),
        world,
        ..PlanProblem::new(end, home)
    };
    let planned = batchplan::plan(device, worlds, &[going_home], &PlanOptions::default())?;
    Ok((followed, Some(planned)))
}
```

## Joining motions

`join(&device, &worlds, &sequences, &JoinOptions)` runs consecutive motions without stopping between them, as MoveIt's Pilz planner blends a motion sequence. A `Sequence` names its world, its paths in order, each rest-to-rest as `plan` and `follow` return them and starting where the one before ends, and a blend radius for each join, as each item of a Pilz sequence gives its own.

```rust,no_run
# use batchplan::{Device, Error, Hand, HandSpeed, JoinOptions, Near, Sequence, Trajectory, World, WorldId};
# fn run(device: &Device, transit: Vec<f32>, approach: Vec<f32>) -> Result<(), Error> {
let robot = device.robot();
let grasp = robot.ee_pose(&approach[approach.len() - robot.dof()..], Hand(0)).position;
let worlds = device.upload(&[World::default()])?;
let sequence = Sequence {
    world: WorldId(0),
    paths: vec![transit, approach],
    blends: vec![0.05],
    constraints: vec![],
    holding: None,
};
let joined = batchplan::join(device, &worlds, &[sequence], &JoinOptions::default())?;
// One path per stretch the robot moves without stopping: here one, unless the join stopped.
// The hand comes as fast as the joints allow and covers the last 6 cm to the grasp at 5 cm/s.
let arriving = HandSpeed {
    hand: Hand(0),
    linear: 0.05,
    angular: f32::INFINITY,
    near: Some(Near { point: grasp, radius: 0.06 }),
    tool_offset: None,
};
for path in &joined[0].paths {
    let trajectory = Trajectory::with_hand_speed(robot, path, &[arriving])?;
    println!("{:.2} s", trajectory.duration());
}
# Ok(())
# }
```

- **The blend.** Near a join, the joined path leaves the motions only while every hand is within the join's radius of where it is at the join (0 stops there), and is the motions themselves elsewhere: a tool path stays on its line outside the blend. Inside it, the path follows a curve that sets out and arrives along both motions without curving there, so jerk-limited timing can follow it at speed.
- **Kept only where it is sooner.** Each join weighs three blends: the widest within the radius, one dropping half as many control points, and the narrowest. Those that make the stretch so far and the next motion finish sooner than with a stop between them are checked for collision, soonest first, and the first that is free is kept. A turn back, or a tight turn at speed, rarely gains, and keeps its stop. `Joined::blends` gives each join's radius, `None` where it stops. Joining never makes a sequence take longer.
- **The result.** Per sequence, one path for each stretch the robot moves without stopping, to time with `Trajectory::try_new` or `with_hand_speed`. A stretch of one motion is that motion as given.
- **Holding an object.** A sequence's `holding` (a pick's `Held`) is carried through it: every blend is checked with the object in the hand, as `plan` and `follow` check a problem's, on the device without it. A carry joins into the move in of its place this way.
- **What it gains.** On pick-like sequences, a transit into a straight move in and a straight move out into the next transit, a 5 cm radius finished 5.8% sooner on average on a reBot B601 (15% at most) and 8.4% on an SO-101 (17%), and joining 60 of them took 12 ms on 32 threads ([Benchmarks](benchmarks.md#joining-motions)). Motions that carry on in about the same direction gain more; a sharp turn needs most of a stop's braking anyway.
- **Arriving slowly.** Each stretch has one timing. For the hand to come fast and reach a grasp slowly, time the stretch with a cap that holds near the grasp alone (`HandSpeed::near`, [below](#executable-trajectories)): a cap without it slows the whole stretch.
- **Limits.** `pick` and `place` still stop between their steps; a task without its transit leaves the way to its moves to join with them. Each join times the stretch so far, so joining a long sequence costs more per join than a short one.

## Executable trajectories

`Trajectory::try_new(&robot, path, speed_scale)` keeps the path and adds a time map `s = σ(t)` (itself a uniform cubic B-spline), choosing the faster of two timings:

- **Time-optimal** (TOPP-RA, Pham and Pham 2018): the fastest timing of the path under joint velocity and acceleration limits, plus a speed cap from the jerk limit, smoothed into a B-spline time map. Where the smoothed map overshoots a limit, the profile is solved again going slower there, and the map stretched by what overshoot remains. On planned Panda paths it takes 0.53 times as long as uniform timing on average and never longer (`tests/trajectory.rs`), at about 0.23 ms per trajectory on one of the Ryzen's threads ([runs](benchmarks.md#timing-for-less-work)).
- **Uniform**: `σ(t) = t / h`, with the smallest `h` that keeps every joint within its limits. Velocity, acceleration and jerk are then B-splines over the control points' differences, so the bound holds exactly along the whole curve.

Either is slowed by `speed_scale` (1.0 is as fast as the limits allow). Limits come from `RobotOptions::joint_limits` for joints it names, then from the robot description when it has them (URDF 1.2 `acceleration` and `jerk`), otherwise from `RobotOptions` (5 rad/s² and 50 rad/s³ by default). `Trajectory::with_hand_speed(&robot, path, &[HandSpeed])` keeps hands under caps too: `linear` on a hand's speed (m/s) and `angular` on how fast it turns (rad/s), where `f32::INFINITY` leaves one uncapped. Both timings keep them, and `check` checks the joints' limits only.

A cap holds along the whole path, or, with `near: Some(Near { point, radius })`, only while the hand's frame is within `radius` of `point` (in the robot's frame): the motion slows as the hand enters that ball and runs as fast as the joints allow outside it. A ball as wide as the move to a grasp is long, around the grasp, covers that move and the first of the move away. Several caps hold together, each where it is, so one stretch from a grasp to a place can be slow at both ends.

A cap measures the hand's IK frame unless it names another: `tool_offset: Some(offset)`, a frame fixed in the hand's (what a `ToolPath`'s `tool_offset` or `Held::offset_in_hand` gives), is the frame whose speed `linear` caps and whose distance to `near` decides where the cap holds. A held tool's tip moves faster than the hand wherever the hand turns: a hand turning about its own axis stands still while a tip 30 cm out moves 0.3 m/s for each radian per second, which a cap at the hand's frame leaves uncapped. How fast it turns is the hand's, whatever the offset. Drake's TOPP-RA takes the frame to limit the same way (`Toppra::AddFrameTranslationalSpeedLimit(constraint_frame, upper_limit)`).

- **For control loops**: `trajectory.at(t, &mut state)` writes position, velocity and acceleration without allocating.
- **For datasets**: `trajectory.sample(hz)` returns fixed-rate samples.
- **Many at once**: `time(&device, &paths, speed_scale, &each)` times every path of a call in one call on the device's threads, each as `Trajectory::try_new` times it, and gives each its trajectory or its error in order. `each` gives one `PathTiming` per path (`&[]` for none): its `hand_speeds`, the caps it keeps, and `holding`, what it holds, which it carries where the robot keeps torque limits (below).
- **For safety layers**: a `Trajectory` is plain serializable data. `trajectory.check(&robot)` refuses one that is non-finite, does not start and end at rest, leaves a joint range, runs backward, or exceeds a velocity, acceleration or jerk limit.
- **Its ends**: `trajectory.start()` and `trajectory.end()` are where it starts and comes to rest: its first and last control points, or for a stop, where the stop begins and ends along the path.
- **Payloads**: with torque limits on (below), a held object's mass weighs on its timing. Without them, timing knows the joints' limits, not the load, and a heavy carry is timed as an empty one.
- **For stopping**: `trajectory.stop(&robot, t)` is a controlled stop: the same path from time `t`, braking to rest as soon as an even deceleration within the limits allows, at once or after carrying on as it was going for one span of the stop's time map, whichever stops sooner along the path: while the motion still gathers speed, braking at once would break a jerk limit. It stays on the checked path, so it needs no new collision check; verify it with `check_from` and the state at `t`. On planned Panda reaches it takes 0.6 ms to compute a quarter of the way along (`examples/timing.rs`, an M4 Pro), rests in about two fifths of the time left, and errors where none of its braking maps fits before the path ends: late in short, fast motions, and for some states early in a motion at speed (52 of 960 through the first fifth of 48 planned motions).

### Torque limits

`RobotOptions::torque: Some(TorqueOptions { gravity })` keeps every joint's torque within its limit wherever a trajectory is timed, stopped or checked, under that gravity in the robot's frame ((0, 0, -9.81) by default; a robot on a wall or tilted has it along another direction). It is opt-in: `None`, the default, leaves every timing as it was, to the bit.

- **What it reads.** Each link's mass, centre of mass and inertia, and each joint's torque (force) limit, from the description: URDF `<inertial>` and `<limit effort>`; MJCF `<inertial>`, or the mass of a body's geoms where MuJoCo takes it from them (`inertiafromgeom`: primitives by their closed forms, a mesh as MuJoCo's `inertia` mode says, which by default is the mesh's own where it is convex and unknown where not), joint `armature` and `actuatorfrcrange`, and each joint actuator's `gear` times its `forcerange` (a motor's `ctrlrange` where it has none); OpenUSD `PhysicsMassAPI` where it authors mass, centre of mass and inertia, a drive's `maxForce`, `MjcActuator` force ranges and `mjc:armature`. `JointLimits::torque` replaces a joint's limit. Nothing is guessed: loading fails where a moving link's mass is unknown (an MJCF geom with `shellinertia` or a mesh that is not convex under MuJoCo's default mesh inertia, which overestimates it, as the 2F-85's `base_mount`; a USD body whose mass PhysX would compute), where the description gives no mass, or where no joint has a torque limit. `robot.qualify()` lists links with geometry and no mass in `massless` first. A joint others follow (mimics, a loop's passive joints) bears their torques.
- **What it carries.** `Held::payload` (`Inertial { mass, centre_of_mass, inertia }` in the object's frame; `Inertial::solid(mass, &shape)` spreads a mass through a shape evenly), `AttachedObject::inertial`, and `Pick::payload` for what a pick lifts. Every call that holds it is timed carrying it: tasks, `time` with `PathTiming::holding`, a `Follower`'s replans and stops, and a robot that has it attached. A held object without one weighs nothing: the arm keeps its own limits only. Hands that hold an object together cannot carry a mass, and a handover refuses one: how its weight is shared between the arms is not determined.
- **How it is kept.** The torque along a path is `τ = A s̈ + B ṡ² + G`, with `A = M(q) q′`, `B = M(q) q″ + C(q, q′) q′` and `G = g(q)`, each from the recursive Newton-Euler algorithm at every TOPP stage, as toppra and Drake write TOPP's torque constraint: two more lines per joint and stage, beside acceleration's. The smoothed map is measured against the same coefficients between stages, and stretched or slowed where it overshoots as for acceleration. `check` measures each torque by the inverse dynamics at its samples. `robot.torque(&state)` is the inverse dynamics at one state, and `trajectory.torque_load(&robot)` each joint's largest torque as a share of its limit.
- **Where it cannot.** Where gravity alone needs more torque than a joint has anywhere along the path, no timing holds it there and no stop could: `Error::Unsafe` names the joint, where along the path, and the torque. Planning does not know torque: such a path is found, then refused when it is timed.
- **Not modelled.** Joint friction and damping, torque-speed curves and limits on how fast torque changes; a base moving outside the robot's joints.
- **Cost.** Off, timing costs what it did. On, the Panda's timings take 1.3 to 2.6 times as long: on the Ryzen, 451 µs from rest against 234, 444 against 186 for the hand's straight moves, 593 against 345 from a moving start and 931 against 743 for a stop; carrying 3 kg, 525, 448, 830 and 1,146 µs, as more stages come near a limit. The inverse dynamics take 0.45 µs per stage for 7 joints and 0.80 µs for 14 ([runs](benchmarks.md#timing-with-torque-limits)).

### Starting from a moving state

To replan mid-motion, give `PlanProblem::start_motion` the robot's current velocity and acceleration. The spline's first control points then continue that motion, and `Trajectory::moving(&robot, path, &start_motion)` times it from exactly that state, as fast as the limits allow.
- `plan` only returns splines that can run from that state: `Trajectory::moving` times them from it, keeping every limit and joint range, as `check_from` checks. Where momentum would carry a joint out of its range in the first span, longer first spans are tried; a path that still cannot run is not returned.
- The spline's first spans last as long as the robot needs to change its velocity (about |v| / a). Where it still cannot follow the motion, longer spans are tried, and then trajectory optimization smooths the spline until it can.
- Timing gives the start the full limits, since its motion is not ours to choose, easing over the path's first two spans to those the rest keeps, and stretches the rest of the motion where its smoothed map needs it while keeping the start's speed. Replanned to new goals from halfway along planned Panda motions, at about 3 rad/s, motions take 3.5 s on average, against 12.9 s when timing gave up on such starts, and none took longer ([Benchmarks](benchmarks.md#replanning-while-moving)).
- When reaches are replanned to the same goal from partway through, plans succeeded every time, with every joint below 1.5 rad/s and with one faster, near the Panda's full speed (24 of 24). Where one fails, momentum carries a joint out of its range or into the scene.
- A path that cannot brake in time is refused with `Error::Unsafe`.
- `trajectory.check_from(&robot, &state)` verifies that a trajectory starts at a given state: each position to 1e-4 of (1 + |q|) rad, each velocity and acceleration to 1e-4 of its value plus the joint's limit.

```rust,no_run
use batchplan::{
    Device, Error, JointState, PlanOptions, PlanProblem, Robot, RobotOptions, StartMotion,
    Trajectory, World,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load(
        "assets/ur5e/ur_description/urdf/ur5e.urdf",
        &RobotOptions::default(),
    )?;
    let device = Device::cpu(&robot)?;
    let worlds = device.upload(&[World::default()])?;
    let now = JointState {
        position: robot.default_q().to_vec(),
        velocity: vec![0.2; robot.dof()],
        acceleration: vec![0.0; robot.dof()],
    };
    let motion = StartMotion {
        velocity: now.velocity.clone(),
        acceleration: now.acceleration.clone(),
    };
    let goal = vec![0.5, -1.2, 1.0, -1.4, -1.5, 0.3];
    let problem = PlanProblem {
        start_motion: Some(motion.clone()),
        ..PlanProblem::new(now.position.clone(), goal)
    };
    let result = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default())?;
    if let Ok(planned) = result.at(0) {
        let trajectory = Trajectory::moving(&robot, planned.path, &motion)?;
        trajectory.check_from(&robot, &now)?;
        println!("{:.2} s from the moving start", trajectory.duration());
    }
    Ok(())
}
```

## Live motion

A `Follower` runs a trajectory while the world changes. Each `tick(&device, &worlds, now, measured)` returns the state to command (`Tick`) and checks the rest of the motion against the worlds it is given: samples `check_every` apart (20 ms), in one `evaluate` batch. `now`, and every time a status gives back, is seconds on the caller's clock, in single precision: count it from a recent origin, such as when the loop starts, since an `f32` holds a millisecond only below about 16,000 s (4.5 h). Seconds since 1970 would stop the commanded state moving between ticks.
- **Path or goal:** `FollowerOptions::keeps` says what the follower keeps where the rest of the motion collides, or the robot is measured past `tolerance`. `Keeps::Path`, the default, keeps the trajectory's path: it stops on the path and reports `Blocked` at rest, and holds a robot measured past `tolerance` where it is, `Blocked`; follow the rest of the path again from there, or give up. That is right for any trajectory. `Keeps::Goal` keeps only its goal: it plans a new free-space motion to where the trajectory ends, at full speed, wherever the planner finds a way, which is right only for a trajectory from `plan`, whose path was the planner's choice too. A followed tool path (`follow`, timed with `HandSpeed`) or a joined motion (`join`) must keep its path, as the hand's straight move to a grasp or away from it must, so follow it keeping its path. The follower cannot tell where a trajectory came from: the caller says.
- **Measured state:** given the state the robot was measured in, a tick compares it with where the trajectory has it. Within `tolerance` (0.2 rad per joint), as a servo settles short under load, the follower goes on from its own states, so commands never step. Farther, as an arm held back or pushed, one that replans plans from the measured state, within `budget`, and reports `Reanchored { off }`; one that stops, or cannot plan, holds the robot where it is and reports `Blocked`. `None` trusts the trajectory, as in simulation.
- **Replanned:** with `Keeps::Goal`, when the rest collides, it plans from the state the trajectory reaches `budget + lead` later (50 ms and 0), starting in motion, within `budget`, and switches to the new trajectory then. A tick that replans takes as long as the plan, up to `budget`; a controller that keeps running the current trajectory meanwhile (`trajectory()`, `began()`) never waits for it. `Replanned { at, trajectory }` hands the new trajectory over when it is planned, so a controller in another process or on the robot can take it up at `at`; `lead` is the time it has to get there. Only replans wait for the lead: stops, re-anchors and collisions take effect at the tick that reports them, and each drops a replan sent before. On `Stopping`, `Collides` or `Blocked` such a controller stops the robot itself; on `Reanchored` it takes up `trajectory()` from `began()`, the tick's time, as soon as it can.
- **Before a takeover:** the rest of the motion is the current trajectory up to the takeover, then the replan. If either collides, as where what the replan went around has moved since, the replan is dropped. Where the current trajectory alone is clear, the follower keeps to it and reports `Following`; where it collides, another is planned as at any tick, from where the current trajectory is `budget + lead` later, its `Replanned` replacing the one before; where none starts before the current trajectory collides, or none is found in time, the robot stops. A controller in another process drops a replan it holds on any status but `Replanned` before its takeover.
- **Stopping, then blocked:** with `Keeps::Path`, or when no plan arrives in time, or the collision comes sooner than `budget + lead`, it takes the controlled stop along its path and reports `Blocked` at rest. Every tick of the stop while it is clear reports `Stopping { contacts }`: what the rest of the motion collided with where it was first found to, as `Device::contacts` lists it, its obstacles numbered as in the worlds given to the tick the stop began at, however the worlds change after. A graze the GPU's check finds just outside what the CPU threads list names the nearest within 0.1 mm. Plan again from there, or give up.
- **Collides:** the stop is checked too. When no stop within the limits ends short of the collision, the status is `Collides { at, contacts }`, with the time it comes and what the robot collides with then, numbered as in that tick's worlds, and at a graze the nearest within 0.1 mm, as for `Stopping`: stop the robot some other way.
- **Holding an object:** `FollowerOptions::holding` takes the `Held` the trajectory was planned holding ([holding objects](robots.md#holding-objects)), with the robot and the devices that do not hold it, as a problem's `holding` does. The rest of the motion and any stop are checked with the object in the hand, contacts name it (`RobotPart::Held(hand)`), and replans and re-anchors carry it; what it may touch is the worlds' `Touch::held`. The first tick on a device builds the device that holds it, and later ticks on that device reuse it (a follower keeps one, so alternating ticks between two devices builds each time): on a GPU that builds kernels unless a call there has already held an object in that hand, as the plan the trajectory came from has.

`servo(&device, &worlds, world, &state, target, &ServoOptions)` is one control step of the hand toward a pose that may move, as MoveIt Servo does. The step works like this:
- **Velocity:** the hand moves at the pose's error times `gain`, within the `linear` and `angular` caps, by damped least squares on its Jacobian. It turns the shorter way round.
- **Limits:** the joints keep their velocity, acceleration and jerk limits, and reach the velocity they are asked for without overshooting it. A joint brakes in time to rest within its range.
- **Near obstacles:** it checks where the robot would come to rest if it braked at the limits from the state it commands, and the path there, with clearances exact out to `slow_within`. Within `slow_within` of an obstacle (2 cm) it slows, so that an even deceleration brings it to `halt_within` (2 mm); there it brakes to rest instead.
- **Too close to stop:** `Halted { clearance }` carries the least clearance while it brakes. At zero or below, no stop within the limits ends short of contact, as when an obstacle appears closer than the robot can stop.
- **What it slows or halts for:** a step that slows or halts lists it in `ServoStep::contacts`, nearest first, as `Device::contacts` lists contacts: what the robot comes within `slow_within` of at the configuration that comes nearest on the braking path from the state it would command at full speed. Pairs of the robot's own links are listed only where they halted the step, at contact, since they slow nothing. That costs one more configuration's contacts, on those steps only; every other step's `contacts` is empty and costs nothing.
- **Within the joints' limits, in the solve.** A step solves the hand's motion for the joints that can follow: a joint asked past its velocity limit, or toward an end of its range it must brake for, is held at the velocity it will have and the others are solved for the rest, so the arm goes on with the joints it has left where one runs out. The joints then move toward what is asked as one, each by the same share of its change of velocity, so the hand's motion turns toward the one asked along a straight line and not by each joint's own pace; and they are slowed as one where the twist they are asked would take the hand past `linear` or `angular`, which the solve can ask near a weak direction, where it gives more turning for less travel or the reverse. `ServoOptions::damping` (0.05) is the least damping of the solve: near a singular pose the hand's weakest direction is damped by more where the joints could not follow what is asked along it, by the least that keeps their speed, acceleration and jerk within their limits on the way in. With the default damping and caps it seldom adds any, and the hand keeps within 2% of its caps (two Pandas, a UR5e, and chains with a slide and with a mimic follower, toward targets out of reach, across singular poses and into range ends). With a fifth of the default damping those arms still come to rest at full stretch toward a target out of reach, `Stalled` once and never backing away, but crossing a singular pose the hand passes its cap by up to 1.3 times for some steps. With no damping at all the solve is singular at a singular pose: the hand stays within reach of where it should be, and the status changes back and forth there, hundreds of times on some reaches.
- **Stalled:** where the joints free to move give the hand less than a hundredth of the motion asked of it, along that motion, the step is `Stalled`. A joint is not free where the step brakes it for the end of its range that it is asked toward, it no longer moves the way asked, and a step from there would brake it too. A target out of reach, one a singularity keeps the hand from, and one only joints at the ends of their ranges could bring it to all end this way. The status describes the step's command, not whether the robot is at rest: an arm stretched out toward a target 1.5 m away is `Stalled` while it still creeps on. A joint decelerating into the end of its range still turns the way asked, so its steps stay `Normal` until it can turn no further, the steps that let it creep the last hair to its end among them; from then on they are `Stalled`, with one change-over. Joints turning back for a target the other way are free, even while braked for the end they came toward. Along a direction the arm moves the hand in weakly, with singular value `s`, the solve gives `s² / (s² + damping²)` of the motion asked, so more `damping` reads steps near a singular pose as `Stalled` sooner, with the hand still creeping: at 0.5, ten times the default, a reach to 5 mm short of full stretch reads `Stalled` for 93 s before it arrives; at 0.2 no step of it does.

`ServoStep::status` says whether the step moved normally, slowed, halted, stalled or arrived. `Slowing`, `Halted` and `Arrived` take precedence over `Stalled`.

```rust,no_run
use batchplan::{
    Device, Error, FollowStatus, Follower, FollowerOptions, Keeps, PlanOptions, PlanProblem, Robot,
    RobotOptions, Trajectory, World, WorldId,
};

fn main() -> Result<(), Error> {
    let robot = Robot::load(
        "assets/ur5e/ur_description/urdf/ur5e.urdf",
        &RobotOptions::default(),
    )?;
    let device = Device::cpu(&robot)?;
    let worlds = device.upload(&[World::default()])?;
    let goal = vec![0.5, -1.2, 1.0, -1.4, -1.5, 0.3];
    let problem = PlanProblem::new(robot.default_q(), goal);
    let result = batchplan::plan(&device, &worlds, &[problem], &PlanOptions::default())?;
    let Ok(planned) = result.at(0) else {
        return Ok(());
    };
    let trajectory = Trajectory::try_new(&robot, planned.path, 1.0)?;
    // A trajectory from `plan`: the follower keeps only its goal, and may replan its path.
    let replan = FollowerOptions {
        keeps: Keeps::Goal,
        ..FollowerOptions::default()
    };
    let mut follower = Follower::try_new(&robot, WorldId(0), trajectory, 0.0, replan)?;
    // A 100 Hz loop; upload the worlds again whenever perception updates them. A tick that
    // replans can take up to the 50 ms budget.
    for step in 0..10_000 {
        let tick = follower.tick(&device, &worlds, step as f32 * 0.01, None)?;
        // Command tick.state here.
        if matches!(tick.status, FollowStatus::Arrived | FollowStatus::Blocked) {
            break;
        }
    }
    Ok(())
}
```

## Options worth knowing

| Option | Default | What it trades |
|---|---|---|
| `IkOptions::seeds` | 64 | More seeds find more and better-cleared solutions, at proportional cost. |
| `PlanOptions::rrt.max_iterations` | 10,000 | Samples a search draws without its clearance before it gives up, after up to 500 with it: more solve rarer problems, and unsolvable ones take longer to give up. |
| `PlanOptions::rrt.clearance`, `shortcut.clearance` | 1.5 cm, 1 cm | Distance searches and shortcuts keep from obstacles, away from the path's ends. More in shortcuts keeps paths clear of geometry the spheres miss, but makes them longer. |
| `PlanOptions::shortcut.passes` | 3 | Shortcut and smoothing passes: more give shorter paths, at some time. |
| `PlanOptions::shortcut.straighten` | on | Straighten each joint along the path: about 1% shorter paths on the Panda benchmark and 13–18% less joint travel on pick-and-place carries, for about 3% of batched throughput. |
| `PlanOptions::control_points` | 24 | Control points of the spline and of optimized seeds: more follow longer paths more closely. A searched path that no spline this size follows gets more. |
| `PlanOptions::seeds` | 0 | Trajectory optimization seeds per problem: with 2, paths are about 3% shorter (shorter than cuRobo's on its benchmark), at milliseconds per problem. |
| `RobotOptions::velocity_scale`, `acceleration_scale`, `jerk_scale` | 1 | A slower robot everywhere: plans, timings, checks and replanning from motion all keep to the scaled limits. `Trajectory::try_new`'s speed scale slows one trajectory instead. |
| `PlanOptions::time_budget` | none | Bounded latency, at the cost of determinism. |
