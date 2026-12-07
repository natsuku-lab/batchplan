//! Joining motions without stopping (`join`), on every device: the joined motion turns within the
//! blend radius of each join and is the motions themselves elsewhere, finishes sooner than the
//! motions one after another and never later, keeps the limits and the sequence's constraints, and
//! checks its blends with what a hand holds.
//! Falling back from blends that collide is tested in `src/join.rs`.

#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::rng::Rng;
use batchplan::{
    CollisionWeights, Device, Hand, HandConstraint, Held, JoinOptions, JoinResult, Obstacle,
    PlanOptions, PlanProblem, Pose, Robot, Sequence, ToolPath, ToolPathOptions, Trajectory, World,
    WorldId, Worlds,
};
use glam::{Quat, Vec3};

/// The radius the tests join at: 5 cm.
const BLEND: f32 = 0.05;

/// `paths` joined within `blend` at every join.
fn join(device: &Device, worlds: &Worlds, paths: Vec<Vec<f32>>, blend: f32) -> JoinResult {
    let sequence = Sequence {
        world: WorldId(0),
        blends: vec![blend; paths.len() - 1],
        paths,
        constraints: vec![],
        holding: None,
    };
    batchplan::join(device, worlds, &[sequence], &JoinOptions::default()).unwrap()
}

/// The hand moved `down` meters down from the ready pose, then `side` sideways: two straight
/// motions with a right-angled corner between them. Returns them and the hand's start, corner and
/// end.
fn corner(device: &Device, worlds: &Worlds, down: f32, side: f32) -> (Vec<Vec<f32>>, [Vec3; 3]) {
    let robot = device.robot();
    let start = robot.ee_pose(robot.default_q(), Hand(0));
    let corner = start.position - Vec3::new(0.0, 0.0, down);
    let end = corner + Vec3::new(0.0, side, 0.0);
    let o = ToolPathOptions::default();
    let mut from = robot.default_q().to_vec();
    let mut paths = vec![];
    for to in [corner, end] {
        let path = ToolPath {
            world: WorldId(0),
            start: from.clone(),
            hand: Hand(0),
            waypoints: vec![Pose::new(to, start.rotation)],
            hold: vec![],
            holding: None,
            also: vec![],
            tool_offset: None,
            tolerance: None,
        };
        let followed = batchplan::follow(device, worlds, &[path], &o).unwrap();
        assert_eq!(
            followed.get(0).fraction,
            1.0,
            "{:?}",
            followed.get(0).stopped
        );
        let p = followed.get(0).path.clone();
        from = p[p.len() - robot.dof()..].to_vec();
        paths.push(p);
    }
    (paths, [start.position, corner, end])
}

/// The configurations a path passes through, timed and sampled at 500 Hz.
fn samples(robot: &Robot, path: &[f32]) -> Vec<f32> {
    let trajectory = Trajectory::try_new(robot, path, 1.0).unwrap();
    trajectory.sample(500.0).unwrap().positions
}

/// The distance from `p` to the segment from `a` to `b`.
fn off_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
    p.distance(a + (b - a) * t)
}

/// Seconds the paths take, each timed alone.
fn duration(robot: &Robot, paths: &[Vec<f32>]) -> f32 {
    paths
        .iter()
        .map(|p| Trajectory::try_new(robot, p, 1.0).unwrap().duration())
        .sum()
}

#[test]
fn joined_motions_turn_within_the_blend_and_finish_sooner() {
    let robot = common::panda().unwrap();
    let precision = ToolPathOptions::default().precision;
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[World::default()]).unwrap();
        let (paths, [start, corner, end]) = self::corner(&device, &worlds, 0.1, 0.1);
        let joined = join(&device, &worlds, paths.clone(), BLEND);
        let radius = joined.get(0).blends[0].expect("a free corner blends");
        assert!(radius > 0.0 && radius <= BLEND, "{name}: blend {radius} m");
        assert_eq!(
            joined.get(0).paths.len(),
            1,
            "{name}: one motion, without stopping"
        );
        let path = &joined.get(0).paths[0];

        let trajectory = Trajectory::try_new(&robot, path, 1.0).unwrap();
        trajectory.check(&robot).unwrap();
        let apart = duration(&robot, &paths);
        assert!(
            trajectory.duration() < apart,
            "{name}: {} s joined, {apart} s apart",
            trajectory.duration()
        );

        // Beyond the blend radius of the corner, the hand is on the two lines; within it, it turns
        // without passing through the corner itself.
        let mut nearest = f32::INFINITY;
        for q in samples(&robot, path).chunks(robot.dof()) {
            let p = robot.ee_pose(q, Hand(0)).position;
            nearest = nearest.min(p.distance(corner));
            if p.distance(corner) > radius + 1e-4 {
                let off = off_segment(p, start, corner).min(off_segment(p, corner, end));
                assert!(off <= precision + 1e-4, "{name}: {off} m off the lines");
            }
        }
        assert!(
            nearest > 1e-3,
            "{name}: the hand passes {nearest} m from the corner"
        );
    }
}

#[test]
fn planned_motions_join_within_the_limits_alike_on_every_device() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    // A sweep across the front, each motion carrying on roughly where the last was going.
    let stops_at = [
        vec![-1.2, -0.6, 0.0, -2.2, 0.0, 1.6, 0.8],
        vec![-0.4, -0.3, 0.1, -1.9, 0.1, 1.7, 0.7],
        vec![0.4, -0.2, 0.2, -1.8, 0.2, 1.8, 0.6],
        vec![1.2, -0.4, 0.3, -2.0, 0.3, 1.9, 0.5],
    ];
    let problems: Vec<PlanProblem> = stops_at
        .windows(2)
        .map(|w| PlanProblem::new(w[0].clone(), w[1].clone()))
        .collect();
    let mut first: Option<JoinResult> = None;
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&[World::default()]).unwrap();
        let plans = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default()).unwrap();
        let paths: Vec<Vec<f32>> = (plans.iter().filter_map(Result::ok))
            .map(|planned| planned.path.to_vec())
            .collect();
        assert_eq!(paths.len(), 3, "{name}: every motion plans");
        let joined = join(&device, &worlds, paths.clone(), BLEND);
        assert_eq!(joined.get(0).blends.len(), 2);
        assert!(
            joined.get(0).blends.iter().all(Option::is_some),
            "{name}: {:?}",
            joined.get(0).blends
        );
        assert_eq!(
            joined.get(0).paths.len(),
            1,
            "{name}: one motion, without stopping"
        );
        let path = &joined.get(0).paths[0];
        assert_eq!(
            &path[..n],
            &stops_at[0][..],
            "{name}: starts where the first starts"
        );
        assert_eq!(
            &path[path.len() - n..],
            &paths[2][paths[2].len() - n..],
            "{name}"
        );
        let trajectory = Trajectory::try_new(&robot, path, 1.0).unwrap();
        trajectory.check(&robot).unwrap();
        let apart = duration(&robot, &paths);
        assert!(
            trajectory.duration() < 0.9 * apart,
            "{name}: {} s, {apart} s apart",
            trajectory.duration()
        );
        match &first {
            None => first = Some(joined),
            Some(cpu) => {
                assert_eq!(
                    joined.get(0).paths,
                    cpu.get(0).paths,
                    "{name}: joins as the CPU does"
                );
                assert_eq!(joined.get(0).blends, cpu.get(0).blends, "{name}");
            }
        }
    }
}

#[test]
fn longer_sequences_never_finish_later_than_their_motions() {
    // Random planned sequences of three to five motions on the SO-101: each join's blend is weighed
    // against the stretch so far, so no stretch of joined motions takes longer than they do apart.
    // So too on the Panda for motions that turn back.
    let robot = Robot::load(
        common::asset("so101/so101_new_calib.urdf"),
        &Default::default(),
    )
    .unwrap();
    let n = robot.dof();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let mut rng = batchplan::rng::Rng::new(3);
    let mut random = || -> Vec<f32> {
        (0..n)
            .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
            .collect()
    };
    let mut sequences = vec![];
    for k in 0..60 {
        let stops: Vec<Vec<f32>> = std::iter::once(robot.default_q().to_vec())
            .chain((0..3 + k % 3).map(|_| random()))
            .collect();
        let problems: Vec<PlanProblem> = stops
            .windows(2)
            .map(|w| PlanProblem::new(w[0].clone(), w[1].clone()))
            .collect();
        let plans = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default()).unwrap();
        let paths: Option<Vec<Vec<f32>>> = plans
            .iter()
            .map(|answer| answer.ok().map(|planned| planned.path.to_vec()))
            .collect();
        sequences.extend(paths);
    }
    assert!(
        sequences.len() >= 20,
        "{} sequences planned",
        sequences.len()
    );
    for blend in [0.02, 0.05, 0.1] {
        let sequences: Vec<Sequence> = sequences
            .iter()
            .map(|paths| Sequence {
                world: WorldId(0),
                paths: paths.clone(),
                blends: vec![blend; paths.len() - 1],
                constraints: vec![],
                holding: None,
            })
            .collect();
        let joined =
            batchplan::join(&device, &worlds, &sequences, &JoinOptions::default()).unwrap();
        let each = joined.iter().map(|answer| answer.paths).zip(&sequences);
        for (i, (stretches, sequence)) in each.enumerate() {
            let (joined, apart) = (
                duration(&robot, stretches),
                duration(&robot, &sequence.paths),
            );
            assert!(
                joined <= apart,
                "blend {blend} m, sequence {i} of {} motions: {joined} s joined, {apart} s apart",
                sequence.paths.len()
            );
        }
    }
    // Out and straight back, and motions that turn by 116 and 153 degrees in joint space: blends
    // through such turns can be slower than stopping, and are kept only where they are not.
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let out = vec![0.6, -0.8, 0.2, -2.2, 0.1, 1.7, 0.5];
    let sequences = [
        vec![
            robot.default_q().to_vec(),
            out.clone(),
            robot.default_q().to_vec(),
        ],
        vec![
            robot.default_q().to_vec(),
            out,
            vec![-0.5, -0.5, -0.3, -1.8, 0.4, 1.9, 1.2],
            vec![0.2, -1.0, 0.5, -2.6, -0.3, 1.4, 0.3],
        ],
    ];
    for stops_at in sequences {
        let problems: Vec<PlanProblem> = stops_at
            .windows(2)
            .map(|w| PlanProblem::new(w[0].clone(), w[1].clone()))
            .collect();
        let plans = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default()).unwrap();
        let paths: Vec<Vec<f32>> = (plans.iter().filter_map(Result::ok))
            .map(|planned| planned.path.to_vec())
            .collect();
        assert_eq!(paths.len(), problems.len());
        for blend in [0.02, 0.05, 0.1, 0.2, 0.4] {
            let joined = join(&device, &worlds, paths.clone(), blend);
            let (joined, apart) = (
                duration(&robot, joined.get(0).paths),
                duration(&robot, &paths),
            );
            assert!(
                joined <= apart,
                "blend {blend} m: {joined} s joined, {apart} s apart"
            );
        }
    }
}

/// Planned paths through `stops`, one per pair.
fn planned(device: &Device, worlds: &Worlds, stops: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let problems: Vec<PlanProblem> = stops
        .windows(2)
        .map(|w| PlanProblem::new(w[0].clone(), w[1].clone()))
        .collect();
    let plans = batchplan::plan(device, worlds, &problems, &PlanOptions::default()).unwrap();
    let paths: Vec<Vec<f32>> = (plans.iter().filter_map(Result::ok))
        .map(|planned| planned.path.to_vec())
        .collect();
    assert_eq!(paths.len(), problems.len(), "every motion plans");
    paths
}

#[test]
fn a_kept_stop_ends_one_stretch_at_rest_and_starts_the_next() {
    // A sweep that blends, then a motion of one span, which leaves no room for a blend.
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let mut paths = planned(
        &device,
        &worlds,
        &[
            vec![-1.2, -0.6, 0.0, -2.2, 0.0, 1.6, 0.8],
            vec![-0.4, -0.3, 0.1, -1.9, 0.1, 1.7, 0.7],
            vec![0.4, -0.2, 0.2, -1.8, 0.2, 1.8, 0.6],
        ],
    );
    let end = paths[1][paths[1].len() - n..].to_vec();
    let on: Vec<f32> = end
        .iter()
        .enumerate()
        .map(|(j, v)| v + if j == 0 { 0.01 } else { 0.0 })
        .collect();
    let middle: Vec<f32> = end.iter().zip(&on).map(|(a, b)| 0.5 * (a + b)).collect();
    paths.push([end.repeat(3), middle, on.repeat(3)].concat());
    let joined = join(&device, &worlds, paths.clone(), BLEND);
    assert!(
        matches!(joined.get(0).blends, [Some(_), None]),
        "{:?}",
        joined.get(0).blends
    );
    let stretches = joined.get(0).paths;
    assert_eq!(stretches.len(), 2);
    assert_eq!(stretches[1], paths[2], "a lone motion is as given");
    assert_eq!(
        &stretches[0][stretches[0].len() - n..],
        &paths[2][..n],
        "they meet"
    );
    for stretch in stretches {
        Trajectory::try_new(&robot, stretch, 1.0)
            .unwrap()
            .check(&robot)
            .unwrap();
    }
}

#[test]
fn each_join_turns_within_its_own_radius() {
    // The sweep of three motions, joined at radii that differ per join, as each item of a Pilz
    // sequence gives its own.
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let paths = planned(
        &device,
        &worlds,
        &[
            vec![-1.2, -0.6, 0.0, -2.2, 0.0, 1.6, 0.8],
            vec![-0.4, -0.3, 0.1, -1.9, 0.1, 1.7, 0.7],
            vec![0.4, -0.2, 0.2, -1.8, 0.2, 1.8, 0.6],
            vec![1.2, -0.4, 0.3, -2.0, 0.3, 1.9, 0.5],
        ],
    );
    let radii = [
        vec![BLEND, 0.0],
        vec![0.0, BLEND],
        vec![0.2, BLEND],
        vec![0.0, 0.0],
    ];
    let sequences: Vec<Sequence> = radii
        .into_iter()
        .map(|blends| Sequence {
            world: WorldId(0),
            paths: paths.clone(),
            blends,
            constraints: vec![],
            holding: None,
        })
        .collect();
    let joined = batchplan::join(&device, &worlds, &sequences, &JoinOptions::default()).unwrap();
    for (sequence, (blends, stretches)) in sequences
        .iter()
        .zip(joined.iter().map(|answer| (answer.blends, answer.paths)))
    {
        let asked = &sequence.blends;
        for (k, (&radius, &got)) in asked.iter().zip(blends).enumerate() {
            match got {
                None => assert_eq!(radius, 0.0, "join {k} of {asked:?} stops"),
                Some(got) => assert!(
                    got > 0.0 && got <= radius,
                    "join {k} of {asked:?} turns within {got} m"
                ),
            }
        }
        let stops = asked.iter().filter(|&&r| r == 0.0).count();
        assert_eq!(
            stretches.len(),
            1 + stops,
            "{asked:?}: a stretch per stop and one more"
        );
        // Stopping at every join gives the motions as they are, one after another.
        if stops == asked.len() {
            assert_eq!(stretches, &paths, "{asked:?}");
        }
    }
}

#[test]
fn a_stop_separates_the_joins_either_side_of_it() {
    // Random planned motions joined at radii [r, 0, r] join as the two sequences either side of
    // the stop, joined alone: how one side is split to time it never depends on the other.
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&[World::default()]).unwrap();
    let mut rng = batchplan::rng::Rng::new(5);
    let mut compared = 0;
    for trial in 0..24 {
        let stops: Vec<Vec<f32>> = (0..5)
            .map(|_| {
                (0..n)
                    .map(|j| {
                        let (lower, upper) = (robot.lower()[j], robot.upper()[j]);
                        let middle = 0.5 * (lower + upper);
                        rng.range(
                            middle - 0.3 * (upper - lower),
                            middle + 0.3 * (upper - lower),
                        )
                    })
                    .collect()
            })
            .collect();
        let problems: Vec<PlanProblem> = stops
            .windows(2)
            .map(|w| PlanProblem::new(w[0].clone(), w[1].clone()))
            .collect();
        let plans = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default()).unwrap();
        let Some(paths) = plans
            .iter()
            .map(|answer| answer.ok().map(|planned| planned.path.to_vec()))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let r = [0.02, 0.05, 0.1][trial % 3];
        let sequence = |paths: &[Vec<f32>], blends: Vec<f32>| Sequence {
            world: WorldId(0),
            paths: paths.to_vec(),
            blends,
            constraints: vec![],
            holding: None,
        };
        let sequences = [
            sequence(&paths, vec![r, 0.0, r]),
            sequence(&paths[..2], vec![r]),
            sequence(&paths[2..], vec![r]),
        ];
        let joined =
            batchplan::join(&device, &worlds, &sequences, &JoinOptions::default()).unwrap();
        let apart: Vec<Vec<f32>> = (joined.get(1).paths.iter())
            .chain(joined.get(2).paths)
            .cloned()
            .collect();
        let blends: Vec<Option<f32>> =
            [joined.get(1).blends[0], None, joined.get(2).blends[0]].to_vec();
        assert_eq!(joined.get(0).blends, blends, "trial {trial}, {r} m");
        assert_eq!(joined.get(0).paths, apart, "trial {trial}, {r} m");
        compared += 1;
    }
    assert!(compared >= 16, "{compared} trials planned");
}

/// Blends keep the sequence's constraints: motions planned with the gripper within 2° of straight
/// down, joined 30 cm wide, stay within it once timed, where the same blends without the
/// constraint tilt it past (to 11.0° on the Ryzen, 4.3° on the M4 Pro). The goals are seed 4's:
/// once splines passed through points projected inside the cone, seed 3's unconstrained blends
/// stayed within 1.14°, inside it, on the Ryzen and on its Radeon (2026-11-03). Blends between
/// motions that keep the cone stray past it only where they are wide.
#[test]
fn blends_keep_the_sequence_constraints() {
    let robot = common::panda().unwrap();
    let down = common::upright(0.0);
    let upright = HandConstraint {
        tilt: 2f32.to_radians(),
        ..HandConstraint::new(Hand(0), Pose::new(Vec3::ZERO, down))
    };
    let tilt =
        |q: &[f32]| (robot.ee_pose(q, Hand(0)).rotation * Vec3::Z).angle_between(down * Vec3::Z);
    // The same stops for every device: IK on the GPU lands a little elsewhere.
    let cpu = Device::cpu(&robot).unwrap();
    let scene = common::pillar_scene();
    let reaching = cpu.upload(std::slice::from_ref(&scene)).unwrap();
    let (start, goals) = common::upright_reaches(&cpu, &reaching, 24, &mut Rng::new(4)).unwrap();
    let mut stops = vec![start];
    stops.extend(goals.into_iter().take(19));
    for device in common::devices(&robot) {
        let worlds = device.upload(std::slice::from_ref(&scene)).unwrap();
        let problems: Vec<PlanProblem> = stops
            .windows(2)
            .map(|w| PlanProblem {
                constraints: vec![upright],
                ..PlanProblem::new(w[0].clone(), w[1].clone())
            })
            .collect();
        let planned =
            batchplan::plan(&device, &worlds, &problems, &PlanOptions::default()).unwrap();
        let paths: Vec<Vec<f32>> = planned
            .iter()
            .map(|answer| answer.expect("an upright motion").path.to_vec())
            .collect();
        let most = |constraints: Vec<HandConstraint>| {
            let sequence = Sequence {
                world: WorldId(0),
                blends: vec![0.3; paths.len() - 1],
                paths: paths.clone(),
                constraints,
                holding: None,
            };
            let joined =
                batchplan::join(&device, &worlds, &[sequence], &JoinOptions::default()).unwrap();
            assert!(
                joined.get(0).blends.iter().any(Option::is_some),
                "nothing blended"
            );
            joined
                .get(0)
                .paths
                .iter()
                .flat_map(|p| samples(&robot, p))
                .collect::<Vec<f32>>()
                .chunks(robot.dof())
                .map(tilt)
                .fold(0.0, f32::max)
        };
        let (kept, free) = (most(vec![upright]), most(vec![]));
        assert!(
            kept <= upright.tilt + 1e-5 && free > upright.tilt + 1e-3,
            "{}: the joined motion tilts {:.3}° with the constraint and {:.3}° without",
            device.name(),
            kept.to_degrees(),
            free.to_degrees()
        );
    }
}

#[test]
fn a_blend_is_checked_with_what_the_hand_holds() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    // A ball carried 6 cm past the hand's frame through a turn of 60 degrees, and one standing
    // inside the turn at its height: the motions pass it, the hand passes over it, and the blend
    // the motions join within takes the carried ball through it.
    let held = Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        also: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        hand: Hand(0),
        object: Obstacle::sphere(Vec3::ZERO, 0.02),
        grasp: Pose::new(Vec3::Z * -0.06, Quat::IDENTITY),
        payload: None,
    };
    let ready = robot.ee_pose(robot.default_q(), Hand(0));
    let down = ready.rotation * Vec3::Z;
    let first = ready.rotation * Vec3::X;
    let second = Quat::from_axis_angle(down, 60f32.to_radians()) * first;
    let corner = ready.position + first * 0.25;
    let inward = (second - first).normalize();
    let standing = Obstacle::sphere(corner + down * 0.06 + inward * 0.055, 0.02);
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device
            .upload(&[World::new(vec![standing.clone()])])
            .unwrap();
        let mut from = robot.default_q().to_vec();
        let mut paths = vec![];
        for to in [corner, corner + second * 0.25] {
            let path = ToolPath {
                world: WorldId(0),
                start: from.clone(),
                hand: Hand(0),
                waypoints: vec![Pose::new(to, ready.rotation)],
                hold: vec![],
                holding: Some(held.clone()),
                also: vec![],
                tool_offset: None,
                tolerance: None,
            };
            let o = ToolPathOptions::default();
            let followed = batchplan::follow(&device, &worlds, &[path], &o).unwrap();
            assert_eq!(
                followed.get(0).fraction,
                1.0,
                "{name}: the motions clear the ball"
            );
            let p = followed.get(0).path.clone();
            from = p[p.len() - n..].to_vec();
            paths.push(p);
        }
        let sequence = |holding: Option<Held>| Sequence {
            world: WorldId(0),
            paths: paths.clone(),
            blends: vec![0.15],
            constraints: vec![],
            holding,
        };
        // The one that holds the ball first: each comes back in its place.
        let sequences = [sequence(Some(held.clone())), sequence(None)];
        let o = JoinOptions::default();
        let joined = batchplan::join(&device, &worlds, &sequences, &o).unwrap();
        let (carrying, bare) = (joined.get(0).blends[0], joined.get(1).blends[0]);
        assert!(
            bare > Some(0.1),
            "{name}: the bare hand turns wide, {bare:?}"
        );
        assert!(
            carrying < bare,
            "{name}: {carrying:?} holding the ball, {bare:?} without"
        );
        // Carried along each, the ball hits the one standing on the bare hand's path alone.
        let attached = robot.attach(&held.attachment(&robot).unwrap()).unwrap();
        let holder = device.with_robot(&attached).unwrap();
        let clearance = |stretches: &[Vec<f32>]| {
            let q: Vec<f32> = stretches.iter().flat_map(|p| samples(&robot, p)).collect();
            let weights = CollisionWeights::default();
            let checked = holder.evaluate(&worlds, &vec![WorldId(0); q.len() / n], &q, &weights);
            let nearest = checked.unwrap().world_clearance.into_iter();
            nearest.fold(f32::INFINITY, f32::min)
        };
        let (carried, alone) = (
            clearance(joined.get(0).paths),
            clearance(joined.get(1).paths),
        );
        assert!(
            alone < -0.005,
            "{name}: the wide blend clears the ball by {alone} m"
        );
        assert!(
            carried >= 0.0,
            "{name}: the ball is carried {carried} m into the other"
        );
    }
}
