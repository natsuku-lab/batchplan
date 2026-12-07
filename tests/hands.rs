//! Robots with several hands: two arms assembled into one robot, IK toward both hands' targets at
//! once, and an arm without a target held where it is.

#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::rng::Rng;
use batchplan::{
    CollisionWeights, Device, Hand, IkOptions, IkProblem, Obstacle, Part, PlanOptions, PlanProblem,
    Pose, Robot, RobotOptions, SphereOptions, Trajectory, World, WorldId, Worlds,
};
use glam::{Quat, Vec3};

const UR5E: &str = "ur5e/ur_description/urdf/ur5e.urdf";

/// Two UR5e arms a metre apart, facing the same way.
fn two_arms() -> Robot {
    two_arms_within(None)
}

/// [`two_arms`] with their spheres fitted within `budget`.
fn two_arms_within(budget: Option<usize>) -> Robot {
    let part = |prefix: &str, y: f32| Part {
        path: common::asset(UR5E).into(),
        prefix: prefix.into(),
        base: Pose::new(Vec3::new(0.0, y, 0.0), Quat::IDENTITY),
    };
    let options = RobotOptions {
        ee_links: vec!["left_tool0".into(), "right_tool0".into()],
        spheres: SphereOptions {
            budget,
            ..Default::default()
        },
        ..Default::default()
    };
    Robot::assemble(&[part("left_", 0.5), part("right_", -0.5)], &options).unwrap()
}

/// Collision-free configurations of both arms near `robot`'s default.
fn configurations(robot: &Robot, cpu: &Device, worlds: &Worlds, count: usize) -> Vec<Vec<f32>> {
    let n = robot.dof();
    let mut rng = Rng::new(3);
    let mut out = vec![];
    while out.len() < count {
        let q: Vec<f32> = (0..n)
            .map(|j| {
                (robot.default_q()[j] + rng.range(-1.0, 1.0))
                    .clamp(robot.lower()[j], robot.upper()[j])
            })
            .collect();
        if cpu
            .evaluate(worlds, &[WorldId(0)], &q, &CollisionWeights::NONE)
            .unwrap()
            .collision_free(0)
        {
            out.push(q);
        }
    }
    out
}

#[test]
fn two_arms_assemble_into_one_robot() {
    let robot = two_arms();
    let single = Robot::load(common::asset(UR5E), &RobotOptions::default()).unwrap();
    assert_eq!((robot.dof(), robot.hands()), (12, 2));
    assert!(
        robot
            .joint_names()
            .iter()
            .all(|n| n.starts_with("left_") || n.starts_with("right_"))
    );
    let (left, right) = (robot.hand_joints(Hand(0)), robot.hand_joints(Hand(1)));
    assert_eq!((left.len(), right.len()), (6, 6));
    assert!(
        left.iter().all(|j| !right.contains(j)),
        "the arms share joints"
    );
    // Each hand sits where the arm alone puts it, moved to its base.
    let q: Vec<f32> = (0..12).map(|j| 0.1 * j as f32 - 0.5).collect();
    for (hand, joints, y) in [(0, &left, 0.5), (1, &right, -0.5)] {
        let arm: Vec<f32> = joints.iter().map(|&j| q[j]).collect();
        let alone = single.ee_pose(&arm, Hand(0));
        let assembled = robot.ee_pose(&q, Hand(hand));
        assert!((assembled.position - alone.position - Vec3::new(0.0, y, 0.0)).length() < 1e-5);
        assert!(
            assembled.rotation.dot(alone.rotation).abs() > 1.0 - 1e-6,
            "hand {hand} turned"
        );
    }
    assert_eq!(robot.parts().len(), 2);
    // Each hand's frame and the links its joints move are its arm's, prefixed: the first, its
    // shoulder, stands where the arm alone has it, moved to its base.
    let chain = [
        "shoulder_link",
        "upper_arm_link",
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
    ];
    assert_eq!(
        single.hand_chain(Hand(0)),
        chain,
        "the UR5e's six moving links"
    );
    for (hand, joints, prefix, y) in [(0, &left, "left_", 0.5), (1, &right, "right_", -0.5)] {
        assert_eq!(
            robot.ee_link(Hand(hand)),
            format!("{prefix}tool0"),
            "hand {hand}'s frame"
        );
        let own = chain.map(|l| format!("{prefix}{l}"));
        assert_eq!(robot.hand_chain(Hand(hand)), own, "hand {hand}'s links");
        let arm: Vec<f32> = joints.iter().map(|&j| q[j]).collect();
        let alone = single.link_pose(&arm, chain[0]).unwrap().position;
        let shoulder = robot.link_pose(&q, &own[0]).unwrap().position;
        assert!(
            (shoulder - alone - Vec3::new(0.0, y, 0.0)).length() < 1e-5,
            "hand {hand}'s shoulder stands off its base"
        );
    }
    // Where the hands share a joint, the first is what it moves: the torso both arms stand on.
    let torso = common::pandas_on_a_torso();
    for (hand, prefix) in [(0, "left_"), (1, "right_")] {
        let arm = (1..=7).map(|k| format!("{prefix}panda_link{k}"));
        let on_torso: Vec<String> = std::iter::once("torso".to_string()).chain(arm).collect();
        assert_eq!(
            torso.hand_chain(Hand(hand)),
            on_torso,
            "hand {hand} on the torso"
        );
    }
    // The default budget is derived from the robot: a single arm keeps 64, and each of two arms
    // keeps at least that, though their twelve links a joint moves would take six each.
    let budget = |robot: &Robot| {
        let budget = robot.qualify(&Default::default()).unwrap().budget;
        budget.map(|b| (b.spheres, b.derived))
    };
    assert_eq!(budget(&single), Some((64, true)));
    assert_eq!(budget(&robot), Some((128, true)));
}

/// IK reaches both hands' targets at once, of two arms and of hands that share joints, which it
/// solves as one system: with each hand's step taken alone and summed, both moved the shared
/// joints in full, and the default iterations ended short of the targets.
#[test]
fn ik_reaches_both_hands_targets_at_once() {
    let sharing = sharing_hands();
    let (first, second) = (sharing.hand_joints(Hand(0)), sharing.hand_joints(Hand(1)));
    assert!(
        second.len() == 4 && second.iter().all(|j| first.contains(j)),
        "the second hand moves on four of the first's joints"
    );
    for robot in [two_arms(), sharing] {
        ik_reaches_both_hands_targets_of(&robot);
    }
}

fn ik_reaches_both_hands_targets_of(robot: &Robot) {
    let cpu = Device::cpu(robot).unwrap();
    let scene = [World::default()];
    let on_cpu = cpu.upload(&scene).unwrap();
    // Targets both hands reach at once, without touching each other.
    let problems: Vec<IkProblem> = configurations(robot, &cpu, &on_cpu, 32)
        .iter()
        .map(|q| IkProblem {
            world: WorldId(0),
            targets: vec![
                Some(robot.ee_pose(q, Hand(0))),
                Some(robot.ee_pose(q, Hand(1))),
            ],
            seed: None,
            hold: vec![],
            holding: vec![],
            tool_offsets: vec![],
        })
        .collect();
    let o = IkOptions::default();
    for d in common::devices(robot) {
        let worlds = d.upload(&scene).unwrap();
        let ik = batchplan::solve_ik(&d, &worlds, &problems, &o).unwrap();
        let solved: Vec<_> = (problems.iter().zip(ik.iter()))
            .filter_map(|(problem, solutions)| Some((problem, solutions?.best())))
            .collect();
        eprintln!(
            "{}: {} of {} two-hand problems",
            d.name(),
            solved.len(),
            problems.len()
        );
        assert!(
            solved.len() >= 28,
            "{}: solved {} of {}",
            d.name(),
            solved.len(),
            problems.len()
        );
        for &(problem, solution) in &solved {
            for (hand, target) in problem.targets.iter().enumerate() {
                let reached = robot.ee_pose(solution, Hand(hand));
                let target = target.unwrap();
                assert!(
                    (reached.position - target.position).length() < o.position_tolerance,
                    "{}: hand {hand} misses",
                    d.name()
                );
            }
            let e = cpu
                .evaluate(&on_cpu, &[WorldId(0)], solution, &CollisionWeights::NONE)
                .unwrap();
            assert!(e.collision_free(0), "{}: the arms collide", d.name());
        }
    }
}

/// IK's collision push moves only along what keeps every targeted hand where it is: from a
/// configuration already at both hands' targets, each forearm inside a box, one step moves both
/// arms and neither hand, but for what the damping lets through (2.07 and 1.80 mm). Projected
/// with a stale Jacobian, the second hand's push moved the hands 0.29 and 0.27 m. Hands that share
/// joints push as one system: the Panda's hand and its fourth link (`sharing_hands`), a box at its
/// sixth link, leave the arm no motion that keeps both, and neither moves.
#[test]
fn the_collision_push_keeps_both_hands_at_their_targets() {
    let robot = two_arms();
    let q: Vec<f32> = robot.default_q().iter().map(|v| v + 0.4).collect();
    let boxes = ["left_forearm_link", "right_forearm_link"].map(|link| {
        let at = robot.link_pose(&q, link).expect("the forearm is a link");
        Obstacle::cuboid(at.position + Vec3::new(0.0, 0.0, 0.05), Vec3::splat(0.06))
    });
    let scene = [World::new(boxes.to_vec())];
    let problem = IkProblem {
        world: WorldId(0),
        targets: vec![
            Some(robot.ee_pose(&q, Hand(0))),
            Some(robot.ee_pose(&q, Hand(1))),
        ],
        seed: Some(q.clone()),
        hold: vec![],
        holding: vec![],
        tool_offsets: vec![],
    };
    let o = IkOptions {
        seeds: 1,
        iterations: 1,
        ..Default::default()
    };
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let ik = batchplan::solve_ik(&d, &worlds, std::slice::from_ref(&problem), &o).unwrap();
        let stepped = ik.seeds(0).next().unwrap().q;
        let (left, right) = (robot.hand_joints(Hand(0)), robot.hand_joints(Hand(1)));
        let moved = |joints: &[usize]| {
            joints
                .iter()
                .map(|&j| (stepped[j] - q[j]).abs())
                .fold(0.0, f32::max)
        };
        let strayed = |h: usize| {
            (robot.ee_pose(stepped, Hand(h)).position - robot.ee_pose(&q, Hand(h)).position)
                .length()
        };
        eprintln!(
            "{}: the arms move up to {:.4} and {:.4} rad, the hands {:.2e} and {:.2e} m",
            d.name(),
            moved(&left),
            moved(&right),
            strayed(0),
            strayed(1)
        );
        assert!(
            moved(&left) > 0.01 && moved(&right) > 0.01,
            "{}: both boxes push their arm",
            d.name()
        );
        for h in 0..2 {
            assert!(
                strayed(h) < 1e-2,
                "{}: hand {h} strays {} m",
                d.name(),
                strayed(h)
            );
        }
    }
    let robot = sharing_hands();
    let q = robot.default_q().to_vec();
    let at = robot
        .link_pose(&q, "panda_link6")
        .expect("the sixth link is a link");
    let scene = [World::new(vec![Obstacle::cuboid(
        at.position,
        Vec3::splat(0.06),
    )])];
    let problem = IkProblem {
        world: WorldId(0),
        targets: vec![
            Some(robot.ee_pose(&q, Hand(0))),
            Some(robot.ee_pose(&q, Hand(1))),
        ],
        seed: Some(q.clone()),
        hold: vec![],
        holding: vec![],
        tool_offsets: vec![],
    };
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let ik = batchplan::solve_ik(&d, &worlds, std::slice::from_ref(&problem), &o).unwrap();
        let stepped = ik.seeds(0).next().unwrap().q;
        for h in 0..2 {
            let strayed = (robot.ee_pose(stepped, Hand(h)).position
                - robot.ee_pose(&q, Hand(h)).position)
                .length();
            assert!(
                strayed < 1e-2,
                "{}: the sharing hand {h} strays {strayed} m",
                d.name()
            );
        }
    }
}

/// A problem's held joints stay where its seed has them in every seed, though the targeted hands
/// move on them, as a mobile base placed beside a table while its arms reach: the Panda's first
/// two joints held, toward poses it reaches with them there, with one hand and with two hands
/// sharing those joints (`sharing_hands`), which solve as one system.
#[test]
fn ik_holds_the_joints_a_problem_names() {
    for robot in [common::panda().unwrap(), sharing_hands()] {
        let cpu = Device::cpu(&robot).unwrap();
        let scene = [World::default()];
        let on_cpu = cpu.upload(&scene).unwrap();
        let seed = robot.default_q().to_vec();
        let hold = vec![0, 1];
        let problems: Vec<IkProblem> = configurations(&robot, &cpu, &on_cpu, 32)
            .into_iter()
            .map(|mut q| {
                for &j in &hold {
                    q[j] = seed[j];
                }
                IkProblem {
                    world: WorldId(0),
                    targets: (0..robot.hands())
                        .map(|h| Some(robot.ee_pose(&q, Hand(h))))
                        .collect(),
                    seed: Some(seed.clone()),
                    hold: hold.clone(),
                    holding: vec![],
                    tool_offsets: vec![],
                }
            })
            .collect();
        let o = IkOptions::default();
        for d in common::devices(&robot) {
            let worlds = d.upload(&scene).unwrap();
            let ik = batchplan::solve_ik(&d, &worlds, &problems, &o).unwrap();
            let solved = ik.iter().filter(Option::is_some).count();
            eprintln!(
                "{}: {solved} of {} problems with two joints held, {} hands",
                d.name(),
                problems.len(),
                robot.hands()
            );
            assert!(
                solved >= 24,
                "{}: solved {solved} of {} with {} hands",
                d.name(),
                problems.len(),
                robot.hands()
            );
            let ends = (0..problems.len()).flat_map(|p| ik.seeds(p));
            for (i, end) in ends.enumerate() {
                assert!(
                    hold.iter().all(|&j| end.q[j] == seed[j]),
                    "{}: seed {i} moves a held joint, {} hands",
                    d.name(),
                    robot.hands()
                );
            }
        }
    }
}

/// The Panda with a second hand at its fourth link, sharing joints 1-4 with the first, as two arms
/// on one mobile base share its joints.
fn sharing_hands() -> Robot {
    let options = RobotOptions {
        ee_links: vec!["panda_hand".into(), "panda_link4".into()],
        ..common::panda_options()
    };
    Robot::load(common::asset("franka/franka_panda.urdf"), &options).unwrap()
}

#[test]
fn a_hand_without_a_target_holds_its_arm() {
    let robot = two_arms();
    let cpu = Device::cpu(&robot).unwrap();
    let scene = [World::default()];
    let on_cpu = cpu.upload(&scene).unwrap();
    let qs = configurations(&robot, &cpu, &on_cpu, 16);
    let left = robot.hand_joints(Hand(0));
    // The left hand moves to where another configuration has it; the right arm waits.
    let problems: Vec<IkProblem> = qs
        .windows(2)
        .map(|w| IkProblem {
            world: WorldId(0),
            targets: vec![Some(robot.ee_pose(&w[1], Hand(0))), None],
            seed: Some(w[0].clone()),
            hold: vec![],
            holding: vec![],
            tool_offsets: vec![],
        })
        .collect();
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let ik = batchplan::solve_ik(&d, &worlds, &problems, &IkOptions::default()).unwrap();
        let solved = ik.iter().filter(Option::is_some).count();
        assert!(
            solved >= 12,
            "{}: solved {} of {}",
            d.name(),
            solved,
            problems.len()
        );
        // Every seed, successful or not, keeps the right arm exactly where the seed has it.
        for (p, problem) in problems.iter().enumerate() {
            let seed = problem.seed.as_ref().unwrap();
            for (s, end) in ik.seeds(p).enumerate() {
                let q = end.q;
                let right = (0..robot.dof()).filter(|j| !left.contains(j));
                for j in right {
                    assert_eq!(
                        q[j],
                        seed[j],
                        "{}: problem {p} seed {s} moves held joint {j}",
                        d.name()
                    );
                }
            }
        }
    }
}

/// A wall in front of the left arm, and problems that carry the left hand from one side of it to
/// the other while the right arm stays where it starts.
fn over_the_wall(robot: &Robot, cpu: &Device) -> (World, Vec<PlanProblem>) {
    let n = robot.dof();
    let left = robot.hand_joints(Hand(0));
    let right: Vec<usize> = (0..n).filter(|j| !left.contains(j)).collect();
    let wall = World::new(vec![Obstacle::cuboid(
        Vec3::new(0.47, 0.5, 0.25),
        Vec3::new(0.02, 0.35, 0.25),
    )]);
    let worlds = cpu.upload(std::slice::from_ref(&wall)).unwrap();
    let mut rng = Rng::new(9);
    let (mut near, mut far) = (vec![], vec![]);
    while near.len() < 24 || far.len() < 24 {
        let q: Vec<f32> = (0..n)
            .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
            .collect();
        let hand = robot.ee_pose(&q, Hand(0)).position;
        // Below the wall's top and across from its middle, on either side.
        let (side_near, side_far) = (
            hand.x > 0.15 && hand.x < 0.35,
            hand.x > 0.6 && hand.x < 0.85,
        );
        if hand.z > 0.05 && hand.z < 0.45 && (hand.y - 0.5).abs() < 0.3 && (side_near || side_far) {
            let free = cpu
                .evaluate(&worlds, &[WorldId(0)], &q, &CollisionWeights::NONE)
                .unwrap()
                .collision_free(0);
            if free && side_near && near.len() < 24 {
                near.push(q);
            } else if free && side_far && far.len() < 24 {
                far.push(q);
            }
        }
    }
    let problems = near
        .iter()
        .zip(&far)
        .map(|(a, b)| {
            let goal: Vec<f32> = (0..n)
                .map(|j| if left.contains(&j) { b[j] } else { a[j] })
                .collect();
            PlanProblem {
                world: WorldId(0),
                start: a.clone(),
                goal: goal.into(),
                start_motion: None,
                hold: right.clone(),
                constraints: vec![],
                holding: vec![],
                tool_offsets: vec![],
            }
        })
        .collect();
    (wall, problems)
}

/// Plans move only what they may: over the wall, every valid seed of every plan (searched or
/// optimized) and every timed sample keeps the right arm where it starts.
#[test]
fn plans_hold_an_arm_still() {
    // At the derived 128 spheres the left arm's `base_link_inertia` and `upper_arm_link` no longer
    // overlap at rest and are checked (their meshes meet up to 8.5 mm deep), and hands low across
    // the wall become rare: drawing the problems took 256 s and 2 optimized seeds were valid. The
    // budget this test was written at keeps it about holding an arm.
    let robot = two_arms_within(Some(64));
    let cpu = Device::cpu(&robot).unwrap();
    let n = robot.dof();
    let (wall, problems) = over_the_wall(&robot, &cpu);
    let scene = [wall];
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let o = PlanOptions {
            seeds: 2,
            ..Default::default()
        };
        let result = batchplan::plan(&d, &worlds, &problems, &o).unwrap();
        let solved = result.iter().filter(Result::is_ok).count();
        eprintln!("{}: planned {solved} of {}", d.name(), problems.len());
        assert!(
            solved >= 20,
            "{}: planned {solved} of {}",
            d.name(),
            problems.len()
        );
        let mut optimized = 0;
        for (p, problem) in problems.iter().enumerate() {
            let valid = result.seeds(p).enumerate().filter(|(_, seed)| seed.valid);
            for (s, seed) in valid {
                optimized += usize::from(s > 0);
                for q in seed.path.chunks(n) {
                    assert!(
                        problem.hold.iter().all(|&j| q[j] == problem.start[j]),
                        "{}: seed {s} moves the held arm",
                        d.name()
                    );
                }
            }
            if let Ok(planned) = result.at(p) {
                // Blending equal control points is exact up to rounding.
                for q in Trajectory::try_new(&robot, planned.path, 1.0)
                    .unwrap()
                    .sample(100.0)
                    .unwrap()
                    .positions
                    .chunks(n)
                {
                    let moved = problem
                        .hold
                        .iter()
                        .map(|&j| (q[j] - problem.start[j]).abs())
                        .fold(0.0, f32::max);
                    assert!(
                        moved < 1e-5,
                        "{}: the timed path moves the held arm {moved} rad",
                        d.name()
                    );
                }
            }
        }
        assert!(
            optimized >= 10,
            "{}: only {optimized} optimized seeds are valid",
            d.name()
        );
    }
}
