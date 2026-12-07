//! Why a request failed: plans say which end collides and with what, or whether the search, the
//! spline or the time ran out; IK tells a pose out of reach from one reached only in collision.
//! GPU parts are skipped when no adapter is available unless `BATCHPLAN_REQUIRE_GPU=1`.

#[path = "../examples/common/mod.rs"]
mod common;

use std::f32::consts::FRAC_PI_2;
use std::time::Duration;

use batchplan::rng::Rng;
use batchplan::{
    CollisionModel, CollisionWeights, Contact, Device, Goal, Hand, HandConstraint, IkFailure,
    IkOptions, IkProblem, IkSeed, Obstacle, ObstacleId, PlanFailure, PlanOptions, PlanProblem,
    Pose, Robot, RobotOptions, RobotPart, RrtOptions, StartMotion, World, WorldId, WorldPart,
};
use glam::{Quat, Vec3};

/// A box around the hand at configuration `q`.
fn around_hand(robot: &Robot, q: &[f32]) -> Obstacle {
    Obstacle::cuboid(robot.ee_pose(q, Hand(0)).position, Vec3::splat(0.05))
}

/// Whether `contacts` all collide and one of them is the hand's `panda_hand` link in `obstacle`.
fn hand_in(contacts: &[Contact], obstacle: ObstacleId) -> bool {
    contacts.iter().all(|c| c.distance() < 0.0)
        && contacts.iter().any(|c| {
            matches!(c, Contact::World { part: RobotPart::Link(link), against, .. } if link == "panda_hand" && *against == WorldPart::Obstacle(obstacle))
        })
}

#[test]
fn plans_say_which_end_collides_and_with_what() {
    let robot = common::panda().unwrap();
    let start = robot.default_q().to_vec();
    let mut goal = start.clone();
    goal[0] += 1.2;
    let scene = vec![
        World::new(vec![around_hand(&robot, &start)]),
        World::new(vec![around_hand(&robot, &goal)]),
        World::default(),
    ];
    let problems = [
        PlanProblem::new(start.clone(), goal.clone()),
        PlanProblem {
            world: WorldId(1),
            ..PlanProblem::new(start.clone(), goal.clone())
        },
        PlanProblem {
            world: WorldId(2),
            ..PlanProblem::new(start, goal)
        },
    ];
    let mut failures = None;
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let result = batchplan::plan(&d, &worlds, &problems, &PlanOptions::default()).unwrap();
        let name = d.name();
        assert!(
            matches!(result.get(0), Err(PlanFailure::StartCollides { contacts }) if hand_in(contacts, ObstacleId(0))),
            "{name}: {:?}",
            result.get(0).err()
        );
        assert!(
            matches!(result.get(1), Err(PlanFailure::GoalCollides { contacts }) if hand_in(contacts, ObstacleId(0))),
            "{name}: {:?}",
            result.get(1).err()
        );
        assert!(result.get(2).is_ok(), "{name}: the free reach is solved");
        let said: Vec<Option<PlanFailure>> = result.iter().map(|a| a.err().cloned()).collect();
        match &failures {
            None => failures = Some(said),
            Some(first) => assert_eq!(*first, said, "{name} says otherwise"),
        }
    }
}

#[test]
fn plans_say_whether_the_search_the_spline_or_the_time_ran_out() {
    let robot = common::panda().unwrap();
    let (scene, problems) = common::blocked_reaches(&robot);
    assert!(problems.len() > 20, "{} blocked reaches", problems.len());
    let device = Device::cpu(&robot).unwrap();
    let worlds = device.upload(&scene).unwrap();
    // A ball across every straight line leaves a search that may not sample nothing to find.
    let no_samples = PlanOptions {
        rrt: RrtOptions {
            max_iterations: 0,
            ..PlanOptions::default().rrt
        },
        ..PlanOptions::default()
    };
    let result = batchplan::plan(&device, &worlds, &problems, &no_samples).unwrap();
    let failed: Vec<&PlanFailure> = result.iter().filter_map(Result::err).collect();
    assert!(
        !failed.is_empty() && failed.iter().all(|f| **f == PlanFailure::NoPath),
        "{failed:?}"
    );
    // No time at all: nothing is searched, and no optimization starts, on any device.
    let no_time = PlanOptions {
        seeds: 4,
        time_budget: Some(Duration::ZERO),
        ..PlanOptions::default()
    };
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let result = batchplan::plan(&d, &worlds, &problems, &no_time).unwrap();
        assert!(
            result
                .iter()
                .all(|answer| matches!(answer, Err(PlanFailure::OutOfTime))),
            "{}: {:?}",
            d.name(),
            result.iter().map(Result::err).collect::<Vec<_>>()
        );
        assert!(
            (0..result.len()).all(|p| result.seeds(p).all(|seed| !seed.valid)),
            "{}: a seed was planned or optimized",
            d.name()
        );
    }
    // Moving fast toward a ball it cannot brake short of, on a Panda slowed to a fifth of its
    // acceleration: the way back is free, but no spline that continues the motion misses the ball.
    let slowed = Robot::load(
        common::asset("franka/franka_panda.urdf"),
        &RobotOptions {
            acceleration_scale: 0.2,
            jerk_scale: 0.2,
            ..common::panda_options()
        },
    )
    .unwrap();
    let device = Device::cpu(&slowed).unwrap();
    let start = slowed.default_q().to_vec();
    let mut ahead = start.clone();
    ahead[0] += 1.0;
    let ball = Obstacle::sphere(
        slowed.link_pose(&ahead, "panda_hand").unwrap().position,
        0.04,
    );
    let worlds = device.upload(&[World::new(vec![ball])]).unwrap();
    let free = |q: &[f32]| {
        device
            .evaluate(&worlds, &[WorldId(0)], q, &CollisionWeights::NONE)
            .unwrap()
            .collision_free(0)
    };
    let mut goal = start.clone();
    goal[0] -= 1.0;
    assert!(
        free(&start) && free(&goal) && !free(&ahead),
        "the ball is ahead"
    );
    let mut velocity = vec![0.0; slowed.dof()];
    velocity[0] = 0.9 * slowed.max_velocity()[0];
    let moving = PlanProblem {
        start_motion: Some(StartMotion {
            velocity,
            acceleration: vec![0.0; slowed.dof()],
        }),
        ..PlanProblem::new(start, goal)
    };
    let result = batchplan::plan(&device, &worlds, &[moving], &PlanOptions::default()).unwrap();
    assert_eq!(result.get(0).err(), Some(&PlanFailure::NoSpline));
}

#[test]
fn ik_tells_a_pose_out_of_reach_from_one_reached_only_in_collision() {
    let robot = common::panda().unwrap();
    let reachable = robot.ee_pose(robot.default_q(), Hand(0));
    let far = Pose::new(Vec3::new(2.0, 0.0, 0.5), reachable.rotation);
    let mut rng = Rng::new(9);
    // Balls in the hand's way at random reachable poses: some poses collide deep enough that the
    // push away from obstacles holds every seed off them.
    let mut scene = vec![
        World::default(),
        World::new(vec![around_hand(&robot, robot.default_q())]),
    ];
    let mut problems = vec![
        IkProblem::new(reachable),
        IkProblem::new(far),
        IkProblem {
            world: WorldId(1),
            ..IkProblem::new(reachable)
        },
    ];
    for _ in 0..200 {
        let world = common::tabletop(&mut rng);
        let target = common::grasp_target(&world, &mut rng);
        let ball = Obstacle::sphere(target.position + Vec3::Z * rng.range(0.0, 0.15), 0.06);
        problems.push(IkProblem {
            world: WorldId(scene.len()),
            ..IkProblem::new(target)
        });
        scene.push(World::new(vec![ball]));
    }
    let o = IkOptions::default();
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let result = batchplan::solve_ik(&d, &worlds, &problems, &o).unwrap();
        let failures = batchplan::ik::failures(&d, &worlds, &problems, &result, &o).unwrap();
        let name = d.name();
        assert_eq!(failures[0], None, "{name}: solved");
        assert!(
            matches!(failures[1], Some(IkFailure::Unreachable { .. })),
            "{name}: {:?}",
            failures[1]
        );
        assert!(
            matches!(&failures[2], Some(IkFailure::Collides { contacts }) if hand_in(contacts, ObstacleId(0))),
            "{name}: {:?}",
            failures[2]
        );
        let tolerances = |p: usize| {
            result.seeds(p).any(|seed| {
                seed.position_error < o.position_tolerance
                    && seed.rotation_error < o.rotation_tolerance
            })
        };
        // Reached only once the push is off: solving again is what tells.
        let held_off = (3..problems.len())
            .filter(|&p| !tolerances(p) && matches!(failures[p], Some(IkFailure::Collides { .. })))
            .count();
        assert!(
            held_off > 5,
            "{name}: {held_off} poses held off by the push"
        );
        assert!(
            (0..problems.len()).all(|p| result.get(p).is_some() == failures[p].is_none()),
            "{name}: a failure for every unsolved problem, and none for the rest"
        );
    }
}

/// The collision gradient pushes a slide off its target throughout its travel. At the target
/// its sphere is still 5 mm clear of the obstacle, so the solve without the push finds a free end.
#[test]
fn a_free_solution_found_without_the_push_can_end_a_plan() {
    let robot = Robot::from_urdf(
        r#"<robot name="slide"><link name="base"/><link name="tip"/>
          <joint name="slide" type="prismatic"><parent link="base"/><child link="tip"/>
            <axis xyz="1 0 0"/><limit lower="-0.02" upper="0" velocity="1" effort="1"/></joint>
        </robot>"#,
        &RobotOptions {
            collision_model: Some(CollisionModel {
                spheres: [("tip".into(), vec![[0.0, 0.0, 0.0, 0.01]])].into(),
                ..Default::default()
            }),
            ..RobotOptions::default()
        },
    )
    .unwrap();
    let target = robot.ee_pose(&[0.0], Hand(0));
    let start = vec![-0.02];
    let to = PlanProblem::new(start.clone(), target);
    let kept = PlanProblem {
        constraints: vec![HandConstraint {
            position: Vec3::new(0.001, f32::INFINITY, f32::INFINITY),
            ..HandConstraint::new(Hand(0), robot.ee_pose(&start, Hand(0)))
        }],
        ..to.clone()
    };
    let goals = [to, kept];
    let problem = IkProblem {
        seed: Some(start),
        ..IkProblem::new(target)
    };
    let o = IkOptions {
        seeds: 1,
        damping: 0.5,
        collision: CollisionWeights {
            margin: 0.1,
            ..IkOptions::default().collision
        },
        ..IkOptions::default()
    };
    let options = PlanOptions {
        goal_ik: o,
        ..PlanOptions::default()
    };
    for d in common::devices(&robot) {
        let ball = Obstacle::sphere(target.position + 0.025 * Vec3::X, 0.01);
        let worlds = d.upload(&[World::new(vec![ball])]).unwrap();
        let problems = std::slice::from_ref(&problem);
        let pushed = batchplan::solve_ik(&d, &worlds, problems, &o).unwrap();
        let free = IkOptions {
            collision_step: 0.0,
            ..o
        };
        let unpushed = batchplan::solve_ik(&d, &worlds, problems, &free).unwrap();
        let stopped = pushed.seeds(0).next().unwrap();
        assert!(
            pushed.get(0).is_none() && stopped.position_error > 0.015,
            "the pushed seed stops at least 15 mm short"
        );
        let reached = unpushed.seeds(0).next().unwrap();
        assert!(
            reached.success && reached.position_error < 0.0001 && reached.world_clearance > 0.004,
            "the same seed reaches within 0.1 mm with more than 4 mm clearance"
        );
        let planned = batchplan::plan(&d, &worlds, &goals, &options).unwrap();
        let end = planned
            .get(0)
            .unwrap_or_else(|why| panic!("free goal: {why}"))
            .path;
        assert!(
            end.last().unwrap().abs() < o.position_tolerance,
            "the path ends within tolerance of the target"
        );
        assert!(
            matches!(planned.get(1), Err(PlanFailure::GoalUnreachable { hands })
                if hands.len() == 1 && hands[0].converged),
            "the free end breaches the constraint: {:?}",
            planned.get(1).err()
        );
        let why = batchplan::ik::failures(&d, &worlds, problems, &pushed, &o).unwrap();
        let Some(IkFailure::ReachedWithoutPush {
            hands,
            configuration,
        }) = &why[0]
        else {
            panic!("a free solution exists without the push: {:?}", why[0]);
        };
        assert!(
            hands.len() == 1 && !hands[0].converged && hands[0].position_error > 0.015,
            "the hands report where the pushed seed stopped: {hands:?}"
        );
        assert_eq!(
            configuration, reached.q,
            "the configuration is the single seed verified within tolerance and clear"
        );
    }
}

/// A pose goal out of reach says which hand misses and by how far: the left Panda's pose 30 cm out
/// past where its stretched arm puts the hand, the right's one its arm reaches. A hand that misses
/// at the seed nearest both poses, other than the one that misses most, is measured at the seed
/// nearest its own, so the right reads converged wherever its pose is: where it is at the start,
/// and poses IK reaches with the right hand alone where random configurations of its own arm put
/// it, every other one at a tool frame 10 cm along the fingers and turned, the frame measured.
#[test]
fn a_pose_out_of_reach_names_the_hand_that_misses_and_by_how_far() {
    let robot = common::two_pandas().unwrap();
    let start = robot.default_q().to_vec();
    let joint = |name: String| robot.joint_names().iter().position(|n| *n == name).unwrap();
    // The left arm straight out at its shoulder's height, the hand pointing on: 0.93 m from the
    // shoulder, within 2 cm of the farthest the hand reaches (0.94 m). A pose 30 cm farther out
    // is out of reach by 28 to 30 cm.
    let mut stretched = start.clone();
    let joints = [0.0, FRAC_PI_2, 0.0, -0.07, 0.0, 3.0]
        .into_iter()
        .enumerate();
    for (k, value) in joints {
        stretched[joint(format!("left_panda_joint{}", k + 1))] = value;
    }
    let shoulder = robot.link_pose(&stretched, "left_panda_link2").unwrap();
    let reached = robot.ee_pose(&stretched, Hand(0));
    let out = (reached.position - shoulder.position).normalize();
    let far = Pose::new(reached.position + 0.3 * out, reached.rotation);
    // The right hand's pose and tool frame in each problem: where it is, then 32 poses IK reaches
    // with the right hand alone, drawn where random configurations of its arm put its hand.
    let tool = Pose::new(Vec3::new(0.0, 0.0, 0.1), Quat::from_rotation_z(0.5));
    let mut rights = vec![(robot.ee_pose(&start, Hand(1)), None)];
    let cpu = Device::cpu(&robot).unwrap();
    let empty = cpu.upload(&[World::default()]).unwrap();
    let mut rng = Rng::new(3);
    for _ in 0..100 {
        if rights.len() > 32 {
            break;
        }
        let mut q = start.clone();
        for j in (1..=7).map(|k| joint(format!("right_panda_joint{k}"))) {
            q[j] = rng.range(robot.lower()[j] + 0.1, robot.upper()[j] - 0.1);
        }
        let offset = (rights.len() % 2 == 0).then_some(tool);
        let at = robot.ee_pose(&q, Hand(1));
        let right = offset.map_or(at, |offset| at.mul_pose(offset));
        let alone = IkProblem {
            targets: vec![None, Some(right)],
            tool_offsets: vec![None, offset],
            ..IkProblem::new(right)
        };
        let solved = batchplan::solve_ik(&cpu, &empty, &[alone], &IkOptions::default()).unwrap();
        if solved.get(0).is_some() {
            rights.push((right, offset));
        }
    }
    assert_eq!(rights.len(), 33, "32 right poses IK reaches alone");
    let problems: Vec<PlanProblem> = (rights.iter())
        .map(|&(right, offset)| PlanProblem {
            tool_offsets: vec![None, offset],
            ..PlanProblem::new(start.clone(), Goal::Poses(vec![Some(far), Some(right)]))
        })
        .collect();
    for d in common::devices(&robot) {
        let name = d.name();
        let worlds = d.upload(&[World::default()]).unwrap();
        let o = PlanOptions::default();
        let result = batchplan::plan(&d, &worlds, &problems, &o).unwrap();
        let failures = result.iter().map(Result::err).zip(&rights).enumerate();
        for (k, (failure, &(right_at, offset))) in failures {
            let Some(PlanFailure::GoalUnreachable { hands }) = failure else {
                panic!("{name}: the left hand's pose is out of reach: {failure:?}");
            };
            let named: Vec<(usize, Pose)> = hands.iter().map(|h| (h.hand.0, h.target)).collect();
            assert_eq!(
                named,
                [(0, far), (1, right_at)],
                "{name}: each hand, in order"
            );
            let [left, right] = &hands[..] else {
                unreachable!("two hands named");
            };
            // With the right arm's pose drawn, the left's nearest seed may stop farther short.
            let short = match k {
                0 => 0.27..0.3,
                _ => 0.27..f32::INFINITY,
            };
            assert!(
                !left.converged && short.contains(&left.position_error),
                "{name}: the left hand 30 cm short: {left:?}"
            );
            assert!(
                right.converged,
                "{name}: the right hand reaches its pose, at {offset:?}: {right:?}"
            );
        }
    }
}

/// A hand within both tolerances at a seed reads converged, though a seed past one of them is
/// nearer its pose by the weighted sum: on a robot whose left hand turns on a 30 cm arm, out of
/// reach of a pose 1.7 m off, and whose right slides up to 4 mm and turns up to 0.02 rad on the
/// spot, its pose where both are zero. Without IK steps the seeds stay where they are drawn, and a
/// rotation weight of 0.001 ranks them by position alone: the right's nearest seed by it is past
/// the rotation tolerance about half the time, where an eighth of the seeds meet both. Planned to
/// the right's pose alone and kept more than a millimetre from it, where every solution breaks the
/// constraint, the right reads converged too.
#[test]
fn a_hand_within_its_tolerances_at_a_seed_reads_converged() {
    let urdf = r#"<robot name="turn_and_slide">
      <link name="base"/><link name="l1"/><link name="l_ee"/><link name="r1"/><link name="r_ee"/>
      <joint name="l_turn" type="revolute"><parent link="base"/><child link="l1"/>
        <origin xyz="0 0.3 0"/><axis xyz="0 0 1"/>
        <limit lower="-1" upper="1" velocity="1" effort="1"/></joint>
      <joint name="l_tip" type="fixed"><parent link="l1"/><child link="l_ee"/>
        <origin xyz="0.3 0 0"/></joint>
      <joint name="r_slide" type="prismatic"><parent link="base"/><child link="r1"/>
        <origin xyz="0 -0.3 0"/><axis xyz="1 0 0"/>
        <limit lower="0" upper="0.004" velocity="1" effort="1"/></joint>
      <joint name="r_turn" type="revolute"><parent link="r1"/><child link="r_ee"/>
        <axis xyz="0 0 1"/><limit lower="0" upper="0.02" velocity="1" effort="1"/></joint>
    </robot>"#;
    let options = RobotOptions {
        ee_links: vec!["l_ee".into(), "r_ee".into()],
        ..RobotOptions::default()
    };
    let robot = Robot::from_urdf(urdf, &options).unwrap();
    let joint = |name: &str| robot.joint_names().iter().position(|n| n == name).unwrap();
    let (left, slide, turn) = (joint("l_turn"), joint("r_slide"), joint("r_turn"));
    let mut corner = vec![0.0; robot.dof()];
    (corner[slide], corner[turn]) = (0.004, 0.02);
    let right = robot.ee_pose(&vec![0.0; robot.dof()], Hand(1));
    let o = IkOptions {
        iterations: 0,
        rotation_weight: 0.001,
        collision_step: 0.0,
        ..IkOptions::default()
    };
    let within = |q: &[f32]| q[slide] < o.position_tolerance && q[turn] < o.rotation_tolerance;
    let weighted = |q: &[f32]| q[slide] + o.rotation_weight * q[turn];
    // Seeded from the corner farthest from the right's pose; each far pose draws its own seeds.
    let problems: Vec<IkProblem> = (0..32)
        .map(|i| {
            let far = Pose::new(Vec3::new(2.0, 0.3, 0.01 * i as f32), right.rotation);
            IkProblem {
                targets: vec![Some(far), Some(right)],
                seed: Some(corner.clone()),
                ..IkProblem::new(right)
            }
        })
        .collect();
    let kept = HandConstraint {
        position: Vec3::new(0.0025, f32::INFINITY, f32::INFINITY),
        ..HandConstraint::new(Hand(1), robot.ee_pose(&corner, Hand(1)))
    };
    // Each started at another turn of the left arm, which draws other seeds.
    let plans: Vec<PlanProblem> = (0..16)
        .map(|i| {
            let mut start = corner.clone();
            start[left] = 0.05 * i as f32;
            PlanProblem {
                constraints: vec![kept],
                ..PlanProblem::new(start, Goal::Poses(vec![None, Some(right)]))
            }
        })
        .collect();
    let plan_options = PlanOptions {
        goal_ik: o,
        ..PlanOptions::default()
    };
    for d in common::devices(&robot) {
        let name = d.name();
        let worlds = d.upload(&[World::default()]).unwrap();
        let result = batchplan::solve_ik(&d, &worlds, &problems, &o).unwrap();
        let failures = batchplan::ik::failures(&d, &worlds, &problems, &result, &o).unwrap();
        let mut passed_over = 0;
        for (p, failure) in failures.iter().enumerate() {
            let Some(IkFailure::Unreachable { hands }) = failure else {
                panic!("{name}: the left hand's pose is out of reach: {failure:?}");
            };
            let seeds = || result.seeds(p).map(|seed| seed.q);
            let reaches = seeds().any(within);
            let all = result
                .seeds(p)
                .min_by(|a, b| {
                    let error = |seed: &IkSeed<'_>| {
                        seed.position_error + o.rotation_weight * seed.rotation_error
                    };
                    error(a).total_cmp(&error(b))
                })
                .unwrap();
            let own = seeds()
                .min_by(|a, b| weighted(a).total_cmp(&weighted(b)))
                .unwrap();
            passed_over += usize::from(reaches && !within(all.q) && !within(own));
            assert!(
                !hands[0].converged && hands[1].converged == reaches,
                "{name}: problem {p}, where a seed reaches the right's pose: {reaches}: {hands:?}"
            );
        }
        assert!(
            passed_over > 3,
            "{name}: {passed_over} problems whose seeds nearest by the weighted sum miss the \
             right's pose where another reaches it"
        );
        let planned = batchplan::plan(&d, &worlds, &plans, &plan_options).unwrap();
        let failures = planned.iter().map(Result::err);
        for failure in failures {
            assert!(
                matches!(failure, Some(PlanFailure::GoalUnreachable { hands })
                    if hands.len() == 1 && hands[0].hand == Hand(1) && hands[0].converged),
                "{name}: IK reaches the pose, and the constraint is what fails: {failure:?}"
            );
        }
        // Of the same seeds, the one nearest the right's pose by the weighted sum alone is past
        // the rotation tolerance in some plans: what a rotation tolerance past the turn's range,
        // where the slide alone decides, reports there.
        let loose = PlanOptions {
            goal_ik: IkOptions {
                rotation_tolerance: 1.0,
                ..o
            },
            ..plan_options
        };
        let loosely = batchplan::plan(&d, &worlds, &plans, &loose).unwrap();
        let passed_over = (loosely.iter())
            .filter(|answer| {
                matches!(answer, Err(PlanFailure::GoalUnreachable { hands })
                    if hands[0].rotation_error >= o.rotation_tolerance)
            })
            .count();
        assert!(
            passed_over > 4,
            "{name}: {passed_over} plans whose seed nearest by the weighted sum misses the right's \
             pose"
        );
    }
}

/// A failure out of reach leaves a hand short: the one that misses most of those that miss where
/// the seeds come nearest all the targets, though a hand within its tolerances there misses by
/// more. On one joint that turns two hands, 10 m and 30 cm out, up to 6 mrad: the far hand's pose
/// is where the joint is at 0 but turned 9 mrad, within the rotation tolerance; the near hand's is
/// 1.5 mm to one side, which it comes within a millimetre of past 1.7 mrad, where the far hand is
/// 17 mm off. Without IK steps the seeds stay where they are drawn, and the seed at 0 is nearest.
#[test]
fn an_unreachable_failure_leaves_a_hand_short() {
    let urdf = r#"<robot name="near_and_far">
      <link name="base"/><link name="arm"/><link name="far"/><link name="near"/>
      <joint name="turn" type="revolute"><parent link="base"/><child link="arm"/>
        <axis xyz="0 0 1"/><limit lower="0" upper="0.006" velocity="1" effort="1"/></joint>
      <joint name="to_far" type="fixed"><parent link="arm"/><child link="far"/>
        <origin xyz="10 0 0"/></joint>
      <joint name="to_near" type="fixed"><parent link="arm"/><child link="near"/>
        <origin xyz="0.3 0 0"/></joint>
    </robot>"#;
    let options = RobotOptions {
        ee_links: vec!["far".into(), "near".into()],
        ..RobotOptions::default()
    };
    let robot = Robot::from_urdf(urdf, &options).unwrap();
    let o = IkOptions {
        iterations: 0,
        collision_step: 0.0,
        ..IkOptions::default()
    };
    let problem = IkProblem {
        targets: vec![
            Some(Pose::new(
                Vec3::new(10.0, 0.0, 0.0),
                Quat::from_rotation_z(-0.009),
            )),
            Some(Pose::new(Vec3::new(0.3, 0.0015, 0.0), Quat::IDENTITY)),
        ],
        seed: Some(vec![0.0]),
        ..IkProblem::new(Pose::IDENTITY)
    };
    for d in common::devices(&robot) {
        let name = d.name();
        let worlds = d.upload(&[World::default()]).unwrap();
        let problems = std::slice::from_ref(&problem);
        let result = batchplan::solve_ik(&d, &worlds, problems, &o).unwrap();
        let near_alone = result.seeds(0).filter(|seed| seed.q[0] > 0.0017).count();
        assert!(
            near_alone > 0,
            "{name}: no seed where the near hand alone arrives"
        );
        let failure = &batchplan::ik::failures(&d, &worlds, problems, &result, &o).unwrap()[0];
        assert!(
            matches!(failure, Some(IkFailure::Unreachable { hands })
                if hands[0].converged && !hands[1].converged),
            "{name}: no seed reaches both, the near hand short where the seeds come nearest: \
             {failure:?}"
        );
    }
}

/// With a tool offset, IK meets its tolerances at the tool, which the hand's frame can miss by
/// the offset times the rotation error: the result's errors, its successes and a failure's hands
/// are all the tool's. Two arms pivot 8 to 9 mrad about x with a tool 50 cm out along z: about
/// the tool's tip, which stays at its pose while the hand swings 4 mm off its own, the pose is
/// reached; about the hand, which stays while the tip swings 4 mm off, it is not, nor planned to.
/// On slides that cannot turn the hand, its tool 30 cm out along x: a pose that puts the hand's
/// frame 1.5 mm past a slide's limit, turned back 5 mrad, is reached with the hand at the limit and
/// the tool within 4 micrometres; one that puts it at that limit turned 9 mrad, the hand's frame
/// within the tolerances and the tool 2.7 mm off, is not, nor planned to.
#[test]
fn ik_meets_its_tolerances_at_the_tool() {
    let pivot = |joint_at: f32, hand_at: f32| {
        let urdf = format!(
            r#"<robot name="pivot">
              <link name="base"/><link name="arm"/><link name="ee"/>
              <joint name="tilt" type="revolute"><parent link="base"/><child link="arm"/>
                <origin xyz="0 0 {joint_at}"/><axis xyz="1 0 0"/>
                <limit lower="0.008" upper="0.009" velocity="1" effort="1"/></joint>
              <joint name="hand" type="fixed"><parent link="arm"/><child link="ee"/>
                <origin xyz="0 0 {hand_at}"/></joint>
            </robot>"#
        );
        let options = RobotOptions {
            ee_links: vec!["ee".into()],
            ..RobotOptions::default()
        };
        Robot::from_urdf(&urdf, &options).unwrap()
    };
    let slides = Robot::from_urdf(
        r#"<robot name="slides">
          <link name="base"/><link name="x"/><link name="y"/><link name="ee"/>
          <joint name="along_x" type="prismatic"><parent link="base"/><child link="x"/>
            <axis xyz="1 0 0"/><limit lower="-0.5" upper="0.5" velocity="1" effort="1"/></joint>
          <joint name="along_y" type="prismatic"><parent link="x"/><child link="y"/>
            <axis xyz="0 1 0"/><limit lower="-0.5" upper="0.2" velocity="1" effort="1"/></joint>
          <joint name="along_z" type="prismatic"><parent link="y"/><child link="ee"/>
            <axis xyz="0 0 1"/><limit lower="-0.5" upper="0.5" velocity="1" effort="1"/></joint>
        </robot>"#,
        &RobotOptions::default(),
    )
    .unwrap();
    let tip = Pose::new(Vec3::new(0.0, 0.0, 0.5), Quat::IDENTITY);
    let tool = Pose::new(Vec3::new(0.3, 0.0, 0.0), Quat::IDENTITY);
    // The slides' tool's poses, from where they put the hand's frame.
    let past = Pose::new(Vec3::new(0.1, 0.2015, 0.0), Quat::from_rotation_z(-0.005)).mul_pose(tool);
    let turned = Pose::new(Vec3::new(0.1, 0.2, 0.0), Quat::from_rotation_z(0.009)).mul_pose(tool);
    let cases = [
        ("about the tip", pivot(0.5, -0.5), tip, tip, true),
        ("about the hand", pivot(0.0, 0.0), tip, tip, false),
        ("past a limit", slides.clone(), tool, past, true),
        ("turned at it", slides, tool, turned, false),
    ];
    let o = IkOptions::default();
    for (case, robot, offset, target, reached) in &cases {
        let start = robot.default_q().to_vec();
        let problem = IkProblem {
            seed: Some(start.clone()),
            tool_offsets: vec![Some(*offset)],
            ..IkProblem::new(*target)
        };
        for d in common::devices(robot) {
            let name = d.name();
            let worlds = d.upload(&[World::default()]).unwrap();
            let problems = std::slice::from_ref(&problem);
            let result = batchplan::solve_ik(&d, &worlds, problems, &o).unwrap();
            let seeds = result.seeds(0).enumerate();
            for (k, seed) in seeds {
                let at = robot.ee_pose(seed.q, Hand(0)).mul_pose(*offset);
                let off = at.position.distance(target.position);
                let turned = at.rotation.angle_between(target.rotation);
                let position = seed.position_error;
                assert!(
                    (position - off).abs() < 1e-5,
                    "{name}, {case}: seed {k} reads {position} m off, its tool is {off} m off"
                );
                assert_eq!(
                    seed.success,
                    off < o.position_tolerance && turned < o.rotation_tolerance,
                    "{name}, {case}: seed {k}, its tool {off} m and {turned} rad off"
                );
            }
            let failure = &batchplan::ik::failures(&d, &worlds, problems, &result, &o).unwrap()[0];
            let solved = result.get(0).is_some();
            assert_eq!(solved, *reached, "{name}, {case}: {failure:?}");
            if !reached {
                assert!(
                    matches!(failure, Some(IkFailure::Unreachable { hands })
                        if !hands[0].converged && hands[0].position_error >= o.position_tolerance),
                    "{name}, {case}: the tool short of its pose: {failure:?}"
                );
                let to = PlanProblem {
                    tool_offsets: vec![Some(*offset)],
                    ..PlanProblem::new(start.clone(), Goal::Poses(vec![Some(*target)]))
                };
                let planned = batchplan::plan(&d, &worlds, &[to], &PlanOptions::default()).unwrap();
                let failure = planned.get(0).err();
                assert!(
                    matches!(failure, Some(PlanFailure::GoalUnreachable { hands })
                        if !hands[0].converged && hands[0].position_error >= o.position_tolerance),
                    "{name}, {case}: planned to: {failure:?}"
                );
            }
        }
    }
}
