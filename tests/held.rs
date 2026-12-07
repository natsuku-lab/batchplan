//! A held object per problem (`PlanProblem::holding`, `IkProblem::holding`, `ToolPath::holding`):
//! one call takes problems holding nothing, different objects and one object by different grasps,
//! and gives each what a device holding its object alone gives.

#[path = "../examples/common/mod.rs"]
mod common;

use std::f32::consts::FRAC_PI_2;

use batchplan::live::{FollowStatus, Follower, FollowerOptions};
use batchplan::{
    AttachedObject, Contact, Device, Error, Hand, Held, IkOptions, IkProblem, Obstacle, ObstacleId,
    PlanFailure, PlanOptions, PlanProblem, Pose, Robot, RobotPart, SphereOptions, Timing, ToolPath,
    ToolPathOptions, ToolPathStop, Touch, Trajectory, World, WorldId, WorldPart,
};
use glam::{Quat, Vec3};

const SLAB: ObstacleId = ObstacleId(0);
const HELD: RobotPart = RobotPart::Held(Hand(0));

/// A 10 cm cube held with the IK frame `inset` from its middle toward the hand.
fn cube(inset: f32) -> Held {
    Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        also: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        hand: Hand(0),
        object: Obstacle::cuboid(Vec3::ZERO, Vec3::splat(0.05)),
        grasp: Pose::new(Vec3::new(0.0, 0.0, -inset), Quat::IDENTITY),
        payload: None,
    }
}

/// A 24 cm bar held across the hand, level, by its middle.
fn bar() -> Held {
    Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        also: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        hand: Hand(0),
        object: Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.02, 0.02, 0.12)),
        grasp: Pose::new(Vec3::ZERO, Quat::from_rotation_y(FRAC_PI_2)),
        payload: None,
    }
}

/// The Panda at its ready pose over a slab 4 cm under its IK frame: clear of the hand, in the way
/// of a cube held there. `up` is 15 cm higher and `aside` 20 cm to the side of that.
struct Scene {
    robot: Robot,
    world: World,
    ready: Vec<f32>,
    up: Vec<f32>,
    aside: Vec<f32>,
}

impl Scene {
    fn new() -> Self {
        let robot = common::panda().unwrap();
        let ready = robot.default_q().to_vec();
        let hand = robot.ee_pose(&ready, Hand(0));
        let slab = Obstacle::cuboid(
            hand.position - Vec3::Z * 0.045,
            Vec3::new(0.15, 0.15, 0.005),
        );
        let world = World::new(vec![slab]);
        let device = Device::cpu(&robot).unwrap();
        let worlds = device.upload(std::slice::from_ref(&world)).unwrap();
        let reach = |by: Vec3| {
            let target = Pose::new(hand.position + by, hand.rotation);
            let problem = IkProblem {
                seed: Some(ready.clone()),
                ..IkProblem::new(target)
            };
            let solved =
                batchplan::solve_ik(&device, &worlds, &[problem], &IkOptions::default()).unwrap();
            solved.at(0).expect("reachable").nearest(&ready).to_vec()
        };
        let up = reach(Vec3::Z * 0.15);
        let aside = reach(Vec3::new(0.0, 0.2, 0.15));
        Self {
            robot,
            world,
            ready,
            up,
            aside,
        }
    }

    /// Where problem `i` of a batch of [`holds`] goes: the first three to the ready pose, the rest
    /// aside, so the problems holding alike differ.
    fn goal(&self, i: usize) -> &[f32] {
        if i < 3 { &self.ready } else { &self.aside }
    }

    /// A device of `device`'s holding `held`, as attaching it gives one.
    fn holder(&self, device: &Device, held: Option<&Held>) -> Device {
        let robot = match held {
            Some(held) => self
                .robot
                .attach(&held.attachment(&self.robot).unwrap())
                .unwrap(),
            None => self.robot.clone(),
        };
        device.with_robot(&robot).unwrap()
    }
}

/// Holding nothing, a cube by two grasps and a bar, interleaved, the first cube twice.
fn holds() -> Vec<Vec<Held>> {
    vec![
        vec![],
        vec![cube(0.0)],
        vec![cube(0.02)],
        vec![bar()],
        vec![],
        vec![cube(0.0)],
    ]
}

/// [`holds`], then as many problems all holding the cube by its first grasp, one batch each: in
/// each, the problem first holding the cube goes down to the ready pose.
fn batches() -> [(Vec<Vec<Held>>, usize); 2] {
    [(holds(), 1), (vec![vec![cube(0.0)]; 6], 0)]
}

fn held_at_slab(contacts: &[Contact]) -> bool {
    contacts.iter().any(|c| {
        matches!(c, Contact::World { part: HELD, against: WorldPart::Obstacle(SLAB), distance } if *distance < 0.0)
    })
}

#[test]
fn each_plan_holds_its_own_object() {
    let s = Scene::new();
    let o = PlanOptions::default();
    for device in common::devices(&s.robot) {
        let name = device.name();
        let worlds = device.upload(std::slice::from_ref(&s.world)).unwrap();
        for (holds, cube) in batches() {
            // The first three down to the ready pose, the rest aside, so each group's problems differ.
            let problems: Vec<PlanProblem> = holds
                .into_iter()
                .enumerate()
                .map(|(i, holding)| PlanProblem {
                    holding,
                    ..PlanProblem::new(s.up.clone(), s.goal(i).to_vec())
                })
                .collect();
            let all = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
            for (i, p) in problems.iter().enumerate() {
                let holder = s.holder(&device, p.holding.first());
                let alone = PlanProblem {
                    holding: vec![],
                    ..p.clone()
                };
                let one = batchplan::plan(&holder, &worlds, &[alone], &o).unwrap();
                assert_eq!(
                    all.seeds(i).collect::<Vec<_>>(),
                    one.seeds(0).collect::<Vec<_>>(),
                    "{name}: problem {i}"
                );
                assert_eq!(all.at(i), one.at(0), "{name}: problem {i}");
            }
            // Holding nothing, the hand reaches the ready pose over the slab; holding the cube, it
            // would put the cube into it.
            if cube > 0 {
                assert!(all.at(0).is_ok(), "{name}: {:?}", all.at(0).err());
            }
            assert!(
                matches!(all.at(cube), Err(PlanFailure::GoalCollides { contacts }) if held_at_slab(contacts)),
                "{name}: {:?}",
                all.at(cube).err()
            );
        }
    }
}

#[test]
fn each_ik_problem_holds_its_own_object() {
    let s = Scene::new();
    let o = IkOptions::default();
    for device in common::devices(&s.robot) {
        let name = device.name();
        let worlds = device.upload(std::slice::from_ref(&s.world)).unwrap();
        for (holds, cube) in batches() {
            let problems: Vec<IkProblem> = holds
                .into_iter()
                .enumerate()
                .map(|(i, holding)| IkProblem {
                    seed: Some(s.up.clone()),
                    holding,
                    ..IkProblem::new(s.robot.ee_pose(s.goal(i), Hand(0)))
                })
                .collect();
            let all = batchplan::solve_ik(&device, &worlds, &problems, &o).unwrap();
            let why = batchplan::ik::failures(&device, &worlds, &problems, &all, &o).unwrap();
            for (i, p) in problems.iter().enumerate() {
                let holder = s.holder(&device, p.holding.first());
                let alone = [IkProblem {
                    holding: vec![],
                    ..p.clone()
                }];
                let one = batchplan::solve_ik(&holder, &worlds, &alone, &o).unwrap();
                assert_eq!(
                    all.seeds(i).collect::<Vec<_>>(),
                    one.seeds(0).collect::<Vec<_>>(),
                    "{name}: problem {i}"
                );
                let alone_why =
                    batchplan::ik::failures(&holder, &worlds, &alone, &one, &o).unwrap();
                assert_eq!(why[i], alone_why[0], "{name}: problem {i}");
            }
            // The hand alone reaches the ready pose; the cube held there meets the slab, and its
            // failure says so.
            if cube > 0 {
                assert!(all.at(0).is_some(), "{name}");
            }
            assert!(
                matches!(&why[cube], Some(batchplan::IkFailure::Collides { contacts }) if held_at_slab(contacts)),
                "{name}: {:?}",
                why[cube]
            );
        }
    }
}

#[test]
fn each_tool_path_holds_its_own_object() {
    let s = Scene::new();
    let o = ToolPathOptions::default();
    for device in common::devices(&s.robot) {
        let name = device.name();
        let worlds = device.upload(std::slice::from_ref(&s.world)).unwrap();
        for (holds, cube) in batches() {
            let paths: Vec<ToolPath> = holds
                .into_iter()
                .enumerate()
                .map(|(i, holding)| ToolPath {
                    world: WorldId(0),
                    start: s.up.clone(),
                    hand: Hand(0),
                    waypoints: vec![s.robot.ee_pose(s.goal(i), Hand(0))],
                    hold: vec![],
                    holding,
                    also: vec![],
                    tool_offset: None,
                    tolerance: None,
                })
                .collect();
            let all = batchplan::follow(&device, &worlds, &paths, &o).unwrap();
            for (i, p) in paths.iter().enumerate() {
                let holder = s.holder(&device, p.holding.first());
                let alone = ToolPath {
                    hold: vec![],
                    holding: vec![],
                    ..p.clone()
                };
                let one = batchplan::follow(&holder, &worlds, &[alone], &o).unwrap();
                assert_eq!(all[i], one[0], "{name}: path {i}");
            }
            // Down to the ready pose: the hand alone gets there; the cube stops on the slab.
            if cube > 0 {
                assert_eq!(all[0].fraction, 1.0, "{name}: {:?}", all[0].stopped);
            }
            assert!(
                held_at_slab(common::collided(all[cube].stopped.as_ref())),
                "{name}: {:?}",
                all[cube].stopped
            );
        }
    }
}

#[test]
fn each_plan_holds_its_own_object_through_optimization() {
    // Reaches around a ball, so searches detour and optimized seeds have work to do.
    let robot = common::panda().unwrap();
    let (scene, reaches) = common::blocked_reaches(&robot);
    let o = PlanOptions {
        seeds: 2,
        ..PlanOptions::default()
    };
    let cycle = holds();
    let problems: Vec<PlanProblem> = reaches
        .into_iter()
        .take(12)
        .enumerate()
        .map(|(i, p)| PlanProblem {
            holding: cycle[i % cycle.len()].clone(),
            ..p
        })
        .collect();
    let s = Scene::new();
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(&scene).unwrap();
        let all = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
        for (i, p) in problems.iter().enumerate() {
            let holder = s.holder(&device, p.holding.first());
            let alone = PlanProblem {
                holding: vec![],
                ..p.clone()
            };
            let one = batchplan::plan(&holder, &worlds, &[alone], &o).unwrap();
            assert_eq!(
                all.seeds(i).collect::<Vec<_>>(),
                one.seeds(0).collect::<Vec<_>>(),
                "{name}: problem {i}"
            );
            assert_eq!(all.at(i), one.at(0), "{name}: problem {i}");
        }
        let optimized = |i: usize| all.seeds(i).skip(1).any(|seed| seed.valid);
        assert!(
            (0..problems.len()).any(|i| !problems[i].holding.is_empty() && optimized(i)),
            "{name}: no held problem has a valid optimized seed"
        );
    }
}

/// A world uploaded to the device that holds nothing lets what a hand comes to hold touch an
/// obstacle (`Touch::held`): a problem holding there is checked as on a device holding its object,
/// with the world uploaded to that one letting the held link touch it.
#[test]
fn a_world_lets_what_a_hand_comes_to_hold_touch_an_obstacle() {
    let s = Scene::new();
    let o = IkOptions::default();
    let held = cube(0.0);
    let mut resting = s.world.clone();
    resting[SLAB].touch.push(Touch::held(Hand(0)));
    for device in common::devices(&s.robot) {
        let name = device.name();
        // World 0 as it was, world 1 with the cube free to rest on the slab.
        let worlds = device.upload(&[s.world.clone(), resting.clone()]).unwrap();
        let at_ready = |world: WorldId, holding: Vec<Held>| IkProblem {
            seed: Some(s.up.clone()),
            holding,
            world,
            ..IkProblem::new(s.robot.ee_pose(&s.ready, Hand(0)))
        };
        let problems = [
            at_ready(WorldId(0), vec![held.clone()]),
            at_ready(WorldId(1), vec![held.clone()]),
            at_ready(WorldId(1), vec![]),
            at_ready(WorldId(0), vec![]),
        ];
        let all = batchplan::solve_ik(&device, &worlds, &problems, &o).unwrap();
        assert!(all.at(0).is_none(), "{name}: the cube meets the slab");
        assert!(all.at(1).is_some(), "{name}: the cube may rest on the slab");
        // Nothing is held where nothing is: the two worlds are one to the bare hand.
        let of = |i: usize| all.seeds(i).map(|seed| seed.q).collect::<Vec<_>>();
        assert!(all.at(2).is_some(), "{name}");
        assert_eq!(of(2), of(3), "{name}");

        // As the device holding the cube solves it, in the world uploaded to that one.
        let holder = s.holder(&device, Some(&held));
        let mut named = s.world.clone();
        named[SLAB].touch.push(Touch::new([HELD]));
        let on_holder = holder.upload(&[s.world.clone(), named]).unwrap();
        // What a hand holds has one name, `RobotPart::Held`: the link the holder's robot has for
        // it, named as a link, is refused, in an upload's touch or in a hold's touch links, even
        // where the robot has that link.
        let bare = s.robot.link_names();
        let mut added = holder.robot().link_names().into_iter();
        let link = added
            .find(|l| !bare.contains(l))
            .expect("holding adds a link");
        let mut spelled = s.world.clone();
        spelled[SLAB].touch.push(Touch::new([link]));
        let refused = |e: Error| matches!(&e, Error::Input(m) if m.contains("RobotPart::Held"));
        let e = holder.upload(&[spelled]).map(|_| ()).unwrap_err();
        assert!(refused(e), "{name}: an upload's touch");
        let touching = Held {
            touch_links: vec![RobotPart::from(link)],
            ..held.clone()
        };
        let solved = batchplan::solve_ik(
            &device,
            &worlds,
            &[at_ready(WorldId(0), vec![touching])],
            &o,
        );
        assert!(
            refused(solved.map(|_| ()).unwrap_err()),
            "{name}: a hold's touch links"
        );
        let one =
            batchplan::solve_ik(&holder, &on_holder, &[at_ready(WorldId(1), vec![])], &o).unwrap();
        assert_eq!(
            all.seeds(1).collect::<Vec<_>>(),
            one.seeds(0).collect::<Vec<_>>(),
            "{name}"
        );

        // A plan and a straight move holding the cube end where it rests, in that world alone.
        let down = |world: WorldId| PlanProblem {
            holding: vec![held.clone()],
            world,
            ..PlanProblem::new(s.up.clone(), s.ready.clone())
        };
        let plans = [down(WorldId(0)), down(WorldId(1))];
        let planned = batchplan::plan(&device, &worlds, &plans, &PlanOptions::default()).unwrap();
        let solved: Vec<usize> = (0..plans.len())
            .filter(|&p| planned.at(p).is_ok())
            .collect();
        assert_eq!(solved, [1], "{name}");
        let lower = |world: WorldId| ToolPath {
            world,
            start: s.up.clone(),
            hand: Hand(0),
            waypoints: vec![s.robot.ee_pose(&s.ready, Hand(0))],
            hold: vec![],
            holding: vec![held.clone()],
            also: vec![],
            tool_offset: None,
            tolerance: None,
        };
        let paths = [lower(WorldId(0)), lower(WorldId(1))];
        let o = ToolPathOptions::default();
        let followed = batchplan::follow(&device, &worlds, &paths, &o).unwrap();
        assert!(
            followed[0].fraction < 1.0,
            "{name}: {:?}",
            followed.iter().map(|f| f.fraction).collect::<Vec<_>>()
        );
        assert_eq!(
            followed[1].fraction, 1.0,
            "{name}: {:?}",
            followed[1].stopped
        );
    }
}

/// One upload names what each of two hands comes to hold (`Touch::held`), each on its own slab: a
/// problem holding a cube in each hand rests each on its own slab and not on the other's, whichever
/// order it lists them in, and contacts name the cube on the slab it may not touch. A problem
/// holding only the second hand's cube there is an input error: the worlds number the first's
/// before it. A follower holding both follows on where its next tick's worlds name the second's
/// alone.
#[test]
fn an_upload_lets_what_each_hand_comes_to_hold_touch_its_own_obstacle() {
    let robot = common::two_pandas().unwrap();
    let ready = robot.default_q().to_vec();
    let cube_in = |hand: Hand| Held { hand, ..cube(0.0) };
    let (left, right) = (cube_in(Hand(0)), cube_in(Hand(1)));
    // A slab 4 cm under each hand's IK frame: clear of the hand, in the way of the cube held there.
    let slab = |hand: Hand| {
        let at = robot.ee_pose(&ready, hand).position;
        Obstacle::cuboid(at - Vec3::Z * 0.045, Vec3::new(0.15, 0.15, 0.005))
    };
    let resting = |on_left: Hand, on_right: Hand| {
        let mut world = World::new(vec![slab(Hand(0)), slab(Hand(1))]);
        world[ObstacleId(0)].touch.push(Touch::held(on_left));
        world[ObstacleId(1)].touch.push(Touch::held(on_right));
        world
    };
    let targets: Vec<Option<Pose>> = (0..2)
        .map(|h| Some(robot.ee_pose(&ready, Hand(h))))
        .collect();
    for device in common::devices(&robot) {
        let name = device.name();
        // World 0: each cube may rest on the slab under it; world 1: each on the other's.
        let worlds = device
            .upload(&[resting(Hand(0), Hand(1)), resting(Hand(1), Hand(0))])
            .unwrap();
        let orders = [
            vec![left.clone(), right.clone()],
            vec![right.clone(), left.clone()],
        ];
        let at_ready = |world: WorldId, holding: Vec<Held>| IkProblem {
            world,
            seed: Some(ready.clone()),
            targets: targets.clone(),
            holding,
            ..IkProblem::new(Pose::IDENTITY)
        };
        let problems: Vec<IkProblem> = (orders.iter())
            .flat_map(|holding| [0, 1].map(|w| at_ready(WorldId(w), holding.clone())))
            .collect();
        let solved = batchplan::solve_ik(&device, &worlds, &problems, &IkOptions::default());
        let solved = solved.unwrap();
        for (i, p) in problems.iter().enumerate() {
            assert_eq!(
                solved.at(i).is_some(),
                p.world == WorldId(0),
                "{name}: problem {i}, in world {}, each cube on its own slab only in world 0",
                p.world.0
            );
        }
        let q = [ready.clone(), ready.clone()].concat();
        for holding in &orders {
            let found = device
                .contacts(
                    &worlds,
                    &[WorldId(0), WorldId(1)],
                    &q,
                    0.0,
                    &[holding.as_slice(), holding.as_slice()],
                )
                .unwrap();
            assert!(found[0].is_empty(), "{name}: {:?}", found[0]);
            let on_the_others = |hand: Hand, slab: ObstacleId| {
                found[1].iter().any(|c| {
                    matches!(c, Contact::World { part, against, .. } if *part == RobotPart::Held(hand) && *against == WorldPart::Obstacle(slab))
                })
            };
            assert!(
                on_the_others(Hand(0), ObstacleId(0)) && on_the_others(Hand(1), ObstacleId(1)),
                "{name}: {:?}",
                found[1]
            );
        }
        let lacking = [at_ready(WorldId(0), vec![right.clone()])];
        let refused = batchplan::solve_ik(&device, &worlds, &lacking, &IkOptions::default());
        assert!(
            matches!(&refused, Err(Error::Input(m)) if m.contains("these worlds let what hand 0 holds touch obstacles before it")),
            "{name}: {refused:?}"
        );
        // A follower holding both, the left arm turning a little, follows on through a tick whose
        // worlds let each cube rest on its slab and then one whose worlds let only the right's,
        // the left's slab gone: each tick holds them in the order its worlds take.
        let mut turned = ready.clone();
        turned[0] += 0.1;
        let between: Vec<f32> = ready
            .iter()
            .zip(&turned)
            .map(|(a, b)| (a + b) / 2.0)
            .collect();
        let path = [&ready, &ready, &ready, &between, &turned, &turned, &turned];
        let path: Vec<f32> = path.into_iter().flatten().copied().collect();
        let trajectory = Trajectory::time(&robot, &path, &Timing::default()).unwrap();
        let o = FollowerOptions {
            holding: orders[0].clone(),
            ..FollowerOptions::default()
        };
        let mut follower = Follower::try_new(&robot, WorldId(0), trajectory, 0.0, o).unwrap();
        let mut right_alone = resting(Hand(0), Hand(1));
        right_alone.remove(ObstacleId(0)).unwrap();
        let changed = device.upload(&[right_alone]).unwrap();
        for (now, worlds) in [(0.0, &worlds), (0.01, &changed)] {
            let tick = follower.tick(&device, worlds, now, None);
            assert!(
                matches!(&tick, Ok(tick) if tick.status == FollowStatus::Following),
                "{name}: at {now} s: {tick:?}"
            );
        }
    }
}

/// A hold says where the fingers closed (`Held::locked`), and every call that holds the object
/// checks the robot so: a ball where the open left finger is, and the closed one is not, stops a
/// path that holds nothing narrower, lets one held closed through, and the closed hold gives what a
/// device for the robot relocked there gives.
#[test]
fn a_hold_checks_the_fingers_where_they_closed() {
    let robot = common::panda().unwrap();
    let q = robot.default_q().to_vec();
    let closed: std::collections::HashMap<String, f32> = [
        ("panda_finger_joint1".to_string(), 0.005),
        ("panda_finger_joint2".to_string(), 0.005),
    ]
    .into();
    let narrow = robot.relock(&closed).unwrap();
    // Balls on a grid around the open left finger; the first the open robot touches and the
    // closed one does not.
    let finger = robot.link_pose(&q, "panda_leftfinger").unwrap().position;
    let grid = (0..343).map(|i| {
        let at = |k: usize| (k as f32 - 3.0) * 0.01;
        finger + Vec3::new(at(i % 7), at(i / 7 % 7), at(i / 49))
    });
    let balls: Vec<Vec3> = grid.collect();
    let worlds_of: Vec<World> = balls
        .iter()
        .map(|&b| World::new(vec![Obstacle::sphere(b, 0.006)]))
        .collect();
    let free = |robot: &Robot| {
        let device = Device::cpu(robot).unwrap();
        let worlds = device.upload(&worlds_of).unwrap();
        let items: Vec<WorldId> = (0..balls.len()).map(WorldId).collect();
        let configurations: Vec<f32> = items.iter().flat_map(|_| q.iter().copied()).collect();
        let e = device
            .evaluate(
                &worlds,
                &items,
                &configurations,
                &batchplan::CollisionWeights::NONE,
            )
            .unwrap();
        (0..balls.len())
            .map(|i| e.collision_free(i))
            .collect::<Vec<bool>>()
    };
    let (open, shut) = (free(&robot), free(&narrow));
    let ball = (0..balls.len())
        .find(|&i| !open[i] && shut[i])
        .map(|i| balls[i])
        .expect("a ball only the open finger touches");
    let small = Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        also: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        hand: Hand(0),
        object: Obstacle::sphere(Vec3::ZERO, 0.004),
        grasp: Pose::IDENTITY,
        payload: None,
    };
    let held_closed = Held {
        locked: closed,
        ..small.clone()
    };
    let hand = robot.ee_pose(&q, Hand(0));
    let up = Pose::new(hand.position + Vec3::Z * 0.02, hand.rotation);
    let path = |holding: Held| ToolPath {
        world: WorldId(0),
        start: q.clone(),
        hand: Hand(0),
        waypoints: vec![up],
        hold: vec![],
        holding: vec![holding],
        also: vec![],
        tool_offset: None,
        tolerance: None,
    };
    let o = ToolPathOptions::default();
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device
            .upload(&[World::new(vec![Obstacle::sphere(ball, 0.006)])])
            .unwrap();
        let both = [path(small.clone()), path(held_closed.clone())];
        let result = batchplan::follow(&device, &worlds, &both, &o).unwrap();
        assert!(
            matches!(result[0].stopped, Some(ToolPathStop::Collision { .. })),
            "{name}: open, {:?}",
            result[0].stopped
        );
        assert_eq!(
            result[1].fraction, 1.0,
            "{name}: closed, {:?}",
            result[1].stopped
        );
        let relocked = device.with_robot(&narrow).unwrap();
        let alone = batchplan::follow(&relocked, &worlds, &[path(small.clone())], &o).unwrap();
        assert_eq!(
            result[1].path, alone[0].path,
            "{name}: as the relocked robot"
        );
        let wrong = Held {
            locked: [("panda_joint1".to_string(), 0.0)].into(),
            ..small.clone()
        };
        let refused = batchplan::follow(&device, &worlds, &[path(wrong)], &o);
        assert!(
            matches!(refused, Err(Error::Input(_))),
            "{name}: a joint not locked is refused, got {refused:?}"
        );
    }
}

/// A plate slid over a table away from a ball 6 mm from its side, where its spheres for a
/// tolerance of 12 mm reach farthest past it: held with those, which reach farther than the gap,
/// it reads as against the ball and does not move; held with spheres that stay within the gap
/// (`Held::spheres`), the default's within 5 mm whatever their budget or a limit on how far they
/// reach, it goes.
#[test]
fn a_held_plate_passes_a_neighbor_a_few_millimeters_away_with_finer_spheres() {
    let robot = common::panda().unwrap();
    let ready = robot.default_q().to_vec();
    let down = robot.ee_pose(&ready, Hand(0)).rotation;
    let (radius, half_height, top) = (0.0695, 0.009, 0.2);
    let at = Vec3::new(0.45, 0.0, top + half_height);
    let table = Obstacle::cuboid(Vec3::new(0.5, 0.0, top - 0.02), Vec3::new(0.4, 0.4, 0.02));
    let cylinder = Obstacle::cylinder(Vec3::ZERO, radius, half_height);
    let coarse = SphereOptions {
        tolerance: 0.012,
        ..Default::default()
    };
    // Where the coarse spheres reach farthest past the plate's side, which a hand holds turned
    // as it lies.
    let attached = robot
        .attach(&AttachedObject {
            name: "plate".into(),
            link: "panda_hand".into(),
            shapes: vec![cylinder.clone()],
            touch_links: vec![],
            spheres: coarse,
            inertial: None,
        })
        .unwrap();
    let past_side = |s: &[f32; 4]| Vec3::new(s[0], s[1], 0.0).length() + s[3] - radius;
    let farthest = attached.collision_model().spheres["plate"]
        .iter()
        .max_by(|a, b| past_side(a).total_cmp(&past_side(b)))
        .copied()
        .expect("the plate has spheres");
    assert!(past_side(&farthest) > 0.006, "{farthest:?}");
    let toward = Vec3::new(farthest[0], farthest[1], 0.0).normalize();
    let beside = Obstacle::sphere(at + toward * (radius + 0.006 + 0.03), 0.03);
    let table = Obstacle {
        touch: vec![Touch::held(Hand(0))],
        ..table
    };
    let world = World::new(vec![table, beside]);
    let hand = Pose::new(at + Vec3::Z * 0.06, down);
    let plate = |spheres: SphereOptions| Held {
        parts: vec![],
        carries: vec![],
        touch_links: vec![],
        also: vec![],
        hand: Hand(0),
        object: cylinder.clone(),
        grasp: Pose::new(hand.position - at, hand.rotation),
        locked: Default::default(),
        spheres,
        payload: None,
    };
    // Within the 5 mm the default asks for, which leave room for where IK puts the hand (to 1 mm
    // and 0.01 rad).
    let fine = SphereOptions::default();
    for device in common::devices(&robot) {
        let name = device.name();
        let worlds = device.upload(std::slice::from_ref(&world)).unwrap();
        let reach = IkProblem {
            seed: Some(ready.clone()),
            holding: vec![plate(fine)],
            ..IkProblem::new(hand)
        };
        let solved =
            batchplan::solve_ik(&device, &worlds, &[reach], &IkOptions::default()).unwrap();
        let start = solved
            .at(0)
            .expect("over the plate")
            .nearest(&ready)
            .to_vec();
        let slide = |spheres: SphereOptions| ToolPath {
            world: WorldId(0),
            start: start.clone(),
            hand: Hand(0),
            waypoints: vec![Pose::new(hand.position - toward * 0.05, hand.rotation)],
            hold: vec![],
            holding: vec![plate(spheres)],
            also: vec![],
            tool_offset: None,
            tolerance: None,
        };
        // Or held within 4 mm of it, which leaves some of it outside them.
        let held_in = SphereOptions {
            max_overhang: Some(0.004),
            ..Default::default()
        };
        let paths = [slide(coarse), slide(fine), slide(held_in)];
        let followed =
            batchplan::follow(&device, &worlds, &paths, &ToolPathOptions::default()).unwrap();
        assert_eq!(followed[0].fraction, 0.0, "{name}");
        let against = |c: &Contact| {
            matches!(
                c,
                Contact::World {
                    part: HELD,
                    against: WorldPart::Obstacle(ObstacleId(1)),
                    ..
                }
            )
        };
        assert!(
            common::collided(followed[0].stopped.as_ref())
                .iter()
                .any(against),
            "{name}: {:?}",
            followed[0].stopped
        );
        for path in [1, 2] {
            assert_eq!(
                followed[path].fraction, 1.0,
                "{name}: {:?}",
                followed[path].stopped
            );
        }
    }
}

/// What a configuration touches holding an object, asked of the device that holds nothing: what
/// a device built by attaching the object lists, each item with its own hold, in the items'
/// order; and what the world lets the held object touch is not a contact.
#[test]
fn contacts_are_listed_for_what_each_configuration_holds() {
    let s = Scene::new();
    let (cube, bar) = (cube(0.0), bar());
    let mut resting = s.world.clone();
    resting[SLAB].touch.push(Touch::held(Hand(0)));
    for device in common::devices(&s.robot) {
        let name = device.name();
        let worlds = device.upload(&[s.world.clone(), resting.clone()]).unwrap();
        // At the ready pose the hand is clear of the slab and a cube held there is in it.
        let (cube_held, bar_held) = (std::slice::from_ref(&cube), std::slice::from_ref(&bar));
        let holds: [&[Held]; 6] = [&[], cube_held, bar_held, cube_held, &[], cube_held];
        let q: Vec<f32> = [&s.ready, &s.ready, &s.ready, &s.up, &s.up, &s.ready]
            .iter()
            .flat_map(|q| q.iter().copied())
            .collect();
        let item_world = [0, 0, 0, 0, 0, 1].map(WorldId);
        let found = device
            .contacts(&worlds, &item_world, &q, 0.0, &holds)
            .unwrap();
        assert_eq!(found.len(), holds.len(), "{name}");
        assert!(found[0].is_empty(), "{name}: {:?}", found[0]);
        assert!(held_at_slab(&found[1]), "{name}: {:?}", found[1]);
        assert!(
            found[3].is_empty() && found[4].is_empty(),
            "{name}: lifted clear"
        );
        assert!(found[5].is_empty(), "{name}: the world lets it rest there");
        // Each as a device holding its object alone lists it.
        let n = s.robot.dof();
        for (i, hold) in holds.iter().enumerate() {
            let holder = s.holder(&device, hold.first());
            let alone = holder
                .contacts(
                    &worlds,
                    &item_world[i..=i],
                    &q[i * n..(i + 1) * n],
                    0.0,
                    &[],
                )
                .unwrap();
            assert_eq!(found[i], alone[0], "{name}: item {i}");
        }
        assert_ne!(found[1], found[2], "{name}: the cube and the bar differ");
        // Holds the robot can take, named by their item, whichever lot it is in.
        let input = |e: Error, says: &str| {
            assert!(
                matches!(e, Error::Input(_)) && e.to_string().contains(says),
                "{name}: {e}"
            );
        };
        let other_hand = Held {
            hand: Hand(1),
            ..bar.clone()
        };
        let wrong: [&[Held]; 2] = [&[], std::slice::from_ref(&other_hand)];
        let refused = device.contacts(&worlds, &[WorldId(0), WorldId(0)], &q[..2 * n], 0.0, &wrong);
        input(refused.unwrap_err(), "item 1");
        // A configuration that is not finite is named by its item, whichever lot it is in.
        let mut broken = q.clone();
        broken[5 * n] = f32::NAN;
        let refused = device.contacts(&worlds, &item_world, &broken, 0.0, &holds);
        input(refused.unwrap_err(), "item 5");
        // Holding nothing anywhere, it is `contacts`.
        let nothing: [&[Held]; 6] = [&[]; 6];
        assert_eq!(
            device
                .contacts(&worlds, &item_world, &q, 0.01, &nothing)
                .unwrap(),
            device
                .contacts(&worlds, &item_world, &q, 0.01, &[])
                .unwrap(),
            "{name}"
        );
        assert!(
            device
                .contacts(&worlds, &[], &[], 0.0, &[])
                .unwrap()
                .is_empty(),
            "{name}: no items, no contacts"
        );
    }
}

/// Problems that hold objects in many ways are planned on a device for each, and what runs on
/// one waits for work it hands the device's threads, where a thread that waits takes up
/// another's on top of its own: four thousand ways to hold a cube, two plans holding it each
/// way, are planned in one call, the last as they are alone.
#[test]
fn as_many_holds_as_fill_a_stack_at_once_are_planned_in_one_call() {
    let s = Scene::new();
    let device = Device::cpu(&s.robot).unwrap();
    let worlds = device.upload(std::slice::from_ref(&s.world)).unwrap();
    let o = PlanOptions::default();
    const WAYS: usize = 4000;
    let holding = |way: usize| cube(0.05 + way as f32 * 1e-6);
    let across = |way: usize| {
        let there = PlanProblem {
            holding: vec![holding(way)],
            ..PlanProblem::new(s.up.clone(), s.aside.clone())
        };
        let back = PlanProblem {
            holding: vec![holding(way)],
            ..PlanProblem::new(s.aside.clone(), s.up.clone())
        };
        [there, back]
    };
    let problems: Vec<PlanProblem> = (0..WAYS).flat_map(across).collect();
    let planned = batchplan::plan(&device, &worlds, &problems, &o).unwrap();
    assert_eq!(planned.iter().filter(Result::is_ok).count(), 2 * WAYS);
    let alone = batchplan::plan(&device, &worlds, &across(WAYS - 1), &o).unwrap();
    let among = planned.iter().filter_map(Result::ok).skip(2 * WAYS - 2);
    for (a, b) in among.zip(alone.iter().filter_map(Result::ok)) {
        assert_eq!(a.path, b.path);
    }
}

/// A held object whose primary shape sits offset in the body's frame (like a MuJoCo mug whose
/// body origin is at its base `z = 0` and cuboid center is at `(0, 0, +0.048)`) keeps that local
/// offset in `Held::attachment`, `contacts` holding it and planning — never sinking into a table
/// below its base.
#[test]
fn held_object_preserves_local_offset_in_attachment_and_collision() {
    let s = Scene::new();
    let q = s.robot.default_q();
    let ee = s.robot.ee_pose(q, Hand(0));
    // Body origin at `z = 0`, cuboid of half-height 0.048 centered at `(0, 0, +0.048)` (base at 0).
    let mug_local = Obstacle::cuboid(Vec3::new(0.0, 0.0, 0.048), Vec3::new(0.035, 0.035, 0.048));
    // Place the body origin in world so the hand grasps its top (+0.096 m along body Z = world Z).
    let body_pose = Pose::new(ee.position - Vec3::new(0.0, 0.0, 0.096), Quat::IDENTITY);
    let grasp = body_pose.inverse().mul_pose(ee);
    let held = Held {
        hand: Hand(0),
        object: mug_local,
        parts: vec![],
        grasp,
        also: vec![],
        touch_links: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        carries: vec![],
        payload: None,
    };
    // 1. Attachment preserves the local offset in the hand's frame.
    let att = held.attachment(&s.robot).unwrap();
    let expected_center = ee.inverse().mul_pose(Pose::new(
        body_pose.position + Vec3::new(0.0, 0.0, 0.048),
        Quat::IDENTITY,
    ));
    assert!(
        att.shapes[0]
            .pose
            .position
            .distance(expected_center.position)
            < 1e-4,
        "attachment wiped local offset: got {:?}, expected {:?}",
        att.shapes[0].pose.position,
        expected_center.position
    );
    // 2. Table 2 cm below the mug's base (`body_pose.position.z - 0.02`): must NOT collide.
    //    If `Held::holding` dropped `(0, 0, +0.048)`, the mug would sink 48 mm into this table.
    let table_free = Obstacle::cuboid(
        Vec3::new(
            body_pose.position.x,
            body_pose.position.y,
            body_pose.position.z - 0.02 - 0.02,
        ),
        Vec3::new(0.15, 0.15, 0.02),
    );
    // Table raised right through the mug's middle (`body_pose.position.z + 0.048`): MUST collide.
    let table_hit = Obstacle::cuboid(
        Vec3::new(
            body_pose.position.x,
            body_pose.position.y,
            body_pose.position.z + 0.048,
        ),
        Vec3::new(0.15, 0.15, 0.02),
    );
    for device in common::devices(&s.robot) {
        let worlds = device
            .upload(&[
                World::new(vec![table_free.clone()]),
                World::new(vec![table_hit.clone()]),
            ])
            .unwrap();
        let holding = std::slice::from_ref(&held);
        let contacts = device
            .contacts(
                &worlds,
                &[WorldId(0), WorldId(1)],
                &[q, q].concat(),
                0.0,
                &[holding, holding],
            )
            .unwrap();
        assert!(
            contacts[0].is_empty(),
            "{}: held object with local offset sank into table below base: {:?}",
            device.name(),
            contacts[0]
        );
        assert!(
            contacts[1]
                .iter()
                .any(|c| matches!(c, batchplan::Contact::World { part: HELD, .. })),
            "{}: held object should collide with table through its middle: {:?}",
            device.name(),
            contacts[1]
        );
    }
}
