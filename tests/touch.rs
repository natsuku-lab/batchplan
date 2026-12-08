//! Links a world lets touch an obstacle (`Obstacle::touch`), on every device: evaluation, IK,
//! planning and the mesh check skip those pairs, and only those.

#[path = "../examples/common/mod.rs"]
mod common;

use std::sync::Arc;

use batchplan::rng::Rng;
use batchplan::{
    AttachedObject, CollisionWeights, Contact, Device, Error, Followed, Hand, IkOptions, IkProblem,
    MeshModel, Obstacle, ObstacleId, PlanOptions, PlanProblem, Pose, Robot, RobotPart, SdfGrid,
    Shape, SphereOptions, ToolPath, ToolPathOptions, ToolPathStop, Touch, World, WorldId,
    WorldPart,
};
use glam::{Quat, Vec3};

/// A bar between the open fingers at `q`, as a grasp holds it: through both finger pads.
fn grasped(robot: &Robot, q: &[f32]) -> Obstacle {
    let tool = robot.ee_pose(q, Hand(0));
    Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.01, 0.06, 0.01)).placed(tool)
}

fn touching(obstacles: Vec<Obstacle>, obstacle: ObstacleId, links: &[&str]) -> World {
    let mut world = World::new(obstacles);
    world[obstacle]
        .touch
        .push(Touch::new(links.iter().copied()));
    world
}

/// A world of `obstacle` alone, which `touch` touches.
fn touched(obstacle: Obstacle, touch: Touch) -> World {
    World::new(vec![Obstacle {
        touch: vec![touch],
        ..obstacle
    }])
}

/// `links` kept `clearance` from an obstacle (meters, negative to graze it).
fn guarded<S: Into<RobotPart>>(links: impl IntoIterator<Item = S>, clearance: f32) -> Touch {
    Touch {
        clearance: Some(clearance),
        ..Touch::new(links)
    }
}

fn world_clearance(device: &Device, world: &World, q: &[f32]) -> f32 {
    let worlds = device.upload(std::slice::from_ref(world)).unwrap();
    device
        .evaluate(&worlds, &[WorldId(0)], q, &CollisionWeights::NONE)
        .unwrap()
        .world_clearance[0]
}

#[test]
fn links_touch_only_the_obstacles_the_world_lets_them() {
    let robot = common::panda().unwrap();
    let q = robot.default_q().to_vec();
    let bar = grasped(&robot, &q);
    let hand = robot.hand_links(Hand(0));
    // An obstacle around the forearm, which no hand link reaches.
    let forearm = robot.link_pose(&q, "panda_link5").unwrap().position;
    let around_forearm = Obstacle::sphere(forearm, 0.08);
    // A grid, a box, a grid, a sphere and a box, in that order, and configurations all over the
    // joints' ranges.
    let ball = |center: Vec3, radius: f32| {
        let (cells, voxel, origin) = (21u32, 0.01, center - Vec3::splat(0.1));
        let at = |i: u32| {
            let cell = Vec3::new(
                (i % cells) as f32,
                (i / cells % cells) as f32,
                (i / cells / cells) as f32,
            );
            (origin + cell * voxel).distance(center) - radius
        };
        let values: Vec<f32> = (0..cells * cells * cells).map(at).collect();
        Obstacle::from_grid(SdfGrid::try_new([cells; 3], voxel, origin, &values).unwrap())
    };
    let among_grids = vec![
        ball(Vec3::new(0.45, 0.0, 0.45), 0.06),
        Obstacle::cuboid(Vec3::new(0.5, 0.2, 0.3), Vec3::new(0.05, 0.1, 0.15)),
        ball(Vec3::new(0.3, -0.25, 0.55), 0.05),
        Obstacle::sphere(Vec3::new(0.2, 0.3, 0.6), 0.08),
        Obstacle::cuboid(Vec3::new(0.35, -0.3, 0.2), Vec3::splat(0.06)),
    ];
    let model = robot.collision_model();
    let every_link: Vec<&str> = model.spheres.keys().map(String::as_str).collect();
    let mut rng = Rng::new(5);
    let many: Vec<f32> = (0..500)
        .flat_map(|_| common::random_q(&robot, &mut rng))
        .collect();
    let pushed = CollisionWeights {
        world: 100.0,
        self_collision: 0.0,
        margin: 0.05,
        self_margin: 0.0,
    };
    for device in common::devices(&robot) {
        let name = device.name();
        let clearance = |world: &World| world_clearance(&device, world, &q);
        assert!(
            clearance(&World::new(vec![bar.clone()])) < 0.0,
            "{name}: the bar must collide with the fingers to test anything"
        );
        assert!(
            clearance(&touching(vec![bar.clone()], ObstacleId(0), &hand)) > 0.0,
            "{name}: the hand may touch the bar"
        );
        assert!(
            clearance(&touching(
                vec![bar.clone()],
                ObstacleId(0),
                &["panda_leftfinger"]
            )) < 0.0,
            "{name}: the right finger may not touch it"
        );
        let both = vec![bar.clone(), around_forearm.clone()];
        assert!(
            clearance(&touching(both.clone(), ObstacleId(0), &hand)) < 0.0,
            "{name}: the forearm still collides with the other obstacle"
        );
        assert!(
            clearance(&touching(
                vec![around_forearm.clone()],
                ObstacleId(0),
                &hand
            )) < 0.0,
            "{name}: links not named still collide with a touched obstacle"
        );
        // A touch stays with its obstacle where a world holds distance grids among the others:
        // obstacles every link may touch are as good as gone, as those removed are, at the start,
        // a box after a grid, a grid after a box, two in a row between boxes and at the end, and
        // contacts name each obstacle by its id.
        for gone in [&[0][..], &[1], &[2], &[2, 3], &[4]] {
            let mut skipping = World::new(among_grids.clone());
            let mut without = World::new(among_grids.clone());
            for &k in gone {
                let every = Touch::new(every_link.iter().copied());
                skipping[ObstacleId(k)].touch.push(every);
                without.remove(ObstacleId(k)).unwrap();
            }
            let worlds = [World::new(among_grids.clone()), skipping, without];
            let uploaded = device.upload(&worlds).unwrap();
            let evaluated = |world: WorldId| {
                let item_world = vec![world; many.len() / robot.dof()];
                device
                    .evaluate(&uploaded, &item_world, &many, &pushed)
                    .unwrap()
            };
            let (whole, skipped, removed) = (
                evaluated(WorldId(0)),
                evaluated(WorldId(1)),
                evaluated(WorldId(2)),
            );
            assert_ne!(
                whole.world_clearance, removed.world_clearance,
                "{name}: obstacles {gone:?} must be in reach to test anything"
            );
            assert_eq!(
                skipped.world_clearance, removed.world_clearance,
                "{name}: obstacles {gone:?}, which every link may touch, still count"
            );
            assert_eq!(skipped.cost, removed.cost, "{name}: obstacles {gone:?}");
            // Its contacts name the others by their ids, beside the place it left.
            let item_world = vec![WorldId(2); many.len() / robot.dof()];
            let contacts = device
                .contacts(&uploaded, &item_world, &many, 0.0, &[])
                .unwrap();
            let world_contact = |c: &Contact| {
                let Contact::World {
                    against: WorldPart::Obstacle(obstacle),
                    ..
                } = c
                else {
                    return None;
                };
                Some(*obstacle)
            };
            let named: Vec<ObstacleId> = contacts
                .iter()
                .flatten()
                .filter_map(world_contact)
                .collect();
            for k in (0..among_grids.len()).map(ObstacleId) {
                assert_eq!(
                    named.contains(&k),
                    !gone.contains(&k.0),
                    "{name}: {k}, beside obstacles {gone:?}, which were removed"
                );
            }
        }
        let worlds = device.upload(&[World::new(among_grids.clone())]).unwrap();
        let item_world = vec![WorldId(0); many.len() / robot.dof()];
        let contacts = device
            .contacts(&worlds, &item_world, &many, 0.0, &[])
            .unwrap();
        for k in 0..among_grids.len() {
            let named = |c: &Contact| matches!(c, Contact::World { against, .. } if *against == WorldPart::Obstacle(ObstacleId(k)));
            assert!(
                contacts.iter().flatten().any(named),
                "{name}: no contact names obstacle {k} by its id"
            );
        }
    }
}

#[test]
fn ik_grasps_inside_an_object_only_where_the_hand_may_touch_it() {
    let robot = common::panda().unwrap();
    let q = robot.default_q().to_vec();
    let bar = grasped(&robot, &q);
    let o = IkOptions {
        seeds: 8,
        ..Default::default()
    };
    let target = robot.ee_pose(&q, Hand(0));
    for device in common::devices(&robot) {
        let name = device.name();
        let solved = |world: World| {
            let worlds = device.upload(&[world]).unwrap();
            let problem = IkProblem {
                seed: Some(q.clone()),
                ..IkProblem::new(target)
            };
            let result = batchplan::solve_ik(&device, &worlds, &[problem], &o).unwrap();
            result.at(0).is_some()
        };
        assert!(
            !solved(World::new(vec![bar.clone()])),
            "{name}: every solution puts the fingers in the bar"
        );
        assert!(
            solved(touching(
                vec![bar.clone()],
                ObstacleId(0),
                &robot.hand_links(Hand(0))
            )),
            "{name}: with the hand allowed to touch it"
        );
    }
}

#[test]
fn plans_reach_into_an_object_only_where_the_hand_may_touch_it() {
    let robot = common::panda().unwrap();
    let goal = robot.default_q().to_vec();
    let mut start = goal.clone();
    start[0] += 0.8;
    let bar = grasped(&robot, &goal);
    let o = PlanOptions::default();
    for device in common::devices(&robot) {
        let name = device.name();
        let planned = |world: &World| {
            let worlds = device.upload(std::slice::from_ref(world)).unwrap();
            let problem = PlanProblem::new(start.clone(), goal.clone());
            let result = batchplan::plan(&device, &worlds, &[problem], &o).unwrap();
            result.at(0).ok().map(|planned| planned.path.to_vec())
        };
        assert!(
            planned(&World::new(vec![bar.clone()])).is_none(),
            "{name}: the goal has the fingers in the bar"
        );
        let world = touching(vec![bar.clone()], ObstacleId(0), &robot.hand_links(Hand(0)));
        let path = planned(&world).unwrap_or_else(|| panic!("{name}: no path into the grasp"));
        let n = robot.dof();
        let end = &path[path.len() - n..];
        assert!(
            end.iter().zip(&goal).all(|(a, b)| (a - b).abs() < 1e-4),
            "{name}: the path ends at the grasp"
        );
    }
}

#[test]
fn mesh_checks_skip_what_the_world_lets_touch() {
    let robot = common::panda().unwrap();
    let q = robot.default_q().to_vec();
    let model = MeshModel::try_new(&robot).unwrap();
    let bar = grasped(&robot, &q);
    let world = |w: World| model.clearance(&[w], &[WorldId(0)], &q).unwrap()[0].world;
    assert_eq!(
        world(World::new(vec![bar.clone()])),
        0.0,
        "the bar must pass through the finger meshes to test anything"
    );
    assert!(
        world(touching(
            vec![bar],
            ObstacleId(0),
            &robot.hand_links(Hand(0))
        )) > 0.0
    );
}

#[test]
fn a_held_object_may_touch_what_the_world_lets_it() {
    let robot = common::panda().unwrap();
    let q = robot.default_q().to_vec();
    // A box hanging below the fingertips, and a small table its bottom sinks into, out of the
    // arm's reach.
    let held = robot
        .attach(&AttachedObject {
            name: "held box".into(),
            link: "panda_hand".into(),
            shapes: vec![Obstacle::cuboid(
                Vec3::new(0.0, 0.0, 0.17),
                Vec3::new(0.03, 0.03, 0.05),
            )],
            touch_links: vec!["panda_leftfinger".into(), "panda_rightfinger".into()],
            spheres: SphereOptions::default(),
            inertial: None,
        })
        .unwrap();
    let bottom = held.link_pose(&q, "panda_hand").unwrap();
    let bottom = bottom.position + bottom.rotation * Vec3::new(0.0, 0.0, 0.22);
    let table = Obstacle::cuboid(
        bottom - Vec3::new(0.0, 0.0, 0.05 - 0.01),
        Vec3::new(0.06, 0.06, 0.05),
    );
    for device in common::devices(&robot) {
        let name = device.name();
        let holder = device.with_robot(&held).unwrap();
        let clearance = |world: &World| world_clearance(&holder, world, &q);
        assert!(
            clearance(&World::new(vec![table.clone()])) < 0.0,
            "{name}: the box must sink into the table to test anything"
        );
        let resting = touching(vec![table.clone()], ObstacleId(0), &["held box"]);
        assert!(clearance(&resting) > 0.0, "{name}: the box may rest on it");
        // Only the device holding the box has a link of that name.
        let err = device.upload(&[resting]).unwrap_err();
        assert!(matches!(&err, Error::Input(_)), "{name}: {err:?}");
    }
}

#[test]
fn removing_an_obstacle_keeps_every_other_id() {
    let ball = |x: f32, link: &str| Obstacle {
        touch: vec![Touch::new([link])],
        ..Obstacle::sphere(Vec3::new(x, 0.0, 0.0), 0.1)
    };
    let mut world = World::new(vec![ball(0.0, "a"), ball(1.0, "b"), ball(2.0, "c")]);
    assert_eq!(
        world.remove(ObstacleId(1)).unwrap(),
        ball(1.0, "b"),
        "the obstacle goes with its touches"
    );
    let left: Vec<(ObstacleId, &Obstacle)> = world.iter().collect();
    assert_eq!(
        left,
        [
            (ObstacleId(0), &ball(0.0, "a")),
            (ObstacleId(2), &ball(2.0, "c"))
        ],
        "the others keep their ids and touches"
    );
    assert_eq!(
        world.add(ball(3.0, "d")),
        ObstacleId(3),
        "a new id, never a freed one"
    );
    assert_eq!(world.remove(ObstacleId(0)).unwrap(), ball(0.0, "a"));
    assert_eq!(
        world[ObstacleId(2)],
        ball(2.0, "c"),
        "an id still names its obstacle"
    );
    assert!(
        matches!(world.remove(ObstacleId(1)), Err(Error::Input(_))),
        "an id removed is no obstacle"
    );
}

#[test]
fn links_that_touch_their_table_in_every_configuration_are_found() {
    let robot = Robot::load(
        common::asset("so101/so101_new_calib.urdf"),
        &Default::default(),
    )
    .unwrap();
    // A table whose top is a centimeter above the base's foot, through the spheres of the link
    // that turns on the base; a post beside the arm that some motions reach.
    let table = Obstacle::cuboid(Vec3::new(0.0, 0.0, -0.19), Vec3::new(0.5, 0.5, 0.2));
    let post = Obstacle::cuboid(Vec3::new(0.25, 0.0, 0.1), Vec3::new(0.02, 0.02, 0.1));
    // A block the gripper is in at the default configuration, and only near it.
    let at_rest = robot.link_pose(robot.default_q(), "gripper_link").unwrap();
    let block = Obstacle::sphere(at_rest.position, 0.03);
    // A slab under the table, 3.5 cm below the shoulder's spheres whatever the arm does.
    let below = Obstacle::cuboid(Vec3::new(0.0, 0.0, -0.33), Vec3::new(0.5, 0.5, 0.3));
    let touches = |world: &World| -> Vec<(ObstacleId, Vec<Touch>)> {
        let with = world.iter().filter(|(_, o)| !o.touch.is_empty());
        with.map(|(id, o)| (id, o.touch.clone())).collect()
    };
    let shoulder = vec![(ObstacleId(0), vec![Touch::new(["shoulder_link"])])];
    let mut with_block = World::new(vec![table.clone(), post.clone(), block, below]);
    with_block.add_always_touching(&robot);
    assert_eq!(touches(&with_block), shoulder);
    let world = World::new(vec![table, post]);
    let mut mounted = world.clone();
    mounted.add_always_touching(&robot);
    assert_eq!(touches(&mounted), shoulder);
    // Without them, nothing can be planned from rest; with them, it can.
    let start = robot.default_q().to_vec();
    let mut goal = start.clone();
    goal[0] += 1.0;
    let problem = PlanProblem::new(start, goal);
    for d in common::devices(&robot) {
        let worlds = d.upload(&[world.clone(), mounted.clone()]).unwrap();
        let o = PlanOptions::default();
        let bare = batchplan::plan(&d, &worlds, std::slice::from_ref(&problem), &o).unwrap();
        assert!(
            matches!(
                bare.at(0),
                Err(batchplan::PlanFailure::StartCollides { .. })
            ),
            "{}: {:?}",
            d.name(),
            bare.at(0).err()
        );
        let on_table = PlanProblem {
            world: WorldId(1),
            ..problem.clone()
        };
        let planned = batchplan::plan(&d, &worlds, &[on_table], &o).unwrap();
        assert!(planned.at(0).is_ok(), "{}", d.name());
    }
    // Touches the world already has are not found again.
    let mut again = mounted.clone();
    again.add_always_touching(&robot);
    assert_eq!(touches(&again), shoulder);
    // A turntable turns without limit, its table always in a slab level with it.
    let dir = std::env::temp_dir().join(format!("batchplan-turntable-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("turntable.urdf"), common::TURNTABLE).unwrap();
    let turntable = Robot::load(dir.join("turntable.urdf"), &Default::default()).unwrap();
    assert_eq!(turntable.continuous(), [true, false]);
    let slab = Obstacle::cuboid(Vec3::new(0.0, 0.0, 0.04), Vec3::new(1.0, 1.0, 0.1));
    let mut on_slab = World::new(vec![slab]);
    on_slab.add_always_touching(&turntable);
    let slab = &on_slab[ObstacleId(0)].touch;
    assert!(
        slab.len() == 1 && slab[0].links.contains(&RobotPart::from("table")),
        "{slab:?}"
    );
}

#[test]
fn fingers_named_in_the_options_are_the_hands_fingers() {
    // The Panda's hand is its frame's link, the hand's and its fingers.
    let panda = common::panda().unwrap();
    let mut links = panda.hand_links(Hand(0));
    links.sort_unstable();
    assert_eq!(
        links,
        [
            "ee_link",
            "panda_hand",
            "panda_leftfinger",
            "panda_rightfinger"
        ]
    );
    let path = common::asset("so101/so101_new_calib.urdf");
    let frame = "gripper_frame_link";
    let bare = batchplan::RobotOptions {
        ee_links: vec![frame.into()],
        ..Default::default()
    };
    // The SO-101's fixed jaw is part of its palm's link: only the moving jaw is below it.
    let robot = Robot::load(&path, &bare).unwrap();
    assert_eq!(robot.finger_links(Hand(0)), ["moving_jaw_so101_v1_link"]);
    let jaws = ["gripper_link", "moving_jaw_so101_v1_link"];
    let named = batchplan::RobotOptions {
        finger_links: [(frame.to_string(), jaws.map(String::from).to_vec())].into(),
        collision_model: Some(robot.collision_model().clone()),
        ..bare.clone()
    };
    let named = Robot::load(&path, &named).unwrap();
    assert_eq!(named.finger_links(Hand(0)), jaws);
    let mut hand = named.hand_links(Hand(0));
    hand.sort_unstable();
    assert_eq!(hand, [frame, "gripper_link", "moving_jaw_so101_v1_link"]);
    // A block against the fixed jaw, between the jaws: the named fingers may touch it.
    let q = robot.default_q();
    let palm = robot.link_pose(q, "gripper_link").unwrap();
    let tool = robot.ee_pose(q, Hand(0));
    let block = Obstacle::sphere(palm.position.lerp(tool.position, 0.5), 0.015);
    for (robot, free) in [(&robot, false), (&named, true)] {
        let device = Device::cpu(robot).unwrap();
        let world = touching(
            vec![block.clone()],
            ObstacleId(0),
            &robot.finger_links(Hand(0)),
        );
        assert_eq!(
            world_clearance(&device, &world, q) >= 0.0,
            free,
            "{:?}",
            robot.finger_links(Hand(0))
        );
    }
    // Names that are not a hand, or not a link, are load errors.
    for (hand, link) in [("wrist_link", "gripper_link"), (frame, "jaw")] {
        let wrong = batchplan::RobotOptions {
            finger_links: [(hand.to_string(), vec![link.to_string()])].into(),
            ..bare.clone()
        };
        let err = Robot::load(&path, &wrong).unwrap_err();
        assert!(
            matches!(err, Error::Load { .. })
                && err
                    .to_string()
                    .contains(if hand == frame { link } else { hand }),
            "{err}"
        );
    }
}

#[test]
fn guarded_clearance_allows_sliding_and_blocks_plunging_on_both_devices() {
    let robot = common::panda().unwrap();
    let q = robot.default_q();
    let hand = robot.ee_pose(q, Hand(0));
    // Find the lowest sphere z of the hand at default_q so we can place a tabletop right under it.
    let hand_links = robot.hand_links(Hand(0));
    let tip_z = robot
        .hand_spheres(Hand(0))
        .iter()
        .map(|s| (hand.position + (hand.rotation * s.center)).z - s.radius)
        .fold(f32::INFINITY, f32::min);
    // Tabletop pad under the hand whose top sits 6 mm ABOVE the lowest hand sphere (d = -6 mm).
    let half_z = 0.02;
    let table = Obstacle::cuboid(
        Vec3::new(hand.position.x, hand.position.y, tip_z + 0.006 - half_z),
        Vec3::new(0.12, 0.18, half_z),
    );
    // Deep tabletop 30 mm ABOVE the lowest hand sphere (unguarded d = -30 mm).
    let deep_table = Obstacle::cuboid(
        Vec3::new(hand.position.x, hand.position.y, tip_z + 0.030 - half_z),
        Vec3::new(0.12, 0.18, half_z),
    );
    // Standoff table 10 mm BELOW the lowest hand sphere (unguarded d = +10 mm).
    let near_table = Obstacle::cuboid(
        Vec3::new(hand.position.x, hand.position.y, tip_z - 0.010 - half_z),
        Vec3::new(0.12, 0.18, half_z),
    );
    // World 0: unguarded grazing table (collides at -6 mm).
    let w_bare = World::new(vec![table.clone()]);
    // World 1: guarded sliding -12 mm on grazing table (free: -6 mm >= -12 mm, d_eff = +6 mm).
    let w_slide = touched(table, guarded(hand_links.iter().copied(), -0.012));
    // World 2: guarded sliding -12 mm on deep table (collides: -30 mm < -12 mm, d_eff = -18 mm).
    let w_plunge = touched(
        deep_table.clone(),
        guarded(hand_links.iter().copied(), -0.012),
    );
    // World 3: binary Touch on deep table (blindly allows plunging).
    let w_binary = touched(deep_table, Touch::new(hand_links.iter().copied()));
    // World 4: positive standoff +20 mm on near table 10 mm away (collides: +10 mm < +20 mm).
    let w_standoff = touched(near_table, guarded(hand_links.iter().copied(), 0.020));
    let scenes = [w_bare, w_slide, w_plunge, w_binary, w_standoff];
    let weights = CollisionWeights {
        world: 100.0,
        self_collision: 100.0,
        margin: 0.012,
        self_margin: 0.005,
    };
    let item_world = [0, 1, 2, 3, 4].map(WorldId);
    let qs: Vec<f32> = (0..5).flat_map(|_| q.iter().copied()).collect();
    let devices = common::devices(&robot);
    let mut evals = vec![];
    for d in &devices {
        let worlds = d.upload(&scenes).unwrap();
        let eval = d.evaluate(&worlds, &item_world, &qs, &weights).unwrap();
        let contacts = d.contacts(&worlds, &item_world, &qs, 0.0, &[]).unwrap();
        // World 0: bare collides (-6 mm), non-zero cost, reported in contacts.
        assert!(
            eval.world_clearance[0] < -0.004,
            "{}: {:?}",
            d.name(),
            eval.world_clearance
        );
        assert!(eval.cost[0] > 0.0);
        assert!(!contacts[0].is_empty());
        // World 1: guarded sliding (-12 mm) is FREE (+6 mm), ZERO cost (no repulsion while sliding), no contacts.
        assert!(
            eval.world_clearance[1] > 0.004,
            "{}: sliding clearance {}",
            d.name(),
            eval.world_clearance[1]
        );
        assert_eq!(
            eval.cost[1],
            0.0,
            "{}: sliding should have zero repulsion cost",
            d.name()
        );
        assert!(contacts[1].is_empty(), "{}: {:?}", d.name(), contacts[1]);
        // World 2: guarded sliding (-12 mm) BLOCKS plunging (-30 mm -> d_eff = -18 mm), non-zero cost & gradient.
        assert!(
            eval.world_clearance[2] < -0.015,
            "{}: plunging clearance {}",
            d.name(),
            eval.world_clearance[2]
        );
        assert!(
            eval.cost[2] > 0.0,
            "{}: plunging must add penalty",
            d.name()
        );
        assert!(
            !contacts[2].is_empty(),
            "{}: plunging must report contact",
            d.name()
        );
        // World 3: binary Touch ignores deep plunge completely.
        assert!(eval.world_clearance[3] > 0.0);
        assert!(contacts[3].is_empty());
        // World 4: positive standoff (+20 mm) flags obstacle 10 mm away as colliding (-10 mm).
        assert!(
            eval.world_clearance[4] < -0.008,
            "{}: standoff clearance {}",
            d.name(),
            eval.world_clearance[4]
        );
        assert!(!contacts[4].is_empty());
        // Slide along tabletop with follow (sideways 8 cm): succeeds on World 1, fails on World 0.
        let across = batchplan::Pose::new(hand.position + Vec3::new(0.0, 0.08, 0.0), hand.rotation);
        let plunge = batchplan::Pose::new(hand.position - Vec3::new(0.0, 0.0, 0.03), hand.rotation);
        let paths = [
            batchplan::ToolPath::new(q, Hand(0), vec![across]),
            batchplan::ToolPath {
                world: WorldId(1),
                ..batchplan::ToolPath::new(q, Hand(0), vec![across])
            },
            batchplan::ToolPath {
                world: WorldId(1),
                ..batchplan::ToolPath::new(q, Hand(0), vec![plunge])
            },
        ];
        let moved =
            batchplan::follow(d, &worlds, &paths, &batchplan::ToolPathOptions::default()).unwrap();
        assert_eq!(moved[0].fraction, 0.0, "{}: bare start collides", d.name());
        assert_eq!(
            moved[1].fraction,
            1.0,
            "{}: guarded slide completes",
            d.name()
        );
        assert!(
            moved[2].fraction < 1.0
                && matches!(
                    moved[2].stopped,
                    Some(batchplan::ToolPathStop::Collision { .. })
                ),
            "{}: guarded plunge must stop on collision: {:?} ({})",
            d.name(),
            moved[2].stopped,
            moved[2].fraction
        );
        // Planning a sideways move while grazing the table succeeds on World 1 despite RRT's 15 mm
        // clearance.
        let problem = PlanProblem {
            world: WorldId(1),
            ..PlanProblem::new(q, across)
        };
        let planned = batchplan::plan(d, &worlds, &[problem], &PlanOptions::default()).unwrap();
        assert!(
            planned.at(0).is_ok(),
            "{}: guarded slide plan failed: {:?}",
            d.name(),
            planned.at(0).err()
        );
        // L-BFGS (`seeds: 2`) validates a guarded sliding path whose clearance past the guard is
        // +1 mm (smaller than SPLINE_MARGIN = 2 mm) at every sample (pure base-yaw rotation keeps
        // Z constant), which would fail if `validate` subtracted `keep.margin(q)` from guarded
        // pairs. Setting `control_points` or a small waypoint detour forces L-BFGS to run.
        let mut q_yaw = q.to_vec();
        q_yaw[0] += 0.08;
        let tight_world = touched(
            scenes[0][ObstacleId(0)].clone(),
            guarded(robot.hand_links(Hand(0)), -0.007),
        );
        let tight_worlds = d.upload(&[tight_world]).unwrap();
        let tight_plan = batchplan::plan(
            d,
            &tight_worlds,
            &[PlanProblem::new(q, q_yaw)],
            &PlanOptions {
                seeds: 2,
                max_samples: 0,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            tight_plan.at(0).is_ok(),
            "{}: guarded plan at +1 mm above negative guard failed: valid={:?}, fail={:?}",
            d.name(),
            (tight_plan.seeds(0).map(|seed| seed.valid)).collect::<Vec<_>>(),
            tight_plan.at(0).err()
        );
        evals.push(eval);
    }
    // CPU and GPU parity on costs, clearances and gradients with guarded clearances.
    if evals.len() == 2 {
        for i in 0..5 {
            assert!(
                (evals[0].world_clearance[i] - evals[1].world_clearance[i]).abs() < 1e-4,
                "clearance mismatch at {i}: {} vs {}",
                evals[0].world_clearance[i],
                evals[1].world_clearance[i]
            );
            assert!(
                (evals[0].cost[i] - evals[1].cost[i]).abs() < 1e-3 * (1.0 + evals[0].cost[i]),
                "cost mismatch at {i}: {} vs {}",
                evals[0].cost[i],
                evals[1].cost[i]
            );
        }
        for (j, (&a, &b)) in evals[0].gradient.iter().zip(&evals[1].gradient).enumerate() {
            assert!(
                (a - b).abs() < 1e-2 * (1.0 + a.abs()),
                "gradient mismatch at {j}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn guarded_clearance_works_for_sdf_held_objects_and_mesh_model() {
    let robot = common::panda().unwrap();
    let q = robot.default_q();
    let hand = robot.ee_pose(q, Hand(0));
    let hand_links: Vec<String> = robot
        .hand_links(Hand(0))
        .into_iter()
        .map(String::from)
        .collect();
    let min_z = robot
        .hand_spheres(Hand(0))
        .iter()
        .map(|s| (hand.position + hand.rotation * s.center).z - s.radius)
        .fold(f32::INFINITY, f32::min);
    // 1. SDF grid obstacle with guarded sliding clearance on CPU and GPU.
    let pad_center = Vec3::new(hand.position.x, hand.position.y, min_z - 0.025 + 0.004);
    let pad_half = Vec3::new(0.06, 0.08, 0.025);
    let verts: Vec<Vec3> = (0..8)
        .map(|i| {
            Vec3::new(
                if i & 1 != 0 { pad_half.x } else { -pad_half.x },
                if i & 2 != 0 { pad_half.y } else { -pad_half.y },
                if i & 4 != 0 { pad_half.z } else { -pad_half.z },
            )
        })
        .collect();
    let grid = batchplan::SdfGrid::from_convex_hull(
        &verts,
        &batchplan::SdfOptions {
            voxel: 0.01,
            padding: 0.04,
        },
    )
    .unwrap();
    let sdf_obs =
        Obstacle::from_grid(grid).placed(batchplan::Pose::new(pad_center, glam::Quat::IDENTITY));
    let sdf_guarded = touched(sdf_obs.clone(), guarded(hand_links.clone(), -0.025));
    let deeper = batchplan::Pose::new(
        pad_center + Vec3::new(0.0, 0.0, 0.035),
        glam::Quat::IDENTITY,
    );
    let sdf_deep = touched(sdf_obs.placed(deeper), guarded(hand_links, -0.012));

    // 2. Held object guarded against a surface via a guarded `Touch::held`.
    let held_ball = Obstacle::sphere(Vec3::ZERO, 0.025);
    let held = batchplan::Held {
        hand: Hand(0),
        object: held_ball,
        parts: vec![],
        grasp: batchplan::Pose::IDENTITY,
        also: vec![],
        touch_links: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        carries: vec![],
        payload: None,
    };
    let held_bottom = hand.position.z - 0.025;
    let table_top = held_bottom + 0.005; // held box grazes 5 mm into the table
    let table = Obstacle::cuboid(
        Vec3::new(hand.position.x, hand.position.y, table_top - 0.02),
        Vec3::new(0.08, 0.08, 0.02),
    );
    let held_touch = Touch {
        clearance: Some(-0.012),
        ..Touch::held(Hand(0))
    };
    let held_world = touched(table, held_touch.clone());
    let plunged = Obstacle::cuboid(
        Vec3::new(hand.position.x, hand.position.y, held_bottom + 0.025 - 0.02),
        Vec3::new(0.08, 0.08, 0.02),
    );
    let held_plunge = touched(plunged, held_touch);

    let q2: Vec<f32> = [q, q].concat();
    let q3: Vec<f32> = [q, q, q].concat();
    let weights = CollisionWeights {
        world: 100.0,
        self_collision: 100.0,
        margin: 0.015,
        self_margin: 0.005,
    };
    let mut sdf_evals = Vec::new();
    for d in common::devices(&robot) {
        let worlds = d.upload(&[sdf_guarded.clone(), sdf_deep.clone()]).unwrap();
        let eval = d
            .evaluate(&worlds, &[WorldId(0), WorldId(1)], &q2, &weights)
            .unwrap();
        assert!(
            eval.world_clearance[0] > 0.0 && eval.cost[0] == 0.0,
            "{}: guarded SDF graze should be free: c={}, cost={}",
            d.name(),
            eval.world_clearance[0],
            eval.cost[0]
        );
        assert!(
            eval.world_clearance[1] < 0.0 && eval.cost[1] > 0.0,
            "{}: guarded SDF plunge should collide: c={}, cost={}",
            d.name(),
            eval.world_clearance[1],
            eval.cost[1]
        );
        sdf_evals.push(eval);

        // Held object guarded check via contacts holding it.
        let hworlds = d
            .upload(&[held_world.clone(), held_plunge.clone()])
            .unwrap();
        let holding = std::slice::from_ref(&held);
        let c = d
            .contacts(
                &hworlds,
                &[WorldId(0), WorldId(1)],
                &q2,
                0.0,
                &[holding, holding],
            )
            .unwrap();
        assert!(
            c[0].is_empty(),
            "{}: the guarded held box's graze should have no contacts: {:?}",
            d.name(),
            c[0]
        );
        assert!(
            !c[1].is_empty(),
            "{}: the guarded held box's plunge must report contact",
            d.name()
        );
    }
    if sdf_evals.len() == 2 {
        for i in 0..2 {
            assert!(
                (sdf_evals[0].world_clearance[i] - sdf_evals[1].world_clearance[i]).abs() < 2e-4,
                "SDF guard parity {i}: {} vs {}",
                sdf_evals[0].world_clearance[i],
                sdf_evals[1].world_clearance[i]
            );
        }
    }

    // 3. MeshModel reports 0.0 (collision) when a link plunges past a negative guard on both
    //    solid primitives and SDF grids, and > 0.0 when clear of the guard.
    let meshes = batchplan::MeshModel::try_new(&robot).unwrap();
    let solid_plunge = touched(
        Obstacle::cuboid(
            Vec3::new(hand.position.x, hand.position.y, min_z + 0.04),
            Vec3::new(0.08, 0.08, 0.04),
        ),
        guarded(robot.hand_links(Hand(0)), -0.012),
    );
    let solid_safe = touched(
        Obstacle::cuboid(
            Vec3::new(hand.position.x, hand.position.y, min_z - 0.03),
            Vec3::new(0.08, 0.08, 0.025),
        ),
        guarded(robot.hand_links(Hand(0)), -0.012),
    );
    let mc = meshes
        .clearance(
            &[solid_plunge, solid_safe, sdf_deep],
            &[WorldId(0), WorldId(1), WorldId(2)],
            &q3,
        )
        .unwrap();
    assert_eq!(mc[0].world, 0.0, "MeshModel solid plunge must read 0.0");
    assert!(mc[1].world > 0.01, "MeshModel solid safe must read > 0");
    assert_eq!(mc[2].world, 0.0, "MeshModel SDF plunge must read 0.0");
}

/// A world with a guarded touch is checked by copies of the world's checks that read each pair's
/// guard (on the CPU `primitive_run_guarded`, `grid_run_guarded` and the lanes' `*_guarded`; on a
/// GPU the kernels built for guarded touches), kept apart so that a world without guards runs
/// checks with nothing of them. The two must agree wherever no guard applies: a guard on the
/// robot's base, which nothing moves and so no check reads, sends a scene of every obstacle kind
/// and a distance grid through the guarded copies without changing collision costs or motion.
#[test]
fn a_guard_no_check_reads_leaves_every_result_as_it_was() {
    let robot = common::panda().unwrap();
    let side = 16;
    let ball: Vec<f32> = (0..side * side * side)
        .map(|i| {
            let at = Vec3::new(
                (i % side) as f32,
                (i / side % side) as f32,
                (i / (side * side)) as f32,
            );
            ((at - 7.5) * 0.02).length() - 0.1
        })
        .collect();
    let grid = Arc::new(SdfGrid::try_new([side as u32; 3], 0.02, Vec3::ZERO, &ball).unwrap());
    let scene = World::new(vec![
        Obstacle::cuboid(Vec3::new(0.4, 0.0, -0.02), Vec3::new(0.7, 0.8, 0.02)),
        Obstacle::sphere(Vec3::new(0.45, 0.25, 0.35), 0.08),
        Obstacle::cylinder(Vec3::new(0.5, -0.25, 0.2), 0.05, 0.2),
        Obstacle::capsule(Vec3::new(0.3, 0.0, 0.65), 0.04, 0.15),
        Obstacle::new(
            Shape::Sdf { grid },
            Pose::new(Vec3::new(0.15, -0.6, 0.1), Quat::from_rotation_z(0.3)),
        ),
    ]);
    let mut guarded_scene = scene.clone();
    guarded_scene[ObstacleId(0)]
        .touch
        .push(guarded(["panda_link0"], 0.02));
    let mut rng = Rng::new(23);
    let items = 4096;
    let q: Vec<f32> = (0..items)
        .flat_map(|_| common::random_q(&robot, &mut rng))
        .collect();
    let weights = CollisionWeights {
        world: 100.0,
        self_collision: 100.0,
        margin: 0.03,
        self_margin: 0.01,
    };
    let start = robot.default_q();
    let hand = robot.ee_pose(start, Hand(0));
    let paths: Vec<ToolPath> = (0..64)
        .map(|_| {
            let d = Vec3::new(rng.normal(), rng.normal(), rng.normal()).normalize();
            let to = Pose::new(hand.position + d * 0.3, hand.rotation);
            ToolPath::new(start, Hand(0), vec![to])
        })
        .collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let item_world = vec![WorldId(0); items];
    for device in common::devices(&robot) {
        let name = device.name();
        let run = |world: &World| {
            let worlds = device.upload(std::slice::from_ref(world)).unwrap();
            let evaluated = device.evaluate(&worlds, &item_world, &q, &weights).unwrap();
            let clear = device.clearance(&worlds, &item_world, &q, &[]).unwrap();
            let o = ToolPathOptions::default();
            let followed = batchplan::follow(&device, &worlds, &paths, &o).unwrap();
            (evaluated, clear, followed)
        };
        let (plain, plain_clear, plain_paths) = run(&scene);
        let (with, with_clear, with_paths) = run(&guarded_scene);
        // The scene reaches every check: configurations in it and clear of it, costs within the
        // margin, the grid among the obstacles met, paths that stop on it and that get through.
        let worlds = device.upload(std::slice::from_ref(&scene)).unwrap();
        let contacts = device.contacts(&worlds, &item_world, &q, 0.0, &[]).unwrap();
        let on_grid = contacts
            .iter()
            .filter(|c| {
                c.iter().any(|c| {
                    matches!(
                        c,
                        Contact::World {
                            against: WorldPart::Obstacle(ObstacleId(4)),
                            ..
                        }
                    )
                })
            })
            .count();
        let hit = plain.world_clearance.iter().filter(|&&c| c < 0.0).count();
        let costly = plain.cost.iter().filter(|&&c| c > 0.0).count();
        let stopped = plain_paths.iter().map(|f| &f.stopped);
        let stopped = stopped
            .filter(|s| matches!(s, Some(ToolPathStop::Collision { .. })))
            .count();
        let through = plain_paths.iter().filter(|f| f.fraction == 1.0).count();
        assert!(
            hit > 200 && items - hit > 200 && costly > hit && on_grid > 20,
            "{name}: {hit} in the scene, {costly} within its margin, {on_grid} on the grid"
        );
        assert!(
            stopped > 4 && through > 4,
            "{name}: {stopped} paths stop on the scene, {through} get through"
        );
        // evaluate reports a lower bound above the cost margin, clearance above zero. On an
        // RTX 4090 the separately compiled kernels round these bounds up to one ULP of the
        // 0.03 m margin apart (1.86 nm). At or below each call's threshold require the same bits.
        let tolerance = weights.margin.next_up() - weights.margin;
        for i in 0..items {
            let world_matches = |a: f32, b: f32, threshold: f32| {
                let above = a > threshold && b > threshold && (a - b).abs() <= tolerance;
                assert!(
                    a.is_finite() && b.is_finite() && (a.to_bits() == b.to_bits() || above),
                    "{name}: world clearance {i} is {a} plain and {b} guarded (threshold {threshold})"
                );
            };
            world_matches(
                plain.world_clearance[i],
                with.world_clearance[i],
                weights.margin,
            );
            world_matches(plain_clear[i].world, with_clear[i].world, 0.0);
            assert_eq!(
                plain_clear[i].self_collision.to_bits(),
                with_clear[i].self_collision.to_bits(),
                "{name}: checked self clearance {i}"
            );
        }
        assert_eq!(bits(&plain.cost), bits(&with.cost), "{name}: costs");
        assert_eq!(
            bits(&plain.gradient),
            bits(&with.gradient),
            "{name}: gradients"
        );
        assert_eq!(
            bits(&plain.self_clearance),
            bits(&with.self_clearance),
            "{name}: self clearances"
        );
        let fractions = |f: &[Followed]| f.iter().map(|f| f.fraction).collect::<Vec<_>>();
        assert_eq!(
            bits(&fractions(&plain_paths)),
            bits(&fractions(&with_paths)),
            "{name}: covered"
        );
        let paths = |f: &[Followed]| f.iter().map(|f| f.path.clone()).collect::<Vec<_>>();
        assert_eq!(
            paths(&plain_paths),
            paths(&with_paths),
            "{name}: followed paths"
        );
    }
}
