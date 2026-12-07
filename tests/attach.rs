//! Attached objects (MoveIt's attach and detach) and devices that switch robots without
//! re-uploading worlds. GPU parts are skipped when no adapter is available unless
//! `BATCHPLAN_REQUIRE_GPU=1`.

#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::rng::Rng;
use batchplan::{
    AttachedObject, CollisionWeights, Device, Hand, IkOptions, IkProblem, Obstacle, PlanOptions,
    PlanProblem, Pose, Robot, Shape, SphereOptions, Trajectory, World, WorldId,
};
use glam::{Mat3, Quat, Vec2, Vec3};

/// A box held between the Panda's open fingers, wide enough to press into them.
fn held_box(touch_links: &[&str]) -> AttachedObject {
    AttachedObject {
        name: "box".into(),
        link: "panda_hand".into(),
        shapes: vec![Obstacle::cuboid(
            Vec3::new(0.0, 0.0, 0.1),
            Vec3::new(0.02, 0.045, 0.03),
        )],
        touch_links: touch_links.iter().map(|s| s.to_string()).collect(),
        spheres: SphereOptions {
            budget: Some(12),
            ..Default::default()
        },
        inertial: None,
    }
}

const FINGERS: [&str; 2] = ["panda_leftfinger", "panda_rightfinger"];

#[test]
fn attached_objects_move_with_their_link_and_skip_touch_links() {
    let robot = common::panda().unwrap();
    let held = robot.attach(&held_box(&FINGERS)).unwrap();
    let mut rng = Rng::new(2);
    for _ in 0..20 {
        let q: Vec<f32> = (0..robot.dof())
            .map(|j| rng.range(robot.lower()[j], robot.upper()[j]))
            .collect();
        let (object, hand) = (
            held.link_pose(&q, "box").unwrap(),
            robot.link_pose(&q, "panda_hand").unwrap(),
        );
        let rotation = (Mat3::from_quat(object.rotation) - Mat3::from_quat(hand.rotation)).abs();
        assert!(
            (object.position - hand.position).length() < 1e-6
                && rotation.to_cols_array().iter().all(|&v| v < 1e-6)
        );
    }
    let cpu = Device::cpu(&robot).unwrap();
    let pose = robot.default_q();
    // An obstacle between the open fingers misses the bare hand but hits the box.
    let hand = robot.link_pose(pose, "panda_hand").unwrap();
    let between = World::new(vec![Obstacle::sphere(
        hand.position + hand.rotation * Vec3::new(0.0, 0.0, 0.1),
        0.01,
    )]);
    let worlds = cpu.upload(&[between]).unwrap();
    let evaluate = |d: &Device| {
        d.evaluate(&worlds, &[WorldId(0)], pose, &CollisionWeights::NONE)
            .unwrap()
    };
    let (bare, holding) = (evaluate(&cpu), evaluate(&cpu.with_robot(&held).unwrap()));
    assert!(
        bare.world_clearance[0] > 0.0 && holding.world_clearance[0] < 0.0,
        "{bare:?} vs {holding:?}"
    );
    // The box presses into the fingers: a collision unless they are touch links.
    assert!(
        holding.self_clearance[0] >= 0.0,
        "touch links still collide: {holding:?}"
    );
    let gripping = robot.attach(&held_box(&[])).unwrap();
    assert!(
        evaluate(&cpu.with_robot(&gripping).unwrap()).self_clearance[0] < 0.0,
        "the box misses the fingers"
    );
    // Collision gradients reach the joints through the box's frame.
    let holder = cpu.with_robot(&held).unwrap();
    let w = CollisionWeights {
        world: 1000.0,
        self_collision: 0.0,
        margin: 0.03,
        self_margin: 0.0,
    };
    let cost = |q: &[f32]| holder.evaluate(&worlds, &[WorldId(0)], q, &w).unwrap();
    let at = cost(pose);
    assert!(at.cost[0] > 1.0, "the box should press into the obstacle");
    let h = 1e-3;
    for j in 0..robot.dof() {
        let (mut up, mut down) = (pose.to_vec(), pose.to_vec());
        up[j] += h;
        down[j] -= h;
        let fd = (cost(&up).cost[0] - cost(&down).cost[0]) / (2.0 * h);
        assert!(
            (fd - at.gradient[j]).abs()
                < 2e-2 * at.gradient.iter().fold(1.0f32, |m, g| m.max(g.abs())),
            "joint {j}: {fd} vs {}",
            at.gradient[j]
        );
    }
    // Detaching gives back the robot as it was.
    let detached = held.detach("box").unwrap();
    assert_eq!(detached.collision_model(), robot.collision_model());
    assert!(detached.link_pose(pose, "box").is_none());
    assert_eq!(
        evaluate(&cpu.with_robot(&detached).unwrap()).self_clearance,
        bare.self_clearance
    );
}

#[test]
fn attaching_leaves_the_calling_thread_out_of_rayon() {
    // Outside a pool, the spheres are fitted on the calling thread; registering it with a rayon
    // pool would leave every parallel loop it starts later running on that one thread.
    let robot = common::panda().unwrap();
    std::thread::spawn(move || {
        robot.attach(&held_box(&FINGERS)).unwrap();
        assert_eq!(
            rayon::current_thread_index(),
            None,
            "attaching made the caller a rayon worker"
        );
    })
    .join()
    .unwrap();
}

#[test]
fn devices_for_an_attached_robot_plan_in_worlds_already_uploaded() {
    let robot = common::panda().unwrap();
    let held = robot.attach(&held_box(&FINGERS)).unwrap();
    let mut rng = Rng::new(5);
    let scene: Vec<World> = (0..8).map(|_| common::tabletop(&mut rng)).collect();
    let goals: Vec<IkProblem> = (0..8)
        .map(|w| IkProblem {
            world: WorldId(w),
            ..IkProblem::new(common::grasp_target(&scene[w], &mut rng))
        })
        .collect();
    let checker = Device::cpu(&held).unwrap();
    let on_checker = checker.upload(&scene).unwrap();
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let holding = d.with_robot(&held).unwrap();
        let ik = batchplan::solve_ik(&holding, &worlds, &goals, &IkOptions::default()).unwrap();
        let problems: Vec<PlanProblem> = (goals.iter().zip(ik.iter()))
            .filter_map(|(goal, solutions)| Some((goal, solutions?)))
            .map(|(goal, solutions)| PlanProblem {
                world: goal.world,
                ..PlanProblem::new(held.default_q(), solutions.best())
            })
            .collect();
        let result =
            batchplan::plan(&holding, &worlds, &problems, &PlanOptions::default()).unwrap();
        let solved: Vec<_> = (problems.iter().zip(result.iter()))
            .filter_map(|(problem, planned)| Some((problem, planned.ok()?)))
            .collect();
        assert!(
            solved.len() >= 6,
            "{}: planned {} of 8",
            d.name(),
            solved.len()
        );
        // Every plan keeps the box clear of the tables, checked independently.
        let n = held.dof();
        let (mut q, mut item_world) = (vec![], vec![]);
        for (problem, planned) in solved {
            let trajectory = Trajectory::try_new(&held, planned.path, 1.0).unwrap();
            let samples = trajectory
                .sample(32.0 / trajectory.knot_interval)
                .unwrap()
                .positions;
            item_world.extend(std::iter::repeat_n(problem.world, samples.len() / n));
            q.extend(samples);
        }
        let e = checker
            .evaluate(&on_checker, &item_world, &q, &CollisionWeights::NONE)
            .unwrap();
        let worst = e
            .world_clearance
            .iter()
            .chain(&e.self_clearance)
            .fold(f32::INFINITY, |m, &v| m.min(v));
        assert!(worst > -2e-3, "{}: a plan penetrates by {worst}", d.name());
        // The derived device sees the box exactly as a device made for the held robot does.
        let mine = holding
            .evaluate(&worlds, &item_world, &q, &CollisionWeights::NONE)
            .unwrap();
        let differs = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
        };
        assert!(
            differs(&mine.world_clearance, &e.world_clearance) < 1e-4,
            "{}",
            d.name()
        );
        assert!(
            differs(&mine.self_clearance, &e.self_clearance) < 1e-4,
            "{}",
            d.name()
        );
    }
}

/// A single shape is fitted in its own frame, so its spheres move with it: a cylinder held upright
/// and tilted in the hand has the same spheres, tilted.
#[test]
fn a_held_shape_has_the_same_spheres_wherever_it_sits_on_its_link() {
    let robot = common::panda().unwrap();
    let upright = Obstacle::cylinder(Vec3::ZERO, 0.03, 0.08);
    let pose = Pose::new(
        Vec3::new(0.0, 0.02, 0.1),
        Quat::from_rotation_x(1.2) * Quat::from_rotation_z(0.3),
    );
    let spheres = |shape: Obstacle| {
        let held = robot
            .attach(&AttachedObject {
                shapes: vec![shape],
                spheres: SphereOptions::default(),
                ..held_box(&FINGERS)
            })
            .unwrap();
        held.collision_model().spheres["box"].clone()
    };
    let (own, turned) = (spheres(upright.clone()), spheres(upright.placed(pose)));
    assert!(own.len() > 1, "{own:?}");
    assert_eq!(own.len(), turned.len());
    for (o, t) in own.iter().zip(&turned) {
        let moved = pose.position + pose.rotation * Vec3::new(o[0], o[1], o[2]);
        assert!(
            moved.distance(Vec3::new(t[0], t[1], t[2])) < 1e-6 && (o[3] - t[3]).abs() < 1e-7,
            "{o:?} moved to {moved}, but the turned shape has {t:?}"
        );
    }
}

/// A round shape held with `options`, alone or with a small ball beside it, and the shape's
/// spheres in its own frame (its axis along z).
fn held_round(
    robot: &Robot,
    shape: fn(Vec3, Quat) -> Obstacle,
    options: SphereOptions,
    with_a_ball: bool,
) -> Vec<[f32; 4]> {
    let rotation = Quat::from_rotation_z(0.4) * Quat::from_rotation_x(0.3);
    let center = Vec3::new(0.0, 0.01, 0.12);
    let mut shapes = vec![shape(center, rotation)];
    if with_a_ball {
        shapes.push(Obstacle::sphere(center + Vec3::X * 0.2, 0.01));
    }
    let held = robot
        .attach(&AttachedObject {
            shapes,
            spheres: options,
            ..held_box(&FINGERS)
        })
        .unwrap();
    let own = |s: &[f32; 4]| {
        let p = rotation.inverse() * (Vec3::new(s[0], s[1], s[2]) - center);
        [p.x, p.y, p.z, s[3]]
    };
    let spheres = &held.collision_model().spheres["box"];
    let its = spheres.len() - usize::from(with_a_ball);
    spheres[..its].iter().map(own).collect()
}

/// Boxes a held object's medial cover takes: the blocks two reBot arms hand over in the
/// training-data examples, a 6 cm cube, a cereal box and a box thinner than either tolerance.
const MEDIAL_BOXES: [(&str, Vec3); 7] = [
    ("block 1", Vec3::new(0.12, 0.0125, 0.025)),
    ("block 2", Vec3::new(0.125, 0.016, 0.028)),
    ("block 3", Vec3::new(0.13, 0.015, 0.027)),
    ("block 4", Vec3::new(0.14, 0.0175, 0.03)),
    ("a 6 cm cube", Vec3::new(0.03, 0.03, 0.03)),
    ("a cereal box", Vec3::new(0.095, 0.035, 0.135)),
    ("a thin box", Vec3::new(0.07, 0.05, 0.0005)),
];

/// A held object's spheres hold all of it and reach no farther past it than the tolerance, or
/// than `max_overhang` where that is the smaller, on the shapes that test that hardest: a bowl and
/// two plates at 5 and 1 mm, held by rings along their medial structure; a slab 2 mm thick, where
/// a sphere crosses its faces steeply; a sheet 0.08 mm thick, too thin for a center inside it to
/// reach its faces; a bar 12 mm square and 60 cm long at a budget of 8; a disc 1 cm thick at
/// 0.4 mm; a mug, a cylinder with a box through its side; a wheel's rim, which a layer of rings
/// covers; a capsule 1.21 m long; the boxes a medial cover takes, at 5 and 1 mm; a box, a cereal
/// box, a plate, a rod, a can and a capsule turned and off the link's origin; and a box, a capsule,
/// a plate, a sheet and a disc of no thickness under a limit on overhang, which no limit lets a
/// box's, a cylinder's or a capsule's spheres leave any of uncovered but one of zero, which holds
/// them inside it. Points of each surface at random, its corners, its edges and rims, and its rims
/// at the middles of 24 sectors each lie inside a sphere, and every sphere's radius and its
/// center's signed distance to the shapes sum to no more than the bound. Where a limit binds, the
/// same shapes' spheres without it reach past it.
#[test]
fn a_held_objects_spheres_hold_all_of_it() {
    use std::f32::consts::TAU;

    let robot = common::panda().unwrap();
    let options = |budget: usize, tolerance: f32| SphereOptions {
        budget: Some(budget),
        tolerance,
        ..Default::default()
    };
    let limited = |budget: usize, limit: f32| SphereOptions {
        budget: Some(budget),
        max_overhang: Some(limit),
        ..Default::default()
    };
    let cylinder = |radius, half_height| Obstacle::cylinder(Vec3::ZERO, radius, half_height);
    let cuboid = |half: Vec3| Obstacle::cuboid(Vec3::ZERO, half);
    // Turned and off the link's origin.
    let (turn, aside) = (
        Quat::from_rotation_z(0.4) * Quat::from_rotation_x(0.3),
        Vec3::new(0.0, 0.01, 0.12),
    );
    let turned_box = Obstacle::new(
        Shape::Cuboid {
            half_extents: Vec3::new(0.02, 0.035, 0.028),
        },
        Pose::new(aside, turn),
    );
    let turned_cylinder = |radius, half_height| {
        Obstacle::new(
            Shape::Cylinder {
                radius,
                half_height,
            },
            Pose::new(aside, turn),
        )
    };
    let turned_capsule = |radius, half_length| {
        Obstacle::new(
            Shape::Capsule {
                radius,
                half_length,
            },
            Pose::new(aside, turn),
        )
    };
    let cereal = Obstacle::new(
        Shape::Cuboid {
            half_extents: Vec3::new(0.095, 0.0325, 0.140),
        },
        Pose::new(
            Vec3::new(0.02, -0.01, 0.09),
            Quat::from_rotation_x(0.7) * Quat::from_rotation_y(1.1) * Quat::from_rotation_z(0.5),
        ),
    );
    let mug = vec![
        cylinder(0.04, 0.05),
        Obstacle::cuboid(Vec3::new(0.045, 0.0, 0.0), Vec3::new(0.02, 0.006, 0.03)),
    ];
    let fit = |shapes: &[Obstacle], spheres: SphereOptions| {
        let held = robot
            .attach(&AttachedObject {
                shapes: shapes.to_vec(),
                spheres,
                ..held_box(&FINGERS)
            })
            .unwrap();
        held.collision_model().spheres["box"].clone()
    };
    let default = SphereOptions::default();
    let cases = [
        (
            "a bowl",
            vec![cylinder(0.05603, 0.02537)],
            options(64, 0.005),
        ),
        (
            "a bowl at 1 mm",
            vec![cylinder(0.05603, 0.02537)],
            options(64, 0.001),
        ),
        (
            "a slab",
            vec![cuboid(Vec3::new(0.1, 0.1, 0.001))],
            options(64, 0.005),
        ),
        (
            "a sheet",
            vec![cuboid(Vec3::new(0.025, 0.025, 4e-5))],
            options(64, 0.005),
        ),
        (
            "a bar",
            vec![cuboid(Vec3::new(0.3, 0.006, 0.006))],
            options(8, 0.005),
        ),
        ("a disc", vec![cylinder(0.03, 0.005)], options(64, 0.0004)),
        ("a mug", mug, options(64, 0.005)),
        ("a plate", vec![cylinder(0.0695, 0.009)], options(64, 0.005)),
        (
            "a plate at 1 mm",
            vec![cylinder(0.0695, 0.009)],
            options(64, 0.001),
        ),
        (
            "goal 5's plate",
            vec![cylinder(0.06860558, 0.009563851)],
            options(64, 0.005),
        ),
        (
            "goal 5's plate at 1 mm",
            vec![cylinder(0.06860558, 0.009563851)],
            options(64, 0.001),
        ),
        (
            "a wheel's rim",
            vec![cylinder(0.1, 0.01)],
            options(64, 0.005),
        ),
        (
            "a capsule 1.21 m long",
            vec![Obstacle::capsule(Vec3::ZERO, 0.005, 0.6)],
            default,
        ),
        (
            "a block",
            vec![cuboid(Vec3::new(0.025, 0.025, 0.035))],
            default,
        ),
        ("a turned box", vec![turned_box.clone()], options(64, 0.008)),
        ("a turned cereal box", vec![cereal], default),
        (
            "a turned plate",
            vec![turned_cylinder(0.0695, 0.009)],
            options(256, 0.005),
        ),
        ("a turned rod", vec![turned_cylinder(0.004, 0.07)], default),
        ("a turned can", vec![turned_cylinder(0.033, 0.06)], default),
        (
            "a turned capsule",
            vec![turned_capsule(0.02, 0.05)],
            default,
        ),
        (
            "a turned box within 3 mm",
            vec![turned_box.clone()],
            limited(512, 0.003),
        ),
        (
            "a turned box within 3 mm of 64",
            vec![turned_box.clone()],
            limited(64, 0.003),
        ),
        (
            "a turned box within nothing",
            vec![turned_box],
            limited(64, 0.0),
        ),
        (
            "a turned capsule within 1 mm",
            vec![turned_capsule(0.02, 0.06)],
            limited(64, 0.001),
        ),
        (
            "a turned capsule within 1 mm of 2",
            vec![turned_capsule(0.02, 0.06)],
            limited(2, 0.001),
        ),
        (
            "a turned capsule within nothing",
            vec![turned_capsule(0.02, 0.06)],
            limited(64, 0.0),
        ),
        (
            "a turned plate within 4 mm",
            vec![turned_cylinder(0.0695, 0.009)],
            limited(512, 0.004),
        ),
        (
            "a sheet of no thickness",
            vec![cuboid(Vec3::new(0.03, 0.03, 0.0))],
            limited(16, 0.002),
        ),
        (
            "a disc of no thickness",
            vec![turned_cylinder(0.05, 0.0)],
            limited(64, 0.002),
        ),
    ]
    .into_iter()
    .chain(MEDIAL_BOXES.into_iter().flat_map(|(name, half)| {
        [0.005, 0.001].map(|tolerance| (name, vec![cuboid(half)], options(64, tolerance)))
    }));
    let mut rng = Rng::new(17);
    let sign = |rng: &mut Rng| if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
    for (name, shapes, spheres) in cases {
        let fitted = fit(&shapes, spheres);
        // Points of each shape's surface outside every other shape, in its own frame first.
        let mut points = vec![];
        for shape in &shapes {
            let mut on = vec![];
            let Pose {
                position: center,
                rotation,
            } = shape.pose;
            #[expect(
                clippy::wildcard_enum_match_arm,
                reason = "`Shape` is non-exhaustive: a match on it outside its crate needs a wildcard"
            )]
            let (center, rotation) = match shape.shape {
                Shape::Cylinder {
                    radius,
                    half_height: h,
                } => {
                    let rim = |a: f32| Vec3::new(radius * a.cos(), radius * a.sin(), 0.0);
                    for _ in 0..20_000 {
                        let a = rng.range(0.0, TAU);
                        let z = sign(&mut rng) * h;
                        on.push(rim(a) + Vec3::Z * rng.range(-h, h));
                        on.push(rim(a) * rng.uniform().sqrt() + Vec3::Z * z);
                        on.push(rim(a) + Vec3::Z * z);
                    }
                    // The middles of the sectors of a mesh of 24 sides, where it lies deepest.
                    for k in 0..24 {
                        let a = TAU * (k as f32 + 0.5) / 24.0;
                        for step in 0..=40 {
                            on.push(rim(a) + Vec3::Z * h * (step as f32 / 20.0 - 1.0));
                        }
                    }
                    (center, rotation)
                }
                Shape::Capsule {
                    radius,
                    half_length: h,
                } => {
                    for _ in 0..20_000 {
                        let a = rng.range(0.0, TAU);
                        let side = Vec3::new(radius * a.cos(), radius * a.sin(), rng.range(-h, h));
                        let dir = Vec3::new(rng.normal(), rng.normal(), rng.normal()).normalize();
                        let end = Vec3::Z * h * dir.z.signum();
                        on.extend([side, end + dir * radius]);
                    }
                    // Its tips, and its rims where the side meets the ends, at the sectors' middles.
                    on.extend([Vec3::Z * (h + radius), -Vec3::Z * (h + radius)]);
                    for k in 0..24 {
                        let a = TAU * (k as f32 + 0.5) / 24.0;
                        let rim = Vec3::new(radius * a.cos(), radius * a.sin(), 0.0);
                        on.extend([rim + Vec3::Z * h, rim - Vec3::Z * h]);
                    }
                    (center, rotation)
                }
                Shape::Cuboid { half_extents: half } => {
                    for corner in 0..8 {
                        let sign = |bit: i32| if corner & bit == 0 { -1.0 } else { 1.0 };
                        on.push(half * Vec3::new(sign(1), sign(2), sign(4)));
                    }
                    // Along each of its 12 edges.
                    for axis in 0..3 {
                        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                        for (su, sv) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                            for step in 0..=200 {
                                let mut p = Vec3::ZERO;
                                p[axis] = (2.0 * step as f32 / 200.0 - 1.0) * half[axis];
                                p[u] = su * half[u];
                                p[v] = sv * half[v];
                                on.push(p);
                            }
                        }
                    }
                    for _ in 0..30_000 {
                        let mut p = Vec3::new(
                            rng.range(-half.x, half.x),
                            rng.range(-half.y, half.y),
                            rng.range(-half.z, half.z),
                        );
                        let axis = (rng.uniform() * 3.0) as usize % 3;
                        p[axis] = sign(&mut rng) * half[axis];
                        on.push(p);
                        let other = (axis + 1 + (rng.uniform() * 2.0) as usize % 2) % 3;
                        p[other] = sign(&mut rng) * half[other];
                        on.push(p);
                    }
                    (center, rotation)
                }
                _ => unreachable!("a cylinder, a capsule or a box"),
            };
            let others: Vec<&Obstacle> = shapes.iter().filter(|o| *o != shape).collect();
            let outside_others = |p: &Vec3| others.iter().all(|o| o.distance(*p).value >= 0.0);
            let placed = on.into_iter().map(|p| center + rotation * p);
            points.extend(placed.filter(outside_others));
        }
        // How far the farthest point lies outside every sphere.
        let outside = |p: &Vec3| {
            let to = |s: &[f32; 4]| p.distance(Vec3::new(s[0], s[1], s[2])) - s[3];
            fitted.iter().map(to).fold(f32::INFINITY, f32::min)
        };
        let gap = points.iter().map(outside).fold(0.0, f32::max);
        // How far past the shapes the farthest sphere reaches: no more than past the one its
        // center lies deepest in.
        let reach = |fitted: &[[f32; 4]]| {
            let past = |s: &[f32; 4]| {
                let c = Vec3::new(s[0], s[1], s[2]);
                let depth = shapes.iter().map(|o| o.distance(c).value);
                s[3] + depth.fold(f32::INFINITY, f32::min)
            };
            fitted.iter().map(past).fold(f32::NEG_INFINITY, f32::max)
        };
        let bound = spheres
            .max_overhang
            .map_or(spheres.tolerance, |limit| limit.min(spheres.tolerance));
        // A limit of zero holds the spheres inside, which leaves surface outside them.
        let whole = spheres.max_overhang != Some(0.0);
        let reached = reach(&fitted);
        assert!(
            (!whole || gap <= 1e-6) && reached <= bound + 1e-6,
            "{name}: {} spheres leave {gap} m of it outside and reach {reached} m past it",
            fitted.len()
        );
        if let Some(limit) = spheres.max_overhang.filter(|&limit| limit > 0.0) {
            let free = fit(
                &shapes,
                SphereOptions {
                    max_overhang: None,
                    ..spheres
                },
            );
            assert!(reach(&free) > limit + 5e-4, "{name}: the limit binds");
        }
    }
}

/// A held shape's rotation a thousandth off a unit quaternion, which is accepted, turns it as the
/// unit one does: a long board and a long rod, each fitted in its own frame, keep their spheres
/// where they were. Together, and the board with a ball, they are fitted as they are placed, where
/// the rounding of a rotation can tip which spheres the fit picks: their spheres reach no farther
/// past the shapes as the unit rotation places them than the tolerance.
#[test]
fn a_held_shape_turned_by_a_rotation_not_quite_unit_is_not_stretched() {
    let robot = common::panda().unwrap();
    let turn = Quat::from_rotation_y(1.6) * Quat::from_rotation_x(0.4);
    let shapes = |rotation: Quat| {
        let board = Obstacle::new(
            Shape::Cuboid {
                half_extents: Vec3::new(0.6, 0.03, 0.01),
            },
            Pose::new(Vec3::new(0.0, 0.0, 0.1), rotation),
        );
        let rod = Obstacle::new(
            Shape::Cylinder {
                radius: 0.02,
                half_height: 0.6,
            },
            Pose::new(Vec3::new(0.0, 0.05, 0.1), rotation),
        );
        let ball = Obstacle::sphere(Vec3::new(0.0, 0.0, 0.2), 0.03);
        [
            vec![board.clone()],
            vec![rod.clone()],
            vec![board.clone(), rod],
            vec![board, ball],
        ]
    };
    let spheres = |shapes: Vec<Obstacle>| {
        let held = robot
            .attach(&AttachedObject {
                shapes,
                spheres: SphereOptions::default(),
                ..held_box(&FINGERS)
            })
            .unwrap();
        held.collision_model().spheres["box"].clone()
    };
    // How far the farthest of `spheres` reaches past the board and the rod or the ball, as
    // `turn` places them.
    let past = |spheres: &[[f32; 4]], ball: bool| {
        let reach = |s: &[f32; 4]| {
            let c = Vec3::new(s[0], s[1], s[2]);
            let local = |center: Vec3| turn.inverse() * (c - center);
            let q = local(Vec3::new(0.0, 0.0, 0.1)).abs() - Vec3::new(0.6, 0.03, 0.01);
            let board = q.max(Vec3::ZERO).length() + q.max_element().min(0.0);
            let other = if ball {
                c.distance(Vec3::new(0.0, 0.0, 0.2)) - 0.03
            } else {
                let p = local(Vec3::new(0.0, 0.05, 0.1));
                let d = Vec2::new(p.truncate().length() - 0.02, p.z.abs() - 0.6);
                d.max(Vec2::ZERO).length() + d.max_element().min(0.0)
            };
            s[3] + board.min(other)
        };
        spheres.iter().map(reach).fold(f32::NEG_INFINITY, f32::max)
    };
    let tolerance = SphereOptions::default().tolerance;
    for norm in [0.9991f32, 1.0009] {
        let sets = shapes(turn).into_iter().zip(shapes(turn * norm));
        for (k, (unit, scaled)) in sets.enumerate() {
            let (unit, scaled) = (spheres(unit), spheres(scaled));
            let reach = unit
                .iter()
                .map(|s| Vec3::new(s[0], s[1], s[2] - 0.1).length())
                .fold(0.0, f32::max);
            assert!(reach > 0.5, "the spheres reach {reach} from the hand");
            if k >= 2 {
                let ball = k == 3;
                let (unit, scaled) = (past(&unit, ball), past(&scaled, ball));
                assert!(
                    unit <= tolerance + 1e-5 && scaled <= tolerance + 1e-5,
                    "norm {norm}: {scaled} m past them, against {unit} m"
                );
                continue;
            }
            assert_eq!(unit.len(), scaled.len());
            for (u, s) in unit.iter().zip(&scaled) {
                let apart = u.iter().zip(s).map(|(a, b)| (a - b).abs());
                assert!(
                    apart.fold(0.0, f32::max) < 2e-5,
                    "norm {norm}: {u:?} became {s:?}"
                );
            }
        }
    }
}

/// What a hand holds is among its spheres (`Robot::hand_spheres`): a ball fixed to the hand adds
/// its spheres to the hand's, each placed by the hand's pose where the robot holding it has it.
#[test]
fn a_hands_spheres_take_in_what_it_holds() {
    let robot = common::panda().unwrap();
    let ball = AttachedObject {
        name: "ball".into(),
        link: "panda_hand".into(),
        shapes: vec![Obstacle::sphere(Vec3::new(0.0, 0.03, 0.12), 0.02)],
        touch_links: FINGERS.iter().map(|s| s.to_string()).collect(),
        spheres: SphereOptions::default(),
        inertial: None,
    };
    let holding = robot.attach(&ball).unwrap();
    let q = holding.default_q();
    // Attached objects are links after every one of the robot's, so their spheres come last.
    let everywhere = holding.spheres(q);
    let held = &everywhere[robot.spheres(q).len()..];
    assert!(!held.is_empty(), "the ball has spheres");
    let hand = holding.hand_spheres(Hand(0));
    assert_eq!(hand.len(), robot.hand_spheres(Hand(0)).len() + held.len());
    let frame = holding.ee_pose(q, Hand(0));
    for &[x, y, z, radius] in held {
        let at = |sphere: &batchplan::HandSphere| {
            let center = frame.position + frame.rotation * sphere.center;
            center.distance(Vec3::new(x, y, z)) < 1e-5 && (sphere.radius - radius).abs() < 1e-6
        };
        assert!(
            hand.iter().any(at),
            "the ball's sphere at {x}, {y}, {z} is no hand sphere"
        );
    }
}

/// Checks dense deterministic samples of a solid cuboid (corners, edges, faces, and interior)
/// for strict `f32` enclosure (gap 0) and per-sphere exact overhang via `Obstacle::distance`.
fn check_box_cover_samples(
    name: &str,
    shape: &Obstacle,
    half: Vec3,
    pose: Pose,
    spheres: &[[f32; 4]],
    reach_limit: f32,
    rng: &mut Rng,
) {
    assert!(!spheres.is_empty(), "{name}: empty sphere cover");
    let to_world = |local: Vec3| pose.position + pose.rotation * local;
    let mut points = Vec::new();

    // All 8 corners.
    for corner in 0..8 {
        let sign = |bit: i32| if corner & bit == 0 { -1.0 } else { 1.0 };
        points.push(to_world(half * Vec3::new(sign(1), sign(2), sign(4))));
    }
    // Dense uniform samples along all 12 edges.
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for su in [-1.0, 1.0] {
            for sv in [-1.0, 1.0] {
                for step in 0..=200 {
                    let t = 2.0 * step as f32 / 200.0 - 1.0;
                    let mut p = Vec3::ZERO;
                    p[axis] = t * half[axis];
                    p[u] = su * half[u];
                    p[v] = sv * half[v];
                    points.push(to_world(p));
                }
            }
        }
    }
    // Face centers and box center (catching any missing mid-plane sheet).
    points.push(to_world(Vec3::ZERO));
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            let mut p = Vec3::ZERO;
            p[axis] = sign * half[axis];
            points.push(to_world(p));
        }
    }
    // Fresh deterministic samples across faces, edges, and solid interior.
    for _ in 0..40_000 {
        let mut p = Vec3::new(
            rng.range(-half.x, half.x),
            rng.range(-half.y, half.y),
            rng.range(-half.z, half.z),
        );
        points.push(to_world(p));
        let axis = (rng.uniform() * 3.0) as usize % 3;
        p[axis] = if rng.uniform() < 0.5 {
            -half[axis]
        } else {
            half[axis]
        };
        points.push(to_world(p));
        let other = (axis + 1 + (rng.uniform() * 2.0) as usize % 2) % 3;
        p[other] = if rng.uniform() < 0.5 {
            -half[other]
        } else {
            half[other]
        };
        points.push(to_world(p));
    }

    let outside = |p: &Vec3| {
        spheres
            .iter()
            .map(|s| p.distance(Vec3::new(s[0], s[1], s[2])) - s[3])
            .fold(f32::INFINITY, f32::min)
    };
    let gap = points.iter().map(outside).fold(0.0f32, f32::max);
    let reach = spheres
        .iter()
        .map(|s| s[3] + shape.distance(Vec3::new(s[0], s[1], s[2])).value)
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        gap <= 0.0,
        "{name} ({} spheres): leaves {gap:e} m outside every sphere",
        spheres.len()
    );
    assert!(
        reach <= reach_limit,
        "{name} ({} spheres): reaches {reach} m past box (limit {reach_limit})",
        spheres.len()
    );
}

/// Sweeps thin-box, hybrid-slab, slender-rod, cube, and general regime boundaries (`c / tau`
/// across `[0, 5]`) through `Robot::attach` to verify strict enclosure and overhang everywhere.
#[test]
fn held_cuboids_cover_every_thickness_regime_and_boundary() {
    let robot = common::panda().unwrap();
    let tolerance = 0.005f32;
    let ratios = [
        0.0f32, 0.01, 0.2, 0.5, 0.9, 1.0, 1.2, 1.35, 1.366, 1.37, 1.5, 1.8, 2.1, 2.22, 2.23, 2.5,
        3.0, 4.0, 5.0,
    ];
    let mut rng = Rng::new(31);
    for &ratio in &ratios {
        let c = ratio * tolerance;
        let shapes = [
            ("wide", Vec3::new(0.09, 0.06, c)),
            ("narrow", Vec3::new(0.11, (c + 0.004).max(0.014), c)),
            ("cube-like", Vec3::new(c.max(0.01), c.max(0.01), c)),
        ];
        for (kind, half) in shapes {
            let shape = Obstacle::cuboid(Vec3::ZERO, half);
            let held = robot
                .attach(&AttachedObject {
                    shapes: vec![shape.clone()],
                    spheres: SphereOptions {
                        budget: Some(1),
                        tolerance,
                        ..Default::default()
                    },
                    ..held_box(&FINGERS)
                })
                .unwrap();
            let spheres = &held.collision_model().spheres["box"];
            let label = format!("{kind} c/tau={ratio} ({half:?})");
            check_box_cover_samples(
                &label,
                &shape,
                half,
                Pose::IDENTITY,
                spheres,
                tolerance,
                &mut rng,
            );
        }
    }
}

/// Points about 1 mm apart over the surface of a capsule, a box or a cylinder about z at the origin:
/// rings along a side, a disc's rows and columns, a hemisphere's rings, a face's rows and columns.
fn surface_points(shape: &Obstacle) -> Vec<Vec3> {
    use std::f32::consts::{FRAC_PI_2, TAU};
    let step = 0.001;
    let parts = |length: f32| (length / step).ceil().max(1.0) as usize;
    let mut points = vec![];
    let mut ring = |r: f32, z: f32| {
        let around = parts(TAU * r);
        let at = |i: usize| TAU * i as f32 / around as f32;
        points.extend((0..around).map(|i| Vec3::new(r * at(i).cos(), r * at(i).sin(), z)));
    };
    let mut side = |r: f32, half: f32| {
        let up = parts(2.0 * half);
        for k in 0..=up {
            ring(r, -half + 2.0 * half * k as f32 / up as f32);
        }
    };
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "`Shape` is non-exhaustive: a match on it outside its crate needs a wildcard"
    )]
    match shape.shape {
        Shape::Capsule {
            radius,
            half_length,
        } => {
            side(radius, half_length);
            let rings = parts(FRAC_PI_2 * radius);
            for k in 1..=rings {
                let polar = FRAC_PI_2 * k as f32 / rings as f32;
                for end in [-1.0, 1.0] {
                    ring(
                        radius * polar.cos(),
                        end * (half_length + radius * polar.sin()),
                    );
                }
            }
        }
        Shape::Cylinder {
            radius,
            half_height,
        } => {
            side(radius, half_height);
            let n = parts(radius) as i32;
            for i in -n..=n {
                for j in -n..=n {
                    let (x, y) = (i as f32 * step, j as f32 * step);
                    if x.hypot(y) <= radius {
                        points.extend([-1.0, 1.0].map(|end| Vec3::new(x, y, end * half_height)));
                    }
                }
            }
        }
        Shape::Cuboid { half_extents } => {
            for (a, b, c) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
                let (na, nb) = (parts(2.0 * half_extents[a]), parts(2.0 * half_extents[b]));
                for i in 0..=na {
                    for j in 0..=nb {
                        for end in [-1.0, 1.0] {
                            let mut p = Vec3::ZERO;
                            p[a] = half_extents[a] * (2.0 * i as f32 / na as f32 - 1.0);
                            p[b] = half_extents[b] * (2.0 * j as f32 / nb as f32 - 1.0);
                            p[c] = end * half_extents[c];
                            points.push(p);
                        }
                    }
                }
            }
        }
        _ => unreachable!("a capsule, a cylinder or a box"),
    }
    points
}

/// Under a limit of zero, which no tiles' spheres keep, a held capsule, box and cylinder are fitted
/// inside them, and leave no more of their surface outside than the fit within the budget did
/// before (`b6ffaaa`): of points about 1 mm apart over it, at least as many within 1 mm of a
/// sphere, and none farther outside than its farthest. Those are this test's on `b6ffaaa`: 35
/// spheres in the capsule, 26.05% within 1 mm, 5.12 mm at most; 64 in the box, 29.65%, 7.45 mm; 64
/// in the bowl, 15.42%, 9.76 mm.
#[test]
fn held_shapes_at_a_limit_of_zero_leave_no_more_outside_than_before() {
    let robot = common::panda().unwrap();
    let capsule: fn(Vec3, Quat) -> Obstacle = |center, rotation| {
        Obstacle::new(
            Shape::Capsule {
                radius: 0.02,
                half_length: 0.05,
            },
            Pose::new(center, rotation),
        )
    };
    let boxed: fn(Vec3, Quat) -> Obstacle = |center, rotation| {
        Obstacle::new(
            Shape::Cuboid {
                half_extents: Vec3::new(0.02, 0.035, 0.028),
            },
            Pose::new(center, rotation),
        )
    };
    let bowl: fn(Vec3, Quat) -> Obstacle = |center, rotation| {
        Obstacle::new(
            Shape::Cylinder {
                radius: 0.05603,
                half_height: 0.02537,
            },
            Pose::new(center, rotation),
        )
    };
    let inside = SphereOptions {
        max_overhang: Some(0.0),
        ..Default::default()
    };
    let cases = [
        ("capsule", capsule, (0.2605, 0.00513)),
        ("box", boxed, (0.2965, 0.00745)),
        ("bowl", bowl, (0.1542, 0.00976)),
    ];
    for (name, shape, (share, farthest)) in cases {
        let spheres = held_round(&robot, shape, inside, /* with_a_ball */ false);
        let points = surface_points(&shape(Vec3::ZERO, Quat::IDENTITY));
        let outside = |p: &Vec3| {
            let to = |s: &[f32; 4]| p.distance(Vec3::new(s[0], s[1], s[2])) - s[3];
            spheres.iter().map(to).fold(f32::INFINITY, f32::min)
        };
        let gaps: Vec<f32> = points.iter().map(outside).collect();
        let near = gaps.iter().filter(|&&gap| gap <= 0.001).count() as f32 / gaps.len() as f32;
        let most = gaps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            near >= share && most <= farthest,
            "{name}: {near} within 1 mm (before, {share}), {most} m outside at most \
             (before, {farthest})"
        );
    }
}
