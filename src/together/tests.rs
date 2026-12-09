use super::fit::{self, Together};
use crate::{Contact, Device, Hand, Robot, World, WorldId, common};

fn crossing(count: usize) -> (Robot, Together) {
    let bases = [(-0.5, 0.0), (0.0, -0.5), (-0.5, 1.0)];
    let names = (0..count).map(|i| format!("cart{i}")).collect();
    let robot = common::planar_carts(&bases[..count], names).unwrap();
    let paths = (0..count)
        .map(|i| {
            let j = robot.hand_joints(Hand(i))[usize::from(i == 1)];
            let mut q = robot.default_q().repeat(7);
            for (k, v) in [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0].into_iter().enumerate() {
                q[k * robot.dof() + j] = v;
            }
            q
        })
        .collect();
    (robot, Together::new(paths))
}

fn verify(device: &Device, problem: &Together) -> fit::Coordinated {
    let worlds = device.upload(&[World::default()]).unwrap();
    let robot = device.robot();
    let n = robot.dof();
    let mut midpoint = robot.default_q().to_vec();
    for (j, value) in midpoint.iter_mut().enumerate() {
        *value = problem.paths.iter().map(|p| p[0].path[3 * n + j]).sum();
    }
    let contacts = device
        .contacts(&worlds, &[WorldId(0)], &midpoint, 0.0, &[])
        .unwrap();
    assert!(
        !contacts[0].is_empty(),
        "the simultaneous joint-wise merge intersects"
    );
    let out = fit::together(device, &worlds, std::slice::from_ref(problem))
        .unwrap()
        .remove(0)
        .unwrap();
    out.trajectory.check(robot, None).unwrap();
    let samples = out.trajectory.sample(400.0).unwrap();
    let gaps = device
        .clearance(
            &worlds,
            &vec![WorldId(0); samples.len()],
            &samples.positions,
            &[],
        )
        .unwrap();
    assert!(
        gaps.iter()
            .all(|g| g.world >= 0.0 && g.self_collision >= 0.0),
        "the actual coordinated curve clears the crossing"
    );
    for (i, route) in problem.paths.iter().enumerate() {
        let end = out.trajectory.end();
        for j in robot.hand_joints(Hand(i)) {
            assert!(
                (end[j] - route[0].path[6 * n + j]).abs() < 1e-5,
                "every cart must finish its route"
            );
        }
    }
    out
}

#[test]
fn crossing_paths_wait() {
    let (robot, problem) = crossing(2);
    let result = verify(&Device::cpu(&robot).unwrap(), &problem);
    assert!(
        result.starts[1][0] > result.starts[0][0],
        "the second cart yields at the crossing"
    );
}

#[test]
fn a_third_cart_can_move_while_the_second_waits() {
    let (robot, problem) = crossing(3);
    let result = verify(&Device::cpu(&robot).unwrap(), &problem);
    assert_eq!(
        result.starts[0], result.starts[2],
        "the third cart can leave with the first"
    );
}

#[test]
fn intersecting_final_poses_name_the_parts() {
    let (robot, mut problem) = crossing(2);
    for step in problem.paths.iter_mut().flatten() {
        for v in &mut step.path {
            *v *= 0.5;
        }
    }
    let d = Device::cpu(&robot).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let conflict = fit::together(&d, &w, &[problem])
        .unwrap()
        .remove(0)
        .unwrap_err();
    let fit::Rejected::Collision(conflict) = conflict else {
        panic!("expected a contact")
    };
    assert!(
        conflict
            .contacts
            .iter()
            .any(|c| matches!(c, Contact::SelfCollision { .. })
                && c.to_string().contains("cart0")
                && c.to_string().contains("cart1")),
        "the two final cart poses coincide"
    );
    assert_eq!(
        conflict.at,
        vec![1.0, 1.0],
        "the shared endpoint cannot be retimed away"
    );
}

#[test]
fn coordination_is_independent_of_the_batch_and_device() {
    let (robot, problem) = crossing(3);
    let d = Device::cpu(&robot).unwrap();
    let mut reversed = problem.clone();
    reversed.paths.reverse();
    let w = d.upload(&[World::default()]).unwrap();
    let alone = verify(&d, &problem);
    let batch = fit::together(&d, &w, &[reversed, problem.clone()]).unwrap();
    assert_eq!(
        batch[1].as_ref().unwrap(),
        &alone,
        "another priority order cannot change this answer"
    );
    for gpu in common::devices(&robot).into_iter().skip(1) {
        let actual = verify(&gpu, &problem);
        assert_eq!(
            actual, alone,
            "both devices resolve this well-separated crossing alike"
        );
    }
}

fn carts(bases: &[(f32, f32)], radius: f32) -> Robot {
    let names = (0..bases.len()).map(|i| format!("cart{i}")).collect();
    common::carts_with_radius(bases, names, radius).unwrap()
}

fn cart_path(robot: &Robot, arm: usize, points: &[[f32; 2]]) -> Vec<f32> {
    let joints = robot.hand_joints(Hand(arm));
    let mut path = Vec::new();
    let ends = std::iter::repeat_n(&points[0], 2)
        .chain(points)
        .chain(std::iter::repeat_n(points.last().unwrap(), 2));
    for q in ends {
        let mut row = robot.default_q().to_vec();
        for (&j, &v) in joints.iter().zip(q) {
            row[j] = v;
        }
        path.extend(row);
    }
    path
}

fn schedule(
    device: &Device,
    world: World,
    p: &Together,
) -> Result<fit::Coordinated, fit::Rejected> {
    let w = device.upload(&[world]).unwrap();
    fit::together(device, &w, std::slice::from_ref(p))
        .unwrap()
        .remove(0)
}

fn between(robot: &Robot, p: &Together, arm: usize) -> glam::Vec3 {
    let d = Device::cpu(robot).unwrap();
    let path = schedule(&d, World::default(), p).unwrap().trajectory;
    let mut q = crate::JointState::new(robot.dof());
    let span = (path.control_points.len() / robot.dof() - 3) / 2;
    path.at((span as f32 + 0.25) * path.knot_interval, &mut q);
    robot.ee_pose(&q.position, Hand(arm)).position
}

#[test]
fn thin_obstacle_between_samples_blocks_the_sweep() {
    let r = carts(&[(0., 0.)], 0.00001);
    let p = Together::new(vec![cart_path(&r, 0, &[[0., 0.], [0.5, 0.], [1., 0.]])]);
    let at = between(&r, &p, 0);
    let w = World::new(vec![crate::Obstacle::sphere(at, 0.00001)]);
    for d in common::devices(&r) {
        let c =
            schedule(&d, w.clone(), &p).expect_err("continuous travel crosses the small sphere");
        let fit::Rejected::Collision(c) = c else {
            panic!("expected a contact")
        };
        assert!(
            c.contacts.iter().any(|hit| hit.distance() < 0.),
            "the crossing has a penetrating witness"
        );
    }
}

#[test]
fn touching_box_face_has_one_decision_on_both_devices() {
    let r = carts(&[(0., 0.)], 0.);
    let p = Together::new(vec![cart_path(&r, 0, &[[0., 0.]; 3])]);
    let w = World::new(vec![crate::Obstacle::cuboid(
        glam::Vec3::X,
        glam::Vec3::ONE,
    )]);
    for d in common::devices(&r) {
        assert!(
            schedule(&d, w.clone(), &p).is_ok(),
            "a point on the face has zero penetration"
        );
    }
}

#[test]
fn exact_start_is_tested_before_the_first_blend() {
    let r = carts(&[(0., 0.)], 0.);
    let p = Together::new(vec![cart_path(&r, 0, &[[1.2, 0.], [1.25, 0.], [1.3, 0.]])]);
    let w = World::new(vec![crate::Obstacle::cuboid(
        glam::Vec3::X * 1.2,
        glam::Vec3::new(4e-8, 0.1, 0.1),
    )]);
    let d = Device::cpu(&r).unwrap();
    let c = schedule(&d, w, &p).expect_err("the exact actuator start lies inside the wall");
    let fit::Rejected::Collision(c) = c else {
        panic!("expected a contact")
    };
    assert_eq!(c.at, [0.], "the immovable start is the witness");
}

#[test]
fn a_curved_route_sweeps_the_attached_object() {
    let r = carts(&[(0., 0.)], 0.00001);
    let mut p = Together::new(vec![cart_path(
        &r,
        0,
        &[[0., 0.], [0.2, 0.4], [0.7, 0.1], [1., 0.]],
    )]);
    let at = between(&r, &p, 0);
    let offset = glam::Vec3::Z * 0.3;
    let obstacle = crate::Obstacle::sphere(at + offset, 0.00002);
    let d = Device::cpu(&r).unwrap();
    let w = World::new(vec![obstacle]);
    assert!(
        schedule(&d, w.clone(), &p).is_ok(),
        "the tool itself passes below the obstacle"
    );
    p.holding
        .push(cargo_at(crate::Obstacle::sphere(offset, 0.00002)));
    let c = schedule(&d, w, &p).expect_err("the carried sphere crosses the obstacle");
    let fit::Rejected::Collision(c) = c else {
        panic!("expected a contact")
    };
    assert!(
        c.contacts.iter().any(|c| matches!(
            c,
            Contact::World {
                part: crate::RobotPart::Held(Hand(0)),
                ..
            }
        )),
        "the moving attachment is the witness"
    );
}

fn cargo_at(object: crate::Obstacle) -> crate::Held {
    crate::Held {
        hand: Hand(0),
        object,
        parts: vec![],
        grasp: crate::Pose::IDENTITY,
        also: vec![],
        touch_links: vec![],
        locked: Default::default(),
        spheres: Default::default(),
        carries: vec![],
        payload: None,
    }
}

#[test]
fn partners_keep_their_grasps_while_an_independent_cart_yields() {
    let r = carts(&[(-0.5, 0.), (-0.5, 0.4), (0., -0.5)], 0.04);
    let x = [[0., 0.], [0.5, 0.], [1., 0.]];
    let y = [[0., 0.], [0., 0.5], [0., 1.]];
    let mut good = Together::new(vec![
        cart_path(&r, 0, &x),
        cart_path(&r, 1, &x),
        cart_path(&r, 2, &y),
    ]);
    let mut bar = cargo_at(crate::Obstacle::cuboid(
        glam::Vec3::Y * 0.2,
        glam::Vec3::new(0.01, 0.19, 0.01),
    ));
    bar.also.push(crate::Grip {
        hand: Hand(1),
        grasp: crate::Pose::new(glam::Vec3::Y * 0.4, glam::Quat::IDENTITY),
    });
    good.holding.push(bar);
    let mut bad = good.clone();
    bad.paths[1][0].path = cart_path(&r, 1, &[[0., 0.]; 3]);
    let d = Device::cpu(&r).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let answers = fit::together(&d, &w, &[bad, good])
        .expect("one broken grasp must not discard a neighbour's plan");
    assert!(
        answers[0].is_err(),
        "the bar cannot finish with the hands separated"
    );
    let out = answers[1]
        .as_ref()
        .expect("the coupled holders can cross together");
    assert_eq!(out.starts[0], out.starts[1], "holders depart together");
    assert!(out.starts[2][0] > 0., "the independent cart must yield");
}

#[test]
fn a_departure_before_the_first_midpoint_clears_two_crossings() {
    let r = carts(&[(0., -0.2), (-0.2, 0.)], 0.015);
    let mut a = vec![];
    let mut b = vec![];
    for k in 0..=100 {
        let u = k as f32 * 0.01;
        a.push([(u - 0.39).clamp(0., 0.55), u.min(0.4) - (u - 0.80).max(0.)]);
        b.push([u, if k == 50 { 0.0001 } else { 0. }]);
    }
    let mut p = Together::new(vec![cart_path(&r, 0, &a), cart_path(&r, 1, &b)]);
    let d = Device::cpu(&r).unwrap();
    let first = schedule(
        &d,
        World::default(),
        &Together::new(vec![p.paths[0][0].path.clone()]),
    )
    .unwrap();
    let duration = first.trajectory.duration();
    p.paths[1][0].dwell = duration * 0.10;
    assert!(
        schedule(&d, World::default(), &p).is_ok(),
        "a tenth-duration delay clears both crossings"
    );
    p.paths[1][0].dwell = 0.;
    let out = schedule(&d, World::default(), &p)
        .expect("search the departures between zero and half a route");
    assert!(
        out.starts[1][0] > 0. && out.starts[1][0] < duration / 2.,
        "the feasible window ends before the halfway retry"
    );
}

#[test]
fn another_arm_cannot_pass_through_a_dwelling_tool() {
    let line = [[0., 0.], [0.5, 0.], [1., 0.]];
    let r = carts(&[(0., 0.)], 0.00001);
    let crossing = between(&r, &Together::new(vec![cart_path(&r, 0, &line)]), 0).x;
    let r = carts(&[(crossing, 0.), (0., 0.)], 0.00001);
    let mut p = Together::new(vec![
        cart_path(&r, 0, &[[0., 0.], [0., 0.5], [0., 1.]]),
        cart_path(&r, 1, &line),
    ]);
    p.paths[0][0].dwell = 3.;
    let d = Device::cpu(&r).unwrap();
    let out = schedule(&d, World::default(), &p).unwrap();
    assert!(
        out.starts[1][0] > 0.,
        "the first arrival at the crossing would hit the dwelling tool"
    );
}

#[test]
fn a_shared_carry_preserves_the_synchronized_solution_bit_for_bit() {
    use glam::{Quat, Vec3};

    use crate::{Goal, Grip, PlanOptions, PlanProblem, Pose, Timing, Trajectory};
    let r = common::two_pandas().unwrap();
    let d = Device::cpu(&r).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let q = r.default_q();
    let left = r.ee_pose(q, Hand(0));
    let right = r.ee_pose(q, Hand(1));
    let center = Pose::new(left.position.midpoint(right.position), Quat::IDENTITY);
    let along = right.position - left.position;
    let bar = crate::Obstacle::cuboid(Vec3::ZERO, Vec3::new(along.length() * 0.4, 0.005, 0.005))
        .placed(Pose::new(
            Vec3::ZERO,
            Quat::from_rotation_arc(Vec3::X, along.normalize()),
        ));
    let mut load = cargo_at(bar);
    load.grasp = center.inverse().mul_pose(left);
    load.also.push(Grip {
        hand: Hand(1),
        grasp: center.inverse().mul_pose(right),
    });
    let lift = |p: Pose| Some(Pose::new(p.position + 0.006 * Vec3::Z, p.rotation));
    let problem = PlanProblem {
        holding: vec![load],
        ..PlanProblem::new(q, Goal::Poses(vec![lift(left), lift(right)]))
    };
    let opts = PlanOptions::default();
    let expect =
        crate::trajopt::plan_with(&d, &w, std::slice::from_ref(&problem), &opts.settings())
            .unwrap();
    let actual = crate::plan(&d, &w, &[problem], &opts).unwrap();
    let a = actual.at(0).expect("two hands carry the bar");
    let b = expect.at(0).unwrap();
    assert!(
        a.trajectory.is_none(),
        "the shared grasp retains the synchronized path"
    );
    let timed = |cp: &[f32]| Trajectory::time(&r, cp, &Timing::default()).unwrap();
    assert_eq!(
        timed(a.path),
        timed(b.path),
        "the control points, clock and knot interval match"
    );

    // A single-arm multi-seed batch must also bypass coordination bit for bit.
    let panda = common::panda().unwrap();
    let pd = Device::cpu(&panda).unwrap();
    let pw = pd.upload(&[World::default()]).unwrap();
    let mut g = panda.default_q().to_vec();
    g[0] += 0.35;
    g[1] -= 0.25;
    let sp = PlanProblem::new(panda.default_q(), g);
    let sopts = PlanOptions {
        seeds: 2,
        rng_seed: 7,
        ..Default::default()
    };
    let s_main =
        crate::trajopt::plan_with(&pd, &pw, std::slice::from_ref(&sp), &sopts.settings()).unwrap();
    let s_got = crate::plan(&pd, &pw, &[sp], &sopts).unwrap();
    let (ma, ga) = (s_main.at(0).unwrap(), s_got.at(0).unwrap());
    assert!(
        ga.trajectory.is_none(),
        "single-arm plan carries no extra timing"
    );
    assert_eq!(ga.path, ma.path, "single-arm path is bit-identical to main");
    assert_eq!(
        ga.length.to_bits(),
        ma.length.to_bits(),
        "single-arm length is bit-identical to main"
    );
}

#[test]
fn coordinated_answers_are_bounded_by_the_synchronized_incumbent() {
    let (r, _) = crossing(2);
    let d = Device::cpu(&r).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let q = r.default_q();
    let a = r.hand_joints(Hand(0))[0];
    let b = r.hand_joints(Hand(1))[1];
    let problems: Vec<_> = [0.2, 0.8, 1.]
        .into_iter()
        .map(|y| {
            let mut goal = q.to_vec();
            goal[a] = 1.;
            goal[b] = y;
            crate::PlanProblem::new(q, goal)
        })
        .collect();
    let opts = crate::PlanOptions {
        seeds: 2,
        ..Default::default()
    };
    let synchronized = crate::trajopt::plan_with(&d, &w, &problems, &opts.settings()).unwrap();
    let coordinated = crate::plan(&d, &w, &problems, &opts).unwrap();
    let mut coordinated_count = 0usize;
    for (baseline, answer) in synchronized.iter().zip(coordinated.iter()) {
        let main_p = baseline.unwrap();
        let got_p = answer.unwrap();
        let before = crate::Trajectory::time(&r, main_p.path, &crate::Timing::default()).unwrap();
        let after_dur = match got_p.trajectory {
            Some(t) => {
                coordinated_count += 1;
                t.duration()
            }
            None => {
                assert_eq!(
                    got_p.path, main_p.path,
                    "fallback path must match the synchronized incumbent bit for bit"
                );
                before.duration()
            }
        };
        assert!(
            after_dur <= before.duration(),
            "the selected seed cannot lengthen the original plan"
        );
    }
    assert!(
        coordinated_count > 0,
        "at least one crossing problem should keep a coordinated trajectory"
    );
}

#[test]
fn a_third_move_keeps_the_shared_carry_on_its_original_clock() {
    use crate::{Grip, PlanOptions, PlanProblem, Pose, Timing, Trajectory};
    let robot = common::planar_carts(
        &[(0., 0.), (0., 1.), (0., 3.)],
        (0..3).map(|h| format!("cart{h}")).collect(),
    )
    .unwrap();
    let device = Device::cpu(&robot).unwrap();
    let w = device.upload(&[World::default()]).unwrap();
    let start = robot.default_q();
    let mut goal = start.to_vec();
    let holders: Vec<_> = (0..2).flat_map(|h| robot.hand_joints(Hand(h))).collect();
    for (h, x) in [0.8, 0.8, 0.08].into_iter().enumerate() {
        goal[robot.hand_joints(Hand(h))[0]] = x;
    }
    let mut bar = cargo_at(crate::Obstacle::cuboid(
        glam::Vec3::Y * 0.5,
        glam::Vec3::new(0.01, 0.45, 0.01),
    ));
    bar.grasp = Pose::IDENTITY;
    bar.also.push(Grip {
        hand: Hand(1),
        grasp: robot.ee_pose(start, Hand(1)),
    });
    let p = PlanProblem {
        holding: vec![bar],
        ..PlanProblem::new(start, goal.clone())
    };
    let opts = PlanOptions::default();
    let main =
        crate::trajopt::plan_with(&device, &w, std::slice::from_ref(&p), &opts.settings()).unwrap();
    let inc = Trajectory::time(&robot, main.at(0).unwrap().path, &Timing::default()).unwrap();
    let plans = crate::plan(&device, &w, &[p], &opts).unwrap();
    let t = plans.at(0).unwrap().trajectory.unwrap();
    let (mut a, mut b) = (
        crate::JointState::new(robot.dof()),
        crate::JointState::new(robot.dof()),
    );
    for i in 0..=40 {
        let time = inc.duration() * i as f32 / 40.;
        inc.at(time, &mut a);
        t.at(time, &mut b);
        for &j in &holders {
            assert_eq!(
                [a.position[j], a.velocity[j], a.acceleration[j]],
                [b.position[j], b.velocity[j], b.acceleration[j]],
                "shared grasp state at {time}"
            );
        }
    }
    t.at(inc.duration() * 0.85, &mut b);
    let free = robot.hand_joints(Hand(2))[0];
    assert_eq!(
        b.position[free], goal[free],
        "the untied cart finishes early"
    );
}

#[test]
fn a_free_arm_can_yield_to_another_retained_clock() {
    let (robot, crossing) = crossing(3);
    let d = Device::cpu(&robot).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let time =
        |path: &[f32]| crate::Trajectory::time(&robot, path, &crate::Timing::default()).unwrap();
    let start = robot.default_q();
    let inner = time(&crossing.paths[0][0].path);
    let mut outer = time(&crossing.paths[1][0].path);
    outer.remaining = Some(Box::new(crate::timing::Remaining::single(
        std::sync::Arc::new(inner),
        robot.hand_joints(Hand(0)),
        0.,
    )));
    let path = outer.control_points.clone();
    let p = crate::PlanProblem {
        hold: robot.hand_joints(Hand(2)),
        ongoing: Some((time(&start.repeat(7)), 0.)),
        ..crate::PlanProblem::new(start, outer.end())
    };
    assert!(
        super::sweep::certify_region(&d, &w, WorldId(0), &outer, None).is_err(),
        "the two free carts initially cross together"
    );
    let mut plans = crate::PlanResult {
        seeds: 1,
        timed: vec![Some(outer)],
        paths: vec![path],
        length: vec![1.],
        valid: vec![true],
        failures: vec![None],
    };
    super::ongoing::continue_plans(&d, &w, &[p], &Default::default(), &mut plans, None).unwrap();
    let t = plans
        .at(0)
        .expect("the second cart can wait even after the third is at rest")
        .trajectory
        .unwrap();
    assert!(
        t.remaining.as_ref().unwrap().delay > 0.,
        "the second cart yields"
    );
    super::sweep::certify_region(&d, &w, WorldId(0), t, None).unwrap();
}

#[test]
fn hands_on_one_rail_keep_its_clock_beside_an_independent_rail() {
    let robot = common::planar_carts(
        &[(0., 0.), (0., 2.)],
        vec!["rail0".into(), "cart0".into(), "cart1".into()],
    )
    .unwrap();
    let d = Device::cpu(&robot).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let q = robot.default_q();
    let tied = robot.hand_joints(Hand(1));
    let independent = robot.hand_joints(Hand(2))[0];
    let mut goal = q.to_vec();
    goal[tied[0]] = 0.6;
    goal[tied[1]] = 0.14;
    goal[independent] = 0.025;
    let p = crate::PlanProblem::new(q, goal.clone());
    let o = crate::PlanOptions::default();
    let old = crate::trajopt::plan_with(&d, &w, std::slice::from_ref(&p), &o.settings()).unwrap();
    let old =
        crate::Trajectory::time(&robot, old.at(0).unwrap().path, &Default::default()).unwrap();
    let plans = crate::plan(&d, &w, &[p], &o).unwrap();
    let t = plans
        .at(0)
        .unwrap()
        .trajectory
        .expect("an arm on its own rail has an independent clock");
    let (mut before, mut after) = (
        crate::JointState::new(robot.dof()),
        crate::JointState::new(robot.dof()),
    );
    for k in 0..=40 {
        let time = old.duration() * k as f32 / 40.;
        old.at(time, &mut before);
        t.at(time, &mut after);
        for &j in &tied {
            assert_eq!(
                (
                    before.position[j],
                    before.velocity[j],
                    before.acceleration[j]
                ),
                (after.position[j], after.velocity[j], after.acceleration[j]),
                "the two hands share their original rail motion"
            );
        }
    }
    t.at(t.duration() * 0.8, &mut after);
    assert_eq!(
        after.position[independent], goal[independent],
        "the separate rail finishes early"
    );
    assert!(
        after.position[tied[0]] < goal[tied[0]],
        "the shared rail is still moving"
    );
    let mut next = q.to_vec();
    next[tied[1]] = 0.12;
    let split = crate::PlanProblem {
        hold: vec![tied[0]],
        ongoing: Some((old, 0.)),
        ..crate::PlanProblem::new(q, next)
    };
    assert!(
        matches!(
            crate::plan(&d, &w, &[split], &o),
            Err(crate::Error::Input(_))
        ),
        "a new command cannot separate two hands driven by the same actuator"
    );
}

#[test]
fn synchronized_fallback_keeps_plans_near_sweep_precision_floor() {
    use crate::{Obstacle, PlanOptions, PlanProblem, Timing, Trajectory};

    // Case 1 (equal-distance `all_at_minimum` path skimming within 1 um of an obstacle, like
    // eight-arm reach query 5): main accepts the straight path; sweep fails with Precision.
    let r = carts(&[(0., 0.), (0., 2.)], 0.04);
    let d = Device::cpu(&r).unwrap();
    let q = r.default_q();
    let (a, b) = (r.hand_joints(Hand(0))[0], r.hand_joints(Hand(1))[0]);
    let mut equal = q.to_vec();
    equal[a] = 1.0;
    equal[b] = 1.0;
    let w_equal = d
        .upload(&[World::new(vec![Obstacle::sphere(
            glam::Vec3::new(0.5, 0.08 + 1e-6, 0.0),
            0.04,
        )])])
        .unwrap();
    let p_equal = PlanProblem::new(q, equal);
    let opts = PlanOptions {
        clearance: 0.0,
        ..Default::default()
    };
    let main_equal = crate::trajopt::plan_with(
        &d,
        &w_equal,
        std::slice::from_ref(&p_equal),
        &opts.settings(),
    )
    .unwrap();
    let main_path = main_equal
        .at(0)
        .expect("main solves the equal-distance skim")
        .path;
    let main_traj = Trajectory::time(&r, main_path, &Timing::default()).unwrap();
    assert!(
        matches!(
            super::sweep::certify_region(&d, &w_equal, WorldId(0), &main_traj, None),
            Err(super::sweep::Failure::Precision { .. })
        ),
        "the synchronized path sits inside the sweep precision floor"
    );
    let got_equal = crate::plan(&d, &w_equal, &[p_equal], &opts).unwrap();
    let planned = got_equal
        .at(0)
        .expect("plan must fall back to main's synchronized path when sweep hits Precision");
    assert!(
        planned.trajectory.is_none(),
        "fallback preserves main's untimed synchronized result"
    );
    assert_eq!(
        planned.path, main_path,
        "fallback path must match main bit for bit"
    );

    // Case 2 (unequal distances, not `all_at_minimum`, independent timing cannot certify,
    // fallback synchronized path skims within 1 um, like eight-arm reach query 8).
    let mut unequal = q.to_vec();
    unequal[a] = 1.0;
    unequal[b] = 0.4;
    let p_unequal = PlanProblem::new(q, unequal);
    let main_unequal = crate::trajopt::plan_with(
        &d,
        &w_equal,
        std::slice::from_ref(&p_unequal),
        &opts.settings(),
    )
    .unwrap();
    let main_u_path = main_unequal
        .at(0)
        .expect("main solves the unequal-distance skim")
        .path;
    let main_u_traj = Trajectory::time(&r, main_u_path, &Timing::default()).unwrap();
    assert!(
        matches!(
            super::sweep::certify_region(&d, &w_equal, WorldId(0), &main_u_traj, None),
            Err(super::sweep::Failure::Precision { .. })
        ),
        "the unequal synchronized path also sits inside the sweep precision floor"
    );
    let got_unequal = crate::plan(&d, &w_equal, &[p_unequal], &opts).unwrap();
    let planned_u = got_unequal
        .at(0)
        .expect("plan must fall back to main when independent timing cannot certify");
    assert!(
        planned_u.trajectory.is_none(),
        "fallback returns main's synchronized path without extra rejection"
    );
    assert_eq!(
        planned_u.path, main_u_path,
        "fallback path must match main bit for bit"
    );
}

#[test]
fn seeded_multi_arm_batch_never_loses_or_lengthens_a_main_plan() {
    use crate::rng::Rng;
    use crate::{Obstacle, PlanOptions, PlanProblem, Timing, Trajectory};

    let r = common::two_pandas().unwrap();
    let d = Device::cpu(&r).unwrap();
    let obstacles = World::new(vec![
        Obstacle::sphere(glam::Vec3::new(0.45, 0.0, 0.45), 0.09),
        Obstacle::cuboid(
            glam::Vec3::new(0.35, 0.0, 0.15),
            glam::Vec3::new(0.08, 0.08, 0.15),
        ),
    ]);
    let w = d.upload(&[World::default(), obstacles]).unwrap();
    let mut rng = Rng::new(2026);
    let mut problems = Vec::new();
    while problems.len() < 16 {
        let start = common::random_q(&r, &mut rng);
        let goal = common::random_q(&r, &mut rng);
        let world = WorldId(problems.len() % 2);
        let gaps = d
            .clearance(&w, &[world, world], &[&start[..], &goal[..]].concat(), &[])
            .unwrap();
        if gaps
            .iter()
            .all(|g| g.world > 0.005 && g.self_collision > 0.005)
        {
            problems.push(PlanProblem {
                world,
                ..PlanProblem::new(start, goal)
            });
        }
    }
    let mut shortened = 0usize;
    for seeds in [0, 2] {
        let opts = PlanOptions {
            seeds,
            rng_seed: 17,
            ..Default::default()
        };
        let baseline = crate::trajopt::plan_with(&d, &w, &problems, &opts.settings()).unwrap();
        let actual = crate::plan(&d, &w, &problems, &opts).unwrap();
        for (i, (main_ans, got_ans)) in baseline.iter().zip(actual.iter()).enumerate() {
            let Ok(main_p) = main_ans else {
                continue;
            };
            let got_p = got_ans.unwrap_or_else(|why| {
                panic!("problem {i} (seeds={seeds}) was solved by main but lost: {why}")
            });
            let main_t = Trajectory::time(&r, main_p.path, &Timing::default()).unwrap();
            let got_dur = match got_p.trajectory {
                Some(t) => t.duration(),
                None => {
                    assert_eq!(
                        got_p.path, main_p.path,
                        "problem {i} (seeds={seeds}) fallback must match main bit for bit"
                    );
                    Trajectory::time(&r, got_p.path, &Timing::default())
                        .unwrap()
                        .duration()
                }
            };
            assert!(
                got_dur <= main_t.duration(),
                "problem {i} (seeds={seeds}) lengthened: {got_dur} > {}",
                main_t.duration()
            );
            if got_p.trajectory.is_some() && got_dur < main_t.duration() {
                shortened += 1;
            }
        }
    }
    assert!(
        shortened > 0,
        "batch must exercise independent timing shortening"
    );
}

#[test]
fn ongoing_chain_stays_flat_and_prunes_finished_tracks() {
    use crate::{JointState, PlanOptions, PlanProblem, Trajectory};
    let r = common::planar_carts(
        &[(0., 0.), (0., 2.), (0., 4.)],
        (0..3).map(|h| format!("cart{h}")).collect(),
    )
    .unwrap();
    let d = Device::cpu(&r).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let n = r.dof();
    let mut start = r.default_q().to_vec();
    let mut goal = start.clone();
    goal[r.hand_joints(Hand(0))[0]] = 0.8;
    let first = crate::plan(
        &d,
        &w,
        &[PlanProblem {
            hold: [Hand(1), Hand(2)]
                .into_iter()
                .flat_map(|h| r.hand_joints(h))
                .collect(),
            ..PlanProblem::new(&start[..], &goal[..])
        }],
        &PlanOptions::default(),
    )
    .unwrap();
    let mut current = Trajectory::time(&r, first.at(0).unwrap().path, &Default::default()).unwrap();
    let mut state = JointState::new(n);
    // Chain 18 alternating ongoing moves across three carts so older legs finish along the way.
    for step in 1..18 {
        let arm = step % 3;
        let elapsed = (current.duration() * 0.45).min(current.duration());
        current.at(elapsed, &mut state);
        start.clone_from(&state.position);
        goal.clone_from(&start);
        let j = r.hand_joints(Hand(arm))[0];
        goal[j] = if (step / 3) % 2 == 0 { 0.8 } else { 0.1 };
        let hold: Vec<_> = (0..3)
            .filter(|&h| h != arm)
            .flat_map(|h| r.hand_joints(Hand(h)))
            .collect();
        let next = crate::plan(
            &d,
            &w,
            &[PlanProblem {
                hold,
                ongoing: Some((current.clone(), elapsed)),
                ..PlanProblem::new(&start[..], &goal[..])
            }],
            &PlanOptions::default(),
        )
        .unwrap();
        let t = next
            .at(0)
            .expect("ongoing handoff succeeds")
            .trajectory
            .expect("ongoing plan is timed")
            .clone();
        let rem = t.remaining.as_ref().expect("ongoing retains active tracks");
        assert!(
            rem.tracks.len() <= 2,
            "step {step}: retained tracks stayed flat (<= 2 other carts), got {}",
            rem.tracks.len()
        );
        assert!(
            rem.tracks.iter().all(|tr| tr.source.remaining.is_none()),
            "step {step}: retained tracks must be native (depth 1)"
        );
        // Check exact continuity at t = 0 and JSON round-trip.
        let mut check_state = JointState::new(n);
        t.at(0., &mut check_state);
        for &j in &r.hand_joints(Hand((step + 2) % 3)) {
            assert_eq!(check_state.position[j], state.position[j]);
        }
        t.check(&r, Some(&check_state)).unwrap();
        let json = serde_json::to_string(&t).unwrap();
        let rt: Trajectory = serde_json::from_str(&json).unwrap();
        assert_eq!(rt, t);
        let mut pos_only = vec![0.; n];
        for k in 0..=10 {
            let time = t.duration() * k as f32 / 10.;
            t.at(time, &mut check_state);
            t.position_into(time, &mut pos_only);
            assert_eq!(pos_only, check_state.position);
        }
        current = t;
    }
}

#[test]
fn tightened_sweep_catches_grazing_mid_interval_collision() {
    use crate::{Obstacle, Trajectory};
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let start = robot.default_q().to_vec();
    let mut goal = start.clone();
    goal[0] += 1.0;
    goal[1] += 0.35;
    let mid_q: Vec<f32> = start
        .iter()
        .zip(&goal)
        .map(|(a, b)| a.midpoint(*b))
        .collect();
    let mut cp = start.repeat(3);
    cp.extend_from_slice(&mid_q);
    cp.extend(goal.repeat(3));
    let curve = Trajectory::time(&robot, &cp, &Default::default()).unwrap();
    // Place a small obstacle right on the hand's swept path at t = 0.3 * duration so both
    // endpoints and t = 0.5 * duration are clear, while the continuous motion clips it by ~2 mm.
    let hit_t = curve.duration() * 0.3;
    let mut q_hit = vec![0.; robot.dof()];
    curve.position_into(hit_t, &mut q_hit);
    let fk_hit = robot.fk(&q_hit);
    // Pick the farthest moving link that actually carries collision spheres (Panda's `ee_link`
    // is a virtual tool site with zero spheres; its parent hand/finger links carry the spheres).
    let link = (0..robot.links.len())
        .rev()
        .find(|&l| robot.sphere_ranges[l][1] > 0 && !robot.links[l].chain.is_empty())
        .expect("moving sphere link");
    let first_sphere = robot.sphere_ranges[link][0] as usize;
    let sp = robot.spheres[first_sphere];
    let center = fk_hit.rot[link] * sp.center + fk_hit.pos[link];
    let mut world = World::default();
    let half = 0.005;
    // Offset radially from the base along the horizontal plane so it grazes by ~2 mm.
    let dir = glam::Vec3::new(center.x, center.y, 0.).normalize_or_zero();
    let box_center = center + dir * (sp.radius + half - 0.002);
    world.add(Obstacle::cuboid(box_center, glam::Vec3::splat(half)));
    let worlds = device.upload(&[world]).unwrap();
    let scene = device.contact_world(&worlds, WorldId(0));
    assert!(
        !crate::cpu::contacts(&robot, scene, &fk_hit, 0.).is_empty(),
        "witness at hit_t={hit_t} must genuinely collide"
    );
    // Verify start, end, and exact midpoint are all collision-free.
    for t in [0., curve.duration() * 0.5, curve.duration()] {
        let mut q = vec![0.; robot.dof()];
        curve.position_into(t, &mut q);
        assert!(
            crate::cpu::contacts(&robot, scene, &robot.fk(&q), 0.).is_empty(),
            "probe at t={t} must be clear so only continuous sweep catches the graze"
        );
    }
    let result = super::sweep::certify_region(&device, &worlds, WorldId(0), &curve, None);
    assert!(
        matches!(result, Err(super::sweep::Failure::Collision { .. })),
        "tightened continuous sweep must still catch the mid-interval graze, got {result:?}"
    );
}

#[test]
fn sweep_bfs_catches_late_collision_despite_early_subfloor_graze() {
    use crate::{Obstacle, Trajectory};
    let robot = common::planar_carts(&[(0., 0.)], vec!["cart0".into()]).unwrap();
    let device = Device::cpu(&robot).unwrap();
    let start = robot.default_q().to_vec();
    let mut goal = start.clone();
    goal[0] = 1.0;
    let mid_q: Vec<f32> = start
        .iter()
        .zip(&goal)
        .map(|(a, b)| a.midpoint(*b))
        .collect();
    let mut cp = start.repeat(3);
    cp.extend_from_slice(&mid_q);
    cp.extend(goal.repeat(3));
    let curve = Trajectory::time(&robot, &cp, &Default::default()).unwrap();
    let link = (0..robot.links.len())
        .find(|&l| robot.sphere_ranges[l][1] > 0 && !robot.links[l].chain.is_empty())
        .expect("moving sphere link");
    let sp = robot.spheres[robot.sphere_ranges[link][0] as usize];
    let obs_r = 0.05_f32;
    let sphere_world = |t: f32| {
        let mut q = vec![0.; robot.dof()];
        curve.position_into(t, &mut q);
        let fk = robot.fk(&q);
        fk.rot[link] * sp.center + fk.pos[link]
    };
    let early_t = curve.duration() * 0.25;
    let late_t = curve.duration() * 0.75;
    let c_early = sphere_world(early_t);
    let c_late = sphere_world(late_t);
    // Early obstacle sits `+1e-6 m` clear in +Y (strictly below the sweep precision floor `pad`),
    // while the late obstacle penetrates by 5 mm at `0.75 * duration`. BFS must catch the late
    // collision rather than diving on the early sub-floor graze.
    let mut world = World::default();
    world.add(Obstacle::sphere(
        c_early + glam::Vec3::Y * (sp.radius + obs_r + 1e-6),
        obs_r,
    ));
    world.add(Obstacle::sphere(
        c_late + glam::Vec3::Y * (sp.radius + obs_r - 0.005),
        obs_r,
    ));
    let worlds = device.upload(&[world]).unwrap();
    let scene = device.contact_world(&worlds, WorldId(0));
    for t in [0., early_t, curve.duration() * 0.5, curve.duration()] {
        let mut q = vec![0.; robot.dof()];
        curve.position_into(t, &mut q);
        assert!(
            crate::cpu::contacts(&robot, scene, &robot.fk(&q), 0.).is_empty(),
            "probe at t={t} must not penetrate"
        );
    }
    let result = super::sweep::certify_region(&device, &worlds, WorldId(0), &curve, None);
    match result {
        Err(super::sweep::Failure::Collision { time, .. }) => {
            assert!(
                (time - late_t).abs() < curve.duration() * 0.1,
                "expected collision near late_t={late_t}, got {time}"
            );
        }
        other => panic!("expected late Collision, got {other:?}"),
    }
}

#[test]
fn ongoing_fit_respects_per_link_rest_time() {
    use crate::{PlanFailure, PlanProblem, Trajectory};
    // Three carts: cart0 crosses (0, 0) from (-0.5, 0) to (0.5, 0) quickly, cart2 runs much
    // longer (x: 0 -> 1.8 at y = 2), while cart1 tries to cross cart0's track.
    let robot = common::planar_carts(
        &[(-0.5, 0.), (0., -0.5), (0., 2.0)],
        vec!["cart0".into(), "cart1".into(), "cart2".into()],
    )
    .unwrap();
    let d = Device::cpu(&robot).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let c0 = robot.hand_joints(Hand(0));
    let c1 = robot.hand_joints(Hand(1));
    let c2 = robot.hand_joints(Hand(2));

    let line = |start: &[f32], goal: &[f32]| {
        let mut cp = start.repeat(3);
        cp.extend(start.iter().zip(goal).map(|(a, b)| a.midpoint(*b)));
        cp.extend(goal.repeat(3));
        cp
    };
    let s0 = robot.default_q().to_vec();
    let mut g0 = s0.clone();
    g0[c0[0]] = 1.0; // cart0 moves from (-0.5, 0) through (0, 0) to (0.5, 0)
    let t0 = Trajectory::time(&robot, &line(&s0, &g0), &Default::default()).unwrap();

    let mut g2 = s0.clone();
    g2[c2[0]] = 1.8;
    let mut source = Trajectory::time(&robot, &line(&s0, &g2), &Default::default()).unwrap();
    let t0_dur = t0.duration();
    assert!(
        source.duration() > t0_dur * 1.2,
        "cart2 must keep moving past cart0's rest time"
    );
    crate::timing::Remaining::merge_prior(&mut source, t0, &c0);
    let hold: Vec<usize> = c0.iter().chain(&c2).copied().collect();

    // Case A: cart1 crosses (0, 0) at the same midpoint as cart0 (before cart0 rests). Delaying
    // cart1 lets cart0 clear (0, 0), so ongoing::fit MUST succeed with delay > 0.
    let mut g1_clear = s0.clone();
    g1_clear[c1[1]] = 1.0;
    let p_clear = PlanProblem {
        hold: hold.clone(),
        ongoing: Some((source.clone(), 0.)),
        ..PlanProblem::new(&s0[..], g1_clear.clone())
    };
    let ok = super::ongoing::fit(&d, &w, &p_clear, &line(&s0, &g1_clear), None, None, None)
        .expect("cart1 must delay past cart0's crossing and succeed");
    assert!(
        ok.remaining.as_ref().expect("retained").delay > 0.,
        "cart1 had to wait for cart0 to vacate (0, 0)"
    );

    // Case B: at `elapsed = t0_dur`, cart0 is already parked at (0.5, 0.0) while cart2 is
    // still moving. Crossing straight through (0.5, 0.0) hits parked cart0 and must fail
    // immediately with MotionConflict rather than scanning every 5 ms tick through cart2's end.
    let mut s1_blocked = s0.clone();
    s1_blocked[c1[0]] = 0.5;
    let mut state_at_t0 = crate::JointState::new(robot.dof());
    source.at(t0_dur, &mut state_at_t0);
    for &j in &hold {
        s1_blocked[j] = state_at_t0.position[j];
    }
    let mut g1_blocked = s1_blocked.clone();
    g1_blocked[c1[1]] = 1.0;
    let p_blocked = PlanProblem {
        hold: hold.clone(),
        ongoing: Some((source.clone(), t0_dur)),
        ..PlanProblem::new(&s1_blocked[..], g1_blocked.clone())
    };
    let err = super::ongoing::fit(
        &d,
        &w,
        &p_blocked,
        &line(&s1_blocked, &g1_blocked),
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(
        matches!(err, PlanFailure::MotionConflict { .. }),
        "hitting already-parked cart0 must fail with MotionConflict, got {err:?}"
    );

    // Case C: at `elapsed = 0.0`, cart0 is still at (-0.5, 0.0) so cart1's goal (0.5, 0.0) is
    // clear at t = 0, but coincides with cart0's FINAL resting pose (0.5, 0.0). Preflight must
    // reject it with GoalCollides before geometric search runs (reserving timed MotionConflict
    // for evaluated trajectories).
    let mut s1_end = s0;
    s1_end[c1[0]] = 0.5;
    let mut g1_end_hit = s1_end.clone();
    g1_end_hit[c1[1]] = 0.5;
    let p_end_hit = PlanProblem {
        hold,
        ongoing: Some((source, 0.)),
        ..PlanProblem::new(&s1_end[..], g1_end_hit)
    };
    let preflight = super::ongoing::preflight_conflicts(&d, &w, &[p_end_hit]).unwrap();
    assert!(
        matches!(preflight[0], Some(PlanFailure::GoalCollides { .. })),
        "colliding combined final pose must be caught in preflight with GoalCollides, got {:?}",
        preflight[0]
    );
}

#[test]
fn blocked_multi_arm_and_ongoing_starts_skip_optimization_and_coordination() {
    use crate::{Obstacle, PlanFailure, PlanOptions, PlanProblem, Trajectory};
    let robot = common::two_pandas().unwrap();
    let d = Device::cpu(&robot).unwrap();
    let ready = robot.default_q().to_vec();
    let a = robot.hand_joints(Hand(0));
    let b = robot.hand_joints(Hand(1));
    let mut moved = ready.clone();
    moved[a[0]] += 1.2;
    moved[b[0]] += 0.3;
    let ball = Obstacle::sphere(robot.ee_pose(&moved, Hand(0)).position, 0.08);
    let worlds = d.upload(&[World::new(vec![ball])]).unwrap();
    assert!(
        d.contacts(&worlds, &[WorldId(0)], &ready, 0.0, &[])
            .unwrap()[0]
            .is_empty(),
        "ready start must be free of the obstacle"
    );

    // Build an ongoing recording for arm 1 starting from `moved` (where arm 0 hits the ball).
    let mut b_goal = moved.clone();
    b_goal[b[0]] -= 0.2;
    let mut cp = moved.repeat(3);
    cp.extend(moved.iter().zip(&b_goal).map(|(x, y)| x.midpoint(*y)));
    cp.extend(b_goal.repeat(3));
    let source = Trajectory::time(&robot, &cp, &Default::default()).unwrap();
    let mut a_goal = moved.clone();
    a_goal[a[0]] -= 0.4;

    let problems = [
        PlanProblem::new(&ready[..], moved.as_slice()),
        PlanProblem::new(&moved[..], ready.as_slice()),
        PlanProblem {
            hold: b,
            ongoing: Some((source, 0.)),
            ..PlanProblem::new(&moved[..], a_goal.as_slice())
        },
    ];
    let o = PlanOptions {
        seeds: 4,
        ..PlanOptions::default()
    };
    let res = crate::plan(&d, &worlds, &problems, &o).unwrap();
    assert!(
        matches!(res.at(0), Err(PlanFailure::GoalCollides { contacts }) if !contacts.is_empty()),
        "blocked multi-arm goal must report GoalCollides, got {:?}",
        res.at(0)
    );
    assert!(
        matches!(res.at(1), Err(PlanFailure::StartCollides { contacts }) if !contacts.is_empty()),
        "blocked multi-arm start must report StartCollides, got {:?}",
        res.at(1)
    );
    assert!(
        matches!(res.at(2), Err(PlanFailure::StartCollides { contacts }) if !contacts.is_empty()),
        "blocked ongoing start must preserve StartCollides, got {:?}",
        res.at(2)
    );
    for pi in 0..3 {
        assert!(
            res.seeds(pi).len() == 1 + o.seeds
                && res.seeds(pi).all(|s| s.path.is_empty()
                    && s.trajectory.is_none()
                    && !s.valid
                    && s.length == f32::INFINITY),
            "problem {pi}: blocked endpoint must skip both optimization and coordination"
        );
    }
}

#[test]
fn guarded_distance_grid_negative_allowance_catches_interior_penetration() {
    use std::collections::BTreeMap;

    use crate::{
        CollisionModel, CollisionWeights, Obstacle, PlanFailure, PlanOptions, PlanProblem, SdfGrid,
        Touch, Trajectory,
    };

    // Two-arm planar carts: cart0 is parked at (0, 0) with a 1 mm sphere; cart1 moves far away.
    // Exercise both single-sphere and clustered (> 8 spheres) variants.
    for clustered in [false, true] {
        let mut robot =
            common::planar_carts(&[(0., 0.), (0., 2.0)], vec!["cart0".into(), "cart1".into()])
                .unwrap();
        let mut spheres = BTreeMap::new();
        let parked_link = robot.hand_links(Hand(0))[0].to_string();
        let moving_link = robot.hand_links(Hand(1))[0].to_string();
        let mut parked_spheres = vec![[0.0, 0.0, 0.0, 0.001]];
        if clustered {
            // Add > CLUSTER_SIZE spheres on the same link so cluster-bound pruning runs too.
            for k in 1..10 {
                parked_spheres.push([0.0, 0.0, 0.0001 * k as f32, 0.001]);
            }
        }
        spheres.insert(parked_link.clone(), parked_spheres);
        spheres.insert(moving_link, vec![[0.0, 0.0, 0.0, 0.02]]);
        robot
            .set_collision_model(CollisionModel {
                spheres,
                ..Default::default()
            })
            .unwrap();

        // 3x3x3 grid centered at origin: all 26 face voxels are 0.0 (so grid.sunk() is -1e-5),
        // center voxel (1,1,1) is -20 mm. With a -4 mm touch allowance, guarded clearance of the
        // 1 mm sphere at the center is -20 - 1 - (-4) = -17 mm (deep penetration).
        let mut values = vec![0.0_f32; 27];
        values[1 + 3 + 9] = -0.020;
        let grid = SdfGrid::try_new([3, 3, 3], 0.02, glam::Vec3::splat(-0.02), &values).unwrap();
        let world = World::new(vec![Obstacle {
            touch: vec![Touch {
                clearance: Some(-0.004),
                ..Touch::new([parked_link.as_str()])
            }],
            ..Obstacle::from_grid(grid)
        }]);

        let q0 = robot.default_q().to_vec();
        let mut q1 = q0.clone();
        q1[robot.hand_joints(Hand(1))[0]] = 0.4;
        let mut cp = q0.repeat(3);
        cp.extend(q0.iter().zip(&q1).map(|(a, b)| a.midpoint(*b)));
        cp.extend(q1.repeat(3));
        let curve = Trajectory::time(&robot, &cp, &Default::default()).unwrap();

        for d in common::devices(&robot) {
            let worlds = d.upload(std::slice::from_ref(&world)).unwrap();
            let sweep_res = super::sweep::certify_region(&d, &worlds, WorldId(0), &curve, None);
            assert!(
                matches!(sweep_res, Err(super::sweep::Failure::Collision { .. })),
                "clustered={clustered}: sweep must reject -17 mm interior grid penetration, got {sweep_res:?}"
            );
            let contacts = d
                .contacts(&worlds, &[WorldId(0)], &q0, 0.0, &[])
                .unwrap()
                .remove(0);
            assert!(
                contacts.iter().any(|c| matches!(
                    c,
                    Contact::World { distance, .. } if *distance < -0.015
                )),
                "clustered={clustered}: contacts must report ~-17 mm penetration, got {contacts:?}"
            );
            let clear = d
                .clearance(&worlds, &[WorldId(0)], &q0, &[])
                .unwrap()
                .remove(0);
            assert!(
                clear.world < -0.015,
                "clustered={clustered}: clearance must see ~-17 mm penetration, got {}",
                clear.world
            );
            let eval = d
                .evaluate(&worlds, &[WorldId(0)], &q0, &CollisionWeights::NONE)
                .unwrap();
            assert!(
                eval.world_clearance[0] < -0.015,
                "clustered={clustered}: evaluate must see ~-17 mm penetration, got {}",
                eval.world_clearance[0]
            );
            let planned = crate::plan(
                &d,
                &worlds,
                &[PlanProblem::new(&q0[..], &q1[..])],
                &PlanOptions::default(),
            )
            .unwrap();
            assert!(
                matches!(planned.at(0), Err(PlanFailure::StartCollides { .. })),
                "clustered={clustered}: plan must reject penetrating start, got {:?}",
                planned.at(0)
            );
        }
    }
}

#[test]
fn sweep_stationary_bounds_round_outward_at_large_coordinates() {
    use std::collections::BTreeMap;

    use crate::{CollisionModel, Obstacle, Trajectory};

    // Place two parked links and one moving link at world x = 65,536 m (where 1 ULP = 7.8125 mm).
    // Link A holds two 0.1 mm spheres at local x = 3 mm and 4 mm: its 3.5 mm bound center rounds
    // down to 65,536.0, while the 4 mm sphere rounds up to 65,536.0078125. Link B holds a 0.1 mm
    // sphere at local x = 4 mm (penetrating Link A's 4 mm sphere by 0.2 mm).
    for clustered in [false, true] {
        let mut robot = common::planar_carts(
            &[(65_536.0, 0.0), (65_536.0, 0.0), (65_536.0, 10.0)],
            vec!["cart0".into(), "cart1".into(), "cart2".into()],
        )
        .unwrap();
        let link_a = robot.hand_links(Hand(0))[0].to_string();
        let link_b = robot.hand_links(Hand(1))[0].to_string();
        let link_c = robot.hand_links(Hand(2))[0].to_string();
        let mut spheres_a = vec![[0.003, 0.0, 0.0, 0.0001], [0.004, 0.0, 0.0, 0.0001]];
        if clustered {
            for k in 0..8 {
                spheres_a.push([0.003 + 0.0001 * k as f32, 0.0, 0.0, 0.0001]);
            }
        }
        let mut spheres = BTreeMap::new();
        spheres.insert(link_a.clone(), spheres_a);
        spheres.insert(link_b.clone(), vec![[0.004, 0.0, 0.0, 0.0001]]);
        spheres.insert(link_c, vec![[0.0, 0.0, 0.0, 0.02]]);
        robot
            .set_collision_model(CollisionModel {
                spheres,
                ..Default::default()
            })
            .unwrap();

        let d = Device::cpu(&robot).unwrap();
        let q0 = robot.default_q().to_vec();
        let mut q1 = q0.clone();
        q1[robot.hand_joints(Hand(2))[1]] = 0.5;
        let mut cp = q0.repeat(3);
        cp.extend(q0.iter().zip(&q1).map(|(a, b)| a.midpoint(*b)));
        cp.extend(q1.repeat(3));
        let curve = Trajectory::time(&robot, &cp, &Default::default()).unwrap();

        // 1) Self-collision between the two parked links A and B at x = 65,536 m.
        let empty = d.upload(&[World::default()]).unwrap();
        let sweep_self = super::sweep::certify_region(&d, &empty, WorldId(0), &curve, None);
        assert!(
            matches!(sweep_self, Err(super::sweep::Failure::Collision { .. })),
            "clustered={clustered}: sweep must catch parked self-collision at x=65536, got {sweep_self:?}"
        );
        let contacts_self = d
            .contacts(&empty, &[WorldId(0)], &q0, 0.0, &[])
            .unwrap()
            .remove(0);
        assert!(
            !contacts_self.is_empty(),
            "clustered={clustered}: contacts must catch parked self-collision at x=65536"
        );

        // 2) World collision on Link A's rounded-up 4 mm sphere when Link B is moved away.
        let mut q0_w = q0.clone();
        q0_w[robot.hand_joints(Hand(1))[1]] = -10.0;
        let mut q1_w = q0_w.clone();
        q1_w[robot.hand_joints(Hand(2))[1]] = 0.5;
        let mut cp_w = q0_w.repeat(3);
        cp_w.extend(q0_w.iter().zip(&q1_w).map(|(a, b)| a.midpoint(*b)));
        cp_w.extend(q1_w.repeat(3));
        let curve_w = Trajectory::time(&robot, &cp_w, &Default::default()).unwrap();
        let obs = Obstacle::sphere(glam::Vec3::new(65_536.0_f32 + 0.004, 0.0, 0.0), 0.0001);
        let with_obs = d.upload(&[World::new(vec![obs])]).unwrap();
        let sweep_world = super::sweep::certify_region(&d, &with_obs, WorldId(0), &curve_w, None);
        assert!(
            matches!(sweep_world, Err(super::sweep::Failure::Collision { .. })),
            "clustered={clustered}: sweep must catch parked world collision at x=65536, got {sweep_world:?}"
        );
        let contacts_world = d
            .contacts(&with_obs, &[WorldId(0)], &q0_w, 0.0, &[])
            .unwrap()
            .remove(0);
        assert!(
            !contacts_world.is_empty(),
            "clustered={clustered}: contacts must catch parked world collision at x=65536"
        );
    }
}

#[test]
fn ongoing_straight_retry_enforces_clearance_floor() {
    use crate::{
        CollisionModel, Obstacle, PlanOptions, PlanProblem, Robot, RobotOptions, Trajectory,
    };

    // Part 1 (end-to-end through `plan`): cart1 starts at cart0's goal (1.2, 0) so phase 0's
    // static snapshot fails GoalCollides and triggers the straight retry at ongoing.rs. A world
    // obstacle sits 0.5 mm off the straight line at x = 0.6 (> 0.5 ramp from both ends). Without
    // the 2 mm clearance floor on the straight retry, `plan` returns the 0.5 mm-grazing straight
    // line instead of letting phase 1 route around with >= 2 mm clearance.
    let carts =
        common::planar_carts(&[(0., 0.), (0., 0.)], vec!["cart0".into(), "cart1".into()]).unwrap();
    let d_carts = Device::cpu(&carts).unwrap();
    let c0 = carts.hand_joints(Hand(0));
    let c1 = carts.hand_joints(Hand(1));
    let mut s_c1 = vec![0.0f32; carts.dof()];
    s_c1[c1[0]] = 1.2;
    let mut g_c1 = s_c1.clone();
    g_c1[c1[1]] = 1.0;
    let mut cp_c1 = s_c1.repeat(3);
    cp_c1.extend(s_c1.iter().zip(&g_c1).map(|(a, b)| a.midpoint(*b)));
    cp_c1.extend(g_c1.repeat(3));
    let src_c1 = Trajectory::time(&carts, &cp_c1, &Default::default()).unwrap();

    // Cart radius is 0.11; obstacle radius is 0.11 at y = 0.2205 -> 0.5 mm gap at (0.6, 0).
    let graze = Obstacle::sphere(glam::Vec3::new(0.6, 0.2205, 0.0), 0.11);
    let w_carts = d_carts.upload(&[World::new(vec![graze])]).unwrap();
    let mut goal_c0 = s_c1.clone();
    goal_c0[c0[0]] = 1.2;
    let p_carts = PlanProblem {
        hold: c1.clone(),
        ongoing: Some((src_c1, 0.0)),
        ..PlanProblem::new(&s_c1[..], goal_c0)
    };
    let ans = crate::plan(&d_carts, &w_carts, &[p_carts], &PlanOptions::default()).unwrap();
    let traj = ans
        .at(0)
        .expect("phase 1 should detour around obstacle with >= 2 mm clearance")
        .trajectory
        .expect("ongoing plan returns a trajectory");
    let mut q = vec![0.0f32; carts.dof()];
    let mut min_mid_world = f32::INFINITY;
    for k in 0..=100 {
        let tau = traj.duration() * k as f32 / 100.0;
        traj.position_into(tau, &mut q);
        let d_start = crate::rrt::distance(&q, &traj.start());
        let d_end = crate::rrt::distance(&q, &traj.end());
        if d_start >= 0.5 && d_end >= 0.5 {
            let c = d_carts.clearance(&w_carts, &[WorldId(0)], &q, &[]).unwrap()[0].world;
            min_mid_world = min_mid_world.min(c);
        }
    }
    assert!(
        min_mid_world >= 0.002 - 1e-5,
        "straight retry dropped the 2 mm spline clearance floor: min mid-stroke world clearance was {:.4} m",
        min_mid_world
    );

    // Part 2 (1-DOF slider directly through `ongoing::fit`): the tapered floor rejects a 0.5 mm
    // mid-stroke graze, accepts when clearance == 0, and accepts a 0.5 mm gap near the start
    // where the floor tapers to 0.2 mm.
    let urdf = r#"<robot name="sliders"><link name="base"/>
        <link name="s0"/><joint name="x0" type="prismatic"><parent link="base"/><child link="s0"/>
        <origin xyz="0 0 0"/><axis xyz="1 0 0"/><limit lower="-1.5" upper="1.5" effort="1" velocity="2"/></joint>
        <link name="s1"/><joint name="x1" type="prismatic"><parent link="base"/><child link="s1"/>
        <origin xyz="0 2 0"/><axis xyz="1 0 0"/><limit lower="-1.5" upper="1.5" effort="1" velocity="2"/></joint>
    </robot>"#;
    let mut model = CollisionModel::default();
    model.spheres.insert("s0".into(), vec![[0., 0., 0., 0.1]]);
    model.spheres.insert("s1".into(), vec![[0., 0., 0., 0.1]]);
    let robot = Robot::from_urdf(
        urdf,
        &RobotOptions {
            ee_links: vec!["s0".into(), "s1".into()],
            collision_model: Some(model),
            ..Default::default()
        },
    )
    .unwrap();
    let d = Device::cpu(&robot).unwrap();
    let mid_graze = Obstacle::sphere(glam::Vec3::new(0.6, 0.2005, 0.0), 0.1);
    let end_graze = Obstacle::sphere(glam::Vec3::new(0.05, 0.2005, 0.0), 0.1);
    let w = d
        .upload(&[World::new(vec![mid_graze]), World::new(vec![end_graze])])
        .unwrap();
    let mut cp_src = vec![0.0f32, 0.0].repeat(3);
    cp_src.extend([0.0, 0.5]);
    cp_src.extend([0.0f32, 1.0].repeat(3));
    let source = Trajectory::time(&robot, &cp_src, &Default::default()).unwrap();
    let mut cp_line = vec![0.0f32, 0.0].repeat(3);
    cp_line.extend([0.6, 0.0]);
    cp_line.extend([1.2f32, 0.0].repeat(3));
    let p_mid = PlanProblem {
        world: WorldId(0),
        hold: vec![1],
        ongoing: Some((source.clone(), 0.0)),
        ..PlanProblem::new([0.0, 0.0], [1.2, 0.0])
    };
    let default_shortcut = PlanOptions::default().settings().shortcut;
    let zero_shortcut = PlanOptions {
        clearance: 0.0,
        ..Default::default()
    }
    .settings()
    .shortcut;
    assert!(
        super::ongoing::fit(
            &d,
            &w,
            &p_mid,
            &cp_line,
            None,
            Some(&default_shortcut),
            None
        )
        .is_err(),
        "default 2 mm clearance floor must reject 0.5 mm mid-stroke graze"
    );
    assert!(
        super::ongoing::fit(&d, &w, &p_mid, &cp_line, None, Some(&zero_shortcut), None).is_ok(),
        "zero clearance floor must accept 0.5 mm graze"
    );
    let p_end = PlanProblem {
        world: WorldId(1),
        hold: vec![1],
        ongoing: Some((source, 0.0)),
        ..PlanProblem::new([0.0, 0.0], [1.2, 0.0])
    };
    assert!(
        super::ongoing::fit(
            &d,
            &w,
            &p_end,
            &cp_line,
            None,
            Some(&default_shortcut),
            None
        )
        .is_ok(),
        "tapered clearance floor near start must accept 0.5 mm gap"
    );
}

#[test]
fn ongoing_second_handoff_preserves_busy_clock_bits() {
    use crate::{JointState, PlanOptions, PlanProblem, Timing, Trajectory};

    let robot = common::planar_carts(
        &[(0., 0.), (0., 2.), (0., 4.)],
        vec!["cart0".into(), "cart1".into(), "cart2".into()],
    )
    .unwrap();
    let d = Device::cpu(&robot).unwrap();
    let w = d.upload(&[World::default()]).unwrap();
    let n = robot.dof();
    let c0 = robot.hand_joints(Hand(0));
    let c1 = robot.hand_joints(Hand(1));
    let c2 = robot.hand_joints(Hand(2));

    // Native trajectory on cart0 with duration > 2.0 s so cart0 is moving smoothly around t = 1.0.
    let start0 = robot.default_q().to_vec();
    let mut goal0 = start0.clone();
    goal0[c0[0]] = 1.2;
    let mut cp0 = start0.repeat(3);
    cp0.extend(start0.iter().zip(&goal0).map(|(a, b)| a.midpoint(*b)));
    cp0.extend(goal0.repeat(3));
    let t0 = Trajectory::time(
        &robot,
        &cp0,
        &Timing {
            speed_scale: 0.2,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        t0.duration() > 2.0,
        "expected long trajectory, got {}",
        t0.duration()
    );

    // First handoff at elapsed1 = 1.0: hold cart0 (and cart2), move cart1.
    let mut s1 = JointState::new(n);
    t0.at(1.0, &mut s1);
    assert!(
        s1.velocity[c0[0]].abs() > 1e-3,
        "cart0 must be moving at t=1.0"
    );
    let mut g1 = s1.position.clone();
    g1[c1[0]] = 0.6;
    let t1 = crate::plan(
        &d,
        &w,
        &[PlanProblem {
            hold: [c0.as_slice(), c2.as_slice()].concat(),
            ongoing: Some((t0.clone(), 1.0)),
            ..PlanProblem::new(&s1.position[..], g1)
        }],
        &PlanOptions::default(),
    )
    .unwrap()
    .at(0)
    .unwrap()
    .trajectory
    .unwrap()
    .clone();

    // Second handoff at elapsed2 = 2^-24: hold cart0 and cart1, move cart2.
    let eps = 2.0f32.powi(-24);
    let mut s2 = JointState::new(n);
    t1.at(eps, &mut s2);
    let mut g2 = s2.position.clone();
    g2[c2[0]] = 0.6;
    let t2 = crate::plan(
        &d,
        &w,
        &[PlanProblem {
            hold: [c0.as_slice(), c1.as_slice()].concat(),
            ongoing: Some((t1.clone(), eps)),
            ..PlanProblem::new(&s2.position[..], g2)
        }],
        &PlanOptions::default(),
    )
    .unwrap()
    .at(0)
    .unwrap()
    .trajectory
    .unwrap()
    .clone();

    // At t = 2^-24 (and several other nonzero times), t2.at(t) must match t1.at(elapsed2 + t)
    // bit for bit on every held joint (including cart0 across two handoffs).
    let mut expected = JointState::new(n);
    let mut actual = JointState::new(n);
    for t in [0.0f32, eps, 2.0 * eps, 0.001, 0.125, t2.duration()] {
        t1.at(eps + t, &mut expected);
        t2.at(t, &mut actual);
        for &j in c0.iter().chain(&c1) {
            assert_eq!(
                actual.position[j].to_bits(),
                expected.position[j].to_bits(),
                "position bits differ at t={t} joint {j}: {} vs {}",
                actual.position[j],
                expected.position[j]
            );
            assert_eq!(
                actual.velocity[j].to_bits(),
                expected.velocity[j].to_bits(),
                "velocity bits differ at t={t} joint {j}"
            );
            assert_eq!(
                actual.acceleration[j].to_bits(),
                expected.acceleration[j].to_bits(),
                "acceleration bits differ at t={t} joint {j}"
            );
        }
    }

    // Also test handing off a delayed own-arm track (`elapsed = 1.0`, `delay = 2^-24`, `t = 2^-24`):
    // `(1.0 + 2^-24) - 2^-24` differs from `2^-24 + (1.0 - 2^-24)` if collapsed into one shift.
    let mut delayed = t1.clone();
    delayed.remaining.as_mut().unwrap().delay = eps;
    let mut s_del = JointState::new(n);
    delayed.at(1.0, &mut s_del);
    let mut g_del = s_del.position.clone();
    g_del[c2[0]] = 0.4;
    let t_del = crate::plan(
        &d,
        &w,
        &[PlanProblem {
            hold: [c0.as_slice(), c1.as_slice()].concat(),
            ongoing: Some((delayed.clone(), 1.0)),
            ..PlanProblem::new(&s_del.position[..], g_del)
        }],
        &PlanOptions::default(),
    )
    .unwrap()
    .at(0)
    .unwrap()
    .trajectory
    .unwrap()
    .clone();
    for t in [0.0f32, eps, 2.0 * eps, 0.01, t_del.duration()] {
        delayed.at(1.0 + t, &mut expected);
        t_del.at(t, &mut actual);
        for &j in c0.iter().chain(&c1) {
            assert_eq!(
                actual.position[j].to_bits(),
                expected.position[j].to_bits(),
                "delayed handoff position bits differ at t={t} joint {j}"
            );
            assert_eq!(
                actual.velocity[j].to_bits(),
                expected.velocity[j].to_bits(),
                "delayed handoff velocity bits differ at t={t} joint {j}"
            );
            assert_eq!(
                actual.acceleration[j].to_bits(),
                expected.acceleration[j].to_bits(),
                "delayed handoff acceleration bits differ at t={t} joint {j}"
            );
        }
    }
}

#[test]
fn ongoing_invalid_inputs_return_error_instead_of_panicking() {
    use crate::{
        Error, Grip, HandConstraint, Held, JointState, Obstacle, PlanOptions, PlanProblem, Pose,
        StartMotion, Trajectory,
    };

    let robot =
        common::planar_carts(&[(0., 0.), (0., 2.)], vec!["cart0".into(), "cart1".into()]).unwrap();
    let d_cpu = Device::cpu(&robot).unwrap();
    let w_cpu = d_cpu.upload(&[World::default()]).unwrap();
    let n = robot.dof();
    let c0 = robot.hand_joints(Hand(0));
    let c1 = robot.hand_joints(Hand(1));

    let s0 = robot.default_q().to_vec();
    let mut g0 = s0.clone();
    g0[c0[0]] = 1.0;
    let mut cp0 = s0.repeat(3);
    cp0.extend(s0.iter().zip(&g0).map(|(a, b)| a.midpoint(*b)));
    cp0.extend(g0.repeat(3));
    let source = Trajectory::time(&robot, &cp0, &Default::default()).unwrap();
    let elapsed = source.duration() * 0.25;
    let mut st = JointState::new(n);
    source.at(elapsed, &mut st);
    assert!(st.velocity[c0[0]].abs() > 1e-3);
    let mut goal = st.position.clone();
    goal[c1[0]] = 0.5;

    let base_prob = PlanProblem {
        hold: c0.clone(),
        ongoing: Some((source, elapsed)),
        ..PlanProblem::new(&st.position[..], goal)
    };

    // 1) Worlds from a CPU device passed to another device (second CPU device, plus GPU if present).
    let d_cpu2 = Device::cpu(&robot).unwrap();
    let err_cpu = crate::plan(
        &d_cpu2,
        &w_cpu,
        &[base_prob.clone()],
        &PlanOptions::default(),
    );
    assert!(
        matches!(err_cpu, Err(Error::Input(_))),
        "mismatched CPU worlds must return Error::Input, got {err_cpu:?}"
    );
    if let Ok(d_gpu) = Device::gpu(&robot) {
        let err_gpu = crate::plan(
            &d_gpu,
            &w_cpu,
            &[base_prob.clone()],
            &PlanOptions::default(),
        );
        assert!(
            matches!(err_gpu, Err(Error::Input(_))),
            "CPU worlds on GPU device must return Error::Input without panicking, got {err_gpu:?}"
        );
    }

    // 2) Nonzero held velocity + invalid constraint hand (and invalid relative_to / holding hand).
    let measured = Some(StartMotion {
        velocity: st.velocity.clone(),
        acceleration: st.acceleration.clone(),
    });
    let bad_hand = PlanProblem {
        start_motion: measured.clone(),
        constraints: vec![HandConstraint::new(Hand(99), Pose::IDENTITY)],
        ..base_prob.clone()
    };
    let res = crate::plan(&d_cpu, &w_cpu, &[bad_hand], &PlanOptions::default());
    assert!(
        matches!(res, Err(Error::Input(_))),
        "invalid constraint hand with measured held velocity must return Error::Input, got {res:?}"
    );

    let bad_rel = PlanProblem {
        start_motion: measured.clone(),
        constraints: vec![HandConstraint {
            relative_to: Some(Hand(99)),
            ..HandConstraint::new(Hand(0), Pose::IDENTITY)
        }],
        ..base_prob.clone()
    };
    let res_rel = crate::plan(&d_cpu, &w_cpu, &[bad_rel], &PlanOptions::default());
    assert!(
        matches!(res_rel, Err(Error::Input(_))),
        "invalid relative_to hand must return Error::Input, got {res_rel:?}"
    );

    let bad_hold = PlanProblem {
        start_motion: measured,
        holding: vec![Held {
            hand: Hand(0),
            object: Obstacle::sphere(glam::Vec3::ZERO, 0.02),
            grasp: Pose::IDENTITY,
            also: vec![Grip {
                hand: Hand(99),
                grasp: Pose::IDENTITY,
            }],
            parts: Vec::new(),
            touch_links: Vec::new(),
            locked: Default::default(),
            spheres: Default::default(),
            carries: Vec::new(),
            payload: None,
        }],
        ..base_prob
    };
    let res_hold = crate::plan(&d_cpu, &w_cpu, &[bad_hold], &PlanOptions::default());
    assert!(
        matches!(res_hold, Err(Error::Input(_))),
        "invalid partner hand in holding must return Error::Input, got {res_hold:?}"
    );
}

#[test]
fn ongoing_completed_source_colliding_goal_reports_goal_collides() {
    use crate::{Obstacle, PlanFailure, PlanOptions, PlanProblem, Trajectory};

    let robot =
        common::planar_carts(&[(0., 0.), (0., 2.)], vec!["cart0".into(), "cart1".into()]).unwrap();
    let d = Device::cpu(&robot).unwrap();
    let c0 = robot.hand_joints(Hand(0));
    let c1 = robot.hand_joints(Hand(1));

    let s0 = robot.default_q().to_vec();
    let mut g0 = s0.clone();
    g0[c0[0]] = 0.8;
    let mut cp0 = s0.repeat(3);
    cp0.extend(s0.iter().zip(&g0).map(|(a, b)| a.midpoint(*b)));
    cp0.extend(g0.repeat(3));
    let source = Trajectory::time(&robot, &cp0, &Default::default()).unwrap();

    // At elapsed == source.duration(), cart0 is already at rest; cart1 starts clear at (0, 2)
    // and aims at (0.8, 2), which directly collides with a world obstacle.
    let start = source.end();
    let mut goal = start.clone();
    goal[c1[0]] = 0.8;
    let obs = Obstacle::sphere(glam::Vec3::new(0.8, 2.0, 0.0), 0.12);
    let w = d.upload(&[World::new(vec![obs])]).unwrap();

    let p = PlanProblem {
        hold: c0,
        ongoing: Some((source.clone(), source.duration())),
        ..PlanProblem::new(start, goal)
    };
    let res = crate::plan(&d, &w, &[p], &PlanOptions::default()).unwrap();
    assert!(
        matches!(res.at(0), Err(PlanFailure::GoalCollides { contacts }) if !contacts.is_empty()),
        "completed ongoing source with colliding goal must report GoalCollides, got {:?}",
        res.at(0)
    );
}
