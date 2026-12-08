//! Independent routes share one collision-checked clock.
#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::{Contact, Device, Hand, Robot, Together, World, WorldId};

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

fn verify(device: &Device, problem: &Together) -> batchplan::Coordinated {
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
    let out = batchplan::together(device, &worlds, std::slice::from_ref(problem))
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
    let conflict = batchplan::together(&d, &w, &[problem])
        .unwrap()
        .remove(0)
        .unwrap_err();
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
    let batch = batchplan::together(&d, &w, &[reversed, problem.clone()]).unwrap();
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
