//! The CPU device runs batched work only on threads it starts itself. This file holds a single
//! test, so no other test starts threads beside it. Threads are counted on Linux and macOS.
#![cfg(any(target_os = "linux", target_os = "macos"))]

#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::rng::Rng;
use batchplan::{
    AttachedObject, Device, IkOptions, IkProblem, Obstacle, PlanOptions, PlanProblem,
    SphereOptions, World, WorldId, sdf,
};
use glam::Vec3;

#[cfg(target_os = "linux")]
fn threads() -> usize {
    std::fs::read_dir("/proc/self/task").unwrap().count()
}

#[cfg(target_os = "macos")]
fn threads() -> usize {
    // SAFETY: `proc_taskinfo` is a C struct of integers, for which all zero bytes are a value.
    let mut info: libc::proc_taskinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_taskinfo>() as i32;
    let pid = std::process::id() as i32;
    // SAFETY: `info` is a writable `proc_taskinfo` of exactly `size` bytes.
    let written =
        unsafe { libc::proc_pidinfo(pid, libc::PROC_PIDTASKINFO, 0, (&raw mut info).cast(), size) };
    assert_eq!(written, size, "proc_pidinfo failed");
    info.pti_threadnum as usize
}

#[test]
fn a_one_thread_device_works_on_its_one_thread() {
    let at_start = threads();
    let robot = common::panda().unwrap();
    let device = Device::cpu_threads(&robot, 1).unwrap();
    assert_eq!(
        threads(),
        at_start + 1,
        "the device starts exactly one worker"
    );
    let mut rng = Rng::new(3);
    let scene: Vec<World> = (0..2).map(|_| common::tabletop(&mut rng)).collect();
    let worlds = device.upload(&scene).unwrap();
    let goals: Vec<IkProblem> = (0..2)
        .map(|w| IkProblem {
            world: WorldId(w),
            ..IkProblem::new(common::grasp_target(&scene[w], &mut rng))
        })
        .collect();
    let ik = batchplan::solve_ik(&device, &worlds, &goals, &IkOptions::default()).unwrap();
    let problems: Vec<PlanProblem> = ik
        .iter()
        .zip(&goals)
        .filter_map(|(solutions, goal)| {
            Some(PlanProblem {
                world: goal.world,
                ..PlanProblem::new(robot.default_q(), solutions?.best())
            })
        })
        .collect();
    assert!(problems.len() >= 2, "{} reaches solved", problems.len());
    let planned = batchplan::plan(&device, &worlds, &problems, &PlanOptions::default()).unwrap();
    let planned: Vec<&[f32]> = planned
        .iter()
        .filter_map(Result::ok)
        .map(|planned| planned.path)
        .collect();
    assert!(planned.len() >= 2, "{} paths planned", planned.len());
    let timed = batchplan::time(&device, &planned, 1.0, &[]).unwrap();
    assert!(timed.iter().all(Result::is_ok));
    // Picking something up mid-task fits its spheres on the calling thread.
    let held = robot
        .attach(&AttachedObject {
            name: "box".into(),
            link: "panda_hand".into(),
            shapes: vec![Obstacle::sphere(Vec3::new(0.0, 0.0, 0.1), 0.03)],
            touch_links: vec!["panda_leftfinger".into(), "panda_rightfinger".into()],
            spheres: SphereOptions {
                budget: Some(4),
                ..Default::default()
            },
            inertial: None,
        })
        .unwrap();
    device.with_robot(&held).unwrap();
    // Which of a table and a ball on it each of a few thousand points lies on, in runs.
    let shapes = [
        Obstacle::cuboid(Vec3::new(0.5, 0.0, -0.02), Vec3::new(0.6, 0.6, 0.02)),
        Obstacle::sphere(Vec3::new(0.5, 0.0, 0.05), 0.05),
    ];
    let points: Vec<Vec3> = (0..4096)
        .map(|i| {
            Vec3::new(
                0.2 + 0.01 * (i % 64) as f32,
                -0.32 + 0.01 * (i / 64) as f32,
                0.0,
            )
        })
        .collect();
    let on = sdf::on_shapes(&device, &shapes, &points, &vec![0.01; points.len()]).unwrap();
    assert!(on.iter().all(Option::is_some));
    assert_eq!(
        threads(),
        at_start + 1,
        "batched work started other threads"
    );
}
