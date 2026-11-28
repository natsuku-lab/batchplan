//! Batched calls build each problem's search on the thread that runs it, so the memory a search
//! grows belongs to that thread's allocator arena. Built on the calling thread, every thread of a
//! batch waited for the caller's arena lock. A normal servo step allocates no more than it did
//! before steps named what they slow for. A global allocator of this file's own counts the
//! calling thread's allocations.

#[path = "../examples/common/mod.rs"]
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use batchplan::glam::Vec3;
use batchplan::rrt::{self, RrtOptions, RrtProblem};
use batchplan::{
    Device, JointState, Obstacle, PlanOptions, Pose, ServoOptions, ServoStatus, World, shortcut,
};

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: every call goes to the system allocator unchanged; only a thread-local count is added.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|a| a.set(a.get() + 1));
        // SAFETY: forwarded unchanged; the caller meets the system allocator's requirements.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; the caller meets the system allocator's requirements.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|a| a.set(a.get() + 1));
        // SAFETY: forwarded unchanged; the caller meets the system allocator's requirements.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations `f` makes on the calling thread.
fn allocations(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    f();
    ALLOCATIONS.with(Cell::get) - before
}

#[test]
fn batches_build_their_searches_on_the_threads_that_run_them() {
    let robot = common::panda().unwrap();
    let (scene, problems) = common::reaches(&robot);
    let device = Device::cpu_threads(&robot, 2).unwrap();
    let worlds = device.upload(&scene).unwrap();
    let (few, many) = (8, 40);
    // The calling thread's allocations per problem beyond the first `few`.
    let per_problem = |small: usize, large: usize| (large - small) as f64 / (many - few) as f64;

    let o = PlanOptions::default();
    let small =
        allocations(|| drop(batchplan::plan(&device, &worlds, &problems[..few], &o).unwrap()));
    let large =
        allocations(|| drop(batchplan::plan(&device, &worlds, &problems[..many], &o).unwrap()));
    let plans = per_problem(small, large);

    let searches: Vec<RrtProblem> = problems[..many]
        .iter()
        .map(|p| RrtProblem {
            world: p.world,
            start: p.start.clone(),
            goals: vec![
                p.goal
                    .joints()
                    .expect("reaches end at configurations")
                    .to_vec(),
            ],
            hold: vec![],
            constraints: vec![],
        })
        .collect();
    let small = allocations(|| {
        drop(rrt::connect(&device, &worlds, &searches[..few], &RrtOptions::default()).unwrap())
    });
    let large = allocations(|| {
        drop(rrt::connect(&device, &worlds, &searches, &RrtOptions::default()).unwrap())
    });
    let searched = per_problem(small, large);

    let found = rrt::connect(&device, &worlds, &searches, &RrtOptions::default()).unwrap();
    let (world, paths): (Vec<u32>, Vec<Vec<f32>>) = searches
        .iter()
        .zip(found.paths)
        .filter_map(|(p, path)| Some((p.world, path?)))
        .unzip();
    assert!(
        paths.len() >= many - 4,
        "{} of {many} searches found a path",
        paths.len()
    );
    let shortcuts = |k: usize| {
        let mut paths = paths[..k].to_vec();
        allocations(|| {
            shortcut::shortcut(
                &device,
                &worlds,
                &world[..k],
                &mut paths,
                &Default::default(),
            )
            .unwrap()
        })
    };
    let shortened = (shortcuts(paths.len()) - shortcuts(few)) as f64 / (paths.len() - few) as f64;

    // Built on their threads: 3, 4 and 1, the results' copies of the problems; built on the
    // calling thread: 32, 16 and 7.
    assert!(
        plans <= 8.0,
        "plan allocates {plans:.1} per problem on the calling thread"
    );
    assert!(
        searched <= 8.0,
        "connect allocates {searched:.1} per problem on the calling thread"
    );
    assert!(
        shortened <= 3.0,
        "shortcut allocates {shortened:.1} per path on the calling thread"
    );
}

/// A normal servo step, the one every control period runs, makes no allocation for what only
/// steps that slow, halt or stall need.
#[test]
fn a_normal_servo_step_allocates_as_before_it_named_contacts() {
    let robot = common::panda().unwrap();
    let device = Device::cpu(&robot).unwrap();
    let start = robot.default_q().to_vec();
    let hand = robot.ee_pose(&start, 0);
    let wall = Obstacle::cuboid(hand.position + Vec3::new(0.3, 0.0, 0.0), Vec3::splat(0.05));
    let worlds = device.upload(&[World::new(vec![wall])]).unwrap();
    let target = Pose::new(hand.position + Vec3::new(0.0, 0.1, 0.0), hand.rotation);
    let state = JointState {
        position: start,
        ..JointState::new(robot.dof())
    };
    let o = ServoOptions::default();
    let step = || batchplan::servo(&device, &worlds, 0, &state, target, &o).unwrap();
    assert_eq!(step().status, ServoStatus::Normal);
    let made = allocations(|| drop(step()));
    // 32, counted before steps that slow or halt named what for and steps at rest could stall: what
    // a normal step adds for either would show here.
    assert!(made <= 32, "a normal servo step allocates {made} times");
}
