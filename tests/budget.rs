//! Time budgets, and the devices' threads they depend on. Wall-clock times measured beside other
//! tests' threads swing by more than the slack the tests allow, so this file's tests run one at a
//! time, with no other test file beside them. GPU parts are skipped when no adapter is available
//! unless `BATCHPLAN_REQUIRE_GPU=1`.

#[path = "../examples/common/mod.rs"]
mod common;

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use batchplan::glam::Vec3;
use batchplan::{Hand, Obstacle, PlanOptions, PlanProblem, Robot, RobotOptions, World};

const UR5E: &str = "ur5e/ur_description/urdf/ur5e.urdf";

/// Held by each test, so they run one at a time.
static ALONE: Mutex<()> = Mutex::new(());

/// A budget longer than the clock counts is no deadline: a plan to a pose, with an optimized
/// seed, so that its goal IK, its search and its optimization all read the deadline, ends as it
/// does without a budget. Added to the time unchecked, `Duration::MAX` panicked.
#[test]
fn a_budget_longer_than_the_clock_counts_is_no_deadline() {
    let _alone = ALONE.lock().expect("another timed test panicked");
    let robot = common::panda().unwrap();
    let q = robot.default_q().to_vec();
    let mut goal = q.clone();
    goal[0] += 0.5;
    let reach = batchplan::PlanProblem::new(
        q,
        batchplan::Goal::Poses(vec![Some(robot.ee_pose(&goal, Hand(0)))]),
    );
    let patient = PlanOptions {
        seeds: 1,
        time_budget: Some(Duration::MAX),
        ..PlanOptions::default()
    };
    patient.check().expect("any budget");
    for d in common::devices(&robot) {
        let worlds = d.upload(&[batchplan::World::default()]).unwrap();
        let planned = batchplan::plan(&d, &worlds, std::slice::from_ref(&reach), &patient).unwrap();
        assert_eq!(
            planned.iter().filter(Result::is_ok).count(),
            1,
            "{}: {:?}",
            d.name(),
            planned.at(0).err()
        );
    }
}

#[test]
fn the_search_keeps_the_time_budget() {
    let _alone = ALONE.lock().expect("another timed test panicked");
    // A turn of the UR5e's base, its other joints held still, blocked both ways round (the
    // search also tries the goal a turn away) by a box where the hand passes: no path exists, so
    // each search draws all its samples, long enough to cut.
    let robot = Robot::load(common::asset(UR5E), &RobotOptions::default()).unwrap();
    let start = robot.default_q().to_vec();
    let turned = |yaw: f32| {
        let mut q = start.clone();
        q[0] = yaw;
        q
    };
    let in_the_way = |yaw: f32| {
        let hand = robot.ee_pose(&turned(yaw), Hand(0)).position;
        Obstacle::cuboid(hand, Vec3::splat(0.05))
    };
    let scene = vec![World::new(vec![in_the_way(FRAC_PI_4), in_the_way(-PI)])];
    let blocked = PlanProblem {
        hold: (1..robot.dof()).collect(),
        ..PlanProblem::new(start.clone(), turned(FRAC_PI_2))
    };
    let problems = vec![blocked; 64];
    let slow = PlanOptions {
        max_samples: 100_000,
        ..PlanOptions::default()
    };
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let timed = |o: &PlanOptions| {
            let t = Instant::now();
            batchplan::plan(&d, &worlds, &problems, o).unwrap();
            t.elapsed()
        };
        let full = timed(&slow);
        let budget = full / 4;
        let spent = timed(&PlanOptions {
            time_budget: Some(budget),
            ..slow
        });
        eprintln!(
            "{}: full {full:?}, budget {budget:?} -> {spent:?}",
            d.name()
        );
        assert!(
            full > Duration::from_millis(100),
            "{}: the search is too short to cut ({full:?})",
            d.name()
        );
        assert!(
            spent < budget + full / 8,
            "{}: took {spent:?} of a {budget:?} budget",
            d.name()
        );
    }
}

#[test]
fn a_tiny_time_budget_returns_after_at_most_one_more_chunk() {
    let _alone = ALONE.lock().expect("another timed test panicked");
    let robot = common::panda().unwrap();
    let (scene, problems) = common::blocked_reaches(&robot);
    // Its 100 rounds of optimization (13 chunks) last a fast GPU's plan well beyond one chunk.
    let o = PlanOptions {
        seeds: 8,
        ..Default::default()
    };
    for d in common::devices(&robot) {
        let worlds = d.upload(&scene).unwrap();
        let timed = |o: &PlanOptions| {
            let t = Instant::now();
            let result = batchplan::plan(&d, &worlds, &problems, o).unwrap();
            (t.elapsed(), result)
        };
        timed(&o); // warm up
        let (full, _) = timed(&o);
        // A GPU checks the budget between submissions of 8 rounds: one such chunk takes what the
        // plan does but for the optimization, and 8 of its 100 rounds.
        let (searched, _) = timed(&PlanOptions { seeds: 0, ..o });
        let chunk = searched + full.saturating_sub(searched) * 8 / 100;
        let budget = Duration::from_millis(1);
        let (spent, result) = timed(&PlanOptions {
            time_budget: Some(budget),
            ..o
        });
        eprintln!(
            "{}: full {full:?}, searched {searched:?}, one chunk {chunk:?}, budget {budget:?} -> \
             {spent:?}",
            d.name()
        );
        assert!(
            spent < budget + 2 * chunk + Duration::from_millis(20),
            "{}: took {spent:?}",
            d.name()
        );
        assert!(
            spent < full / 2,
            "{}: the budget saved little ({spent:?} of {full:?})",
            d.name()
        );
        assert_eq!(result.iter().len(), problems.len());
        assert!((0..problems.len()).all(|p| result.seeds(p).len() == 1 + o.seeds));
    }
}

/// The GPU device searches on threads of its own: a host keeping rayon's global pool busy does not
/// hold up its plans.
#[test]
fn a_busy_global_pool_does_not_hold_up_gpu_plans() {
    let _alone = ALONE.lock().expect("another timed test panicked");
    let robot = common::panda().unwrap();
    let gpu = match common::gpu(&robot) {
        Ok(gpu) => gpu,
        Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
            return eprintln!("skipping GPU: {e}");
        }
        Err(e) => panic!("no GPU: {e}"),
    };
    let (scene, problems) = common::reaches(&robot);
    let worlds = gpu.upload(&scene).unwrap();
    batchplan::plan(&gpu, &worlds, &problems, &PlanOptions::default()).unwrap();
    let busy = Duration::from_secs(1);
    let started = Instant::now();
    for _ in 0..rayon::current_num_threads() {
        rayon::spawn(move || std::thread::sleep(busy));
    }
    let result = batchplan::plan(&gpu, &worlds, &problems, &PlanOptions::default()).unwrap();
    let spent = started.elapsed();
    assert!(
        spent < busy / 2,
        "planning waited for the global pool: {spent:?}"
    );
    let solved = result.iter().filter(Result::is_ok).count();
    assert!(solved * 2 > problems.len(), "only {solved} solved");
}
