//! Executable trajectories: limits hold everywhere along planned paths, sampling a trajectory does
//! not allocate, and `check` refuses unsafe trajectories.

#[path = "../examples/common/mod.rs"]
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use batchplan::rng::Rng;
use batchplan::{
    CollisionWeights, Device, Error, Hand, HandSpeed, Held, IkProblem, Inertial, JointLimits,
    JointState, Near, Obstacle, PlanOptions, PlanProblem, Pose, Robot, RobotOptions, SphereOptions,
    StartMotion, Timing, TorqueOptions, Trajectory, World, WorldId,
};
use glam::{Quat, Vec3};

/// Counts allocations made by the current thread, so other test threads cannot interfere.
struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: every call goes to the system allocator unchanged; only a thread-local count is added.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|a| a.set(a.get() + 1));
        // SAFETY: forwarded unchanged; the caller meets the system allocator's requirements.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; the caller meets the system allocator's requirements.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Collision-free plans from the default pose to IK solutions in tabletop worlds.
fn planned(robot: &Robot, count: usize) -> Vec<Vec<f32>> {
    let cpu = Device::cpu(robot).unwrap();
    let mut rng = Rng::new(31);
    let worlds: Vec<World> = (0..count).map(|_| common::tabletop(&mut rng)).collect();
    let goals: Vec<IkProblem> = worlds
        .iter()
        .enumerate()
        .map(|(i, w)| IkProblem {
            world: WorldId(i),
            ..IkProblem::new(common::grasp_target(w, &mut rng))
        })
        .collect();
    let worlds = cpu.upload(&worlds).unwrap();
    let ik = batchplan::solve_ik(&cpu, &worlds, &goals, &common::fixture_ik()).unwrap();
    let problems: Vec<PlanProblem> = (goals.iter().zip(ik.iter()))
        .filter_map(|(goal, solutions)| {
            Some(PlanProblem {
                world: goal.world,
                ..PlanProblem::new(robot.default_q(), solutions?.best())
            })
        })
        .collect();
    let result = batchplan::plan(&cpu, &worlds, &problems, &PlanOptions::default()).unwrap();
    let paths: Vec<Vec<f32>> = (result.iter().filter_map(Result::ok))
        .map(|planned| planned.path.to_vec())
        .collect();
    assert!(
        paths.len() >= count * 3 / 4,
        "only {} of {count} problems planned",
        paths.len()
    );
    paths
}

#[test]
fn trajectories_stay_within_limits_everywhere() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let limits = [
        robot.max_velocity(),
        robot.max_acceleration(),
        robot.max_jerk(),
    ];
    let mut peak = [0.0f32; 3];
    for path in planned(&robot, 16) {
        let trajectory = Trajectory::time(&robot, &path, &Timing::default()).unwrap();
        trajectory.check(&robot, None).unwrap();
        let dt = trajectory.knot_interval / 64.0;
        let samples = trajectory.sample(1.0 / dt).unwrap();
        let (p, v, a) = (
            &samples.positions,
            &samples.velocities,
            &samples.accelerations,
        );
        assert_eq!(&p[..n], &path[..n], "starts exactly at the start");
        assert_eq!(
            &p[p.len() - n..],
            &path[path.len() - n..],
            "ends exactly at the goal"
        );
        assert!(
            v[..n].iter().chain(&v[v.len() - n..]).all(|&x| x == 0.0),
            "at rest at both ends"
        );
        for i in 0..p.len() {
            let j = i % n;
            // The curve stays in the control points' hull, up to f32 rounding of the blend.
            let excess = (robot.lower()[j] - p[i]).max(p[i] - robot.upper()[j]);
            assert!(excess < 1e-5, "joint {j} leaves its range by {excess}");
            peak[0] = peak[0].max(v[i].abs() / limits[0][j]);
            peak[1] = peak[1].max(a[i].abs() / limits[1][j]);
        }
        // Jerk is constant along each span, so finite differences of acceleration never exceed it.
        // A coarser step keeps f32 cancellation in the accelerations from dominating.
        let coarse_dt = trajectory.knot_interval / 4.0;
        let coarse = trajectory.sample(1.0 / coarse_dt).unwrap().accelerations;
        for i in n..coarse.len() - n {
            peak[2] =
                peak[2].max(((coarse[i] - coarse[i - n]) / coarse_dt).abs() / limits[2][i % n]);
        }
        // The analytic derivatives match finite differences of the samples (away from the ends,
        // where sampling clamps).
        for i in 2 * n..p.len() - 2 * n {
            let fd_v = (p[i + n] - p[i - n]) / (2.0 * dt);
            let fd_a = (v[i + n] - v[i - n]) / (2.0 * dt);
            assert!(
                (fd_v - v[i]).abs() < 2e-3 * limits[0][i % n],
                "velocity off: {} vs {fd_v}",
                v[i]
            );
            assert!(
                (fd_a - a[i]).abs() < 2e-2 * limits[1][i % n],
                "acceleration off: {} vs {fd_a}",
                a[i]
            );
        }
    }
    eprintln!("peak fraction of the velocity, acceleration and jerk limits: {peak:?}");
    assert!(
        peak.iter().all(|&p| p <= 1.0 + 1e-3),
        "a limit is exceeded: {peak:?}"
    );
    // The binding limit is reached: the timing is as fast as the limits allow.
    assert!(
        peak.iter().any(|&p| p > 0.9),
        "no limit is close to binding: {peak:?}"
    );
}

/// Samples of paths that run along each joint's upper, then lower, limit for a stretch, starting
/// and ending at rest: blends of control points at the limit round past it unless each is held to
/// the points it blends.
#[test]
fn samples_of_a_path_along_a_limit_stay_within_it() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let (lower, upper) = (robot.lower(), robot.upper());
    let mut rng = Rng::new(7);
    let mut past = 0.0f32;
    for trial in 0..4 * n {
        let held = trial % n;
        let mut points: Vec<Vec<f32>> = (0..4)
            .map(|_| {
                let q = robot.default_q().iter().enumerate();
                q.map(|(j, &v)| (v + rng.range(-0.3, 0.3)).clamp(lower[j], upper[j]))
                    .collect()
            })
            .collect();
        let limit = if trial < 2 * n {
            upper[held]
        } else {
            lower[held]
        };
        for p in &mut points {
            p[held] = limit;
        }
        let (first, last) = (points[0].clone(), points[3].clone());
        let cp = [vec![first; 3], points, vec![last; 3]].concat().concat();
        let samples = Trajectory::time(&robot, &cp, &Timing::default())
            .unwrap()
            .sample(2000.0)
            .unwrap();
        for q in samples.positions.chunks(n) {
            for j in 0..n {
                past = past.max(q[j] - upper[j]).max(lower[j] - q[j]);
            }
        }
    }
    assert!(past <= 0.0, "a sample lies {past} rad past a limit");
}

/// A call's paths are timed in one call as each is alone, in their order, a path that cannot be
/// timed giving its own error among them.
#[test]
fn many_paths_are_timed_in_one_call_as_each_alone() {
    let robot = common::panda().unwrap();
    let mut paths = planned(&robot, 16);
    paths.insert(3, vec![0.0; 5]);
    let paths: Vec<&[f32]> = paths.iter().map(Vec::as_slice).collect();
    let devices = [
        Device::cpu(&robot).unwrap(),
        Device::cpu_threads(&robot, 3).unwrap(),
    ];
    let half = Timing {
        speed_scale: 0.5,
        ..Timing::default()
    };
    for device in devices {
        let name = device.name();
        for count in [paths.len(), 1, 0] {
            let halves = vec![half.clone(); count];
            let timed = batchplan::time(&device, &paths[..count], &halves).unwrap();
            assert_eq!(timed.len(), count, "{name}");
            for (i, (timed, path)) in timed.iter().zip(&paths).enumerate() {
                match (timed, Trajectory::time(&robot, path, &half)) {
                    (Ok(timed), Ok(alone)) => assert_eq!(*timed, alone, "{name}: path {i}"),
                    (Err(Error::Input(_)), Err(Error::Input(_))) => assert_eq!(i, 3, "{name}"),
                    (timed, alone) => panic!("{name}: path {i}: {timed:?} against {alone:?}"),
                }
            }
        }
        // Each path under its own caps: none, one throughout, one near its end.
        let caps: Vec<Vec<HandSpeed>> = (0..paths.len())
            .map(|i| {
                if paths[i].len() < 7 {
                    return vec![];
                }
                let near = Near {
                    point: robot
                        .ee_pose(&paths[i][paths[i].len() - 7..], Hand(0))
                        .position,
                    radius: 0.1,
                };
                let cap = |near: Option<Near>| HandSpeed {
                    hand: Hand(0),
                    linear: Some(0.1),
                    angular: None,
                    near,
                    tool_offset: None,
                };
                match i % 3 {
                    0 => vec![],
                    1 => vec![cap(None)],
                    _ => vec![cap(Some(near))],
                }
            })
            .collect();
        let timings = |speed_scale: f32| -> Vec<Timing> {
            let each = caps.iter().map(|caps| Timing {
                speed_scale,
                hand_speeds: caps.clone(),
                ..Timing::default()
            });
            each.collect()
        };
        let (full, slowed_down) = (timings(1.0), timings(0.5));
        let (full, half) = (
            batchplan::time(&device, &paths, &full).unwrap(),
            batchplan::time(&device, &paths, &slowed_down).unwrap(),
        );
        let mut slowed = 0;
        for (i, path) in paths.iter().enumerate() {
            let Ok(alone) = Trajectory::time(&robot, path, &timings(1.0)[i]) else {
                assert_eq!(i, 3, "{name}");
                assert!(matches!(full[i], Err(Error::Input(_))), "{name}");
                continue;
            };
            let (full, half) = (full[i].as_ref().unwrap(), half[i].as_ref().unwrap());
            assert_eq!(*full, alone, "{name}: path {i}");
            let half_alone = Trajectory::time(&robot, path, &slowed_down[i]).unwrap();
            assert_eq!(*half, half_alone, "{name}: path {i}");
            let free = Trajectory::time(&robot, path, &Timing::default()).unwrap();
            slowed += usize::from(alone.duration() > free.duration());
            assert_eq!(caps[i].is_empty(), alone == free, "{name}: path {i}");
        }
        assert!(slowed >= 8, "{name}: {slowed} paths slowed by their caps");
        // Timings for some paths only are refused.
        assert!(matches!(
            batchplan::time(&device, &paths, &timings(1.0)[..2]),
            Err(Error::Input(_))
        ));
        // The paths differ, so one's trajectory in another's place would show.
        let timed = batchplan::time(&device, &paths, &[]).unwrap();
        let durations: Vec<f32> = timed.iter().flatten().map(Trajectory::duration).collect();
        assert!(
            durations.windows(2).any(|w| w[0] != w[1]),
            "{name}: {durations:?}"
        );
    }
}

#[test]
fn sampling_does_not_allocate() {
    let robot = common::panda().unwrap();
    let trajectory = Trajectory::time(&robot, &planned(&robot, 4)[0], &Timing::default()).unwrap();
    let mut state = JointState::new(robot.dof());
    let before = ALLOCATIONS.with(Cell::get);
    let mut checksum = 0.0;
    for k in 0..=1000 {
        trajectory.at(trajectory.duration() * k as f32 / 1000.0, &mut state);
        checksum += state.position[0] + state.velocity[0] + state.acceleration[0];
    }
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    assert!(checksum.is_finite());
    assert_eq!(
        allocations, 0,
        "Trajectory::at allocated {allocations} times"
    );
    // The counter does see allocations on this thread.
    let probe = std::hint::black_box(Box::new(1u8));
    assert_eq!(ALLOCATIONS.with(Cell::get) - before, 1);
    drop(probe);
}

#[test]
fn check_rejects_unsafe_trajectories() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let path = &planned(&robot, 4)[0];
    let good = Trajectory::time(&robot, path, &Timing::default()).unwrap();
    good.check(&robot, None).unwrap();
    // Timing refuses what it cannot honour instead of producing an unsafe or empty trajectory.
    for scale in [0.0, -1.0, 1.5, f32::NAN] {
        assert!(
            matches!(
                Trajectory::time(
                    &robot,
                    path,
                    &Timing {
                        speed_scale: scale,
                        ..Timing::default()
                    }
                ),
                Err(Error::Input(_))
            ),
            "speed scale {scale}"
        );
    }
    assert!(
        matches!(
            Trajectory::time(&robot, &path[..6 * n], &Timing::default()),
            Err(Error::Input(_))
        ),
        "six control points"
    );
    assert!(
        matches!(good.sample(0.0), Err(Error::Input(_))),
        "sampling at 0 Hz"
    );
    let points = good.control_points.len() / n;
    let rejects = |t: Trajectory, why: &str| {
        let err = t.check(&robot, None).expect_err(why);
        eprintln!("{why}: {err}");
        assert!(
            matches!(err, Error::Unsafe(_)),
            "{why} is an unsafe trajectory, not {err:?}"
        );
    };

    let mut nan = good.clone();
    nan.control_points[5 * n + 2] = f32::NAN;
    rejects(nan, "a NaN");

    let mut fast = good.clone();
    fast.knot_interval *= 0.8;
    rejects(fast, "running too fast");

    // A long move over few control points, timed to its limits, sped up 10%.
    let mut cp = vec![];
    for q0 in [-2.5, -2.5, -2.5, 0.0, 2.5, 2.5, 2.5] {
        let mut q = robot.default_q().to_vec();
        q[0] = q0;
        cp.extend(q);
    }
    let sweep = Trajectory::time(&robot, &cp, &Timing::default()).unwrap();
    sweep.check(&robot, None).unwrap();
    let mut faster = sweep;
    faster.knot_interval *= 0.9;
    rejects(faster, "a sweep timed to its limits, sped up");

    let mut spike = good.clone();
    spike.control_points[(points / 2) * n] += 0.05;
    rejects(spike, "a jerk spike");

    let mut moving_start = good.clone();
    moving_start.control_points[n] += 0.01;
    rejects(moving_start, "not at rest at the start");

    let mut out_of_range = good.clone();
    out_of_range.control_points[(points / 2) * n + 3] = robot.upper()[3] + 0.1;
    rejects(out_of_range, "leaving a joint range");

    let mut fewer = good;
    fewer.dof = n - 1;
    let err = fewer.check(&robot, None).unwrap_err();
    assert!(matches!(&err, Error::Input(_)), "{err:?}");
}

#[test]
fn time_optimal_timing_beats_uniform_timing_within_the_limits() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let limits = [
        robot.max_velocity(),
        robot.max_acceleration(),
        robot.max_jerk(),
    ];
    // Uniform timing's knot interval: control-point differences over their limits.
    let uniform = |cp: &[f32]| {
        let diff = |k: usize, j: usize, w: &[f32]| {
            w.iter()
                .enumerate()
                .map(|(i, w)| w * cp[(k + i) * n + j])
                .sum::<f32>()
        };
        let weights: [&[f32]; 3] = [&[-1.0, 1.0], &[1.0, -2.0, 1.0], &[-1.0, 3.0, -3.0, 1.0]];
        let points = cp.len() / n;
        let mut h = 0.0f32;
        for (order, w) in weights.iter().enumerate() {
            for (j, limit) in limits[order].iter().enumerate() {
                let largest = (0..=points - w.len())
                    .map(|k| diff(k, j, w).abs())
                    .fold(0.0, f32::max);
                h = h.max((largest / limit).powf(1.0 / (order + 1) as f32));
            }
        }
        h * (points - 3) as f32
    };
    let (mut ratios, mut peak) = (vec![], [0.0f32; 3]);
    for path in planned(&robot, 16) {
        let trajectory = Trajectory::time(&robot, &path, &Timing::default()).unwrap();
        trajectory.check(&robot, None).unwrap();
        ratios.push(trajectory.duration() / uniform(&path));
        // Four times denser than the check samples.
        let dt = trajectory.knot_interval / 256.0;
        let s = trajectory.sample(1.0 / dt).unwrap();
        for i in 0..s.positions.len() {
            let j = i % n;
            peak[0] = peak[0].max(s.velocities[i].abs() / limits[0][j]);
            peak[1] = peak[1].max(s.accelerations[i].abs() / limits[1][j]);
        }
    }
    let mean = ratios.iter().sum::<f32>() / ratios.len() as f32;
    eprintln!(
        "duration against uniform timing: mean {mean:.3}, worst {:.3}; peaks {peak:?}",
        ratios.iter().fold(0.0f32, |m, &r| m.max(r))
    );
    assert!(
        ratios.iter().all(|&r| r <= 1.0 + 1e-5),
        "slower than uniform timing: {ratios:?}"
    );
    assert!(mean < 0.95, "time-optimal timing gains little: {mean}");
    assert!(
        peak.iter().take(2).all(|&p| p <= 1.0),
        "between the checked samples a limit is exceeded: {peak:?}"
    );
}

/// A straight line is timed close to the soonest its slowest joint could cover its distance: the
/// time map is not stretched as a whole for what its smoothing overshoots braking into the end.
#[test]
fn straight_lines_take_little_longer_than_their_slowest_joint_needs() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let (velocity, acceleration) = (robot.max_velocity(), robot.max_acceleration());
    let mut rng = Rng::new(7);
    let (mut ratios, mut cruising) = (vec![], 0);
    for _ in 0..16 {
        // Most of a sweep across the front, long enough to cruise at a velocity limit.
        let start = [-1.2, -0.6, 0.0, -2.2, 0.0, 1.6, 0.8];
        let across = [1.2, -0.4, 0.3, -2.0, 0.3, 1.9, 0.5];
        let part = rng.range(0.7, 1.0);
        let end: Vec<f32> = (0..n)
            .map(|j| start[j] + part * (across[j] - start[j]))
            .collect();
        // Ends tripled, so it rests there; the rest evenly spaced.
        let points: usize = 24;
        let mut path = Vec::with_capacity(points * n);
        for i in 0..points {
            let u = i.saturating_sub(2).min(points - 5) as f32 / (points - 5) as f32;
            path.extend((0..n).map(|j| start[j] + u * (end[j] - start[j])));
        }
        // Rest to rest at the acceleration limit, cruising at the velocity limit if it gets there:
        // no joint can cover its distance sooner.
        let soonest = (0..n)
            .map(|j| {
                let (d, v, a) = ((end[j] - start[j]).abs(), velocity[j], acceleration[j]);
                cruising += usize::from(d > v * v / a);
                if d > v * v / a {
                    d / v + v / a
                } else {
                    2.0 * (d / a).sqrt()
                }
            })
            .fold(0.0, f32::max);
        let trajectory = Trajectory::time(&robot, &path, &Timing::default()).unwrap();
        trajectory.check(&robot, None).unwrap();
        ratios.push(trajectory.duration() / soonest);
    }
    assert!(cruising > 0, "no joint reaches its velocity limit");
    assert!(
        ratios.iter().all(|&r| r >= 1.0),
        "sooner than a joint can move: {ratios:?}"
    );
    // The rest is the jerk limit's: the acceleration cannot change at once.
    assert!(
        ratios.iter().all(|&r| r < 1.19),
        "longer than the limits need: {ratios:?}"
    );
}

#[test]
fn moving_starts_are_timed_from_their_motion_or_refused() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let q0 = robot.default_q().to_vec();
    // Joint 0 at 2 rad/s, on a path that stops 2 mrad later: no deceleration within the limits
    // brakes in time.
    let mut velocity = vec![0.0; n];
    velocity[0] = 2.0;
    let motion = StartMotion {
        velocity,
        acceleration: vec![0.0; n],
    };
    let h0 = 1e-3;
    let mut cp = vec![];
    for k in 0..8 {
        let mut q = q0.clone();
        q[0] += match k {
            0 => -2.0 * h0,
            1 => 0.0,
            _ => 2.0 * h0,
        };
        cp.extend(q);
    }
    let err = Trajectory::time(
        &robot,
        &cp,
        &Timing {
            start: Some(motion),
            ..Timing::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::Unsafe(_)), "{err:?}");
    // Control points that do not continue the motion are an input error.
    let still = StartMotion {
        velocity: vec![0.5; n],
        acceleration: vec![0.0; n],
    };
    assert!(matches!(
        Trajectory::time(
            &robot,
            &cp,
            &Timing {
                start: Some(still),
                ..Timing::default()
            }
        ),
        Err(Error::Input(_))
    ));
    // A path that starts moving cannot be timed as if from rest.
    assert!(matches!(
        Trajectory::time(&robot, &cp, &Timing::default()),
        Err(Error::Input(_))
    ));
}

#[test]
fn replanning_while_moving_is_timed_about_as_fast_as_from_rest() {
    // Halfway along planned motions, at about 3 rad/s, replanned to new goals: the motion must
    // brake and turn first, but is timed as fast as the limits allow, not at the pace the
    // replanned path's first span was fitted to (which took up to 15 times as long).
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let cpu = Device::cpu(&robot).unwrap();
    let worlds = cpu.upload(&[World::default()]).unwrap();
    let mut rng = Rng::new(7);
    let mut random = || common::random_q(&robot, &mut rng);
    let problems: Vec<PlanProblem> = (0..16)
        .map(|_| PlanProblem::new(random(), random()))
        .collect();
    let plans = batchplan::plan(&cpu, &worlds, &problems, &PlanOptions::default()).unwrap();
    let mut state = JointState::new(n);
    let (mut replanned, mut against_rest) = (0, 0.0);
    let solved = (plans.iter().enumerate()).filter_map(|(i, answer)| Some((i, answer.ok()?)));
    for (i, planned) in solved.take(12) {
        let trajectory = Trajectory::time(&robot, planned.path, &Timing::default()).unwrap();
        trajectory.at(0.5 * trajectory.duration(), &mut state);
        let motion = StartMotion {
            velocity: state.velocity.clone(),
            acceleration: state.acceleration.clone(),
        };
        let rest = PlanProblem::new(state.position.clone(), random());
        let moving = PlanProblem {
            start_motion: Some(motion.clone()),
            ..rest.clone()
        };
        let both =
            batchplan::plan(&cpu, &worlds, &[rest, moving], &PlanOptions::default()).unwrap();
        let (Ok(from_rest), Ok(from_moving)) = (both.at(0), both.at(1)) else {
            continue;
        };
        let from_rest = Trajectory::time(&robot, from_rest.path, &Timing::default())
            .unwrap()
            .duration();
        let moving = Trajectory::time(
            &robot,
            from_moving.path,
            &Timing {
                start: Some(motion.clone()),
                ..Timing::default()
            },
        )
        .unwrap();
        moving.check(&robot, Some(&state)).unwrap();
        assert!(
            moving.duration() < 3.0 * from_rest,
            "motion {i}: {} s from its moving start, {from_rest} s from rest",
            moving.duration()
        );
        against_rest += moving.duration() / from_rest;
        replanned += 1;
    }
    assert!(replanned >= 10, "only {replanned} replanned");
    // 1.813 on average. A time map kept on the quarter-density measure alone, never measured at
    // the full density, takes 1.851: the bound sits between.
    let mean = against_rest / replanned as f32;
    assert!(mean < 1.845, "{mean} times as long as from rest on average");
}

#[test]
fn paths_planned_from_a_moving_start_run_from_it() {
    // Replanned from 30%, 50% and 70% of the way along planned motions to new goals: every path
    // `plan` returns is timed from exactly that state and keeps every limit and joint range, even
    // where momentum would carry a joint out of its range in the first span.
    let robots = [
        common::panda().unwrap(),
        Robot::load(
            common::asset("so101/so101_new_calib.urdf"),
            &RobotOptions::default(),
        )
        .unwrap(),
    ];
    for robot in robots {
        let n = robot.dof();
        let cpu = Device::cpu(&robot).unwrap();
        let worlds = cpu.upload(&[World::default()]).unwrap();
        let mut rng = Rng::new(17);
        let mut random = || common::random_q(&robot, &mut rng);
        let problems: Vec<PlanProblem> = (0..160)
            .map(|_| PlanProblem::new(random(), random()))
            .collect();
        let plans = batchplan::plan(&cpu, &worlds, &problems, &PlanOptions::default()).unwrap();
        let mut state = JointState::new(n);
        let (mut moving, mut states) = (vec![], vec![]);
        let solved = plans.iter().filter_map(Result::ok);
        for (k, planned) in solved.take(96).enumerate() {
            let trajectory = Trajectory::time(&robot, planned.path, &Timing::default()).unwrap();
            trajectory.at([0.3, 0.5, 0.7][k % 3] * trajectory.duration(), &mut state);
            let motion = StartMotion {
                velocity: state.velocity.clone(),
                acceleration: state.acceleration.clone(),
            };
            moving.push(PlanProblem {
                start_motion: Some(motion),
                ..PlanProblem::new(state.position.clone(), random())
            });
            states.push(state.clone());
        }
        let replans = batchplan::plan(&cpu, &worlds, &moving, &PlanOptions::default()).unwrap();
        let solved: Vec<_> = (replans.iter().enumerate())
            .filter_map(|(i, answer)| Some((i, answer.ok()?)))
            .collect();
        assert!(
            solved.len() >= moving.len() * 3 / 4,
            "only {} of {} replanned",
            solved.len(),
            moving.len()
        );
        for (i, planned) in solved {
            let motion = moving[i].start_motion.as_ref().unwrap();
            let trajectory = Trajectory::time(
                &robot,
                planned.path,
                &Timing {
                    start: Some(motion.clone()),
                    ..Timing::default()
                },
            )
            .unwrap();
            if let Err(e) = trajectory.check(&robot, Some(&states[i])) {
                panic!("replan {i}: {e}");
            }
        }
        // So does every seed trajectory optimization keeps.
        let o = PlanOptions {
            seeds: 2,
            ..Default::default()
        };
        let optimized = batchplan::plan(&cpu, &worlds, &moving[..32], &o).unwrap();
        for index in 0..optimized.iter().len() {
            assert!(
                optimized
                    .seeds(index)
                    .all(|s| s.path.is_empty() || s.length.is_finite()),
                "replan {index}: a seed keeps its measured length even if its timing fails"
            );
        }
        let kept = (0..optimized.iter().len()).flat_map(|index| {
            (optimized.seeds(index).enumerate())
                .filter(|(_, planned)| planned.valid)
                .map(move |(seed, planned)| (index, seed, planned.path))
        });
        for (index, seed, path) in kept {
            let motion = moving[index].start_motion.as_ref().unwrap();
            let trajectory = Trajectory::time(
                &robot,
                path,
                &Timing {
                    start: Some(motion.clone()),
                    ..Timing::default()
                },
            )
            .unwrap();
            if let Err(e) = trajectory.check(&robot, Some(&states[index])) {
                panic!("replan {index}, seed {seed}: {e}");
            }
        }
    }
}

#[test]
fn a_moving_start_is_timed_where_a_coarse_measure_finds_no_map() {
    // A path `plan` returned for the SO-101 from halfway along a motion (seed 17's 23rd replan in
    // `paths_planned_from_a_moving_start_run_from_it`). Turning candidates down at a quarter of
    // the checking density alone steers the timing away from every map that fits.
    let robot = Robot::load(
        common::asset("so101/so101_new_calib.urdf"),
        &RobotOptions::default(),
    )
    .unwrap();
    let state = JointState {
        position: vec![
            0.3351964,
            -0.82430524,
            0.24536689,
            -0.71683973,
            1.3519034,
            0.6695086,
        ],
        velocity: vec![
            1.0468822, 1.4234978, 1.343335, -1.3973533, 2.6722677, -1.9513334,
        ],
        acceleration: vec![
            -0.031902675,
            -0.043385915,
            -0.040934008,
            0.042589433,
            -0.08144881,
            0.05946624,
        ],
    };
    #[rustfmt::skip] // one control point per row
    let path = [
        -0.22735098, -1.5892296, -0.4764807, 0.03403575, -0.084054455, 1.7180675,
        0.3367152, -0.82223976, 0.24731562, -0.7188673, 1.355781, 0.6666776,
        0.8916687, -0.06764277, 0.9594195, -1.459605, 2.7723513, -0.36772642,
        0.33694562, -0.71867406, 0.19489802, -0.7650671, 1.285549, 0.6531232,
        0.2518697, -0.72754353, 0.03119972, -0.69898456, 0.9951236, 0.79812276,
        0.22435135, -0.659929, -0.057733312, -0.70893735, 0.8528402, 0.8360644,
        0.187403, -0.6051369, -0.15876673, -0.70630324, 0.6864857, 0.891583,
        0.15045464, -0.5503448, -0.25980014, -0.70366913, 0.52013135, 0.9471016,
        0.11350629, -0.49555272, -0.36083353, -0.701035, 0.35377687, 1.0026202,
        0.076557934, -0.4407606, -0.46186697, -0.6984009, 0.1874224, 1.0581388,
        0.039609578, -0.3859685, -0.56290036, -0.69576675, 0.021067973, 1.1136575,
        0.0026612019, -0.3311764, -0.6639338, -0.69313264, -0.14528643, 1.1691761,
        -0.03428713, -0.27638435, -0.76496714, -0.69049853, -0.31164074, 1.2246946,
        -0.07123551, -0.22159225, -0.8660006, -0.6878644, -0.47799528, 1.2802132,
        -0.10818383, -0.1668002, -0.9670339, -0.68523026, -0.6443497, 1.3357319,
        -0.14513218, -0.112008095, -1.0680672, -0.68259615, -0.810704, 1.3912504,
        -0.18208054, -0.05721599, -1.1691008, -0.67996204, -0.9770586, 1.446769,
        -0.21902892, -0.0024238816, -1.2701341, -0.67732793, -1.1434128, 1.5022876,
        -0.25597724, 0.05236822, -1.3711675, -0.6746938, -1.3097675, 1.5578063,
        -0.29292563, 0.10716028, -1.4722009, -0.67205966, -1.4761219, 1.6133249,
        -0.33050013, 0.16288093, -1.5749465, -0.6693809, -1.6452954, 1.6697843,
        -0.36682236, 0.21674442, -1.6742678, -0.66679144, -1.8088307, 1.7243621,
        -0.36682236, 0.21674442, -1.6742678, -0.66679144, -1.8088307, 1.7243621,
        -0.36682236, 0.21674442, -1.6742678, -0.66679144, -1.8088307, 1.7243621,
    ];
    let motion = StartMotion {
        velocity: state.velocity.clone(),
        acceleration: state.acceleration.clone(),
    };
    let trajectory = Trajectory::time(
        &robot,
        &path,
        &Timing {
            start: Some(motion),
            ..Timing::default()
        },
    )
    .unwrap();
    trajectory.check(&robot, Some(&state)).unwrap();
}

#[test]
fn a_moving_start_keeps_its_limits_between_the_samples_checked() {
    // A path `plan` returned for the SO-101 from 15% of the way along a motion. Its timing keeps
    // the limits at every sample `check` reads. Where it crosses the path's knots,
    // acceleration has a corner and jerk jumps: held only at evenly spaced samples, or with one
    // sample at each crossing rather than one either side, its jerk reaches 1.038 times a limit.
    let robot = Robot::load(
        common::asset("so101/so101_new_calib.urdf"),
        &RobotOptions::default(),
    )
    .unwrap();
    let motion = StartMotion {
        velocity: vec![
            0.24729584,
            0.25957254,
            -0.6956112,
            0.7756721,
            -0.19901524,
            -0.19785903,
        ],
        acceleration: vec![
            1.1482126,
            1.2052137,
            -3.2297754,
            3.6015053,
            -0.9240415,
            -0.91867447,
        ],
    };
    #[rustfmt::skip] // one control point per row
    let path = [
        0.25124088, 0.3646535, 0.85718244, -1.0552261, -0.61234355, 1.0622548,
        0.2607916, 0.37467834, 0.83031774, -1.0252695, -0.6200297, 1.0546134,
        0.44307217, 0.566008, 0.31758595, -0.45352513, -0.7667228, 0.9087724,
        0.24289702, 0.43632713, 0.654251, -0.8623696, -0.59685236, 0.9772505,
        0.19621414, 0.46775845, 0.55916214, -0.7897677, -0.5505072, 0.922921,
        0.14953128, 0.49918973, 0.46407327, -0.7171658, -0.504162, 0.8685915,
        0.10284838, 0.53062105, 0.36898434, -0.6445639, -0.45781678, 0.8142619,
        0.0561655, 0.56205237, 0.27389544, -0.571962, -0.4114716, 0.75993234,
        0.009482652, 0.5934837, 0.17880666, -0.4993601, -0.36512646, 0.7056029,
        -0.037200212, 0.624915, 0.08371776, -0.42675823, -0.3187813, 0.6512733,
        -0.08388314, 0.6563463, -0.011371195, -0.35415626, -0.27243605, 0.59694374,
        -0.13056603, 0.68777764, -0.106460094, -0.28155434, -0.22609088, 0.54261416,
        -0.1772489, 0.71920896, -0.201549, -0.20895243, -0.17974567, 0.4882846,
        -0.22393176, 0.7506403, -0.29663783, -0.13635051, -0.1334005, 0.43395507,
        -0.2706146, 0.7820716, -0.39172655, -0.06374872, -0.087055385, 0.37962562,
        -0.3172975, 0.8135029, -0.4868155, 0.008853257, -0.04071021, 0.32529604,
        -0.36398032, 0.8449342, -0.58190435, 0.08145505, 0.0056349635, 0.27096653,
        -0.41066328, 0.8763656, -0.6769934, 0.1540572, 0.051980257, 0.2166369,
        -0.45734617, 0.90779686, -0.77208227, 0.226659, 0.09832543, 0.16230732,
        -0.50402904, 0.9392282, -0.8671712, 0.29926103, 0.1446706, 0.10797775,
        -0.550712, 0.9706595, -0.96226007, 0.37186283, 0.19101578, 0.053648233,
        -0.5973948, 1.0020908, -1.0573488, 0.4444648, 0.23736095, -0.0006812662,
        -0.5973948, 1.0020908, -1.0573488, 0.4444648, 0.23736095, -0.0006812662,
        -0.5973948, 1.0020908, -1.0573488, 0.4444648, 0.23736095, -0.0006812662,
    ];
    let trajectory = Trajectory::time(
        &robot,
        &path,
        &Timing {
            start: Some(motion),
            ..Timing::default()
        },
    )
    .unwrap();
    // Jerk by differences of acceleration: finer steps than these read f32 rounding.
    let (samples, mut state) = (4_000, JointState::new(robot.dof()));
    let step = trajectory.duration() / samples as f32;
    let (mut acceleration, mut jerk) = (0.0f32, 0.0f32);
    let mut last: Option<Vec<f32>> = None;
    for sample in 0..=samples {
        trajectory.at(step * sample as f32, &mut state);
        for (j, a) in state.acceleration.iter().enumerate() {
            acceleration = acceleration.max(a.abs() / robot.max_acceleration()[j]);
            if let Some(last) = &last {
                jerk = jerk.max(((a - last[j]) / step).abs() / robot.max_jerk()[j]);
            }
        }
        last = Some(state.acceleration.clone());
    }
    assert!(
        jerk > 0.9,
        "the path does not come near a jerk limit: {jerk}"
    );
    assert!(
        acceleration < 1.001,
        "{acceleration} times an acceleration limit"
    );
    assert!(jerk < 1.001, "{jerk} times a jerk limit");
}

#[test]
fn a_replan_keeps_the_start_only_the_timings_second_pass_fits() {
    // Two UR5e replans from fast starts among posts whose spline follows the start motion only
    // once it stops at every waypoint, and then only by the timing's second pass at the first
    // knot interval tried: left out there, neither is planned.
    let ur5e = Robot::load(
        common::asset("ur5e/ur_description/urdf/ur5e.urdf"),
        &RobotOptions::default(),
    )
    .unwrap();
    let cpu = Device::cpu(&ur5e).unwrap();
    let (scene, _) = common::far_reaches(&ur5e, &cpu, 4, /* above_table */ true);
    let worlds = cpu.upload(&scene).unwrap();
    let cases = [
        (
            1,
            [
                -6.0853887, -1.1014895, 0.9422271, -6.1463857, -4.681736, -3.8040044,
            ],
            [
                0.057526644,
                0.38948536,
                -0.08450991,
                -0.8712345,
                -0.8916578,
                -0.41459402,
            ],
            [
                -3.190817, 5.4199834, -0.5299742, 5.873759, 1.9869857, 1.662416,
            ],
        ),
        (
            3,
            [
                6.1318765, -2.096115, 1.3915989, -3.4039252, -4.8458357, -1.5567546,
            ],
            [
                0.5194375,
                -0.8530892,
                -0.8761967,
                -0.09256578,
                -2.7561107,
                -1.8844876,
            ],
            [
                3.9170928, -3.049145, 2.2163622, -3.614392, 5.3634467, 0.3522582,
            ],
        ),
    ];
    for (world, start, velocity, goal) in cases {
        let state = JointState {
            position: start.to_vec(),
            velocity: velocity.to_vec(),
            acceleration: vec![0.0; 6],
        };
        let motion = StartMotion {
            velocity: state.velocity.clone(),
            acceleration: state.acceleration.clone(),
        };
        let problem = PlanProblem {
            start_motion: Some(motion.clone()),
            world: WorldId(world),
            ..PlanProblem::new(start.to_vec(), goal.to_vec())
        };
        let plans = batchplan::plan(&cpu, &worlds, &[problem], &PlanOptions::default()).unwrap();
        let path = plans
            .at(0)
            .unwrap_or_else(|why| panic!("world {world}: {why}"))
            .path;
        let trajectory = Trajectory::time(
            &ur5e,
            path,
            &Timing {
                start: Some(motion.clone()),
                ..Timing::default()
            },
        )
        .unwrap();
        trajectory.check(&ur5e, Some(&state)).unwrap();
    }
}

#[test]
fn scaled_limits_slow_every_motion() {
    let robot = common::panda().unwrap();
    // Half speed: velocity by a half, acceleration by its square, jerk by its cube.
    let scaled = |velocity, acceleration, jerk| RobotOptions {
        velocity_scale: velocity,
        acceleration_scale: acceleration,
        jerk_scale: jerk,
        ..common::panda_options()
    };
    let slow = Robot::load(
        common::asset("franka/franka_panda.urdf"),
        &scaled(0.5, 0.25, 0.125),
    )
    .unwrap();
    for j in 0..robot.dof() {
        assert_eq!(slow.max_velocity()[j], 0.5 * robot.max_velocity()[j]);
        assert_eq!(
            slow.max_acceleration()[j],
            0.25 * robot.max_acceleration()[j]
        );
        assert_eq!(slow.max_jerk()[j], 0.125 * robot.max_jerk()[j]);
    }
    for path in planned(&robot, 8) {
        let (fast, slow_trajectory) = (
            Trajectory::time(&robot, &path, &Timing::default()).unwrap(),
            Trajectory::time(&slow, &path, &Timing::default()).unwrap(),
        );
        slow_trajectory.check(&slow, None).unwrap();
        let ratio = slow_trajectory.duration() / fast.duration();
        assert!(
            (ratio - 2.0).abs() < 0.02,
            "half the limits took {ratio} times as long"
        );
        // Half the speed scale stretches time by two exactly.
        let half = Trajectory::time(
            &robot,
            &path,
            &Timing {
                speed_scale: 0.5,
                ..Timing::default()
            },
        )
        .unwrap();
        assert!((half.duration() - 2.0 * fast.duration()).abs() < 1e-5 * fast.duration());
        half.check(&robot, None).unwrap();
    }
    for bad in [
        scaled(0.0, 1.0, 1.0),
        scaled(1.0, 1.5, 1.0),
        scaled(1.0, 1.0, f32::NAN),
    ] {
        assert!(matches!(
            Robot::load(common::asset("franka/franka_panda.urdf"), &bad),
            Err(Error::Load { .. })
        ));
    }
}

/// How the frame `tool` in the hand's moves along `trajectory`: the fastest it moves and turns,
/// and how far, from central differences of its pose sampled 64 times per knot interval.
fn hand_motion(robot: &Robot, trajectory: &Trajectory, tool: Pose) -> ([f32; 2], [f32; 2]) {
    let dt = trajectory.knot_interval / 64.0;
    let samples = trajectory.sample(1.0 / dt).unwrap();
    let poses: Vec<_> = samples
        .positions
        .chunks(robot.dof())
        .map(|q| robot.ee_pose(q, Hand(0)).mul_pose(tool))
        .collect();
    let (mut peaks, mut totals) = ([0.0f32; 2], [0.0f32; 2]);
    for w in poses.windows(3) {
        let moved = w[2].position.distance(w[0].position);
        // From the difference's vector part: acos loses small angles to f32 rounding.
        let turned = 2.0
            * (w[0].rotation.inverse() * w[2].rotation)
                .xyz()
                .length()
                .asin();
        for (i, change) in [moved, turned].into_iter().enumerate() {
            peaks[i] = peaks[i].max(change / (2.0 * dt));
            totals[i] += change / 2.0;
        }
    }
    (peaks, totals)
}

/// The Panda's hand turning 1.6 rad about its own z axis, on its last joint alone, from the ready
/// pose, in 16 spans as a planned path has them, and the tip of a tool 30 cm long it holds side
/// on, in the hand's frame: the hand's frame stays where it is while the tip sweeps an arc.
fn turning_in_place(robot: &Robot) -> (Vec<f32>, Pose) {
    let start = robot.default_q();
    let last = robot.dof() - 1;
    let points = (0..19).map(|k| {
        let mut q = start.to_vec();
        q[last] += 1.6 * (k.clamp(2, 16) - 2) as f32 / 14.0;
        q
    });
    let tip = Pose::new(Vec3::new(0.3, 0.0, 0.0), Quat::from_rotation_y(FRAC_PI_2));
    (points.flatten().collect(), tip)
}

/// Caps on the hand's speed and turning hold and bind along planned paths, at full speed and
/// slowed, as does a cap at a tool's tip, which the hand's turning swings as the hand moves; a cap
/// at the tip holds the tip, where the hand turns in place, under it.
#[test]
fn hand_speed_caps_hold_and_bind() {
    let robot = common::panda().unwrap();
    let paths = planned(&robot, 8);
    let (turn, tip) = turning_in_place(&robot);
    let mut ratios = vec![];
    for path in &paths {
        // Each cap alone, then both, at half how fast the joints' limits alone move the hand.
        let fastest = Trajectory::time(&robot, path, &Timing::default()).unwrap();
        let [linear, angular] = hand_motion(&robot, &fastest, Pose::IDENTITY)
            .0
            .map(|peak| peak / 2.0);
        assert!(linear > 0.1 && angular > 0.1, "the hand barely moves");
        let caps = [
            [Some(linear), None],
            [None, Some(angular)],
            [Some(linear), Some(angular)],
        ];
        for [linear, angular] in caps {
            let speed = HandSpeed {
                hand: Hand(0),
                linear,
                angular,
                near: None,
                tool_offset: None,
            };
            let cap = [linear, angular].map(|cap| cap.unwrap_or(f32::INFINITY));
            // Slowed to half, the joints slow and the hand keeps the same caps: at its peak, as
            // fast as at full speed.
            for speed_scale in [1.0, 0.5] {
                let timing = Timing {
                    speed_scale,
                    hand_speeds: vec![speed],
                    ..Timing::default()
                };
                let trajectory = Trajectory::time(&robot, path, &timing).unwrap();
                trajectory.check(&robot, None).unwrap();
                let (peaks, totals) = hand_motion(&robot, &trajectory, Pose::IDENTITY);
                if speed_scale == 1.0 {
                    // The least time the hand's travel and turn take at its caps.
                    let at_caps = (totals[0] / cap[0]).max(totals[1] / cap[1]);
                    ratios.push(trajectory.duration() / at_caps);
                }
                assert!(
                    peaks.iter().zip(cap).all(|(p, c)| *p <= c * (1.0 + 1e-3)),
                    "under caps {cap:?} at {speed_scale} the hand reaches {peaks:?}"
                );
                assert!(
                    peaks.iter().zip(cap).any(|(p, c)| *p > 0.9 * c),
                    "no cap of {cap:?} is close to binding at {speed_scale}: {peaks:?}"
                );
            }
        }
        let cap = hand_motion(&robot, &fastest, tip).0[0] / 2.0;
        let at_tip = HandSpeed {
            hand: Hand(0),
            linear: Some(cap),
            angular: None,
            near: None,
            tool_offset: Some(tip),
        };
        let trajectory = Trajectory::time(
            &robot,
            path,
            &Timing {
                hand_speeds: vec![at_tip],
                ..Timing::default()
            },
        )
        .unwrap();
        let peak = hand_motion(&robot, &trajectory, tip).0[0];
        assert!(
            peak <= cap * (1.0 + 1e-3) && peak > 0.9 * cap,
            "capped at {cap} m/s, the tip reaches {peak}"
        );
    }
    let mean = ratios.iter().sum::<f32>() / ratios.len() as f32;
    eprintln!("duration against the caps' whole way: mean {mean:.3}");
    // Stretching the joints' timing until the hand keeps its caps averages about 1.5.
    assert!(
        mean < 1.35,
        "the caps slow the motion more than they need: {mean}"
    );
    // A hand with neither cap is timed as the joints alone allow.
    let uncapped = HandSpeed {
        hand: Hand(0),
        linear: None,
        angular: None,
        near: None,
        tool_offset: None,
    };
    for path in &paths {
        assert_eq!(
            Trajectory::time(
                &robot,
                path,
                &Timing {
                    hand_speeds: vec![uncapped],
                    ..Timing::default()
                }
            )
            .unwrap(),
            Trajectory::time(&robot, path, &Timing::default()).unwrap()
        );
    }
    // A hand turning about its own frame holding a tool: capped at the tool's tip, the tip keeps
    // under the cap; capped at the hand's frame, which stands still, the tip sweeps as fast as the
    // wrist turns.
    let free = Trajectory::time(&robot, &turn, &Timing::default()).unwrap();
    let [moved, turned] = hand_motion(&robot, &free, Pose::IDENTITY).0;
    assert!(
        moved < 1e-3 && turned > 1.0,
        "the hand moves at {moved} m/s and turns at {turned} rad/s"
    );
    let capped = |tool_offset: Option<Pose>| HandSpeed {
        hand: Hand(0),
        linear: Some(0.1),
        angular: None,
        near: None,
        tool_offset,
    };
    let tip_speed = |tool_offset: Option<Pose>| {
        let speed = capped(tool_offset);
        let trajectory = Trajectory::time(
            &robot,
            &turn,
            &Timing {
                hand_speeds: vec![speed],
                ..Timing::default()
            },
        )
        .unwrap();
        trajectory.check(&robot, None).unwrap();
        hand_motion(&robot, &trajectory, tip).0[0]
    };
    let (at_tip, at_hand) = (tip_speed(Some(tip)), tip_speed(None));
    assert!(
        at_tip <= 0.1 * (1.0 + 1e-3) && at_tip > 0.09,
        "capped at the tip, the tip moves at {at_tip} m/s"
    );
    assert!(
        at_hand > 0.4,
        "capped at the hand, the tip moves at {at_hand} m/s"
    );
    let stretched = Pose {
        rotation: tip.rotation * 2.0,
        ..tip
    };
    assert!(matches!(
        Trajectory::time(
            &robot,
            &turn,
            &Timing {
                hand_speeds: vec![capped(Some(stretched))],
                ..Timing::default()
            }
        ),
        Err(Error::Input(_))
    ));
    let bad = [
        (1, 0.2, 0.5),
        (0, 0.0, 0.5),
        (0, 0.2, f32::NAN),
        (0, f32::INFINITY, 0.5),
        (0, 0.2, f32::INFINITY),
    ];
    for (hand, linear, angular) in bad {
        let speed = HandSpeed {
            hand: Hand(hand),
            linear: Some(linear),
            angular: Some(angular),
            near: None,
            tool_offset: None,
        };
        assert!(matches!(
            Trajectory::time(
                &robot,
                &paths[0],
                &Timing {
                    hand_speeds: vec![speed],
                    ..Timing::default()
                }
            ),
            Err(Error::Input(message)) if !(linear.is_infinite() || angular.is_infinite()) || message.contains("inf")
        ));
    }
}

/// How fast the frame `speed` caps moves along `trajectory` (its hand's, or its `tool_offset` in
/// it), 256 times per knot interval, and whether it is within the cap's `near` there, so the
/// ball's very edge is measured. A sample's speed is read from its joint velocities: the frame's
/// positions 5 ms of that motion either side of the sample, far enough apart for single precision.
fn hand_speeds(robot: &Robot, trajectory: &Trajectory, speed: &HandSpeed) -> Vec<(bool, f32)> {
    let n = robot.dof();
    let near = speed.near.expect("a cap near a point");
    let tool = speed.tool_offset.unwrap_or(Pose::IDENTITY);
    let samples = trajectory.sample(256.0 / trajectory.knot_interval).unwrap();
    let states = samples
        .positions
        .chunks(n)
        .zip(samples.velocities.chunks(n));
    let h = 0.005;
    let each = states.map(|(q, dq)| {
        let moved = |by: f32| -> Vec3 {
            let q: Vec<f32> = q.iter().zip(dq).map(|(q, dq)| q + by * dq).collect();
            robot.ee_pose(&q, speed.hand).mul_pose(tool).position
        };
        let inside = moved(0.0).distance(near.point) <= near.radius;
        (inside, moved(h).distance(moved(-h)) / (2.0 * h))
    });
    each.collect()
}

/// The fastest the hand moves within the ball (`true`) or outside it.
fn peak(speeds: &[(bool, f32)], inside: bool) -> f32 {
    let of = speeds.iter().filter(|(i, _)| *i == inside);
    of.map(|(_, v)| *v).fold(0.0, f32::max)
}

/// A ball the hand only clips, or one a few millimeters across, slows the hand while it is
/// inside and the motion by no more than a stop there would: the cap is neither missed where the
/// hand crosses between two of the timing's samples nor answered by slowing the whole motion.
#[test]
fn a_ball_the_hand_only_clips_slows_it_there_alone() {
    let robot = common::panda().unwrap();
    let cap = 0.05;
    let (mut clipped, mut fast) = (0, 0);
    for path in &planned(&robot, 8)[..4] {
        let free = Trajectory::time(&robot, path, &Timing::default()).unwrap();
        let whole = HandSpeed {
            hand: Hand(0),
            linear: Some(cap),
            angular: None,
            near: None,
            tool_offset: None,
        };
        let throughout = Trajectory::time(
            &robot,
            path,
            &Timing {
                hand_speeds: vec![whole],
                ..Timing::default()
            },
        )
        .unwrap();
        let dt = free.knot_interval / 64.0;
        let at: Vec<Vec3> = free
            .sample(1.0 / dt)
            .unwrap()
            .positions
            .chunks(robot.dof())
            .map(|q| robot.ee_pose(q, Hand(0)).position)
            .collect();
        for tenth in 2..9 {
            // A ball beside the path where the hand is after this share of the motion, reaching
            // across it by a hundredth or a thousandth of its radius.
            let k = at.len() * tenth / 10;
            let along = (at[k + 1] - at[k - 1]).normalize();
            let aside = along.any_orthonormal_vector();
            for (radius, depth) in [(0.005, 0.999), (0.01, 0.99), (0.05, 0.99)] {
                let near = Near {
                    point: at[k] + aside * depth * radius,
                    radius,
                };
                let speed = HandSpeed {
                    near: Some(near),
                    ..whole
                };
                let zoned = Trajectory::time(
                    &robot,
                    path,
                    &Timing {
                        hand_speeds: vec![speed],
                        ..Timing::default()
                    },
                )
                .unwrap();
                zoned.check(&robot, None).unwrap();
                let speeds = hand_speeds(&robot, &zoned, &speed);
                if !speeds.iter().any(|(inside, _)| *inside) {
                    continue;
                }
                clipped += 1;
                fast += usize::from(peak(&speeds, false) > 4.0 * cap);
                let within = peak(&speeds, true);
                assert!(
                    within <= cap * (1.0 + 1e-3),
                    "{within} m/s inside a ball of {radius} m clipped by {depth}"
                );
                let (zoned, free, throughout) =
                    (zoned.duration(), free.duration(), throughout.duration());
                // Slowing for the ball costs no more than stopping there and starting again, with
                // the ball's width at the cap: far from what capping the whole motion costs.
                assert!(
                    zoned > free
                        && zoned < 2.0 * free + 2.0 * radius / cap
                        && zoned < 0.5 * throughout,
                    "{zoned} s past a ball of {radius} m, {free} s without, {throughout} s capped throughout"
                );
            }
        }
    }
    assert!(
        clipped >= 60 && fast >= 40,
        "{clipped} balls clipped, {fast} at speed"
    );
}

/// A cap near a point holds for the hand it names: on two arms, the second hand arrives slowly
/// at its goal while the first stands still elsewhere.
#[test]
fn a_hand_speed_near_a_point_follows_its_own_hand() {
    let robot = common::two_pandas().unwrap();
    let n = robot.dof();
    let cpu = Device::cpu(&robot).unwrap();
    let worlds = cpu.upload(&[World::default()]).unwrap();
    let start = robot.default_q().to_vec();
    let mut goal = start.clone();
    let joints = robot.hand_joints(Hand(1));
    goal[joints[0]] += 0.8;
    goal[joints[3]] += 0.5;
    let problem = PlanProblem::new(&start[..], &goal[..]);
    let planned = batchplan::plan(&cpu, &worlds, &[problem], &PlanOptions::default()).unwrap();
    let path = planned.at(0).expect("a free motion plans").path;
    let still = [&start, &goal].map(|q| robot.ee_pose(q, Hand(0)).position);
    assert!(still[0].distance(still[1]) < 1e-6, "the first hand moves");
    let near = Near {
        point: robot.ee_pose(&path[path.len() - n..], Hand(1)).position,
        radius: 0.08,
    };
    let speed = HandSpeed {
        hand: Hand(1),
        linear: Some(0.03),
        angular: None,
        near: Some(near),
        tool_offset: None,
    };
    let trajectory = Trajectory::time(
        &robot,
        path,
        &Timing {
            hand_speeds: vec![speed],
            ..Timing::default()
        },
    )
    .unwrap();
    let speeds = hand_speeds(&robot, &trajectory, &speed);
    let (within, outside) = (peak(&speeds, true), peak(&speeds, false));
    assert!(
        within <= speed.linear.unwrap() * (1.0 + 1e-3) && within > 0.9 * speed.linear.unwrap(),
        "the second hand arrives at {within} m/s under a cap of {}",
        speed.linear.unwrap()
    );
    assert!(
        outside > 4.0 * speed.linear.unwrap(),
        "{outside} m/s on the way"
    );
}

/// A cap that holds near a point slows the hand there and nowhere else: a planned motion arrives
/// at its goal under the cap, runs as fast as the joints allow before that, and takes little more
/// than the capped stretch adds. At a tool's tip, it holds where the tip is near the point, though
/// the hand is not.
#[test]
fn a_hand_speed_near_a_point_holds_there_alone() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let cap = 0.05;
    // A ball around each path's goal, which the hand enters, and one around its start, which it
    // leaves: the timing slows for a ball from either side.
    let mut zoned_paths = [0; 2];
    for path in &planned(&robot, 8) {
        let ends = [&path[path.len() - n..], &path[..n]];
        let speed = |near: Option<Near>| HandSpeed {
            hand: Hand(0),
            linear: Some(cap),
            angular: None,
            near,
            tool_offset: None,
        };
        let free = Trajectory::time(&robot, path, &Timing::default()).unwrap();
        let whole = Trajectory::time(
            &robot,
            path,
            &Timing {
                hand_speeds: vec![speed(None)],
                ..Timing::default()
            },
        )
        .unwrap();
        for (end, q) in ends.into_iter().enumerate() {
            let near = Near {
                point: robot.ee_pose(q, Hand(0)).position,
                radius: 0.1,
            };
            let zoned = Trajectory::time(
                &robot,
                path,
                &Timing {
                    hand_speeds: vec![speed(Some(near))],
                    ..Timing::default()
                },
            )
            .unwrap();
            zoned.check(&robot, None).unwrap();
            let speeds = hand_speeds(&robot, &zoned, &speed(Some(near)));
            let (within, outside) = (peak(&speeds, true), peak(&speeds, false));
            assert!(
                within <= cap * (1.0 + 1e-3),
                "end {end}: {within} m/s in the ball under a cap of {cap}"
            );
            assert!(
                within > 0.9 * cap,
                "end {end}: the cap does not bind: {within} m/s"
            );
            // The hand's travel inside the ball at the cap: what the cap must add, at least.
            let dt = zoned.knot_interval / 256.0;
            let inside: f32 = speeds.iter().filter(|(i, _)| *i).map(|(_, v)| v * dt).sum();
            assert!(
                inside > 0.08,
                "end {end}: {inside} m of the path within the ball"
            );
            if outside < 4.0 * cap {
                // A motion too short to pick up speed outside the ball shows nothing.
                continue;
            }
            zoned_paths[end] += 1;
            let (free, whole, zoned) = (free.duration(), whole.duration(), zoned.duration());
            assert!(
                zoned > free && zoned < free + 1.25 * inside / cap && zoned < 0.7 * whole,
                "end {end}: {zoned} s with the cap in the ball, {free} s without, {whole} s under it throughout"
            );
        }
    }
    assert!(
        zoned_paths.iter().all(|&paths| paths >= 4),
        "{zoned_paths:?} paths reach speed outside the ball at their goal and at their start"
    );

    // A ball the tip of a tool enters while the hand, turning about its own frame, stays outside
    // it: capped at the tip, the turn slows in the ball and nowhere else; capped at the hand,
    // nothing slows.
    let (turn, tip) = turning_in_place(&robot);
    let near = Near {
        point: robot
            .ee_pose(&turn[turn.len() - n..], Hand(0))
            .mul_pose(tip)
            .position,
        radius: 0.1,
    };
    let at = |tool_offset: Option<Pose>| HandSpeed {
        hand: Hand(0),
        linear: Some(cap),
        angular: None,
        near: Some(near),
        tool_offset,
    };
    let free = Trajectory::time(&robot, &turn, &Timing::default()).unwrap();
    let hand = hand_speeds(&robot, &free, &at(None));
    assert!(
        hand.iter().all(|(inside, _)| !inside),
        "the hand enters the ball"
    );
    let at_hand = Trajectory::time(
        &robot,
        &turn,
        &Timing {
            hand_speeds: vec![at(None)],
            ..Timing::default()
        },
    )
    .unwrap();
    assert_eq!(at_hand, free);
    let zoned = Trajectory::time(
        &robot,
        &turn,
        &Timing {
            hand_speeds: vec![at(Some(tip))],
            ..Timing::default()
        },
    )
    .unwrap();
    zoned.check(&robot, None).unwrap();
    let speeds = hand_speeds(&robot, &zoned, &at(Some(tip)));
    let (within, outside) = (peak(&speeds, true), peak(&speeds, false));
    assert!(
        within <= cap * (1.0 + 1e-3) && within > 0.9 * cap,
        "the tip moves at {within} m/s in the ball under a cap of {cap}"
    );
    assert!(
        outside > 4.0 * cap && zoned.duration() > free.duration(),
        "the tip moves at {outside} m/s on the way, in {} s against {} s free",
        zoned.duration(),
        free.duration()
    );
}

/// Several caps hold together: one at each end of a motion slows both ends, the tighter of two
/// in one place binds, and a cap whose point the hand never comes near, alone, changes nothing.
#[test]
fn hand_speeds_hold_together_each_where_it_is() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let path = &planned(&robot, 8)[0];
    let ends = [&path[..n], &path[path.len() - n..]].map(|q| robot.ee_pose(q, Hand(0)).position);
    assert!(
        ends[0].distance(ends[1]) > 0.3,
        "the motion is short: {ends:?}"
    );
    let zone = |point: Vec3, linear: f32| HandSpeed {
        hand: Hand(0),
        linear: Some(linear),
        angular: None,
        near: Some(Near {
            point,
            radius: 0.08,
        }),
        tool_offset: None,
    };
    let both = [zone(ends[0], 0.04), zone(ends[1], 0.08)];
    let trajectory = Trajectory::time(
        &robot,
        path,
        &Timing {
            hand_speeds: both.to_vec(),
            ..Timing::default()
        },
    )
    .unwrap();
    for speed in both {
        let speeds = hand_speeds(&robot, &trajectory, &speed);
        let within = speeds.iter().filter(|(i, _)| *i).map(|(_, v)| *v);
        let within = within.fold(0.0, f32::max);
        assert!(
            within <= speed.linear.unwrap() * (1.0 + 1e-3) && within > 0.9 * speed.linear.unwrap(),
            "{within} m/s under a cap of {}",
            speed.linear.unwrap()
        );
    }
    let alone = |speed: HandSpeed| {
        Trajectory::time(
            &robot,
            path,
            &Timing {
                hand_speeds: vec![speed],
                ..Timing::default()
            },
        )
        .unwrap()
    };
    assert!(trajectory.duration() > alone(both[0]).duration().max(alone(both[1]).duration()));

    // Two caps in one place, given either way round: the tighter one's timing.
    let (tight, loose) = (zone(ends[1], 0.04), zone(ends[1], 0.08));
    for pair in [[tight, loose], [loose, tight]] {
        assert_eq!(
            Trajectory::time(
                &robot,
                path,
                &Timing {
                    hand_speeds: pair.to_vec(),
                    ..Timing::default()
                }
            )
            .unwrap(),
            alone(tight)
        );
    }
    // A cap on the hand's speed near the goal with one on its turning throughout: each binds,
    // though each leaves the other's kind uncapped.
    let cap = hand_motion(&robot, &alone(tight), Pose::IDENTITY).0[1] / 2.0;
    let turning = HandSpeed {
        hand: Hand(0),
        linear: None,
        angular: Some(cap),
        near: None,
        tool_offset: None,
    };
    let mixed = Trajectory::time(
        &robot,
        path,
        &Timing {
            hand_speeds: vec![tight, turning],
            ..Timing::default()
        },
    )
    .unwrap();
    let turned = hand_motion(&robot, &mixed, Pose::IDENTITY).0[1];
    assert!(
        turned <= cap * (1.0 + 1e-3) && turned > 0.9 * cap,
        "the hand turns at {turned} rad/s under a cap of {cap}"
    );
    let speeds = hand_speeds(&robot, &mixed, &tight);
    let within = speeds.iter().filter(|(i, _)| *i).map(|(_, v)| *v);
    let within = within.fold(0.0, f32::max);
    assert!(
        within <= tight.linear.unwrap() * (1.0 + 1e-3)
            && mixed.duration() > alone(tight).duration(),
        "{within} m/s near the goal under a cap of {}",
        tight.linear.unwrap()
    );
    // A cap out of the hand's way, and no caps at all.
    let free = Trajectory::time(&robot, path, &Timing::default()).unwrap();
    let away = zone(ends[1] + Vec3::new(0.0, 0.0, 2.0), 0.04);
    assert_eq!(alone(away), free);
    assert_eq!(
        Trajectory::time(
            &robot,
            path,
            &Timing {
                hand_speeds: vec![],
                ..Timing::default()
            }
        )
        .unwrap(),
        free
    );

    let bad = [
        (Vec3::ZERO, 0.0),
        (Vec3::ZERO, -0.1),
        (Vec3::NAN, 0.1),
        (Vec3::ZERO, f32::INFINITY),
    ];
    for (point, radius) in bad {
        let speed = HandSpeed {
            near: Some(Near { point, radius }),
            ..tight
        };
        assert!(
            matches!(
                Trajectory::time(
                    &robot,
                    path,
                    &Timing {
                        hand_speeds: vec![speed],
                        ..Timing::default()
                    }
                ),
                Err(Error::Input(_))
            ),
            "{point} within {radius}"
        );
    }
}

#[test]
fn stops_brake_to_rest_along_the_path() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let (mut state, mut end) = (JointState::new(n), JointState::new(n));
    let mut stops = 0;
    for path in planned(&robot, 12) {
        let trajectory = Trajectory::time(&robot, &path, &Timing::default()).unwrap();
        for fraction in [0.2f32, 0.5] {
            let t = fraction * trajectory.duration();
            trajectory.at(t, &mut state);
            // Late in a short, fast motion, the path may end before any stop would.
            let Ok(stop) = trajectory.stop(&robot, t) else {
                continue;
            };
            // From exactly this state, within every limit, at rest at its end, on the same path.
            stop.check(&robot, Some(&state)).unwrap();
            // Not from one a hundredth of a joint's acceleration limit off.
            let mut off = state.clone();
            off.acceleration[1] += 0.01 * robot.max_acceleration()[1];
            assert!(matches!(
                stop.check(&robot, Some(&off)),
                Err(Error::Unsafe(_))
            ));
            assert!(
                trajectory.control_points.ends_with(&stop.control_points),
                "the stop leaves the path"
            );
            stop.at(stop.duration(), &mut end);
            assert!(
                end.velocity
                    .iter()
                    .chain(&end.acceleration)
                    .all(|v| v.abs() < 1e-3),
                "{end:?}"
            );
            assert!(
                stop.duration() < trajectory.duration() - t,
                "stopping took longer than going on"
            );
            // It starts where it was called and ends where it comes to rest, short of the path's
            // end.
            let apart =
                |a: &[f32], b: &[f32]| (0..n).map(|j| (a[j] - b[j]).powi(2)).sum::<f32>().sqrt();
            assert!(apart(&stop.start(), &state.position) < 1e-5);
            assert_eq!(stop.end(), end.position);
            assert!(
                apart(&stop.end(), &path[path.len() - n..]) > 1e-3,
                "the stop runs to the end"
            );
            stops += 1;
        }
    }
    assert!(stops >= 20, "{stops} of 24 stops");
    // A trajectory at rest stops where it is.
    let trajectory = Trajectory::time(&robot, &planned(&robot, 1)[0], &Timing::default()).unwrap();
    trajectory.at(trajectory.duration(), &mut state);
    let stop = trajectory.stop(&robot, trajectory.duration()).unwrap();
    stop.check(&robot, Some(&state)).unwrap();
}

/// A trajectory can be stopped from nearly every state it passes through before it brakes for its
/// own end: at a joint's velocity limit, since a stop's velocity limit is the full one where it
/// starts, and while it still gathers speed.
#[test]
fn motions_can_be_stopped_before_they_brake_for_their_end() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let (mut asked, mut refused, mut fast, mut fast_refused) = (0, 0, 0, 0);
    let mut state = JointState::new(n);
    for path in planned(&robot, 48) {
        // A slow motion stops within a few short map spans, which still have to start in its state.
        let slow = Timing {
            speed_scale: 0.1,
            ..Default::default()
        };
        let trajectory = Trajectory::time(&robot, &path, &slow).unwrap();
        for k in 1..50 {
            let t = 0.02 * k as f32 * trajectory.duration();
            trajectory.at(t, &mut state);
            let stop = trajectory.stop(&robot, t).unwrap();
            stop.check(&robot, Some(&state)).unwrap();
        }
        let trajectory = Trajectory::time(&robot, &path, &Timing::default()).unwrap();
        // Every fiftieth of the first 60%: later, more and more are braking already.
        for k in 1..=30 {
            let t = 0.02 * k as f32 * trajectory.duration();
            trajectory.at(t, &mut state);
            let ratios = state.velocity.iter().zip(robot.max_velocity());
            let at_limit = ratios.map(|(v, l)| v.abs() / l).fold(0.0, f32::max) > 0.995;
            let stop = trajectory.stop(&robot, t);
            asked += 1;
            refused += usize::from(stop.is_err());
            fast += usize::from(at_limit);
            fast_refused += usize::from(at_limit && stop.is_err());
            if let Ok(stop) = stop {
                stop.check(&robot, Some(&state)).unwrap();
            }
        }
    }
    assert!(asked >= 1200, "only {asked} stops asked for");
    assert!(20 * refused <= asked, "{refused} of {asked} stops refused");
    assert!(fast >= 4, "only {fast} states at a velocity limit");
    assert!(
        2 * fast_refused <= fast,
        "{fast_refused} of {fast} at a velocity limit refused"
    );
}

/// On a straight path the joints move in proportion, so the soonest stop has a closed form: the
/// acceleration the motion gains speed by is lost at the jerk limit, then the speed at the
/// acceleration and jerk limits, and the joint that takes longest sets the time. A stop takes that
/// long, within a few percent, from its last three tenths of gathering speed to its full speed.
#[test]
fn a_straight_motion_stops_in_about_the_least_time_its_limits_allow() {
    let robot = common::panda().unwrap();
    let n = robot.dof();
    let least = |state: &JointState| {
        let joint = |j: usize| {
            let (most, jerk) = (robot.max_acceleration()[j], robot.max_jerk()[j]);
            let (v, a) = (state.velocity[j], state.acceleration[j]);
            let gaining = (a * v.signum()).max(0.0);
            let speed = v.abs() + gaining * gaining / (2.0 * jerk);
            let brake = if speed * jerk < most * most {
                2.0 * (speed / jerk).sqrt()
            } else {
                speed / most + most / jerk
            };
            gaining / jerk + brake
        };
        (0..n).map(joint).fold(0.0, f32::max)
    };
    let mut state = JointState::new(n);
    let mut ratios = vec![];
    for (reach, joint) in [(0.4f32, 0), (0.8, 1), (1.2, 3), (1.6, 5)] {
        // One joint goes `reach`, the others a share of it each their own way.
        let points = 24;
        let path: Vec<f32> = (0..points)
            .flat_map(|p| {
                let along = ((p as f32 - 2.0) / (points as f32 - 5.0)).clamp(0.0, 1.0);
                (0..n).map(move |j| {
                    let share = if j == joint {
                        1.0
                    } else {
                        0.1 * j as f32 - 0.3
                    };
                    along * reach * share
                })
            })
            .zip(robot.default_q().iter().cycle())
            .map(|(d, q)| q + d)
            .collect();
        let trajectory = Trajectory::time(&robot, &path, &Timing::default()).unwrap();
        for k in 6..=10 {
            let t = 0.05 * k as f32 * trajectory.duration();
            trajectory.at(t, &mut state);
            let stop = trajectory.stop(&robot, t).unwrap();
            stop.check(&robot, Some(&state)).unwrap();
            ratios.push(stop.duration() / least(&state));
        }
    }
    assert!(
        ratios.iter().all(|r| (0.995..1.05).contains(r)),
        "a stop's time over the least there is: {ratios:?}"
    );
}

/// The Panda with Franka's acceleration and jerk limits, so that its torques can bind, keeping
/// them where `torque` is on.
fn torqued_panda(torque: bool) -> Robot {
    let mut options = common::panda_options();
    let limits = [
        (15.0, 7500.0),
        (7.5, 3750.0),
        (10.0, 5000.0),
        (12.5, 6250.0),
        (15.0, 7500.0),
        (20.0, 10000.0),
        (20.0, 10000.0),
    ];
    for (j, (acceleration, jerk)) in limits.into_iter().enumerate() {
        let limits = JointLimits {
            acceleration: Some(acceleration),
            jerk: Some(jerk),
            ..Default::default()
        };
        options
            .joint_limits
            .insert(format!("panda_joint{}", j + 1), limits);
    }
    options.torque = torque.then(TorqueOptions::default);
    Robot::load(common::asset("franka/franka_panda.urdf"), &options).unwrap()
}

/// A block held 6 cm out from the palm, weighing `mass` kg.
fn block(mass: f32) -> Held {
    let object = Obstacle::cuboid(Vec3::ZERO, Vec3::new(0.04, 0.04, 0.06));
    Held {
        hand: Hand(0),
        grasp: Pose::new(Vec3::new(0.0, 0.0, -0.06), Quat::IDENTITY),
        payload: Some(Inertial::solid(mass, &object).unwrap()),
        object,
        also: vec![],
        touch_links: vec![],
        locked: HashMap::new(),
        spheres: SphereOptions::default(),
        parts: vec![],
        carries: vec![],
    }
}

/// A payload past what the Panda's limits are rated for (5 kg; Franka gives 3) is timed within
/// every joint's torque limit: sampled at 1 kHz, the inverse dynamics of the arm carrying it stay
/// within them. Where the timing that ignores torque would break them, it takes longer than the
/// arm alone, and at least 5% less time than that timing stretched until its torques fit, as a
/// timing that keeps torque at every stage does and one that only stretches its map does not.
/// A path is refused, naming gravity, only where gravity alone breaks it.
#[test]
fn a_payload_is_timed_within_the_torque_limits() {
    let robot = torqued_panda(/* torque */ true);
    let held = block(5.0);
    let carrying = robot.attach(&held.attachment(&robot).unwrap()).unwrap();
    let device = Device::cpu(&robot).unwrap();
    let paths = planned(&robot, 16);
    let slices: Vec<&[f32]> = paths.iter().map(Vec::as_slice).collect();
    let alone = batchplan::time(&device, &slices, &[]).unwrap();
    let holding = Timing {
        holding: Some(held),
        ..Timing::default()
    };
    let loaded = batchplan::time(&device, &slices, &vec![holding; paths.len()]).unwrap();
    let unkept = torqued_panda(/* torque */ false);
    let worst = |t: &Trajectory| {
        t.torque_load(&carrying)
            .unwrap()
            .into_iter()
            .fold(0.0, f32::max)
    };
    let n = robot.dof();
    let mut broken = 0;
    for ((path, alone), loaded) in paths.iter().zip(alone).zip(loaded) {
        let loaded = match loaded {
            Ok(loaded) => loaded,
            Err(Error::Unsafe(message)) if message.contains("against gravity") => {
                let breaks = path.chunks(n).any(|q| {
                    let still = JointState {
                        position: q.to_vec(),
                        velocity: vec![0.0; n],
                        acceleration: vec![0.0; n],
                    };
                    let torque = carrying.torque(&still).unwrap();
                    let limits = robot.torque_limits();
                    (torque.iter().zip(limits)).any(|(&t, &[lo, hi])| t > hi || t < lo)
                });
                assert!(breaks, "held still along the path, but: {message}");
                continue;
            }
            Err(other) => panic!("{other}"),
        };
        loaded.check(&carrying, None).unwrap();
        let samples = loaded.sample(1000.0).unwrap();
        for k in 0..samples.positions.len() / n {
            let state = JointState {
                position: samples.positions[k * n..(k + 1) * n].to_vec(),
                velocity: samples.velocities[k * n..(k + 1) * n].to_vec(),
                acceleration: samples.accelerations[k * n..(k + 1) * n].to_vec(),
            };
            let torque = carrying.torque(&state).unwrap();
            for (j, (&t, &[lo, hi])) in torque.iter().zip(robot.torque_limits()).enumerate() {
                assert!(
                    t <= hi * 1.002 && t >= lo * 1.002,
                    "joint {j} needs {t} N m at {} s, past [{lo}, {hi}]",
                    k as f32 / 1000.0
                );
            }
        }
        let ignoring = Trajectory::time(&unkept, path, &Timing::default()).unwrap();
        if worst(&ignoring) <= 1.01 {
            continue;
        }
        broken += 1;
        let alone = alone.unwrap();
        assert!(
            loaded.duration() > alone.duration(),
            "{} s carrying it, {} s without",
            loaded.duration(),
            alone.duration()
        );
        // The least stretch of the timing that ignores torque that keeps it, by bisection.
        let (mut low, mut high) = (1.0f32, 4.0f32);
        for _ in 0..30 {
            let middle = 0.5 * (low + high);
            let mut stretched = ignoring.clone();
            stretched.knot_interval *= middle;
            if worst(&stretched) <= 1.0 {
                high = middle;
            } else {
                low = middle;
            }
        }
        let share = loaded.duration() / (ignoring.duration() * high);
        assert!(share < 0.95, "{share} of the stretched timing's duration");
    }
    assert!(
        broken * 2 >= paths.len(),
        "of {} motions, {broken} would break a limit timed without torque",
        paths.len()
    );
}

/// Gravity alone needs more torque than the shoulder has holding 20 kg out at arm's length: the
/// timing refuses the path, naming the joint.
#[test]
fn a_payload_gravity_alone_breaks_is_refused() {
    let robot = torqued_panda(/* torque */ true);
    let device = Device::cpu(&robot).unwrap();
    let from: [f32; 7] = [0.0, 1.2, 0.0, -0.3, 0.0, 1.5, 0.8];
    let to: [f32; 7] = [0.3, 1.2, 0.0, -0.3, 0.0, 1.5, 0.8];
    let mut path = from.repeat(3);
    path.extend((0..7).map(|j| 0.5 * (from[j] + to[j])));
    path.extend(to.repeat(3));
    let held = block(20.0);
    let holding = Timing {
        holding: Some(held),
        ..Timing::default()
    };
    let timed = batchplan::time(&device, &[path.as_slice()], &[holding]).unwrap();
    match timed.into_iter().next().unwrap() {
        Err(Error::Unsafe(message)) => assert!(
            message.contains("'panda_joint2'") && message.contains("against gravity"),
            "{message}"
        ),
        other => panic!("timed it: {other:?}"),
    }
    assert!(
        Trajectory::time(&robot, &path, &Timing::default()).is_ok(),
        "the arm alone holds itself there"
    );
}

/// Timed plans are quicker than the same paths timed as they are, and what makes them quicker,
/// cutting corners, costs nothing else: they keep the limits, start and end where asked, touch
/// nothing the path does not and keep the clearance it keeps.
#[test]
fn timed_plans_are_quicker_and_keep_the_clearance_their_paths_keep() {
    let (panda, arms) = (common::panda().unwrap(), common::two_pandas().unwrap());
    let mut rng = Rng::new(31);
    for (robot, least) in [(&panda, 0.02), (&arms, 0.02)] {
        let n = robot.dof();
        let device = Device::cpu(robot).unwrap();
        let scene: Vec<World> = (0..64).map(|_| common::tabletop(&mut rng)).collect();
        let worlds = device.upload(&scene).unwrap();
        let mut free = |world: usize| loop {
            let q = common::random_q(robot, &mut rng);
            let near = device
                .clearance(&worlds, &[WorldId(world)], &q, &[])
                .unwrap()[0];
            if near.world > 0.0 && near.self_collision > 0.0 {
                break q;
            }
        };
        let problems: Vec<PlanProblem> = (0..scene.len())
            .map(|i| PlanProblem {
                world: WorldId(i),
                ..PlanProblem::new(free(i), free(i))
            })
            .collect();
        let plan = |timed| {
            let o = PlanOptions {
                timed,
                ..Default::default()
            };
            batchplan::plan(&device, &worlds, &problems, &o).unwrap()
        };
        let (plain, timed) = (plan(false), plan(true));
        // How near a motion comes to the world where the planner asks for its whole clearance,
        // up to that clearance, and whether it touches anything.
        let ramp = 0.5;
        let nearest = |t: &Trajectory, world: WorldId| {
            let q = t.sample(500.0).unwrap().positions;
            let at = vec![world; q.len() / n];
            let margins = CollisionWeights {
                margin: 0.01,
                ..CollisionWeights::default()
            };
            let near = device.evaluate(&worlds, &at, &q, &margins).unwrap();
            let own = near
                .self_clearance
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
            let gap = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f32>()
                    .sqrt()
            };
            let (start, end) = (t.start(), t.end());
            let kept = q.chunks(n).zip(&near.world_clearance).map(|(q, &near)| {
                let share = gap(q, &start).min(gap(q, &end)) / ramp;
                (near, near - 0.01 * share.min(1.0))
            });
            let least = |(a, b): (f32, f32), (x, y): (f32, f32)| (a.min(x), b.min(y));
            let (touching, short) = kept.fold((f32::INFINITY, f32::INFINITY), least);
            (touching.min(own), short)
        };
        let (mut was, mut now, mut quicker, mut keeping) = (0.0, 0.0, 0, 0);
        for (i, problem) in problems.iter().enumerate() {
            let (Ok(path), Ok(answer)) = (plain.at(i), timed.at(i)) else {
                assert!(plain.at(i).is_err() && timed.at(i).is_err(), "problem {i}");
                continue;
            };
            let own = Trajectory::time(robot, path.path, &Timing::default()).unwrap();
            let own = path.trajectory.unwrap_or(&own);
            let placed = answer.trajectory.expect("every answer is timed");
            placed.check(robot, None).unwrap();
            assert_eq!((placed.start(), placed.end()), (own.start(), own.end()));
            assert_eq!(placed.start(), problem.start);
            assert!(placed.duration() <= own.duration(), "problem {i}");
            let (before, after) = (nearest(own, problem.world), nearest(placed, problem.world));
            // Where links keep no distance apart, a path itself may graze between samples.
            assert!(
                after.0 >= before.0.min(0.0),
                "problem {i} touches: {before:?} to {after:?}"
            );
            // Between the planner's samples a path may dip a little below what they keep.
            if before.1 >= 0.0 {
                keeping += 1;
                assert!(after.1 > -2e-4, "problem {i}: {before:?} to {after:?}");
            }
            was += own.duration();
            now += placed.duration();
            quicker += usize::from(placed.duration() < own.duration());
        }
        assert!(now < (1.0 - least) * was, "{was} s to {now} s");
        assert!(
            quicker >= 16 && keeping >= 32,
            "{quicker} quicker, {keeping} keep it"
        );
    }
}
