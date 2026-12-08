//! Choose between the synchronized spline and independently timed arms.

use std::sync::Arc;
use std::time::Instant;

use super::fit::{self, Job, Together};
use super::{ongoing, sweep};
use crate::error::Result;
use crate::timing::Remaining;
use crate::{Device, JointState, PlanProblem, Robot, Timing, Trajectory, Worlds, held};

/// The order search caches disjoint chains for three or more hands; two independently timed
/// tools need the same ownership test without enabling that search on a two-hand robot.
fn arms(robot: &Robot) -> Option<std::borrow::Cow<'_, [Vec<usize>]>> {
    if let Some(chains) = &robot.independent_arms {
        Some(std::borrow::Cow::Borrowed(chains))
    } else if robot.hands() == 2 && !robot.hands_share_joints() {
        Some(std::borrow::Cow::Owned(
            (0..2).map(|i| robot.hand_joints(crate::Hand(i))).collect(),
        ))
    } else {
        None
    }
}

pub(crate) fn time_plans(
    device: &Device,
    worlds: &Worlds,
    problems: &[crate::PlanProblem],
    result: &mut crate::PlanResult,
    deadline: Option<Instant>,
) -> Result<()> {
    let robot = device.robot();
    if robot.hands() < 2 {
        return Ok(());
    }
    let Some(chains) = arms(robot) else {
        return Ok(());
    };
    let n = robot.dof();
    let mut requests = Vec::new();
    let mut indexes = Vec::new();
    let mut moving = Vec::new();
    for (i, p) in problems.iter().enumerate() {
        if matches!(&p.goal,crate::Goal::Poses(g) if g.iter().flatten().count()<2) {
            continue;
        }
        let mut chains = chains.clone();
        let pins = held::pinned(&p.holding, &p.constraints);
        for c in pins.iter().filter(|c| c.relative_to.is_some()) {
            let tied: Vec<_> = std::iter::once(c.hand)
                .chain(c.relative_to)
                .flat_map(|h| robot.hand_joints(h))
                .collect();
            let mut chain = Vec::new();
            let groups = chains.to_mut();
            for g in groups.iter_mut() {
                if g.iter().any(|j| tied.contains(j)) {
                    chain.append(g);
                }
            }
            groups.retain(|g| !g.is_empty());
            if !chain.is_empty() {
                groups.push(chain);
            }
        }
        if chains.len() < 2 {
            continue;
        }
        for ix in i * result.seeds..(i + 1) * result.seeds {
            if !result.valid[ix] {
                continue;
            }
            let cp = &result.paths[ix];
            let first = if p.start_motion.is_some() {
                p.start.as_slice()
            } else {
                &cp[..n]
            };
            let last = &cp[cp.len() - n..];
            let active: Vec<_> = chains
                .iter()
                .filter(|chain| chain.iter().any(|&j| first[j] != last[j]))
                .collect();
            if active.len() < 2 {
                continue;
            }
            let mut covered = vec![false; n];
            let mut paths = Vec::new();
            for chain in active {
                let mut projected = first.repeat(cp.len() / n);
                for &j in chain {
                    covered[j] = true;
                    for (a, b) in projected.chunks_mut(n).zip(cp.chunks(n)) {
                        a[j] = b[j];
                    }
                }
                paths.push(projected);
            }
            if cp.chunks_exact(n).any(|q| {
                q.iter()
                    .enumerate()
                    .any(|(j, &v)| !covered[j] && v != first[j])
            }) {
                continue;
            }
            if p.start_motion.is_some() {
                moving.push((ix, paths));
                continue;
            }
            requests.push(Together {
                world: p.world,
                holding: p.holding.clone(),
                ..Together::new(paths)
            });
            indexes.push(ix);
        }
    }
    if !moving.is_empty() {
        let holds: Vec<_> = moving
            .iter()
            .map(|(ix, _)| problems[*ix / result.seeds].holding.as_slice())
            .collect();
        let groups = held::by_hold(device, worlds, &holds, |on, items| {
            Ok(items
                .iter()
                .map(|&k| {
                    let (ix, paths) = &moving[k];
                    let p = &problems[*ix / result.seeds];
                    (*ix, moving_arms(on, worlds, p, paths, &result.paths[*ix]))
                })
                .collect::<Vec<_>>())
        })?;
        for (_, group) in groups {
            for (ix, t) in group {
                record(robot, problems, result, ix, t);
            }
        }
    }
    if requests.is_empty() {
        return Ok(());
    }
    result.timed.resize_with(result.paths.len(), || None);
    let holds: Vec<_> = requests.iter().map(|p| p.holding.as_slice()).collect();
    let groups = held::by_hold(device, worlds, &holds, |on, items| {
        let original: Vec<_> = items
            .iter()
            .map(|&k| Trajectory::time(on.robot(), &result.paths[indexes[k]], &Timing::default()))
            .collect();
        let mut jobs = vec![];
        let mut rows = vec![];
        for (row, &k) in items.iter().enumerate() {
            if let Ok(mut job) = Job::new(on.robot(), &requests[k]) {
                if let Ok(t) = &original[row] {
                    job.incumbent = t.duration();
                }
                jobs.push(job);
                rows.push(row);
            }
        }
        let mut answers = vec![Err(fit::Rejected::Uncertified); items.len()];
        for (row, a) in rows
            .into_iter()
            .zip(fit::solve(on, worlds, &mut jobs, deadline)?)
        {
            answers[row] = a;
        }
        Ok(items
            .iter()
            .zip(answers)
            .zip(original)
            .map(|((&k, answer), original)| {
                let ix = indexes[k];
                let p = &problems[ix / result.seeds];
                let pins = held::pinned(&p.holding, &p.constraints);
                let region =
                    (!pins.is_empty()).then(|| crate::constraint::Region::new(on.robot(), &pins));
                let answer = answer.and_then(|c| {
                    if let Some(r) = region.as_ref() {
                        sweep::certify_region(on, worlds, p.world, &c.trajectory, Some(r))
                            .map_err(|_| fit::Rejected::Uncertified)?;
                    }
                    Ok(c)
                });
                let chosen = match (answer, original) {
                    (Ok(c), Ok(t)) if c.trajectory.duration() <= t.duration() => Ok(c.trajectory),
                    (_, Ok(t)) => {
                        sweep::certify_region(on, worlds, p.world, &t, region.as_ref()).map(|()| t)
                    }
                    (Ok(c), Err(_)) => Ok(c.trajectory),
                    (Err(_), Err(_)) => Err(sweep::Failure::Uncertified),
                };
                (ix, chosen)
            })
            .collect::<Vec<_>>())
    })?;
    for (_, group) in groups {
        for (ix, answer) in group {
            record(robot, problems, result, ix, answer);
        }
    }
    Ok(())
}

fn record(
    robot: &Robot,
    problems: &[PlanProblem],
    result: &mut crate::PlanResult,
    ix: usize,
    answer: std::result::Result<Trajectory, sweep::Failure>,
) {
    let i = ix / result.seeds;
    match answer {
        Ok(t) => {
            result.length[ix] = t.sampled_length();
            if result.timed.is_empty() {
                result.timed.resize_with(result.paths.len(), || None);
            }
            result.timed[ix] = Some(t);
        }
        Err(_) if problems[i].ongoing.is_some() => {}
        Err(why) => {
            result.valid[ix] = false;
            result.failures[i] = Some(ongoing::failure(robot, &problems[i], why));
        }
    }
}

fn moving_arms(
    on: &Device,
    worlds: &Worlds,
    p: &PlanProblem,
    paths: &[Vec<f32>],
    original: &[f32],
) -> std::result::Result<Trajectory, sweep::Failure> {
    let robot = on.robot();
    let n = robot.dof();
    let motion = p.start_motion.as_ref().expect("moving arm problem");
    let start = JointState {
        position: p.start.clone(),
        velocity: motion.velocity.clone(),
        acceleration: motion.acceleration.clone(),
    };
    let time = |path: &[f32], start| {
        Trajectory::time(
            robot,
            path,
            &Timing {
                start: Some(start),
                ..Default::default()
            },
        )
    };
    let incumbent = time(original, motion.clone()).ok();
    let pins = held::pinned(&p.holding, &p.constraints);
    let region = (!pins.is_empty()).then(|| crate::constraint::Region::new(robot, &pins));
    let mut clocks: Option<Trajectory> = None;
    let mut owned = vec![];
    for path in paths {
        let mut m = motion.clone();
        let active: Vec<_> = (0..n)
            .filter(|&j| path.chunks_exact(n).any(|q| q[j] != p.start[j]))
            .collect();
        for j in 0..n {
            if !active.contains(&j) {
                m.velocity[j] = 0.;
                m.acceleration[j] = 0.;
            }
        }
        let Ok(mut t) = time(path, m) else {
            clocks = None;
            break;
        };
        if let Some(previous) = clocks.take() {
            t.remaining = Some(Remaining {
                source: Arc::new(previous),
                joints: owned.clone(),
                elapsed: 0.,
                delay: 0.,
            });
        }
        owned.extend(active);
        clocks = Some(t);
    }
    if let Some(t) = clocks
        && incumbent
            .as_ref()
            .is_none_or(|s| t.duration() <= s.duration())
        && t.check(robot, Some(&start)).is_ok()
        && sweep::certify_region(on, worlds, p.world, &t, region.as_ref()).is_ok()
    {
        return Ok(t);
    }
    let t = incumbent.ok_or(sweep::Failure::Uncertified)?;
    sweep::certify_region(on, worlds, p.world, &t, region.as_ref())?;
    Ok(t)
}
