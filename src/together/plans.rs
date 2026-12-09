//! Choose between the synchronized spline and independently timed arms.

use std::collections::HashMap;
use std::time::Instant;

use super::fit::{self, Job, Together};
use super::sweep;
use crate::error::Result;
use crate::timing::Remaining;
use crate::{Device, JointState, PlanProblem, Robot, Timing, Trajectory, Worlds, held};

/// Disjoint actuator groups. Joints of hands sharing an actuator keep the original clock.
pub(super) struct Arms<'a> {
    pub(super) chains: std::borrow::Cow<'a, [Vec<usize>]>,
    pub(super) synchronized: Vec<usize>,
}

/// Merge every group joined by these actuators. Existing groups are disjoint.
fn join(chains: &mut Vec<Vec<usize>>, joints: &mut Vec<usize>) -> bool {
    let before = chains.len();
    chains.retain(|chain| {
        if !chain.iter().any(|j| joints.contains(j)) {
            return true;
        }
        for &j in chain {
            if !joints.contains(&j) {
                joints.push(j);
            }
        }
        false
    });
    chains.len() != before
}

pub(super) fn arms(robot: &Robot) -> Arms<'_> {
    if let Some(chains) = &robot.independent_arms {
        return Arms {
            chains: std::borrow::Cow::Borrowed(chains),
            synchronized: vec![],
        };
    }
    let mut chains = vec![];
    let mut synchronized = vec![];
    for h in 0..robot.hands() {
        let mut joints = robot.hand_joints(crate::Hand(h));
        if joints.is_empty() {
            continue;
        }
        if join(&mut chains, &mut joints) {
            synchronized.extend_from_slice(&joints);
        }
        chains.push(joints);
    }
    Arms {
        chains: std::borrow::Cow::Owned(chains),
        synchronized,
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
    if robot.hands() < 2
        || !result.valid.contains(&true)
        || (robot.hands() == 2 && robot.hands_share_joints())
    {
        return Ok(());
    }
    let groups = arms(robot);
    if groups.chains.len() < 2 {
        return Ok(());
    }
    let n = robot.dof();
    let mut requests = Vec::new();
    let mut indexes = Vec::new();
    let mut moving = Vec::new();
    let mut problem_best: Vec<Option<usize>> = vec![None; problems.len()];
    for (i, p) in problems.iter().enumerate() {
        if matches!(&p.goal,crate::Goal::Poses(g) if g.iter().flatten().count()<2) {
            continue;
        }
        let mut chains = std::borrow::Cow::Borrowed(groups.chains.as_ref());
        let pins = held::pinned(&p.holding, &p.constraints);
        let mut synchronized = groups.synchronized.clone();
        for c in pins.iter().filter(|c| c.relative_to.is_some()) {
            let mut tied: Vec<_> = std::iter::once(c.hand)
                .chain(c.relative_to)
                .flat_map(|h| robot.hand_joints(h))
                .collect();
            join(chains.to_mut(), &mut tied);
            synchronized.extend_from_slice(&tied);
            chains.to_mut().push(tied);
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
            if result.seeds > 1 && p.ongoing.is_none() && problem_best[i].is_none() {
                problem_best[i] = result.best(i);
            }
            if p.start_motion.is_some() || !synchronized.is_empty() {
                moving.push((ix, paths, synchronized.clone()));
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
            .map(|(ix, _, _)| problems[*ix / result.seeds].holding.as_slice())
            .collect();
        let groups = held::by_hold(device, worlds, &holds, |on, items| {
            let mut best_bounds: HashMap<usize, f32> = HashMap::new();
            Ok(items
                .iter()
                .map(|&k| {
                    let (ix, paths, synchronized) = &moving[k];
                    let i = *ix / result.seeds;
                    let p = &problems[i];
                    let timing = Timing {
                        start: p.start_motion.clone(),
                        ..Default::default()
                    };
                    let incumbent = Trajectory::time(on.robot(), &result.paths[*ix], &timing).ok();
                    let own = incumbent
                        .as_ref()
                        .map_or(f32::INFINITY, Trajectory::duration);
                    let bound = problem_bound(
                        on.robot(),
                        result,
                        &timing,
                        problem_best[i],
                        *ix,
                        own,
                        &mut best_bounds,
                    );
                    (
                        *ix,
                        separate_clocks(
                            on,
                            worlds,
                            p,
                            paths.iter().map(Vec::as_slice),
                            synchronized,
                            incumbent,
                            bound,
                        ),
                    )
                })
                .collect::<Vec<_>>())
        })?;
        for (_, group) in groups {
            for (ix, t) in group {
                record(result, ix, t);
            }
        }
    }
    if requests.is_empty() {
        return Ok(());
    }
    let holds: Vec<_> = requests.iter().map(|p| p.holding.as_slice()).collect();
    let groups = held::by_hold(device, worlds, &holds, |on, items| {
        let uniform_min: Vec<bool> = items
            .iter()
            .map(|&k| {
                let cp = &result.paths[indexes[k]];
                let spans = cp.len() / on.robot().dof() - 3;
                let t_uniform = crate::timing::uniform_knot(on.robot(), cp) * spans as f32;
                fit::all_at_minimum(on.robot(), &requests[k].paths, t_uniform)
            })
            .collect();
        let original: Vec<_> = items
            .iter()
            .zip(&uniform_min)
            .map(|(&k, &done)| {
                if done {
                    None
                } else {
                    Some(Trajectory::time(
                        on.robot(),
                        &result.paths[indexes[k]],
                        &Timing::default(),
                    ))
                }
            })
            .collect();
        let mut best_bounds: HashMap<usize, f32> = HashMap::new();
        let timing = Timing::default();
        let bounds: Vec<f32> = items
            .iter()
            .zip(&original)
            .map(|(&k, t)| {
                let Some(t) = t else {
                    return f32::INFINITY;
                };
                let ix = indexes[k];
                let i = ix / result.seeds;
                let own = t.as_ref().map_or(f32::INFINITY, Trajectory::duration);
                problem_bound(
                    on.robot(),
                    result,
                    &timing,
                    problem_best[i],
                    ix,
                    own,
                    &mut best_bounds,
                )
            })
            .collect();
        let at_minimum: Vec<_> = items
            .iter()
            .zip(&uniform_min)
            .zip(&original)
            .map(|((&k, &done), t)| {
                done || t.as_ref().is_some_and(|t| {
                    t.as_ref().is_ok_and(|t| {
                        fit::all_at_minimum(on.robot(), &requests[k].paths, t.duration())
                    })
                })
            })
            .collect();
        let mut jobs = vec![];
        let mut rows = vec![];
        for (row, &k) in items.iter().enumerate() {
            if !at_minimum[row]
                && let Ok(mut job) = Job::new(on.robot(), &requests[k])
            {
                job.incumbent = bounds[row];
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
            .enumerate()
            .zip(answers)
            .zip(original)
            .map(|(((row, &k), answer), original)| {
                let ix = indexes[k];
                let p = &problems[ix / result.seeds];
                let bound = bounds[row];
                let pins = held::pinned(&p.holding, &p.constraints);
                let region =
                    (!pins.is_empty()).then(|| crate::constraint::Region::new(on.robot(), &pins));
                let answer = answer.and_then(|c| {
                    if c.trajectory.duration() > bound {
                        return Err(fit::Rejected::Uncertified);
                    }
                    if let Some(r) = region.as_ref() {
                        sweep::certify_region(on, worlds, p.world, &c.trajectory, Some(r))
                            .map_err(|_| fit::Rejected::Uncertified)?;
                    }
                    Ok(c)
                });
                let chosen = match answer {
                    Ok(c) => Some(c.trajectory),
                    Err(_) if !at_minimum[row] && p.ongoing.is_none() => separate_clocks(
                        on,
                        worlds,
                        p,
                        requests[k]
                            .paths
                            .iter()
                            .map(|steps| steps[0].path.as_slice()),
                        &[],
                        original.and_then(Result::ok),
                        bound,
                    ),
                    Err(_) => None,
                };
                (ix, chosen)
            })
            .collect::<Vec<_>>())
    })?;
    for (_, group) in groups {
        for (ix, answer) in group {
            record(result, ix, answer);
        }
    }
    Ok(())
}

/// The synchronized duration ceiling for a seed: never lengthen its own synchronized timing or
/// main's winning seed for the same problem.
fn problem_bound(
    robot: &Robot,
    result: &crate::PlanResult,
    timing: &Timing,
    best: Option<usize>,
    ix: usize,
    own: f32,
    cache: &mut HashMap<usize, f32>,
) -> f32 {
    let Some(best_ix) = best else {
        return own;
    };
    if best_ix == ix {
        return own;
    }
    let best_dur = *cache.entry(best_ix).or_insert_with(|| {
        Trajectory::time(robot, &result.paths[best_ix], timing)
            .map_or(f32::INFINITY, |t| t.duration())
    });
    own.min(best_dur)
}

fn record(result: &mut crate::PlanResult, ix: usize, answer: Option<Trajectory>) {
    if let Some(t) = answer {
        result.length[ix] = t.sampled_length();
        if result.timed.is_empty() {
            result.timed.resize_with(result.paths.len(), || None);
        }
        result.timed[ix] = Some(t);
    }
}

/// A shared grasp keeps the incumbent's exact state at every instant. A measured moving start
/// similarly fixes each participating arm's initial velocity and acceleration. Returns `None` to
/// fall back to main's synchronized path whenever independent clocks cannot be certified within
/// `bound`.
fn separate_clocks<'a>(
    on: &Device,
    worlds: &Worlds,
    p: &PlanProblem,
    paths: impl Iterator<Item = &'a [f32]>,
    synchronized: &[usize],
    incumbent: Option<Trajectory>,
    bound: f32,
) -> Option<Trajectory> {
    let robot = on.robot();
    let n = robot.dof();
    let mut start = JointState::new(n);
    start.position.clone_from(&p.start);
    if let Some(m) = &p.start_motion {
        start.velocity.clone_from(&m.velocity);
        start.acceleration.clone_from(&m.acceleration);
    }
    let time = |path: &[f32], start| {
        Trajectory::time(
            robot,
            path,
            &Timing {
                start,
                ..Default::default()
            },
        )
    };
    let pins = held::pinned(&p.holding, &p.constraints);
    let region = (!pins.is_empty()).then(|| crate::constraint::Region::new(robot, &pins));
    let mut clocks = if synchronized.is_empty() {
        None
    } else {
        Some(incumbent?)
    };
    let mut owned = synchronized.to_vec();
    owned.sort_unstable();
    owned.dedup();
    for path in paths {
        let active: Vec<_> = (0..n)
            .filter(|&j| path.chunks_exact(n).any(|q| q[j] != p.start[j]))
            .collect();
        if active.iter().any(|j| synchronized.contains(j)) {
            continue;
        }
        let mut m = p.start_motion.clone();
        if let Some(m) = &mut m {
            for j in 0..n {
                if !active.contains(&j) {
                    m.velocity[j] = 0.;
                    m.acceleration[j] = 0.;
                }
            }
        }
        let Ok(mut t) = time(path, m) else {
            return None;
        };
        if let Some(previous) = clocks.take() {
            Remaining::merge_prior(&mut t, previous, &owned);
        }
        owned.extend(active);
        clocks = Some(t);
    }
    let t = clocks?;
    if t.duration() <= bound
        && t.check(robot, Some(&start)).is_ok()
        && sweep::certify_region(on, worlds, p.world, &t, region.as_ref()).is_ok()
    {
        return Some(t);
    }
    None
}
