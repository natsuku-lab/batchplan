//! Choose between the synchronized spline and independently timed arms.

use std::sync::Arc;
use std::time::Instant;

use super::fit::{self, Job, Together};
use super::{ongoing, sweep};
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
    let mut incumbents = Vec::new();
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
            if result.seeds > 1
                && p.ongoing.is_none()
                && incumbents.last().is_none_or(|&(problem, _)| problem != i)
                && let Some(seed) = result.best(i)
            {
                incumbents.push((i, seed));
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
            Ok(items
                .iter()
                .map(|&k| {
                    let (ix, paths, synchronized) = &moving[k];
                    let p = &problems[*ix / result.seeds];
                    (
                        *ix,
                        separate_clocks(
                            on,
                            worlds,
                            p,
                            paths.iter().map(Vec::as_slice),
                            synchronized,
                            Trajectory::time(
                                on.robot(),
                                &result.paths[*ix],
                                &Timing {
                                    start: p.start_motion.clone(),
                                    ..Default::default()
                                },
                            )
                            .ok(),
                        ),
                    )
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
        return bound_selected_seeds(device, worlds, problems, result, &incumbents);
    }
    result.timed.resize_with(result.paths.len(), || None);
    let holds: Vec<_> = requests.iter().map(|p| p.holding.as_slice()).collect();
    let groups = held::by_hold(device, worlds, &holds, |on, items| {
        let original: Vec<_> = items
            .iter()
            .map(|&k| Trajectory::time(on.robot(), &result.paths[indexes[k]], &Timing::default()))
            .collect();
        let at_minimum: Vec<_> = items
            .iter()
            .zip(&original)
            .map(|(&k, t)| {
                t.as_ref().is_ok_and(|t| {
                    if !fit::all_at_minimum(on.robot(), &requests[k].paths, t.duration()) {
                        return false;
                    }
                    let p = &problems[indexes[k] / result.seeds];
                    let pins = held::pinned(&p.holding, &p.constraints);
                    let region = (!pins.is_empty())
                        .then(|| crate::constraint::Region::new(on.robot(), &pins));
                    sweep::certify_region(on, worlds, p.world, t, region.as_ref()).is_ok()
                })
            })
            .collect();
        let mut jobs = vec![];
        let mut rows = vec![];
        for (row, &k) in items.iter().enumerate() {
            if !at_minimum[row]
                && let Ok(mut job) = Job::new(on.robot(), &requests[k])
            {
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
            .zip(at_minimum)
            .map(|(((&k, answer), original), at_minimum)| {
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
                    (_, Ok(t)) if at_minimum => Ok(t),
                    (_, Ok(t)) if p.ongoing.is_none() => separate_clocks(
                        on,
                        worlds,
                        p,
                        requests[k]
                            .paths
                            .iter()
                            .map(|steps| steps[0].path.as_slice()),
                        &[],
                        Some(t),
                    ),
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
    bound_selected_seeds(device, worlds, problems, result, &incumbents)
}

/// A seed with different geometry can become the winner under independent timing. If the
/// shortest original seed missed the timing pass or its certificate, keep its duration as
/// the bound for the problem as a whole.
fn bound_selected_seeds(
    d: &Device,
    w: &Worlds,
    problems: &[PlanProblem],
    out: &mut crate::PlanResult,
    original: &[(usize, usize)],
) -> Result<()> {
    let items: Vec<_> = original
        .iter()
        .copied()
        .filter(|&(i, ix)| {
            out.best(i) != Some(ix)
                && (!out.valid[ix] || out.timed.get(ix).is_none_or(Option::is_none))
        })
        .collect();
    if items.is_empty() {
        return Ok(());
    }
    let holds: Vec<_> = items
        .iter()
        .map(|&(i, _)| problems[i].holding.as_slice())
        .collect();
    let groups = held::by_hold(d, w, &holds, |on, group| {
        let mut answers = vec![];
        for &k in group {
            let (i, ix) = items[k];
            let p = &problems[i];
            let Ok(t) = Trajectory::time(
                on.robot(),
                &out.paths[ix],
                &Timing {
                    start: p.start_motion.clone(),
                    ..Default::default()
                },
            ) else {
                continue;
            };
            let bound = t.duration();
            if out
                .best(i)
                .and_then(|a| out.timed.get(a)?.as_ref())
                .is_some_and(|a| a.duration() <= bound)
            {
                continue;
            }
            let pins = held::pinned(&p.holding, &p.constraints);
            let region =
                (!pins.is_empty()).then(|| crate::constraint::Region::new(on.robot(), &pins));
            answers.push((
                i,
                ix,
                bound,
                sweep::certify_region(on, w, p.world, &t, region.as_ref()).map(|()| t),
            ));
        }
        Ok(answers)
    })?;
    for (_, group) in groups {
        for (i, ix, bound, t) in group {
            if t.is_ok() {
                out.valid[ix] = true;
                out.failures[i] = None;
            } else {
                for seed in i * out.seeds..(i + 1) * out.seeds {
                    if out
                        .timed
                        .get(seed)
                        .and_then(Option::as_ref)
                        .is_none_or(|t| t.duration() > bound)
                    {
                        out.valid[seed] = false;
                    }
                }
            }
            record(d.robot(), problems, out, ix, t);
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

/// A shared grasp keeps the incumbent's exact state at every instant. A measured moving start
/// similarly fixes each participating arm's initial velocity and acceleration.
fn separate_clocks<'a>(
    on: &Device,
    worlds: &Worlds,
    p: &PlanProblem,
    paths: impl Iterator<Item = &'a [f32]>,
    synchronized: &[usize],
    incumbent: Option<Trajectory>,
) -> std::result::Result<Trajectory, sweep::Failure> {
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
        Some(incumbent.clone().ok_or(sweep::Failure::Uncertified)?)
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
