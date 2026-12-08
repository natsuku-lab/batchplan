//! Route the free joints and fit their departure against the busy joints' original clock.

use std::sync::Arc;
use std::time::Instant;

use super::sweep;
use crate::error::{Result, ensure_input};
use crate::timing::Remaining;
use crate::{
    Contact, Device, Goal, Hand, JointState, PlanFailure, PlanOptions, PlanProblem, PlanResult,
    Robot, RobotPart, Timing, Trajectory, Worlds, held, trajopt,
};

pub(crate) fn check_ongoing(robot: &Robot, problems: &[PlanProblem]) -> Result<()> {
    for (i, p) in problems.iter().enumerate() {
        let Some((source, elapsed)) = &p.ongoing else {
            continue;
        };
        ensure_input!(
            p.start.len() == robot.dof()
                && !p.hold.is_empty()
                && p.hold.iter().all(|&j| j < robot.dof()),
            "problem {i} needs held joints and a full start for ongoing motion"
        );
        source.check_recording(robot)?;
        ensure_input!(
            elapsed.is_finite() && *elapsed >= 0. && *elapsed <= source.duration(),
            "problem {i} ongoing time {elapsed} is outside its trajectory"
        );
        let mut state = JointState::new(robot.dof());
        source.at(*elapsed, &mut state);
        ensure_input!(
            p.hold.iter().all(|&j| p.start[j] == state.position[j]),
            "problem {i} start differs from its ongoing motion on a held joint"
        );
        // The free and busy arms keep independent clocks. Ties crossing that boundary cannot
        // be enforced by independently changing departure time.
        let chains = super::arms(robot);
        ensure_input!(
            chains.is_some_and(|chains| chains
                .iter()
                .all(|chain| chain.iter().all(|j| p.hold.contains(j))
                    || chain.iter().all(|j| !p.hold.contains(j)))),
            "problem {i} ongoing motion needs disjoint free and held arm chains"
        );
        ensure_input!(
            p.constraints.is_empty() && p.holding.iter().all(|h| h.also.is_empty()),
            "problem {i} ongoing motion cannot split a constrained or shared grasp"
        );
    }
    Ok(())
}

pub(super) fn failure(robot: &Robot, p: &PlanProblem, why: sweep::Failure) -> PlanFailure {
    let sweep::Failure::Collision { time, contacts } = why else {
        return PlanFailure::NoSpline;
    };
    let involves = |h: Hand, part: &RobotPart| match part {
        RobotPart::Held(who) => *who == h,
        RobotPart::Link(name) => {
            robot.hand_chain(h).contains(&name.as_str())
                || robot.hand_links(h).contains(&name.as_str())
        }
    };
    let hands = || (0..robot.hands()).map(Hand);
    let involved = |h: Hand| {
        contacts.iter().any(|c| match c {
            Contact::SelfCollision { parts, .. } => parts.iter().any(|p| involves(h, p)),
            Contact::World { part, .. } => involves(h, part),
        })
    };
    let hand = hands()
        .filter(|&h| robot.hand_joints(h).iter().any(|j| !p.hold.contains(j)))
        .find(|&h| involved(h))
        .or_else(|| hands().find(|&h| involved(h)))
        .unwrap_or(Hand(0));
    PlanFailure::MotionConflict {
        hand,
        time,
        contacts,
    }
}

fn fit(
    on: &Device,
    worlds: &Worlds,
    p: &PlanProblem,
    path: &[f32],
    deadline: Option<Instant>,
) -> std::result::Result<Trajectory, PlanFailure> {
    let (source, elapsed) = p.ongoing.as_ref().expect("ongoing job");
    let timing = Timing {
        start: p.start_motion.clone(),
        ..Default::default()
    };
    let mut t = Trajectory::time(on.robot(), path, &timing).map_err(|_| PlanFailure::NoSpline)?;
    let end = source.duration() - elapsed;
    t.remaining = Some(Remaining {
        source: Arc::new(source.clone()),
        joints: p.hold.clone(),
        elapsed: *elapsed,
        delay: 0.,
    });
    let mut state = JointState::new(t.dof);
    t.at(0., &mut state);
    // Test every 5 ms departure through the busy motion's exact endpoint. A later departure
    // encounters the same stationary geometry. A moving start cannot wait.
    let ticks = if p.start_motion.is_some() {
        0
    } else {
        (end / 0.005).ceil() as usize
    };
    let mut witness = None;
    for k in 0..=ticks {
        if k > 0 && deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(PlanFailure::OutOfTime);
        }
        t.remaining.as_mut().expect("retained clock").delay = (k as f32 * 0.005).min(end);
        match sweep::certify(on, worlds, p.world, &t) {
            Ok(()) if t.check(on.robot(), Some(&state)).is_ok() => return Ok(t),
            Err(why @ sweep::Failure::Collision { time, .. }) => {
                let immutable = time == 0. || time == t.duration();
                witness = Some(failure(on.robot(), p, why));
                if immutable {
                    break;
                }
            }
            _ => {}
        }
    }
    Err(witness.unwrap_or(PlanFailure::NoSpline))
}

pub(crate) fn continue_plans(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    o: &PlanOptions,
    out: &mut PlanResult,
) -> Result<()> {
    let indices: Vec<_> = problems
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.ongoing.is_some().then_some(i))
        .collect();
    if indices.is_empty() {
        return Ok(());
    }
    let deadline = o.time_budget.and_then(|b| Instant::now().checked_add(b));
    out.timed.resize_with(out.paths.len(), || None);
    let mut pending = Vec::new();
    let mut retries = Vec::new();
    for pass in 0..2 {
        let work = if pass == 0 {
            indices.clone()
        } else {
            std::mem::take(&mut pending)
        };
        if work.is_empty() {
            break;
        }
        let rerouted = if pass == 1 {
            Some(trajopt::plan_with(device, worlds, &retries, &o.settings())?)
        } else {
            None
        };
        let paths = rerouted.as_ref().unwrap_or(out);
        let batch_holds: Vec<_> = work
            .iter()
            .map(|&i| problems[i].holding.as_slice())
            .collect();
        let groups = held::by_hold(device, worlds, &batch_holds, |on, items| {
            Ok(items
                .iter()
                .map(|&k| {
                    let i = work[k];
                    let row = if pass == 0 { i } else { k };
                    let mut found = Vec::new();
                    for seed in 0..paths.seeds {
                        let ix = row * paths.seeds + seed;
                        if paths.valid[ix] {
                            found.push((
                                seed,
                                fit(on, worlds, &problems[i], &paths.paths[ix], deadline),
                                paths.length[ix],
                            ));
                        }
                    }
                    (i, found)
                })
                .collect::<Vec<_>>())
        })?;
        for (_, group) in groups {
            for (i, found) in group {
                let mut ok = false;
                for (seed, answer, length) in found {
                    let ix = i * out.seeds + seed;
                    match answer {
                        Ok(t) => {
                            ok = true;
                            out.paths[ix].clone_from(&t.control_points);
                            out.length[ix] = length;
                            out.timed[ix] = Some(t);
                            out.valid[ix] = true;
                        }
                        Err(why) => {
                            out.valid[ix] = false;
                            out.failures[i] = Some(why);
                        }
                    }
                }
                if ok {
                    out.failures[i] = None;
                    continue;
                }
                if pass == 0 && deadline.is_none_or(|d| Instant::now() < d) {
                    let p = &problems[i];
                    let (source, _) = p.ongoing.as_ref().expect("ongoing job");
                    let end = source.end();
                    let mut retry = p.clone();
                    retry.ongoing = None;
                    for &j in &p.hold {
                        retry.start[j] = end[j];
                        if let Goal::Joints(q) = &mut retry.goal {
                            q[j] = end[j];
                        }
                    }
                    if retry.start != p.start {
                        pending.push(i);
                        retries.push(retry);
                    }
                }
            }
        }
    }
    Ok(())
}
