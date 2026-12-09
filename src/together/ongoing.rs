//! Route the free joints and fit their departure against the busy joints' original clock.

use std::sync::Arc;
use std::time::Instant;

use super::sweep;
use crate::edges::{EdgeQuery, Keep, Search};
use crate::error::{Result, ensure_input};
use crate::shortcut::ShortcutOptions;
use crate::timing::Remaining;
use crate::{
    Contact, Device, Goal, Hand, JointState, PlanFailure, PlanOptions, PlanProblem, PlanResult,
    Robot, RobotPart, Timing, Trajectory, WorldId, Worlds, held, trajopt,
};

/// A measured state may include the velocities of busy joints. The new geometric search
/// holds those joints in its snapshot. Their executable derivatives come from the recording.
pub(crate) fn free_starts(
    robot: &Robot,
    problems: &mut std::borrow::Cow<'_, [PlanProblem]>,
) -> Result<()> {
    for i in 0..problems.len() {
        let p = &problems[i];
        let (Some((source, elapsed)), Some(m)) = (&p.ongoing, &p.start_motion) else {
            continue;
        };
        if m.velocity.len() != robot.dof()
            || m.acceleration.len() != robot.dof()
            || p.hold.iter().any(|&j| j >= robot.dof())
            || !p
                .hold
                .iter()
                .any(|&j| m.velocity[j] != 0. || m.acceleration[j] != 0.)
        {
            continue;
        }
        check_ongoing(robot, p, i)?;
        let mut state = JointState::new(robot.dof());
        source.at(*elapsed, &mut state);
        for &j in &p.hold {
            if m.velocity[j] != 0. || m.acceleration[j] != 0. {
                ensure_input!(
                    (m.velocity[j] - state.velocity[j]).abs()
                        <= 1e-4 * (1. + robot.max_velocity()[j])
                        && (m.acceleration[j] - state.acceleration[j]).abs()
                            <= 1e-4 * (1. + robot.max_acceleration()[j]),
                    "problem {i} measured motion differs from its ongoing trajectory at joint {j}"
                );
            }
        }
        let p = &mut problems.to_mut()[i];
        let m = p.start_motion.as_mut().expect("measured start");
        for &j in &p.hold {
            m.velocity[j] = 0.;
            m.acceleration[j] = 0.;
        }
        if m.velocity.iter().chain(&m.acceleration).all(|v| *v == 0.) {
            p.start_motion = None;
        }
    }
    Ok(())
}

pub(crate) fn check_ongoing(robot: &Robot, p: &PlanProblem, i: usize) -> Result<()> {
    let Some((source, elapsed)) = &p.ongoing else {
        return Ok(());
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
    ensure_input!(
        source.duration().is_finite(),
        "problem {i} ongoing duration must be finite"
    );
    if robot.hands() > 1 && robot.independent_arms.is_none() {
        let arms = super::plans::arms(robot);
        for chain in arms
            .chains
            .iter()
            .filter(|c| c.iter().any(|j| arms.synchronized.contains(j)))
        {
            ensure_input!(
                chain.iter().all(|j| p.hold.contains(j))
                    || chain.iter().all(|j| !p.hold.contains(j)),
                "problem {i} ongoing motion splits hands that share an actuator"
            );
        }
    }
    let pins = held::pinned(&p.holding, &p.constraints);
    // A tie may stay entirely on either clock. Taking only part of its joints would
    // separate the motions that keep the tie.
    for c in pins.iter() {
        robot.check_hand(c.hand, format_args!("problem {i} constraint names "))?;
        if let Some(other) = c.relative_to {
            robot.check_hand(
                other,
                format_args!("problem {i} constraint relative_to names "),
            )?;
        }
        let joints = std::iter::once(c.hand)
            .chain(c.relative_to)
            .flat_map(|h| robot.hand_joints(h));
        ensure_input!(
            joints.clone().all(|j| p.hold.contains(&j))
                || joints.into_iter().all(|j| !p.hold.contains(&j)),
            "problem {i} ongoing motion splits a constraint on hand {}",
            c.hand.0
        );
    }
    Ok(())
}

fn failure(robot: &Robot, p: &PlanProblem, why: sweep::Failure) -> PlanFailure {
    let sweep::Failure::Collision { time, contacts } = why else {
        return PlanFailure::NoSpline;
    };
    let free = (0..robot.hands())
        .map(Hand)
        .filter(|&h| robot.hand_joints(h).iter().any(|j| !p.hold.contains(j)));
    motion_conflict(robot, time, contacts, free)
}

pub(super) fn motion_conflict(
    robot: &Robot,
    time: f32,
    contacts: Vec<Contact>,
    preferred: impl Iterator<Item = Hand>,
) -> PlanFailure {
    let involves = |h: Hand, part: &RobotPart| match part {
        RobotPart::Held(who) => *who == h,
        RobotPart::Link(name) => {
            robot.hand_links(h).contains(&name.as_str())
                || robot
                    .links
                    .iter()
                    .position(|l| l.name == *name)
                    .is_some_and(|link| {
                        robot
                            .chain(link)
                            .any(|(_, j)| robot.chain(robot.ee_links[h.0]).any(|(_, k)| k == j))
                    })
        }
    };
    let involved = |h: Hand| {
        contacts.iter().any(|c| match c {
            Contact::SelfCollision { parts, .. } => parts.iter().any(|p| involves(h, p)),
            Contact::World { part, .. } => involves(h, part),
        })
    };
    let hand = preferred
        .chain((0..robot.hands()).map(Hand))
        .find(|&h| involved(h))
        .unwrap_or(Hand(0));
    PlanFailure::MotionConflict {
        hand,
        time,
        contacts,
    }
}

/// Rejects ongoing joint-goal problems whose inevitable combined final pose
/// (`free = goal`, `held = source.end()`) already collides, avoiding futile geometric search and
/// rerouting across phases when no path or delay can ever pass the sweep's end check.
pub(crate) fn preflight_conflicts(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
) -> Result<Vec<Option<PlanFailure>>> {
    device.check_worlds(worlds)?;
    let mut conflicts = vec![None; problems.len()];
    let candidates: Vec<usize> = problems
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            (p.ongoing.is_some() && matches!(p.goal, Goal::Joints(_))).then_some(i)
        })
        .collect();
    if candidates.is_empty() {
        return Ok(conflicts);
    }
    let holds: Vec<_> = candidates
        .iter()
        .map(|&i| problems[i].holding.as_slice())
        .collect();
    let groups = held::by_hold(device, worlds, &holds, |on, items| {
        let robot = on.robot();
        let dof = robot.dof();
        let mut q_end = vec![0.; dof];
        let mut source_end = vec![0.; dof];
        let mut fk = crate::robot::Fk::new(robot.links.len());
        let mut found = Vec::new();
        for &k in items {
            let i = candidates[k];
            let p = &problems[i];
            let (source, _) = p.ongoing.as_ref().expect("ongoing candidate");
            let Goal::Joints(goal) = &p.goal else {
                continue;
            };
            worlds.check(p.world, format_args!("problem {i}"))?;
            let scene = on.contact_world(worlds, p.world);
            // If the start itself collides, let `trajopt` report `StartCollides` rather than
            // masking it with a final-pose conflict.
            robot.fk_into(&p.start, &mut fk);
            if !crate::cpu::contacts(robot, scene, &fk, 0.).is_empty() {
                continue;
            }
            source.position_into(source.duration(), &mut source_end);
            q_end.copy_from_slice(goal);
            for &j in &p.hold {
                q_end[j] = source_end[j];
            }
            robot.fk_into(&q_end, &mut fk);
            let contacts = crate::cpu::contacts(robot, scene, &fk, 0.);
            if !contacts.is_empty() {
                found.push((i, PlanFailure::GoalCollides { contacts }));
            }
        }
        Ok(found)
    })?;
    for (_, group) in groups {
        for (i, why) in group {
            conflicts[i] = Some(why);
        }
    }
    Ok(conflicts)
}

/// Checks the executed composite trajectory against the planner's tapered clearance floor using
/// `Lanes::keeps_with` (via `Device::search`) at samples spaced no farther than `spacing` apart.
fn keeps_clearance(
    on: &Device,
    worlds: &Worlds,
    world: WorldId,
    t: &Trajectory,
    keep: &Keep,
    spacing: f32,
    deadline: Option<Instant>,
) -> bool {
    let end = t.duration();
    let dof = t.dof;
    let knots = t.clock_knots();
    let mut samples = Vec::new();
    let mut travel = vec![0.0f64; dof];
    for w in knots.windows(2) {
        travel.fill(0.0);
        t.travel_bounds(w[0], w[1], &mut travel);
        let span = travel.iter().map(|&d| d * d).sum::<f64>().sqrt() as f32;
        let sub = if span > 0.0 {
            ((span / spacing).ceil() as usize).max(4)
        } else {
            1
        };
        for k in 0..sub {
            let tau = w[0] + (w[1] - w[0]) * (k as f32 / sub as f32);
            let row = samples.len();
            samples.resize(row + dof, 0.0);
            t.position_into(tau, &mut samples[row..]);
        }
    }
    let row = samples.len();
    samples.resize(row + dof, 0.0);
    t.position_into(end, &mut samples[row..]);
    let total = samples.len() / dof;

    struct StatesCheck {
        query: Option<EdgeQuery>,
        total: usize,
        ok: bool,
    }
    impl Search for StatesCheck {
        fn request(&mut self, _: &mut Vec<f32>) -> Option<EdgeQuery> {
            self.query.take()
        }
        fn answer(&mut self, answer: usize) {
            self.ok = answer == self.total;
        }
    }

    let mut check = StatesCheck {
        query: Some(EdgeQuery {
            keep: Some(Arc::new(keep.clone())),
            ..EdgeQuery::states(world.0, samples)
        }),
        total,
        ok: false,
    };
    on.search(worlds, &mut [&mut check], deadline).is_ok() && check.ok
}

pub(super) fn fit(
    on: &Device,
    worlds: &Worlds,
    p: &PlanProblem,
    path: &[f32],
    timed: Option<&Trajectory>,
    clearance: Option<&ShortcutOptions>,
    deadline: Option<Instant>,
) -> std::result::Result<Trajectory, PlanFailure> {
    let (source, elapsed) = p.ongoing.as_ref().expect("ongoing job");
    let timing = Timing {
        start: p.start_motion.clone(),
        ..Default::default()
    };
    let mut t = match timed {
        Some(t) => t.clone(),
        None => Trajectory::time(on.robot(), path, &timing).map_err(|_| PlanFailure::NoSpline)?,
    };
    // Flatten the supplied busy joints' active tracks onto `t`, dropping already-finished legs.
    Remaining::attach(&mut t, source, *elapsed, &p.hold);
    let retained = t.remaining.as_ref().expect("attached busy clock");
    let end = retained.duration();
    let mut state = JointState::new(t.dof);
    t.at(0., &mut state);
    // Test every 5 ms departure through the busy motion's exact endpoint. A later departure
    // encounters the same stationary geometry. A moving start cannot wait.
    let stationary = path.chunks_exact(t.dof).all(|q| q == &path[..t.dof]);
    let ticks = if p.start_motion.is_some() || stationary {
        0
    } else {
        (end / 0.005).ceil() as usize
    };
    #[derive(Clone, Copy)]
    enum LinkClock {
        /// Driven by `t`'s own delayed spline (and optionally stationary ancestors).
        New,
        /// Every actuated joint on the chain is held or stationary; every moving retained track
        /// on the chain finishes by `rest_time` (`0.0` when parked, fixed, or stationary).
        Held { rest_time: f32 },
        /// Chain mixes moving `New` joints with moving retained tracks.
        Mixed,
    }
    let mut joint_clocks = vec![LinkClock::Held { rest_time: 0. }; t.dof];
    for (j, slot) in joint_clocks.iter_mut().enumerate() {
        if let Some(track) = retained.tracks.iter().find(|tr| tr.joints.contains(&j)) {
            *slot = LinkClock::Held {
                rest_time: track.duration().max(0.),
            };
        } else if retained.parked.iter().any(|&(k, _)| k == j) {
            *slot = LinkClock::Held { rest_time: 0. };
        } else if path.chunks_exact(t.dof).any(|q| q[j] != path[j]) {
            *slot = LinkClock::New;
        }
    }
    let link_clocks: Vec<LinkClock> = (0..on.robot().links.len())
        .map(|l| {
            let mut has_new = false;
            let mut has_moving_held = false;
            let mut max_rest = 0.0_f32;
            for (_, j) in on.robot().chain(l) {
                match joint_clocks[j] {
                    LinkClock::New => has_new = true,
                    LinkClock::Held { rest_time } => {
                        if rest_time > 0. {
                            has_moving_held = true;
                            max_rest = max_rest.max(rest_time);
                        }
                    }
                    LinkClock::Mixed => unreachable!("joint clocks are never mixed"),
                }
            }
            match (has_new, has_moving_held) {
                (true, true) => LinkClock::Mixed,
                (true, false) => LinkClock::New,
                (false, _) => LinkClock::Held {
                    rest_time: max_rest,
                },
            }
        })
        .collect();
    let link_clock = |part: &RobotPart| -> LinkClock {
        let name = held::link_of(part);
        on.robot()
            .links
            .iter()
            .position(|l| l.name == name)
            .map_or(LinkClock::Mixed, |l| link_clocks[l])
    };
    let is_immutable = |c: &Contact, rest_cutoff: f32| -> bool {
        match c {
            Contact::World { part, .. } => {
                matches!(link_clock(part), LinkClock::New | LinkClock::Held { .. })
            }
            Contact::SelfCollision { parts: [a, b], .. } => match (link_clock(a), link_clock(b)) {
                (LinkClock::New, LinkClock::New)
                | (LinkClock::Held { .. }, LinkClock::Held { .. }) => true,
                (LinkClock::New, LinkClock::Held { rest_time })
                | (LinkClock::Held { rest_time }, LinkClock::New) => rest_time <= rest_cutoff,
                _ => false,
            },
        }
    };
    if let Goal::Poses(goals) = &p.goal {
        let fk = on.robot().fk(&t.end());
        let ik = PlanOptions::default().settings().goal_ik;
        let hands: Vec<_> = goals
            .iter()
            .enumerate()
            .filter_map(|(h, g)| {
                Some(crate::HandResidual::measured(
                    on.robot(),
                    &fk,
                    h,
                    p.tool_offsets.get(h).copied().flatten(),
                    (*g)?,
                    &ik,
                ))
            })
            .collect();
        if hands.iter().any(|h| !h.converged) {
            return Err(PlanFailure::GoalUnreachable { hands });
        }
    }
    let floor = clearance.and_then(|s| {
        let c = s.clearance.min(trajopt::SPLINE_MARGIN);
        (c > 0.0).then(|| {
            (
                Keep {
                    clearance: c,
                    apart: 0.0,
                    ramp: s.clearance_ramp,
                    ends: vec![t.start(), t.end()],
                },
                s.resolution,
            )
        })
    });
    let pins = held::pinned(&p.holding, &p.constraints);
    let region = (!pins.is_empty()).then(|| crate::constraint::Region::new(on.robot(), &pins));
    let mut checker = sweep::Sweep::for_curve(on, worlds, p.world, &t, region.as_ref())
        .map_err(|e| failure(on.robot(), p, e))?;
    let mut witness = None;
    let mut recent: Vec<(f32, f32, Option<sweep::WitnessPair>)> = Vec::with_capacity(4);
    'ticks: for k in 0..=ticks {
        if k > 0 && deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(PlanFailure::OutOfTime);
        }
        let delay = (k as f32 * 0.005).min(end);
        t.remaining.as_mut().expect("retained clock").delay = delay;
        for &(at, old_delay, pair) in recent.iter().rev() {
            // Keep each side of a recent contact fixed in turn. A witnessed penetration
            // excludes this departure without another proof over the whole spline.
            let hit = |checker: &mut sweep::Sweep<'_>, time: f32| {
                if let Some(wp) = pair {
                    checker.witness_collides(&t, time, wp)
                } else {
                    let mut pos = vec![0.; t.dof];
                    t.position_into(time, &mut pos);
                    !crate::cpu::contacts(
                        on.robot(),
                        on.contact_world(worlds, p.world),
                        &on.robot().fk(&pos),
                        0.,
                    )
                    .is_empty()
                }
            };
            if hit(&mut checker, at) {
                if delay >= at {
                    break 'ticks;
                }
                continue 'ticks;
            }
            if hit(&mut checker, at + (delay - old_delay)) {
                continue 'ticks;
            }
        }
        match checker.check(&t) {
            Ok(()) if t.check_attached(on.robot(), &state).is_ok() => {
                if floor.as_ref().is_none_or(|(keep, spacing)| {
                    keeps_clearance(on, worlds, p.world, &t, keep, *spacing, deadline)
                }) {
                    return Ok(t);
                }
            }
            Err(sweep::Failure::Collision { time, contacts }) => {
                // Once the colliding held links rest, shifting the active arm later reproduces
                // its contact at the shifted time. Contacts at or before `delay`, or entirely on
                // one clock, cannot be separated by waiting longer either.
                let immutable = time <= delay
                    || time >= end
                    || time == t.duration()
                    || contacts.iter().any(|c| is_immutable(c, time));
                let entry = (time, delay, checker.last_witness());
                if recent.len() == 4 {
                    recent.remove(0);
                }
                recent.push(entry);
                witness = Some(failure(
                    on.robot(),
                    p,
                    sweep::Failure::Collision { time, contacts },
                ));
                if immutable {
                    break;
                }
            }
            Err(sweep::Failure::Precision {
                time,
                lo,
                below_floor,
                pair,
            }) if is_immutable(&pair, if below_floor { time } else { lo }) => {
                // Translating a link-world, same-clock, or already-parked link pair in time
                // cannot separate its geometry. Try the next route if this one cannot certify.
                return Err(PlanFailure::NoSpline);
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
    options: &PlanOptions,
    out: &mut PlanResult,
    deadline: Option<Instant>,
) -> Result<()> {
    let mut pending: Vec<_> = problems
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.ongoing.is_some().then_some(i))
        .collect();
    if pending.is_empty() {
        return Ok(());
    }
    out.timed.resize_with(out.paths.len(), || None);
    // Search beside the running arm at its present pose, at rest, and halfway there. Each
    // resulting route must clear its actual, time-varying pose for the entire command.
    for phase in [0., 1., 0.5] {
        if pending.is_empty() {
            break;
        }
        let mut work = std::mem::take(&mut pending);
        let rerouted = if phase == 0. {
            None
        } else {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            let mut requests = vec![];
            work.retain(|&i| {
                let p = &problems[i];
                let (source, elapsed) = p.ongoing.as_ref().expect("ongoing job");
                let mut state = JointState::new(source.dof);
                source.at(elapsed + (source.duration() - elapsed) * phase, &mut state);
                let mut proxy = p.clone();
                proxy.ongoing = None;
                for &j in &p.hold {
                    proxy.start[j] = state.position[j];
                    if let Goal::Joints(q) = &mut proxy.goal {
                        q[j] = state.position[j];
                    }
                }
                let pins=held::pinned(&p.holding,&p.constraints);
                if !pins.is_empty() && (crate::constraint::breach(device.robot(),&pins,&proxy.start).is_some() ||
                    matches!(&proxy.goal,Goal::Joints(q) if crate::constraint::breach(device.robot(),&pins,q).is_some())){
                    pending.push(i);return false;
                }
                if proxy.start == p.start {
                    pending.push(i);
                    return false;
                }
                requests.push(proxy);
                true
            });
            if work.is_empty() {
                continue;
            }
            let mut settings = options.settings();
            settings.time_budget = deadline.map(|d| d.saturating_duration_since(Instant::now()));
            Some(trajopt::plan_with(device, worlds, &requests, &settings)?)
        };
        let paths = rerouted.as_ref().unwrap_or(out);
        let holds: Vec<_> = work
            .iter()
            .map(|&i| problems[i].holding.as_slice())
            .collect();
        let shortcut = options.settings().shortcut;
        let groups = held::by_hold(device, worlds, &holds, |on, items| {
            on.in_turns(&mut items.to_vec(), |_, &mut k| {
                let i = work[k];
                let row = if phase == 0. { i } else { k };
                let p = &problems[i];
                let mut answers = Vec::new();
                for seed in 0..paths.seeds {
                    let ix = row * paths.seeds + seed;
                    if paths.valid[ix] {
                        let timed = paths.timed.get(ix).and_then(Option::as_ref);
                        answers.push((
                            seed,
                            fit(on, worlds, p, &paths.paths[ix], timed, None, deadline),
                        ));
                    }
                }
                if answers.is_empty()
                    && phase == 0.
                    && !matches!(out.failures[i], Some(PlanFailure::StartCollides { .. }))
                    && p.start_motion.is_none()
                    && p.constraints.is_empty()
                    && p.holding.iter().all(|h| h.also.is_empty())
                    && let Goal::Joints(goal) = &p.goal
                {
                    // A straight path can clear the moving obstacle even when its snapshot
                    // rejects a geometric endpoint. Test it on the actual clock as well,
                    // keeping the planner's tapered clearance floor on the composite motion.
                    let mut cp = p.start.repeat(3);
                    cp.extend(p.start.iter().zip(goal).map(|(a, b)| a.midpoint(*b)));
                    cp.extend(goal.repeat(3));
                    answers.push((0, fit(on, worlds, p, &cp, None, Some(&shortcut), deadline)));
                }
                Ok((i, answers))
            })
        })?;
        for (_, group) in groups {
            for (i, answers) in group {
                let mut valid = false;
                for (seed, answer) in answers {
                    let ix = i * out.seeds + seed;
                    match answer {
                        Ok(t) => {
                            valid = true;
                            out.length[ix] = t.sampled_length();
                            out.paths[ix].clear();
                            out.timed[ix] = Some(t);
                            out.valid[ix] = true;
                        }
                        Err(why) => {
                            out.valid[ix] = false;
                            out.timed[ix] = None;
                            if !matches!(out.failures[i], Some(PlanFailure::MotionConflict { .. }))
                            {
                                out.failures[i] = Some(why);
                            }
                        }
                    }
                }
                if valid {
                    out.failures[i] = None;
                } else if !matches!(out.failures[i], Some(PlanFailure::StartCollides { .. })) {
                    pending.push(i);
                }
            }
        }
    }
    Ok(())
}
