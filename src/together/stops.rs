//! Route each hand through its stops, then time all the routes together.

use std::time::Instant;

use super::fit::{self, Job, PathStep, Rejected, Together};
use crate::error::{Result, ensure_input, input};
use crate::trajopt::{self, PlanSettings};
use crate::{Device, Goal, Hand, PlanFailure, PlanProblem, PlanResult, Robot, Stop, Worlds};

/// One hand's way through its stops.
struct Route<'a> {
    hand: Hand,
    joints: Vec<usize>,
    stops: &'a [Stop],
    /// The configuration its last routed leg ends at.
    at: Vec<f32>,
    steps: Vec<PathStep>,
}

fn routes<'a>(robot: &Robot, pi: usize, p: &'a PlanProblem) -> Result<Vec<Route<'a>>> {
    let Goal::Stops(lists) = &p.goal else {
        return Err(input!("problem {pi}: expected ordered stops"));
    };
    ensure_input!(
        p.start_motion.is_none()
            && p.ongoing.is_none()
            && p.constraints.is_empty()
            && p.holding.is_empty(),
        "problem {pi}: stops start at rest, with no ongoing motion, constraints or held objects"
    );
    ensure_input!(
        lists.len() == robot.hands(),
        "problem {pi}: {} lists of stops for {} hands",
        lists.len(),
        robot.hands()
    );
    trajopt::check_tool_offsets(robot, pi, &p.goal, &p.tool_offsets)?;
    for &j in &p.hold {
        ensure_input!(
            j < robot.dof(),
            "problem {pi}: held joint {j} is outside the robot's {} joints",
            robot.dof()
        );
    }
    let mut owner = vec![None::<usize>; robot.dof()];
    let mut routes = Vec::new();
    for (h, stops) in lists.iter().enumerate() {
        let joints = robot.hand_joints(Hand(h));
        ensure_input!(
            stops.is_empty() || !joints.is_empty(),
            "problem {pi}: hand {h} has no joints to stop"
        );
        for &j in &joints {
            if let Some(earlier) = owner[j] {
                ensure_input!(
                    stops.is_empty() && lists[earlier].is_empty(),
                    "problem {pi}: hands {earlier} and {h} share joint {}, so their stops cannot be timed apart",
                    robot.joint_names()[j]
                );
            }
            owner[j] = Some(h);
        }
        if stops.is_empty() {
            continue;
        }
        let mut q = p.start.clone();
        for (k, stop) in stops.iter().enumerate() {
            ensure_input!(
                stop.joints.len() == joints.len(),
                "problem {pi}: stop {k} of hand {h} has {} values for the hand's {} joints",
                stop.joints.len(),
                joints.len()
            );
            if let Some(path) = &stop.path {
                crate::timing::check_path(path, joints.len())?;
                let mut rows = path.chunks_exact(joints.len());
                let first = rows.next().expect("a checked path has seven or more rows");
                ensure_input!(
                    joints.iter().zip(first).all(|(&j, &v)| v == q[j])
                        && rows.by_ref().take(2).all(|row| row == first)
                        && rows.rev().take(3).all(|row| row == stop.joints),
                    "problem {pi}: hand {h}'s path to stop {k} must start at the preceding configuration and end at the stop, at rest"
                );
                for (axis, &j) in joints
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| p.hold.contains(j))
                {
                    ensure_input!(
                        path.chunks_exact(joints.len())
                            .all(|row| row[axis] == p.start[j]),
                        "problem {pi}: path to stop {k} of hand {h} moves held joint {j}"
                    );
                }
            }
            for (&j, &v) in joints.iter().zip(&stop.joints) {
                ensure_input!(
                    !p.hold.contains(&j) || v == p.start[j],
                    "problem {pi}: stop {k} of hand {h} moves held joint {j} to {v}"
                );
                q[j] = v;
            }
            let reachable = q.iter().all(|v| v.is_finite()) && robot.within(&q);
            ensure_input!(
                reachable,
                "problem {pi}: stop {k} of hand {h} must be finite and within the joint limits"
            );
            ensure_input!(
                stop.dwell.is_finite() && stop.dwell >= 0.0,
                "problem {pi}: stop {k} of hand {h} has dwell {}",
                stop.dwell
            );
        }
        routes.push(Route {
            hand: Hand(h),
            joints,
            stops,
            at: p.start.clone(),
            steps: Vec::with_capacity(stops.len() + 1),
        });
    }
    ensure_input!(!routes.is_empty(), "problem {pi}: no hand has a stop");
    Ok(routes)
}

/// The robot with no collision checks between links that different hands move, to route a leg
/// against the world and its own arm alone. Where the other hands are by then is for the timing.
fn apart(robot: &Robot) -> Result<Robot> {
    let mut apart = robot.clone();
    apart.wrapping.fill(false);
    apart.turns.fill(false);
    if robot.hands() == 1 {
        return Ok(apart);
    }
    let mut hands = vec![Vec::new(); robot.dof()];
    for h in 0..robot.hands() {
        for j in robot.hand_joints(Hand(h)) {
            hands[j].push(h);
        }
    }
    // A link belongs to a hand when that hand alone moves it.
    let owners: Vec<Option<usize>> = (0..robot.links.len())
        .map(|link| {
            let mut movers = robot.chain(link).flat_map(|(_, dof)| hands[dof].iter());
            let first = movers.next()?;
            movers.all(|h| h == first).then_some(*first)
        })
        .collect();
    let mut model = robot.collision_model().clone();
    for (a, &first) in owners.iter().enumerate() {
        for (b, &second) in owners.iter().enumerate().skip(a + 1) {
            if first.is_some() && second.is_some() && first != second {
                let ignored = model
                    .self_collision_ignore
                    .entry(robot.links[a].name.clone())
                    .or_default();
                ignored.push(robot.links[b].name.clone());
            }
        }
    }
    apart
        .set_collision_model(model)
        .map_err(|e| input!("{e:#}"))?;
    Ok(apart)
}

/// Dispatch a batch containing stops and restore the problem order for a mixed batch.
pub(super) fn plan_batch(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    options: &crate::PlanOptions,
    settings: &PlanSettings,
) -> Result<PlanResult> {
    let is_stops = |i: usize| matches!(problems[i].goal, Goal::Stops(_));
    if (0..problems.len()).all(is_stops) {
        return plan_stops(device, worlds, problems, settings);
    }
    let (stops, other): (Vec<_>, Vec<_>) = (0..problems.len()).partition(|&i| is_stops(i));
    let routed = plan_stops(
        device,
        worlds,
        &crate::held::subset(problems, &stops),
        settings,
    )?;
    let rest = crate::plan(
        device,
        worlds,
        &crate::held::subset(problems, &other),
        options,
    )?;
    Ok(PlanResult::gather(
        problems.len(),
        1 + settings.seeds,
        vec![(stops, routed), (other, rest)],
    ))
}

/// Plans problems whose goals are stops ([`Goal::Stops`]): each leg as its own plan against the
/// world and its own arm, a round of the batch for each stop so a leg starts where the last one
/// ended, then one fitted schedule a problem.
fn plan_stops(
    device: &Device,
    worlds: &Worlds,
    problems: &[PlanProblem],
    settings: &PlanSettings,
) -> Result<PlanResult> {
    let robot = device.robot();
    let n = robot.dof();
    let deadline = settings
        .time_budget
        .and_then(|budget| Instant::now().checked_add(budget));
    device.check_worlds(worlds)?;
    let problems = trajopt::corrected_starts(robot, problems)?;
    ensure_input!(
        crate::device::fits_batch(problems.len(), 1 + settings.seeds),
        "{} problems of {} optimization seeds each are more items than a batch holds",
        problems.len(),
        settings.seeds
    );
    let mut plans = Vec::with_capacity(problems.len());
    for (pi, p) in problems.iter().enumerate() {
        worlds.check(p.world, format_args!("problem {pi}"))?;
        plans.push(routes(robot, pi, p)?);
    }
    let item_world: Vec<_> = problems.iter().map(|p| p.world).collect();
    let starts: Vec<f32> = problems.iter().flat_map(|p| &p.start).copied().collect();
    let mut failures: Vec<Option<PlanFailure>> = device
        .contacts(worlds, &item_world, &starts, 0.0, &[])?
        .into_iter()
        .map(|contacts| (!contacts.is_empty()).then_some(PlanFailure::StartCollides { contacts }))
        .collect();
    let mut routing = None;
    let rounds = plans.iter().flatten().map(|route| route.stops.len()).max();
    for k in 0..rounds.unwrap_or(0) {
        let mut legs = Vec::new();
        let mut owners = Vec::new();
        for (pi, plan) in plans.iter_mut().enumerate() {
            if failures[pi].is_some() {
                continue;
            }
            for (ri, route) in plan.iter_mut().enumerate() {
                let Some(stop) = route.stops.get(k) else {
                    continue;
                };
                let mut goal = route.at.clone();
                for (&j, &v) in route.joints.iter().zip(&stop.joints) {
                    goal[j] = v;
                }
                let dwell = k.checked_sub(1).map_or(0.0, |k| route.stops[k].dwell);
                if let Some(own) = &stop.path {
                    // The fit checks that it starts where the hand is and rests at both ends.
                    let mut path = route.at.repeat(own.len() / route.joints.len());
                    for (row, q) in path.chunks_mut(n).zip(own.chunks(route.joints.len())) {
                        for (&j, &v) in route.joints.iter().zip(q) {
                            row[j] = v;
                        }
                    }
                    route.at = goal;
                    route.steps.push(PathStep { path, dwell });
                    continue;
                }
                if goal == route.at {
                    route.steps.push(PathStep {
                        path: goal.repeat(7),
                        dwell,
                    });
                    continue;
                }
                legs.push(PlanProblem {
                    world: problems[pi].world,
                    hold: (0..n)
                        .filter(|j| !route.joints.contains(j) || problems[pi].hold.contains(j))
                        .collect(),
                    ..PlanProblem::new(route.at.clone(), goal)
                });
                owners.push((pi, ri));
            }
        }
        if legs.is_empty() {
            continue;
        }
        if routing.is_none() && (robot.hands() > 1 || robot.turns.contains(&true)) {
            routing = Some(device.with_robot(&apart(robot)?)?);
        }
        let on = routing.as_ref().unwrap_or(device);
        let mut routed = trajopt::plan_from_starts(on, worlds, &legs, settings, deadline)?;
        for (li, &(pi, ri)) in owners.iter().enumerate() {
            let Some(item) = routed.best(li) else {
                if failures[pi].is_none() {
                    failures[pi] = routed.failures[li].take();
                }
                continue;
            };
            let route = &mut plans[pi][ri];
            let path = std::mem::take(&mut routed.paths[item]);
            route.at.copy_from_slice(&path[path.len() - n..]);
            let dwell = k.checked_sub(1).map_or(0.0, |k| route.stops[k].dwell);
            route.steps.push(PathStep { path, dwell });
        }
    }
    let seeds = 1 + settings.seeds;
    let mut result = PlanResult {
        timed: vec![None; problems.len() * seeds],
        seeds,
        paths: vec![Vec::new(); problems.len() * seeds],
        valid: vec![false; problems.len() * seeds],
        length: vec![f32::INFINITY; problems.len() * seeds],
        failures,
    };
    let routed: Vec<usize> = (0..problems.len())
        .filter(|&pi| result.failures[pi].is_none())
        .collect();
    let hands: Vec<Vec<Hand>> = routed
        .iter()
        .map(|&pi| plans[pi].iter().map(|route| route.hand).collect())
        .collect();
    let requests: Vec<Together> = routed
        .iter()
        .map(|&pi| {
            let paths = std::mem::take(&mut plans[pi]).into_iter().map(|route| {
                let mut steps = route.steps;
                // The last stop's dwell is a wait that departs nowhere.
                let dwell = route.stops.last().map_or(0.0, |stop| stop.dwell);
                if dwell > 0.0 {
                    steps.push(PathStep {
                        path: route.at.repeat(7),
                        dwell,
                    });
                }
                steps
            });
            Together {
                world: problems[pi].world,
                paths: paths.collect(),
                holding: vec![],
                schedule: true,
            }
        })
        .collect();
    let mut jobs = requests
        .iter()
        .map(|request| Job::new(robot, request))
        .collect::<Result<Vec<_>>>()?;
    let answers = fit::solve(device, worlds, &mut jobs, deadline)?;
    for ((&pi, answer), hands) in routed.iter().zip(answers).zip(hands) {
        match answer {
            Ok(fitted) => {
                let item = pi * seeds;
                result.valid[item] = true;
                result.length[item] = fitted.trajectory.sampled_length();
                result.timed[item] = Some(fitted.trajectory);
            }
            Err(Rejected::Collision(conflict)) => {
                let moving = hands
                    .into_iter()
                    .zip(conflict.at)
                    .filter_map(|(h, at)| (at.fract() > 0.0).then_some(h));
                result.failures[pi] = Some(super::ongoing::motion_conflict(
                    robot,
                    conflict.time,
                    conflict.contacts,
                    moving,
                ));
            }
            Err(Rejected::Uncertified) => {
                let late = deadline.is_some_and(|d| Instant::now() >= d);
                result.failures[pi] = Some(if late {
                    PlanFailure::OutOfTime
                } else {
                    PlanFailure::NoSpline
                });
            }
        }
    }
    Ok(result)
}
