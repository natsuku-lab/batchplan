//! One hand passing what it holds to another hand of the same robot ([`handover`]), a task on
//! the same steps as [`pick`](crate::pick()) and [`place`](crate::place()): its candidates (each
//! meeting with each of the taker's grasps) run with every other task's, step by step, each step
//! one batch, and every one that gets through comes back quickest first. [`handover_poses`] and
//! [`handover_grasps`] propose the meetings and the grasps.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::ops::Range;

use glam::{Mat3, Quat, Vec2, Vec3};

use crate::constraint::HandConstraint;
use crate::device::{Device, Worlds};
use crate::error::{Result, ensure_input};
use crate::held::{self, Held};
use crate::rng::Rng;
use crate::robot::Robot;
use crate::task::{
    self, Candidate, Extras, Giver, Leg, Outcome, Steps, TaskFailure, TaskOptions, TaskPlan,
    TaskStep, Wave,
};
use crate::types::{Hand, Pose, WorldId};
use crate::world::{Obstacle, Touch};

/// One hand passing the object it holds to another hand of the same robot: both hands meet with
/// it, the taker moves in to its grasp, and once the taker's gripper closes and the giver's
/// opens, the giver moves off.
#[derive(Clone, Debug)]
pub struct Handover {
    /// The world in the batch, the first by default. The held object is not one of its
    /// obstacles.
    pub world: WorldId,
    /// Where the robot starts, at rest, the giving hand holding the object.
    pub start: Vec<f32>,
    /// What the giving hand holds, and how: a pick's [`TaskPlan::effect`].
    pub held: Held,
    /// The hand that takes it.
    pub to: Hand,
    /// Poses of the object's frame where it changes hands, in the robot's frame; any one will do.
    /// [`handover_poses`] proposes some where both arms reach.
    pub meetings: Vec<Pose>,
    /// Poses of the taking hand's IK frame that grasp the object, in the object's frame.
    /// [`handover_grasps`] turns the giver's grasp to the object's other end.
    pub grasps: Vec<Pose>,
    /// How far back along its own z axis the taking hand begins to move in (meters).
    pub approach: f32,
    /// How far back along its own z axis the giving hand moves once it lets go (meters).
    pub retreat: f32,
    /// Where the hands must stay on the way to the meeting ([`HandConstraint`]), as an object
    /// carried level. The start must keep them; a meeting whose move in begins where they break
    /// stops at the transit.
    pub constraints: Vec<HandConstraint>,
    /// How many plans will do, as [`Pick::enough`](crate::Pick::enough): `None`, every meeting is
    /// tried with every grasp; with a count, they are tried in their order, each meeting with all
    /// its grasps before the next, 32 and then twice as many each time, until that many have got
    /// through. Put the meetings worth having first.
    pub enough: Option<usize>,
    /// What other hands hold through the handover, beside `held` ([`Held`]s, as a problem's
    /// `holding`), each checked as part of the robot at every step: empty, nothing. A call runs the
    /// tasks that hold alike as a batch of their own, as it runs problems, and a task gives and
    /// takes with hands that hold none.
    pub holding: Vec<Held>,
}

impl Handover {
    /// `held` passed from its hand to hand `to` from `start` in the first world: at the meetings
    /// [`handover_poses`] proposes, by the grasps [`handover_grasps`] gives, the taker moving in
    /// 10 cm and the giver backing off 10 cm, each along its z axis.
    #[must_use]
    pub fn new(robot: &Robot, start: impl Into<Vec<f32>>, held: Held, to: Hand) -> Self {
        let start = start.into();
        Self {
            world: WorldId::default(),
            meetings: handover_poses(robot, &start, &held, to, &MeetingOptions::default()),
            grasps: handover_grasps(&held),
            start,
            held,
            to,
            approach: 0.1,
            retreat: 0.1,
            constraints: vec![],
            enough: None,
            holding: vec![],
        }
    }
}

/// What a handover leaves: the plan's effect ([`TaskPlan::effect`]).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Handed {
    /// What the taker holds, and how.
    pub held: Held,
    /// The object's pose where it changed hands, in the robot's frame.
    pub meeting: Pose,
}

/// Passes each task's held object to the hand that takes it, trying each meeting with each of the
/// taker's grasps: candidate `meeting * grasps.len() + grasp`. At a meeting the object stands in
/// the world where it changes hands, the giver's hand and the taker's fingers free to touch it:
/// IK solves both hands there at once, the giver holding the object as it does and the taker at
/// its grasp; the taker's move in runs backward from there with the giver's joints held, and the
/// giver's move away runs from there with the taker's held, as on a robot whose arms share a
/// torso the other arm must not move. The way to the meeting is planned with the object in the
/// giver's hand. Run the transit and the approach, close the taker's gripper, open the giver's,
/// then run the departure. What rides on the object ([`Held::carries`]) stands on it at the
/// meeting, where no hand may touch it, and rides on in the taker's hold. `device` is the robot's
/// without the object.
pub fn handover(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Handover],
    o: &TaskOptions,
) -> Result<Vec<std::result::Result<Vec<TaskPlan<Handed>>, TaskFailure>>> {
    let corrected = device
        .robot()
        .correct_starts(tasks, "task", |t| &t.start, |t| &mut t.start)?;
    check_handovers(device.robot(), worlds, &corrected, o)?;
    let holding: Vec<&[Held]> = corrected.iter().map(|t| &t.holding[..]).collect();
    held::by_task_hold(device, worlds, &holding, |device, numbers| {
        hand_over(device, worlds, &held::subset(&corrected, numbers), o)
    })
}

fn check_handovers(
    robot: &Robot,
    worlds: &Worlds,
    tasks: &[Handover],
    o: &TaskOptions,
) -> Result<()> {
    task::check_options(o)?;
    for (i, t) in tasks.iter().enumerate() {
        task::check_task(
            robot,
            worlds,
            i,
            &steps(t),
            &t.start,
            ("to", t.to),
            &t.holding,
        )?;
        t.held
            .check_for_task(robot, worlds, &t.holding, &format!("task {i}: held"))?;
        t.held.check_one_hand(&format!("task {i}"))?;
        ensure_input!(
            t.held.payload.is_none() || robot.dynamics.gravity.is_none(),
            "task {i}: hands it to the other hand with a payload of {} kg, and how its weight is \
             shared between the arms as it passes is not determined: torque limits are kept for an \
             object one hand holds",
            t.held.payload.map_or(0.0, |p| p.mass)
        );
        ensure_input!(
            t.to != t.held.hand,
            "task {i}: hand {} takes what it holds already",
            t.to.0
        );
        task::check_poses(i, "meeting", t.meetings.iter())?;
        task::check_poses(i, "grasp", t.grasps.iter())?;
        ensure_input!(
            t.approach.is_finite() && t.approach > 0.0 && t.retreat.is_finite() && t.retreat > 0.0,
            "task {i} needs a positive approach and retreat, got {} and {} m",
            t.approach,
            t.retreat
        );
        ensure_input!(
            t.enough != Some(0),
            "task {i}: at least one plan must be enough, got 0"
        );
    }
    Ok(())
}

/// [`handover`] for checked tasks that hold alike beside what they pass: each meeting with each
/// grasp, or as many as will do ([`Handover::enough`]).
fn hand_over(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Handover],
    o: &TaskOptions,
) -> Result<Vec<Outcome<Handed>>> {
    let robot = device.robot();
    // A device holding each task's object, as `place` builds them.
    let mut helds: Vec<&Held> = vec![];
    let mut holder_of = vec![];
    for t in tasks {
        let h = match helds.iter().position(|held| **held == t.held) {
            Some(h) => h,
            None => {
                helds.push(&t.held);
                helds.len() - 1
            }
        };
        holder_of.push(h);
    }
    let holders = held::holders(device, robot, &helds)?;
    let counts = tasks.iter().map(|t| t.meetings.len() * t.grasps.len());
    let counts: Vec<usize> = counts.collect();
    let enough: Vec<Option<usize>> = tasks.iter().map(|t| t.enough).collect();
    task::in_waves(&counts, &enough, |next| {
        let tried = exchange(device, worlds, tasks, next, (&holder_of, &holders), o)?;
        let mut wave: Vec<Wave<Handed>> = tasks.iter().map(|_| Wave::default()).collect();
        for (i, outcome) in tried.into_iter().enumerate() {
            wave[i].take(outcome, |k| next[i].start + k);
        }
        Ok(wave)
    })
}

/// Tries the candidates `next` of each task, each numbered from the first of them. `holder_of`
/// each task is which of `holders` holds its object.
fn exchange(
    device: &Device,
    worlds: &Worlds,
    tasks: &[Handover],
    next: &[Range<usize>],
    (holder_of, holders): (&[usize], &[Device]),
    o: &TaskOptions,
) -> Result<Vec<Outcome<Handed>>> {
    let robot = device.robot();
    // A candidate's meeting and grasp, among its task's.
    let exchanged = |task: usize, index: usize| {
        let (k, grasps) = (next[task].start + index, tasks[task].grasps.len());
        (k / grasps, k % grasps)
    };
    let mut candidates = vec![];
    for (t, task) in tasks.iter().enumerate() {
        let from = task.held.hand;
        let steps = steps(task);
        let (giving, taking) = (robot.hand_joints(from), robot.hand_joints(task.to));
        let idle: Vec<usize> = robot
            .idle_joints(task.to)
            .into_iter()
            .filter(|j| !giving.contains(j))
            .collect();
        for index in 0..next[t].len() {
            let (m, g) = exchanged(t, index);
            let meeting = task.meetings[m];
            let gives = meeting.mul_pose(task.held.grasp);
            let at = meeting.mul_pose(task.grasps[g]);
            let poses = [
                task::behind(at, task.approach),
                at,
                task::behind(gives, task.retreat),
            ];
            let mut c = Candidate::new(t, index, &steps, task.to, &task.start, poses);
            c.giver = Some(Giver {
                hand: from,
                at: gives,
                hold_in: giving.clone(),
                hold_away: taking.clone(),
                idle: idle.clone(),
                meeting,
            });
            candidates.push(c);
        }
    }

    // Starts clear of everything, holding the object.
    let worlds_of: Vec<WorldId> = tasks.iter().map(|t| t.world).collect();
    let mut starting = task::by_holder(
        task::live(&mut candidates, TaskStep::Start),
        holder_of,
        holders,
    );
    device.in_turns(&mut starting, |h, group| {
        task::start(&holders[h], worlds, group, &worlds_of)
    })?;

    // Both hands at the meeting and the straight moves there, the object standing where it changes
    // hands: a world for each meeting, where the giver's hand and the taker's fingers may touch it.
    if !task::live(&mut candidates, TaskStep::Reach).is_empty() {
        // Each task's first world, and which of its meetings that world is of.
        let mut first_meeting = vec![];
        let mut meetings = vec![];
        for (i, t) in tasks.iter().enumerate() {
            let tried = match next[i].len() {
                0 => 0..0,
                more => exchanged(i, 0).0..exchanged(i, more - 1).0 + 1,
            };
            first_meeting.push((meetings.len(), tried.start));
            let mut touching = robot.hand_links(t.held.hand);
            touching.extend(task::fingers(robot, t.to));
            for &meeting in &t.meetings[tried] {
                let mut w = worlds[t.world.0].clone();
                for shape in t.held.shapes_at(meeting) {
                    w.add(Obstacle {
                        touch: vec![Touch::new(touching.iter().copied())],
                        ..shape
                    });
                }
                // What rides on it stands with it, touched by no hand.
                for rider in t.held.carried_at(meeting) {
                    w.add(rider);
                }
                meetings.push(w);
            }
        }
        let meetings = device.upload(&meetings)?;
        let at_its_meeting = |_: usize, c: &Candidate| {
            let (world, first) = first_meeting[c.task];
            WorldId(world + exchanged(c.task, c.index).0 - first)
        };
        // The fingers where each hold says they closed: a device relocked so for each set of
        // values, which builds nothing, its tasks' candidates a batch of their own at each step.
        let mut locks: Vec<&HashMap<String, f32>> = vec![];
        let mut lock_of = vec![];
        for t in tasks {
            let k = locks.iter().position(|l| **l == t.held.locked);
            lock_of.push(k.unwrap_or_else(|| {
                locks.push(&t.held.locked);
                locks.len() - 1
            }));
        }
        let relocked: Vec<Device> = locks
            .iter()
            .map(|locked| device.with_robot(&robot.relock(locked)?))
            .collect::<Result<_>>()?;
        let mut each =
            |step: TaskStep,
             run: &(dyn Fn(&Device, &mut [&mut Candidate]) -> Result<()> + Sync)| {
                let mut groups =
                    task::by_holder(task::live(&mut candidates, step), &lock_of, &relocked);
                device
                    .in_turns(&mut groups, |k, group| run(&relocked[k], group))
                    .map(|_| ())
            };
        each(TaskStep::Reach, &|on, group| {
            task::reach(on, &meetings, group, &at_its_meeting, &o.ik)
        })?;
        each(TaskStep::Approach, &|on, group| {
            task::straight(on, &meetings, group, &at_its_meeting, Leg::In, o)
        })?;
        each(TaskStep::Depart, &|on, group| {
            task::straight(on, &meetings, group, &at_its_meeting, Leg::Away, o)
        })?;
        // What the stops met past the obstacles of the tasks' worlds, named.
        let meeting = |c: &Candidate| {
            let t = &tasks[c.task];
            Extras {
                obstacles: worlds[t.world.0].next_id().0,
                shapes: 1 + t.held.parts.len(),
                riders: t.held.carries.len(),
            }
        };
        let met = [TaskStep::Reach, TaskStep::Approach, TaskStep::Depart];
        task::name_met(&mut candidates, &met, meeting);
    }

    // From the start to the meeting, the object in the giver's hand.
    let mut going = task::by_holder(
        task::live(&mut candidates, TaskStep::Transit),
        holder_of,
        holders,
    );
    let constraints: Vec<&[HandConstraint]> = tasks.iter().map(|t| &t.constraints[..]).collect();
    device.in_turns(&mut going, |h, group| {
        task::transit(&holders[h], worlds, group, &constraints, &o.plan)
    })?;

    let leaves = |c: &Candidate| {
        let t = &tasks[c.task];
        let giver = c
            .giver
            .as_ref()
            .expect("a handover's candidate has its giver");
        let held = Held {
            parts: t.held.parts.clone(),
            carries: t.held.carries.clone(),
            touch_links: vec![],
            also: vec![],
            locked: Default::default(),
            spheres: t.held.spheres,
            hand: t.to,
            object: t.held.object.clone(),
            grasp: t.grasps[exchanged(c.task, c.index).1],
            payload: t.held.payload,
        };
        let meeting = giver.meeting;
        (Handed { held, meeting }, 0.0)
    };
    // A held object with a mass is refused above, where the robot keeps torque limits.
    task::choose(
        device,
        tasks.len(),
        &candidates,
        o,
        leaves,
        |_| Ok([None; 3]),
        None,
    )
}

/// Grasps for the hand that takes `held`'s object from the hand that holds it, for
/// [`Handover::grasps`], in the object's frame. The object's own axis nearest the giver's grasp
/// points to the end it holds; the giver's grasp turned half about the other axis nearest its
/// approach puts the taker at the other end from the same side, and turned half about the axis
/// across both, at the other end from the other side; for a grasp from an end face, both come
/// from the far end face, half a turn apart. Every object a hand can hold (a box, ball, cylinder
/// or capsule) is the same object turned so. A grasp
/// at the object's center gives grasps where the giver's hand is, which the hands cannot share.
#[must_use]
pub fn handover_grasps(held: &Held) -> Vec<Pose> {
    let grasp = held.grasp;
    let approach = grasp.rotation * Vec3::Z;
    let nearest = |v: Vec3, not: Option<Vec3>| {
        let axes = Vec3::AXES.into_iter().filter(|&a| Some(a) != not);
        axes.max_by(|a, b| a.dot(v).abs().total_cmp(&b.dot(v).abs()))
            .expect("three axes")
    };
    let toward_end = nearest(grasp.position, None);
    let along = nearest(approach, Some(toward_end));
    let across = along.cross(toward_end).abs();
    [along, across]
        .into_iter()
        .map(|axis| {
            let turn = Quat::from_axis_angle(axis, PI);
            Pose::new(turn * grasp.position, (turn * grasp.rotation).normalize())
        })
        .collect()
}

/// How [`handover_poses`] proposes meetings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeetingOptions {
    /// Angles the giver's hand points from straight down toward the taker's side (radians), for
    /// meetings that turn the object as well: none by default. The meetings that keep the
    /// object's tilt have the giver's hand as `start` has it: straight down after a pick from
    /// above, and the taker's straight up under it. With a quarter turn here the hands meet side
    /// on instead, each reaching in level from its own side, however the object was picked up.
    /// For each angle, at every position, the giver's hand comes at eight turns about its own z
    /// axis, the first with its closing direction in the upright plane through the shoulders,
    /// since which turns an arm reaches depends on its wrist. These meetings come after the ones
    /// that keep the tilt.
    pub tilts: Vec<f32>,
}

/// Poses of `held`'s object where hand `to` may take it from the hand that holds it, for
/// [`Handover::meetings`]. The two arms' shoulders, the first links on the way to each hand that
/// the other hand's joints do not move, are taken where `start` has them, and the object goes where
/// both reach, in front of them halfway between: 30, 45 and 60% of the way out to where either
/// reaches no further, level with the shoulders, 0.3 rad above, or 0.3 or 0.6 rad below. At each it
/// keeps its tilt in the giver's hand at `start`, turned about the
/// vertical so that the end the giver holds faces the giver, and 0.4 rad either way; then, at each
/// again, it is turned for each of [`MeetingOptions::tilts`]. None where the shoulders stand above
/// one another, or `start`, the hands or a tilt do not fit the robot.
#[must_use]
pub fn handover_poses(
    robot: &Robot,
    start: &[f32],
    held: &Held,
    to: Hand,
    o: &MeetingOptions,
) -> Vec<Pose> {
    let from = held.hand;
    let hands = robot.hands();
    let finite = start.iter().chain(&o.tilts).all(|v| v.is_finite());
    if start.len() != robot.dof() || !finite || from.0 >= hands || to.0 >= hands || from == to {
        return vec![];
    }
    let (giving, taking) = (robot.hand_joints(from), robot.hand_joints(to));
    let fk = robot.fk(start);
    let shoulder = |hand: Hand, other: &[usize]| {
        let mut own = robot.chain(robot.ee_links[hand.0]);
        own.find(|(_, dof)| !other.contains(dof))
            .map(|(link, _)| fk.pos[link])
    };
    let (Some(giver), Some(taker)) = (shoulder(from, &taking), shoulder(to, &giving)) else {
        return vec![];
    };
    // The farthest a hand reaches from its shoulder, over configurations of its own joints.
    let reach = |hand: Hand, shoulder: Vec3, other: &[usize]| {
        let own: Vec<usize> = robot
            .hand_joints(hand)
            .into_iter()
            .filter(|j| !other.contains(j))
            .collect();
        let mut rng = Rng::new(REACH_SEED);
        let mut q = start.to_vec();
        let mut farthest = 0.0f32;
        for _ in 0..REACH_SAMPLES {
            for &j in &own {
                q[j] = rng.range(robot.lower()[j], robot.upper()[j]);
            }
            farthest = farthest.max(robot.ee_pose(&q, hand).position.distance(shoulder));
        }
        farthest
    };
    let reach = reach(from, giver, &taking).min(reach(to, taker, &giving));
    let across = (taker - giver).normalize_or_zero();
    let level = Vec3::Z.cross(across).normalize_or_zero();
    if level == Vec3::ZERO {
        return vec![];
    }
    // Forward, toward where the hands are.
    let middle = 0.5 * (giver + taker);
    let ee = |hand: Hand| fk.pos[robot.ee_links[hand.0]];
    let ahead = 0.5 * (ee(from) + ee(to)) - middle;
    let forward = if ahead.dot(level) < 0.0 {
        -level
    } else {
        level
    };
    let half = 0.5 * giver.distance(taker);
    if reach <= half {
        // Shoulders farther apart than either arm reaches.
        return vec![];
    }
    let radius = (reach * reach - half * half).sqrt();
    // The object as the giver holds it, turned about the vertical so its held end faces the giver.
    let object = robot.ee_pose(start, from).mul_pose(held.grasp.inverse());
    let end = object.rotation * held.grasp.position;
    let face = -across;
    let yaw = if Vec2::new(end.x, end.y).length() < 1e-3 {
        0.0
    } else {
        face.y.atan2(face.x) - end.y.atan2(end.x)
    };
    let mut centers = vec![];
    for out in MEETING_OUT {
        for rise in MEETING_RISE {
            centers.push(middle + radius * out * (forward * rise.cos() + Vec3::Z * rise.sin()));
        }
    }
    let mut poses = vec![];
    for &center in &centers {
        for turn in MEETING_TURNS {
            let rotation = Quat::from_rotation_z(yaw + turn) * object.rotation;
            poses.push(Pose::new(center, rotation.normalize()));
        }
    }
    // The giver's hand `tilt` from straight down toward the taker's side, which is level, and its
    // closing direction in the upright plane through the two; then turned about its own z axis.
    let inward = level.cross(Vec3::Z);
    for &tilt in &o.tilts {
        let (sin, cos) = tilt.sin_cos();
        let (points, closes) = (sin * inward - cos * Vec3::Z, cos * inward + sin * Vec3::Z);
        let hand = Quat::from_mat3(&Mat3::from_cols(closes.cross(points), closes, points));
        for &center in &centers {
            for turn in 0..TILTED_TURNS {
                let about = Quat::from_axis_angle(points, TAU * turn as f32 / TILTED_TURNS as f32);
                let rotation = about * hand * held.grasp.rotation.inverse();
                poses.push(Pose::new(center, rotation.normalize()));
            }
        }
    }
    poses
}

/// [`handover_poses`]' meetings: how far out toward where the arms reach no further, how far
/// above the shoulders' level (radians), and the turns about the vertical.
const MEETING_OUT: [f32; 3] = [0.3, 0.45, 0.6];
const MEETING_RISE: [f32; 4] = [0.0, 0.3, -0.3, -0.6];
const MEETING_TURNS: [f32; 3] = [0.0, 0.4, -0.4];
/// How many turns about its own z axis the giver's hand takes at each tilted meeting.
const TILTED_TURNS: usize = 8;
/// How [`handover_poses`] samples each arm's reach.
const REACH_SAMPLES: usize = 64;
const REACH_SEED: u64 = 0x6a6f_696e;

/// A handover's steps: all in its one world, the transit planned.
fn steps(t: &Handover) -> Steps<'_> {
    Steps {
        world: t.world,
        transit_world: t.world,
        depart_world: t.world,
        transit: true,
        constraints: &t.constraints,
    }
}
