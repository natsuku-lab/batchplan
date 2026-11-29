//! Live motion: following a trajectory while the world changes ([`Follower`]), and servoing a
//! hand toward a target that moves ([`servo`]).
//!
//! A `Follower` checks the rest of its motion against the worlds it is given at every tick. When
//! the rest collides, it plans again from the state the robot will be in once the planning time
//! (and a lead, for a controller elsewhere) has passed, starting in motion, and switches to the new
//! trajectory then; when no plan arrives in time, or the collision comes sooner than that, it stops
//! on the path it is on ([`Trajectory::stop`]), naming what it stops for, checks the stop too, and
//! reports itself blocked at rest. One that keeps its path, as along a tool path, stops without
//! planning; one that holds an object checks and plans with it in the hand. `servo` takes one
//! control step toward a hand pose: damped least squares on the hand's Jacobian, within the
//! joints' velocity, acceleration and jerk limits, slowed and then braked to rest where braking
//! from the state it commands would bring the robot too close to an obstacle, and braking each
//! joint in time to rest within its range. A step that slows or halts names what for, and one whose
//! free joints can no longer bring the hand nearer says it is stalled.

use std::borrow::Cow;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;
use std::time::Duration;

use glam::Vec3;

use crate::constraint::{self, HandConstraint};
use crate::cpu::Reach;
use crate::device::{CollisionWeights, Contact, Device, Worlds};
use crate::dynamics::Carried;
use crate::error::{Result, ensure_input};
use crate::held::{self, Held};
use crate::robot::Robot;
use crate::timing::{JointState, Trajectory};
use crate::trajopt::{Goal, PlanOptions, PlanProblem};
use crate::types::{Pose, StartMotion};

/// How a [`Follower`] checks and replans.
#[derive(Clone, Debug)]
pub struct FollowerOptions {
    /// The time a replan may take (seconds): 50 ms. It starts from where the robot will be once
    /// this and `lead` have passed, or with a [`Detour`], no sooner than its window opens.
    pub budget: f32,
    /// The time a replan has after its budget to reach the robot before it takes over (seconds): 0,
    /// for a controller in the same process. A controller elsewhere, sent each replan as
    /// [`FollowStatus::Replanned`] hands it over, needs about as long as sending takes. Only
    /// replans and the start of a detour's `then` ([`FollowStatus::Resumed`]) wait for it: a stop,
    /// a re-anchor and a collision take effect at the tick that reports them, and each drops a
    /// replan sent before. On `Stopping`, `Collides` or `Blocked`
    /// such a controller stops the robot itself; on `Reanchored` it takes up
    /// [`Follower::trajectory`] from [`Follower::began`] as soon as it can.
    pub lead: f32,
    /// Spacing in time of the checks along the rest of the motion (seconds), at least 1 ms: 20 ms.
    pub check_every: f32,
    /// How replans are planned; their time budget is `budget`.
    pub plan: PlanOptions,
    /// Where the hands must stay along replans ([`HandConstraint`]), as the trajectory was planned
    /// to keep them. A replan that would start where they break stops instead.
    pub constraints: Vec<HandConstraint>,
    /// An object a hand holds along the motion ([`Held`]), as the trajectory was planned holding
    /// it: `None`, nothing. The rest of the motion is checked with the object in the hand, and
    /// replans carry it. As for a problem's `holding`, the robot and the devices its ticks are
    /// given are those that do not hold it, and what it may touch is named with
    /// [`Touch::held`](crate::Touch::held). The first tick on a device builds the device that
    /// holds it, which later ticks on that device reuse; a tick on another device builds one for
    /// it. On a GPU that builds kernels too where no call there has held an object in that hand
    /// yet, as the plan the trajectory came from has. Where more hands than one hold it
    /// ([`Held::also`]), replans keep each at its grasp, as under `constraints` that pin them.
    pub holding: Option<Held>,
    /// How far a joint of the measured state a tick is given may be from where the trajectory has
    /// it at that tick (radians, or meters for a prismatic joint) before the follower plans again
    /// from the measured state, or holds the robot there without `replan`: 0.2. Set it above how
    /// far the robot lags its commands at speed. Within it, as a servo settles short under load,
    /// plans continue from the trajectory's own states, so commands do not step.
    pub tolerance: f32,
    /// Whether it plans a new motion to the goal where the rest of its motion collides or the
    /// robot is measured past `tolerance`: on. Off, it keeps the trajectory's path, as a motion
    /// along a tool path ([`crate::follow`]) must, which a replan would leave: where the rest
    /// collides, it stops on the path ([`FollowStatus::Stopping`]), and past `tolerance` it holds
    /// the robot where it is measured ([`FollowStatus::Blocked`]). `budget`, `lead`, `plan` and
    /// `constraints` shape replans only.
    pub replan: bool,
    /// Where the path may change, for a trajectory that joins a motion whose path may change to
    /// one whose path must not ([`crate::join()`]): `None`, all of it, as `replan` says. With a
    /// [`Detour`], the follower replans only where the rest of its motion collides within the
    /// detour's window, or anywhere along a detour, takes the replan over no sooner than the
    /// window opens, plans it to the first state of the detour's `then`, and takes up `then` from
    /// rest there ([`FollowStatus::Resumed`]). Elsewhere, and along `then`, it keeps the path, as
    /// without `replan`; a robot measured past `tolerance` is planned from likewise. It needs
    /// `replan` on.
    pub detour: Option<Detour>,
}

/// A detour a [`Follower`] may take from a trajectory that joins a motion whose path may change
/// with one whose path must not: a way joined into the straight move to a grasp, or a move away
/// joined into the next way.
#[derive(Clone, Debug)]
pub struct Detour {
    /// When the window opens, on the trajectory's own clock (seconds): before it the path is
    /// kept, as along a move away joined into what follows.
    pub from: f32,
    /// When it closes (seconds): from then on the path is kept, as along the move in a way is
    /// joined into.
    pub until: f32,
    /// What follows a detour, from rest at its first state, its path kept: the motion whose path
    /// must not change, as planned apart (a task's move in, without its transit). It must pass
    /// [`Trajectory::check`], so it starts at rest.
    pub then: Trajectory,
}

impl Default for FollowerOptions {
    fn default() -> Self {
        Self {
            budget: 0.05,
            lead: 0.0,
            check_every: 0.02,
            plan: PlanOptions::default(),
            constraints: vec![],
            holding: None,
            tolerance: 0.2,
            replan: true,
            detour: None,
        }
    }
}

/// What a [`Follower`] did at a tick.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum FollowStatus {
    /// On its trajectory, the rest of it clear.
    Following,
    /// The rest of the motion collided; `trajectory` takes over at `at` (seconds, on the caller's
    /// clock), from the state the old one reaches then. Until then the follower keeps commanding
    /// the old one, and [`Follower::trajectory`] is still it. A replan that collides before it
    /// takes over is dropped: a later `Replanned` replaces it, and a `Following` before `at`
    /// keeps the old trajectory, which is then clear.
    Replanned {
        /// When the new trajectory takes over.
        at: f32,
        /// The new trajectory, which begins at `at`.
        trajectory: Trajectory,
    },
    /// No way around in time, or none sought without [`FollowerOptions::replan`]: stopping on its
    /// path, the stop clear.
    Stopping {
        /// What the rest of the motion collided with where it was first found to, which the stop
        /// is for, as [`Device::contacts`] lists it: nearest first, its obstacles numbered as in
        /// the worlds given to the tick the stop began at. The same at every tick of the stop
        /// while the stop is clear. Where a GPU device's check finds a graze its CPU threads put
        /// a hair outside, the nearest contact, less than 0.1 mm away.
        contacts: Vec<Contact>,
    },
    /// The motion it is on collides at `at` (seconds, on the caller's clock) and no stop within
    /// the limits ends short of it: stop the robot some other way.
    Collides {
        /// When the robot collides.
        at: f32,
        /// What it collides with then, as [`Device::contacts`] lists it, its obstacles numbered as
        /// in the worlds given to this tick; at a graze, as for [`FollowStatus::Stopping`].
        contacts: Vec<Contact>,
    },
    /// At rest at the end of a detour ([`FollowerOptions::detour`]): `trajectory`, the detour's
    /// `then`, takes over at `at` (seconds, on the caller's clock), from rest, its path kept.
    /// From then [`Follower::trajectory`] is it.
    Resumed {
        /// When `then` takes over.
        at: f32,
        /// The detour's `then`.
        trajectory: Trajectory,
    },
    /// At the goal, at rest.
    Arrived,
    /// At rest short of the goal after a stop: plan again from here, or give up. A follower that
    /// cannot or does not plan from a measured state past its tolerance holds the robot there,
    /// blocked.
    Blocked,
    /// The measured state was farther from the trajectory than `FollowerOptions::tolerance`, by
    /// `off` at its farthest joint, as an arm held back or pushed: a new trajectory from the
    /// measured state takes over now.
    Reanchored {
        /// How far the farthest joint was from the trajectory (radians or meters).
        off: f32,
    },
}

/// The state to command at a tick, and what the follower did.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Tick {
    /// Position, velocity and acceleration to command.
    pub state: JointState,
    /// What happened at this tick.
    pub status: FollowStatus,
}

/// Follows a trajectory and replans it as the world changes.
#[derive(Clone, Debug)]
pub struct Follower {
    robot: Robot,
    world: u32,
    goal: Vec<f32>,
    trajectory: Trajectory,
    began: f32,
    /// A replan and the time it takes over.
    next: Option<(Trajectory, f32)>,
    stopping: bool,
    /// What the stop it is on is for.
    stopped_for: Vec<Contact>,
    /// Where a follower with a detour is along it.
    leg: Leg,
    /// With a detour, where the robot left the trajectory it was given, on that trajectory's clock:
    /// where a stop on its path comes to rest, or where a hold began. The detour's window is read
    /// there from then on.
    left: Option<f32>,
    /// A device holding what the follower holds, and the device it was made from
    /// (`Device::instance`): that of the last tick that checked the rest of the motion.
    holder: Option<(u64, Arc<Device>)>,
    o: FollowerOptions,
    /// What it holds as mass, where the robot keeps torque limits.
    carried: Option<Carried>,
}

/// Where a follower with a [`Detour`] is: on the trajectory it was given, on a detour toward
/// `then`'s first state, or on `then`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Leg {
    Joined,
    Detouring,
    Kept,
}

/// How far apart a GPU device's clearances and its CPU threads' may be (meters), as the parity
/// tests hold them.
const GRAZE: f32 = 1e-4;

/// Where the robot first collides along the rest of its motion: when, on the caller's clock, and
/// what with.
struct Hit {
    at: f32,
    contacts: Vec<Contact>,
}

/// A stretch of a trajectory to check: from `from` to `to` on its own clock, which began at
/// `began` on the caller's.
struct Stretch<'a> {
    trajectory: &'a Trajectory,
    began: f32,
    from: f32,
    to: f32,
}

impl Follower {
    /// Follows `trajectory` in world `world` of the worlds each tick is given, from time `now`
    /// (seconds, on the caller's clock), toward where it ends, or with a detour, toward the start
    /// of its `then` and along it. Plan options that [`crate::plan`] refuses are refused here,
    /// before a replan would fail with the robot moving, and so, where it replans, are
    /// constraints the goal of its replans breaks. Times are single precision: count them from a
    /// recent origin, as the seconds since the loop started, since they hold a millisecond only
    /// below about 16,000 s (4.5 h).
    pub fn try_new(
        robot: &Robot,
        world: u32,
        trajectory: Trajectory,
        now: f32,
        o: FollowerOptions,
    ) -> Result<Self> {
        ensure_input!(
            trajectory.dof == robot.dof(),
            "a trajectory of {} joints for a robot of {}",
            trajectory.dof,
            robot.dof()
        );
        ensure_input!(now.is_finite(), "a finite start time, got {now}");
        ensure_input!(
            o.budget.is_finite()
                && o.budget >= 0.0
                && o.lead.is_finite()
                && o.lead >= 0.0
                && o.check_every >= 1e-3
                && o.check_every.is_finite(),
            "a follower needs a finite budget and lead of at least 0 and finite checks at least 1 ms apart, got {} s, {} s and {} s",
            o.budget,
            o.lead,
            o.check_every
        );
        ensure_input!(
            o.tolerance > 0.0,
            "a follower needs a positive tolerance, got {}",
            o.tolerance
        );
        o.plan.check()?;
        constraint::check(robot, &o.constraints, "the follower")?;
        let mut o = o;
        if let Some(held) = &o.holding {
            held.check_on(robot, "the follower")?;
            // Hands that hold it together stay at their grasps, as constraints of the follower's.
            if let Cow::Owned(pinned) = held::pinned(Some(held), &o.constraints) {
                o.constraints = pinned;
            }
        }
        let n = robot.dof();
        let points = &trajectory.control_points;
        let mut goal = points[points.len() - trajectory.dof..].to_vec();
        if let Some(detour) = &o.detour {
            ensure_input!(o.replan, "a detour needs replan on");
            let duration = trajectory.duration();
            ensure_input!(
                detour.from >= 0.0 && detour.from <= detour.until && detour.until <= duration,
                "a detour's window runs forward within the trajectory's {duration} s, got {} s to {} s",
                detour.from,
                detour.until
            );
            detour
                .then
                .check(robot)
                .map_err(|e| crate::error::input!("a detour's then: {e}"))?;
            goal = detour.then.control_points[..n].to_vec();
        }
        // A replan's goal must keep them, or planning refuses it with the robot moving.
        if o.replan
            && let Some(why) = constraint::breach(robot, &o.constraints, &goal)
        {
            let goal = match o.detour {
                Some(_) => "the detour's then starts where it",
                None => "the trajectory's goal",
            };
            return Err(crate::error::input!(
                "{goal} breaks the follower's constraints: {why}"
            ));
        }
        Ok(Self {
            robot: robot.clone(),
            world,
            goal,
            trajectory,
            began: now,
            next: None,
            stopping: false,
            stopped_for: vec![],
            leg: Leg::Joined,
            left: None,
            holder: None,
            carried: match &o.holding {
                Some(held) => held.carried(robot)?,
                None => None,
            },
            o,
        })
    }

    /// The trajectory it follows now.
    #[must_use]
    pub fn trajectory(&self) -> &Trajectory {
        &self.trajectory
    }

    /// When the trajectory it follows now began (seconds, on the caller's clock).
    #[must_use]
    pub fn began(&self) -> f32 {
        self.began
    }

    /// The state to command at `now`, given the state the robot was `measured` in, if known.
    /// First, when the measured state is farther from the trajectory than the tolerance, a new
    /// trajectory from it ([`FollowStatus::Reanchored`]), or a hold there where it does not
    /// replan; then, when the rest of the motion collides in `worlds`, a replan from the state the
    /// robot will be in at `now + budget + lead` (with a [`Detour`], no sooner than its window
    /// opens), or a controlled stop when none is found in time, the collision comes sooner or it
    /// does not replan. A tick that replans takes as long as the plan does, up to `budget`.
    /// `now` is on the clock [`Follower::try_new`] was given: single precision, so count it from a
    /// recent origin.
    pub fn tick(
        &mut self,
        device: &Device,
        worlds: &Worlds,
        now: f32,
        measured: Option<&JointState>,
    ) -> Result<Tick> {
        ensure_input!(now.is_finite(), "a tick at a finite time, got {now}");
        let n = self.robot.dof();
        if let Some(m) = measured {
            let finite = |v: &[f32]| v.len() == n && v.iter().all(|x| x.is_finite());
            ensure_input!(
                finite(&m.position) && finite(&m.velocity),
                "a measured state needs {n} finite positions and velocities"
            );
        }
        if self.next.as_ref().is_some_and(|(_, at)| now >= *at) {
            let (trajectory, at) = self.next.take().expect("a replan to take over");
            self.trajectory = trajectory;
            self.began = at;
            if self.o.detour.is_some() {
                self.leg = Leg::Detouring;
            }
        }
        let duration = self.trajectory.duration();
        let t = (now - self.began).max(0.0);
        let mut state = JointState::new(n);
        self.trajectory.at(t.min(duration), &mut state);
        if let Some(m) = measured {
            let off = (0..n)
                .map(|j| {
                    let d = m.position[j] - state.position[j];
                    if self.robot.continuous()[j] {
                        (d + PI).rem_euclid(TAU) - PI
                    } else {
                        d
                    }
                    .abs()
                })
                .fold(0.0, f32::max);
            if off > self.o.tolerance {
                return self.reanchor(device, worlds, now, m, off);
            }
        }
        if t >= duration {
            if !self.stopping
                && self.leg == Leg::Detouring
                && let Some(detour) = &self.o.detour
            {
                // At rest where `then` starts: it takes over from rest.
                self.trajectory = detour.then.clone();
                self.began = now + self.o.lead;
                self.leg = Leg::Kept;
                self.trajectory.at(0.0, &mut state);
                let status = FollowStatus::Resumed {
                    at: self.began,
                    trajectory: self.trajectory.clone(),
                };
                return Ok(Tick { state, status });
            }
            let status = if self.stopping {
                FollowStatus::Blocked
            } else {
                FollowStatus::Arrived
            };
            return Ok(Tick { state, status });
        }
        let holder = self.holder(device, worlds)?;
        let checked = holder.as_deref().unwrap_or(device);
        // The rest of the motion: this trajectory up to a pending replan's takeover, then the
        // replan.
        let mut rest = vec![Stretch {
            trajectory: &self.trajectory,
            began: self.began,
            from: t,
            to: duration,
        }];
        if let Some((next, at)) = &self.next {
            rest[0].to = (at - self.began).min(duration);
            rest.push(Stretch {
                trajectory: next,
                began: *at,
                from: 0.0,
                to: next.duration(),
            });
        }
        let hit = self.first_collision(checked, worlds, &rest)?;
        let Some(mut hit) = hit else {
            let status = if self.stopping {
                FollowStatus::Stopping {
                    contacts: self.stopped_for.clone(),
                }
            } else {
                FollowStatus::Following
            };
            return Ok(Tick { state, status });
        };
        if self.stopping {
            return Ok(Tick {
                state,
                status: hit.collides(),
            });
        }
        // A pending replan that collides, as where what it went around has moved since, is
        // dropped, and the rest of the motion is this trajectory alone: where that is clear, it is
        // followed on; where it collides, it is planned again as at any tick, from where this
        // trajectory is no sooner than `budget + lead` on and before where it collides.
        if self.next.take().is_some() {
            let alone = [Stretch {
                trajectory: &self.trajectory,
                began: self.began,
                from: t,
                to: duration,
            }];
            match self.first_collision(checked, worlds, &alone)? {
                Some(sooner) => hit = sooner,
                None => {
                    return Ok(Tick {
                        state,
                        status: FollowStatus::Following,
                    });
                }
            }
        }
        let soonest = t + self.o.budget + self.o.lead;
        // Whether it may replan, and from when: everywhere as `replan` says; with a detour, for a
        // collision within its window and from no sooner than it opens, or anywhere along the
        // detour, and nowhere along `then`.
        let (may, start) = match (&self.o.detour, self.leg) {
            (None, _) | (Some(_), Leg::Detouring) => (self.o.replan, soonest),
            (Some(detour), Leg::Joined) => {
                let start = soonest.max(detour.from);
                let at = hit.at - self.began;
                let within = detour.from <= at && at <= detour.until;
                (within, start)
            }
            (Some(_), Leg::Kept) => (false, soonest),
        };
        let mut from = JointState::new(n);
        self.trajectory.at(start.min(duration), &mut from);
        // Between the states its plan was checked at, the trajectory may stray past a bound.
        let keeps =
            || constraint::breach(&self.robot, &self.o.constraints, &from.position).is_none();
        if may && self.began + start < hit.at && start < duration && keeps() {
            let motion = StartMotion {
                velocity: from.velocity.clone(),
                acceleration: from.acceleration.clone(),
            };
            let problem = PlanProblem {
                world: self.world,
                start: from.position.clone(),
                goal: Goal::Joints(self.goal.clone()),
                start_motion: Some(motion.clone()),
                hold: vec![],
                constraints: self.o.constraints.clone(),
                holding: self.o.holding.clone(),
            };
            let options = PlanOptions {
                time_budget: Some(Duration::from_secs_f32(self.o.budget.max(1e-3))),
                ..self.o.plan
            };
            let planned = crate::plan(device, worlds, &[problem], &options)?;
            if let Some(path) = planned.best(0)
                && let Ok(next) = Trajectory::moving_by(
                    &self.robot,
                    path,
                    &motion,
                    /* thorough */ true,
                    self.carried.as_ref(),
                )
            {
                let at = self.began + start;
                self.next = Some((next.clone(), at));
                return Ok(Tick {
                    state,
                    status: FollowStatus::Replanned {
                        at,
                        trajectory: next,
                    },
                });
            }
        }
        // No way around in time, or none wanted: stop on the path. A path that ends sooner than any
        // stop would runs to its end, the quickest way to rest.
        let Ok(stop) = self
            .trajectory
            .stop_carrying(&self.robot, t, self.carried.as_ref())
        else {
            return Ok(Tick {
                state,
                status: hit.collides(),
            });
        };
        if self.o.detour.is_some() && self.leg == Leg::Joined {
            let rests = self.trajectory.time_where_stopped(&stop);
            self.left.get_or_insert(rests);
        }
        self.trajectory = stop;
        self.began = now;
        self.stopping = true;
        self.stopped_for = hit.contacts;
        self.trajectory.at(0.0, &mut state);
        let rest = [Stretch {
            trajectory: &self.trajectory,
            began: now,
            from: 0.0,
            to: self.trajectory.duration(),
        }];
        let status = match self.first_collision(checked, worlds, &rest)? {
            Some(hit) => hit.collides(),
            None => FollowStatus::Stopping {
                contacts: self.stopped_for.clone(),
            },
        };
        Ok(Tick { state, status })
    }

    /// A new trajectory to the goal from the measured state `m`, taking over now: from its
    /// position (within the joint ranges) and its velocity (within the limits), planned within the
    /// budget. Where none is found, `m` breaks the constraints or the follower does not replan, the
    /// robot is held at rest where it is, blocked.
    fn reanchor(
        &mut self,
        device: &Device,
        worlds: &Worlds,
        now: f32,
        m: &JointState,
        off: f32,
    ) -> Result<Tick> {
        let n = self.robot.dof();
        let position: Vec<f32> = (0..n)
            .map(|j| {
                let (lo, hi) = self.robot.bounds(j);
                m.position[j].clamp(lo, hi)
            })
            .collect();
        let velocity: Vec<f32> = (0..n)
            .map(|j| {
                let most = self.robot.max_velocity()[j];
                m.velocity[j].clamp(-most, most)
            })
            .collect();
        let moving = velocity.iter().any(|&v| v != 0.0);
        let motion = StartMotion {
            velocity,
            acceleration: vec![0.0; n],
        };
        // As where the rest of the motion collides: with a detour, within its window or along
        // the detour, and not along `then`. Off the trajectory it was given, where it left it.
        let t = self.left.unwrap_or(now - self.began);
        let may = match (&self.o.detour, self.leg) {
            (None, _) | (Some(_), Leg::Detouring) => self.o.replan,
            (Some(detour), Leg::Joined) => detour.from <= t && t <= detour.until,
            (Some(_), Leg::Kept) => false,
        };
        self.next = None;
        self.began = now;
        let keeps = constraint::breach(&self.robot, &self.o.constraints, &position).is_none();
        let planned = if may && keeps {
            let problem = PlanProblem {
                world: self.world,
                start: position.clone(),
                goal: Goal::Joints(self.goal.clone()),
                start_motion: moving.then(|| motion.clone()),
                hold: vec![],
                constraints: self.o.constraints.clone(),
                holding: self.o.holding.clone(),
            };
            let options = PlanOptions {
                time_budget: Some(Duration::from_secs_f32(self.o.budget.max(1e-3))),
                ..self.o.plan
            };
            let result = crate::plan(device, worlds, &[problem], &options)?;
            result.best(0).and_then(|path| {
                let carried = self.carried.as_ref();
                let timed = if moving {
                    Trajectory::moving_by(
                        &self.robot,
                        path,
                        &motion,
                        /* thorough */ true,
                        carried,
                    )
                } else {
                    Trajectory::capped(&self.robot, path, 1.0, &[], carried)
                };
                timed.ok()
            })
        } else {
            None
        };
        let mut state = JointState::new(n);
        if let Some(trajectory) = planned {
            self.trajectory = trajectory;
            self.stopping = false;
            if self.o.detour.is_some() {
                self.leg = Leg::Detouring;
            }
            self.trajectory.at(0.0, &mut state);
            return Ok(Tick {
                state,
                status: FollowStatus::Reanchored { off },
            });
        }
        // Held where it is: a motion that does not move, at the measured position.
        if self.o.detour.is_some() && self.leg == Leg::Joined {
            self.left.get_or_insert(t);
        }
        let still: Vec<f32> = position.iter().copied().cycle().take(7 * n).collect();
        self.trajectory = Trajectory::capped(&self.robot, &still, 1.0, &[], self.carried.as_ref())?;
        self.stopping = true;
        state.position = position;
        Ok(Tick {
            state,
            status: FollowStatus::Blocked,
        })
    }

    /// The device the rest of the motion is checked on where the follower holds an object: one
    /// for `device`'s robot holding it, built at the first tick on `device` and kept until a tick
    /// is given another. `None` where it holds nothing, and `device` checks.
    fn holder(&mut self, device: &Device, worlds: &Worlds) -> Result<Option<Arc<Device>>> {
        let Some(held) = &self.o.holding else {
            return Ok(None);
        };
        if let Some((of, holder)) = &self.holder
            && *of == device.instance()
        {
            return Ok(Some(holder.clone()));
        }
        held.check(device.robot(), worlds, "the follower")?;
        let mut built = held::holders(device, device.robot(), &[held])?;
        let holder = Arc::new(built.remove(0));
        self.holder = Some((device.instance(), holder.clone()));
        Ok(Some(holder))
    }

    /// Where the robot first collides along `stretches` on `device`, each sampled `check_every`
    /// apart and at its end, in one batch.
    fn first_collision(
        &self,
        device: &Device,
        worlds: &Worlds,
        stretches: &[Stretch<'_>],
    ) -> Result<Option<Hit>> {
        let mut times = vec![];
        let mut q = vec![];
        let mut sample = JointState::new(self.robot.dof());
        for stretch in stretches {
            for k in 0.. {
                let at = (stretch.from + k as f32 * self.o.check_every).min(stretch.to);
                stretch.trajectory.at(at, &mut sample);
                q.extend_from_slice(&sample.position);
                times.push(stretch.began + at);
                if at >= stretch.to {
                    break;
                }
            }
        }
        let items = vec![self.world; times.len()];
        let e = device.evaluate(worlds, &items, &q, &CollisionWeights::NONE)?;
        let Some(i) = (0..times.len()).find(|&i| !e.collision_free(i)) else {
            return Ok(None);
        };
        // A GPU device's check may find a graze its CPU threads' contacts put a hair outside: the
        // nearest then, from as far out as the two devices' clearances may differ.
        let n = self.robot.dof();
        let mut near = device.contacts(worlds, &[self.world], &q[i * n..(i + 1) * n], GRAZE)?;
        let mut contacts = near.remove(0);
        let colliding = contacts.iter().take_while(|c| c.distance() <= 0.0).count();
        contacts.truncate(colliding.max(1));
        Ok(Some(Hit {
            at: times[i],
            contacts,
        }))
    }
}

impl Hit {
    fn collides(self) -> FollowStatus {
        FollowStatus::Collides {
            at: self.at,
            contacts: self.contacts,
        }
    }
}

/// How [`servo`] moves the hand.
#[derive(Clone, Debug)]
pub struct ServoOptions {
    /// The hand that moves.
    pub hand: usize,
    /// The control period (seconds): 10 ms.
    pub dt: f32,
    /// Gain from the pose's error to the hand's velocity (1/s): 4.
    pub gain: f32,
    /// Caps on the hand's speed (m/s) and on how fast it turns (rad/s): 0.1 and 0.5.
    pub linear: f32,
    /// See `linear`.
    pub angular: f32,
    /// Clearance where it would come to rest, braking from the state it commands, below which it
    /// slows (meters), and at which it brakes to rest instead: 2 cm and 2 mm, as MoveIt Servo's
    /// scene thresholds.
    pub slow_within: f32,
    /// See `slow_within`.
    pub halt_within: f32,
    /// Damping of the least-squares solve near singularities: 0.05. Along a direction the arm
    /// moves the hand in weakly, with singular value `s`, the solve gives the hand `s² / (s² +
    /// damping²)` of the motion asked, so more damping reads steps near a singular pose as
    /// [`ServoStatus::Stalled`] sooner, with the hand still creeping on. Little or none makes the
    /// solve, and with it the status, erratic near a singular pose.
    pub damping: f32,
}

impl Default for ServoOptions {
    fn default() -> Self {
        Self {
            hand: 0,
            dt: 0.01,
            gain: 4.0,
            linear: 0.1,
            angular: 0.5,
            slow_within: 0.02,
            halt_within: 0.002,
            damping: 0.05,
        }
    }
}

/// What a servo step did.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ServoStatus {
    /// Moving toward the target at the speed the gain and caps allow.
    Normal,
    /// Slowed because braking would bring it near an obstacle (`clearance` where it would rest,
    /// meters).
    Slowing {
        /// The clearance it slowed for.
        clearance: f32,
    },
    /// Braking to rest short of an obstacle (`clearance` along the way, meters). At zero or below,
    /// no stop within the limits ends short of contact.
    Halted {
        /// The least clearance while it brakes.
        clearance: f32,
    },
    /// At the target (within a millimeter and a hundredth of a radian) and nearly at rest.
    Arrived,
    /// Short of the target, with the joints free to move giving the hand less than a hundredth of
    /// the motion asked of it: a target out of reach, one a singularity keeps the hand from, or
    /// one only joints at the ends of their ranges could bring it to. It is about this step's
    /// command, not about being at rest: a robot still coasting down is stalled where it can no
    /// longer approach the target.
    Stalled,
}

/// One servo step: the state to command next, what the step did, and how far the hand is from
/// the target (meters).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ServoStep {
    /// Position, velocity and acceleration to command for the next `dt`.
    pub state: JointState,
    /// What the step did.
    pub status: ServoStatus,
    /// The hand's distance from the target's position before the step (meters).
    pub error: f32,
    /// What it slows or halts for, nearest first: what the robot comes within `slow_within` of
    /// at the configuration that comes nearest on the braking path that decided it, from the state
    /// it would command at full speed ([`Device::contacts`]); at a graze, within 0.1 mm more, as
    /// a GPU device's clearances and its CPU threads' may differ. Pairs of the robot's own links
    /// only where they halted it, at contact; otherwise only the world's obstacles. Empty for a
    /// step that does neither.
    pub contacts: Vec<Contact>,
}

/// Configurations checked along each braking path: from the state commanded to where it rests.
const BRAKE_SAMPLES: usize = 4;

/// How near the hand's position must be to the target's to be at it (meters).
const AT_TARGET: f32 = 1e-3;

/// How near the hand's rotation must be to the target's to be at it (radians).
const AT_TARGET_ANGLE: f32 = 1e-2;

/// The joint speed under which the robot is nearly at rest (radians or meters per second).
const AT_REST: f32 = 1e-3;

/// The share of the hand motion asked of a step, along the motion asked, below which the joints
/// free to move are stalled: a hundredth. The tests pin it against a target out of reach, where it
/// falls smoothly through it, a joint at the end of its range, steps from rest, a slow approach,
/// joints turning back and a reach to near full stretch, which keeps more than a quarter.
const STUCK: f32 = 1e-2;

/// The least conditioning of the solve's factor ([`Reach::velocity`]) at which [`share`] takes the
/// share from the solve's task-space identity: its rounding, about `f32::EPSILON` over the
/// conditioning, stays under a hundredth of [`STUCK`]. On the Panda the two differ by 4.7e-4 at
/// most above this, by up to 0.011 below it, and without bound where a pivot was floored. Below,
/// the Jacobian's product.
const TRUSTED: f32 = 100.0 * f32::EPSILON / STUCK;

/// One servo step from `state` toward the hand at `target`, in world `world` of `worlds`: the
/// joint state that best follows the hand velocity the pose's error asks for, within the joints'
/// velocity, acceleration and jerk limits. It is slowed where braking from that state would bring
/// the robot near an obstacle and braked to rest where it would bring it within `halt_within`,
/// and each joint brakes in time to rest within its range. A step that slows or halts lists what
/// for ([`ServoStep::contacts`]); one whose free joints give the hand under a hundredth of the
/// motion asked is [`ServoStatus::Stalled`].
pub fn servo(
    device: &Device,
    worlds: &Worlds,
    world: u32,
    state: &JointState,
    target: Pose,
    o: &ServoOptions,
) -> Result<ServoStep> {
    let robot = device.robot();
    let n = robot.dof();
    ensure_input!(
        state.position.len() == n && state.velocity.len() == n && state.acceleration.len() == n,
        "a state of {n} joints, got {} positions, {} velocities and {} accelerations",
        state.position.len(),
        state.velocity.len(),
        state.acceleration.len()
    );
    let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
    ensure_input!(
        finite(&state.position) && finite(&state.velocity) && finite(&state.acceleration),
        "a finite state, got {state:?}"
    );
    ensure_input!(
        target.position.is_finite() && target.rotation.is_finite(),
        "a finite target, got {target:?}"
    );
    ensure_input!(
        o.hand < robot.hands(),
        "hand {} of {}",
        o.hand,
        robot.hands()
    );
    ensure_input!(
        o.dt > 0.0 && o.dt.is_finite() && o.gain > 0.0 && o.gain.is_finite(),
        "servo needs a finite positive period and gain, got {} s and {}",
        o.dt,
        o.gain
    );
    ensure_input!(
        o.linear > 0.0 && o.angular > 0.0 && o.damping >= 0.0 && o.damping.is_finite(),
        "servo needs positive speed caps and a finite damping of at least 0, got {} m/s, {} rad/s \
         and {}",
        o.linear,
        o.angular,
        o.damping
    );
    ensure_input!(
        !o.slow_within.is_nan() && !o.halt_within.is_nan(),
        "servo needs slow_within and halt_within that are numbers, got {} m and {} m",
        o.slow_within,
        o.halt_within
    );
    let q = &state.position;
    let pose = robot.ee_pose(q, o.hand);
    let dp = target.position - pose.position;
    let turn = target.rotation * pose.rotation.inverse();
    // The shorter way round: q and -q are the same rotation.
    let dr = if turn.w < 0.0 { -turn } else { turn }.to_scaled_axis();
    let error = dp.length();
    let speed: f32 = state.velocity.iter().map(|v| v.abs()).fold(0.0, f32::max);
    // The hand's velocity: proportional to the error, within the caps.
    let cap = |v: Vec3, most: f32| {
        if v.length() > most {
            v * (most / v.length())
        } else {
            v
        }
    };
    let (linear, angular) = (cap(dp * o.gain, o.linear), cap(dr * o.gain, o.angular));
    let at_target = error < AT_TARGET && dr.length() < AT_TARGET_ANGLE;
    let twist = [
        linear.x, linear.y, linear.z, angular.x, angular.y, angular.z,
    ];
    // The state it commands at full speed and the one braking now, each checked along its braking
    // path, with the state it starts in, in one batch.
    let (qdot, full, share) = full_speed(robot, state, twist, at_target, o);
    let brake = command(robot, state, &vec![0.0; n], o.dt, None);
    let mut configs = q.clone();
    for s in [&full, &brake] {
        configs.extend(braking_path(robot, s, o.dt));
    }
    let items = vec![world; configs.len() / n];
    // Clearances are exact up to the margin: as far out as it slows for.
    let exact = CollisionWeights {
        margin: o.slow_within,
        ..CollisionWeights::NONE
    };
    let e = device.evaluate(worlds, &items, &configs, &exact)?;
    let least = |c: &[f32]| c.iter().copied().fold(f32::INFINITY, f32::min);
    let (now, self_now) = (e.world_clearance[0], e.self_clearance[0]);
    let paths = [
        1..1 + BRAKE_SAMPLES,
        1 + BRAKE_SAMPLES..1 + 2 * BRAKE_SAMPLES,
    ];
    let [ahead, braking] = paths.clone().map(|p| least(&e.world_clearance[p]));
    let [self_ahead, self_braking] = paths.map(|p| least(&e.self_clearance[p]));
    // The robot's own links only halt it short of touching, as they sit close by design.
    let self_contact = self_ahead < self_now && self_ahead <= 0.0;
    let (out, mut status) = if (ahead < now && ahead <= o.halt_within) || self_contact {
        let clearance = braking.min(self_braking);
        (brake, ServoStatus::Halted { clearance })
    } else if ahead < now && ahead < o.slow_within {
        // As fast as an even deceleration to rest at the halt clearance allows, so it gets there.
        let scale = ((ahead - o.halt_within) / (o.slow_within - o.halt_within)).sqrt();
        let slowed: Vec<f32> = qdot.iter().map(|v| v * scale).collect();
        let out = command(robot, state, &slowed, o.dt, None);
        (out, ServoStatus::Slowing { clearance: ahead })
    } else {
        (full, ServoStatus::Normal)
    };
    if at_target && speed < AT_REST {
        status = ServoStatus::Arrived;
    } else if status == ServoStatus::Normal && share.is_some_and(|share| share < STUCK) {
        status = ServoStatus::Stalled;
    }
    let contacts = match status {
        ServoStatus::Slowing { .. } | ServoStatus::Halted { .. } => {
            // The braking path from the state at full speed, which decides both.
            let full = 1..1 + BRAKE_SAMPLES;
            let path = &configs[full.start * n..full.end * n];
            let own = self_contact.then(|| &e.self_clearance[full.clone()]);
            slowed_for(
                device,
                worlds,
                world,
                path,
                &e.world_clearance[full],
                own,
                o,
            )?
        }
        _ => Vec::new(),
    };
    Ok(ServoStep {
        state: out,
        status,
        error,
        contacts,
    })
}

/// The joint velocities that move the hand at `twist` from `state`, none at the target, the state
/// at full speed [`command`] gives for them, and the [`share`] of `twist` the joints it leaves free
/// give the hand (`None` at the target). Out of line, so the solve's buffers take no room in
/// [`servo`]'s frame.
#[inline(never)]
fn full_speed(
    robot: &Robot,
    state: &JointState,
    twist: [f32; 6],
    at_target: bool,
    o: &ServoOptions,
) -> (Vec<f32>, JointState, Option<f32>) {
    if at_target {
        let qdot = vec![0.0; robot.dof()];
        let full = command(robot, state, &qdot, o.dt, None);
        return (qdot, full, None);
    }
    let mut reach = Reach::new(robot);
    let (qdot, solved, conditioning) =
        reach.velocity(robot, o.hand, &state.position, twist, o.damping);
    let qdot = qdot.to_vec();
    let mut lost = [0.0; 6];
    let full = command(
        robot,
        state,
        &qdot,
        o.dt,
        Some((reach.jacobian(), &mut lost)),
    );
    let share = if conditioning >= TRUSTED {
        share(&solved, &lost, &twist, o.damping)
    } else {
        share_of_product(reach.jacobian(), &qdot, &lost, &twist)
    };
    (qdot, full, share)
}

/// The share of the hand's `twist` asked of a step that the solve's joint velocities give it along
/// that twist, less `lost`, the twist of the joints held at the ends of their ranges: what they
/// give, less `lost`, dotted with `twist`, over `twist` dotted with itself, linear and angular
/// parts unweighted as the solve weighs them. What they give is `twist - damping^2 solved`, with
/// `solved` the solve's task-space solution ([`Reach::velocity`]). `None` for a step asked no
/// motion.
fn share(solved: &[f32; 6], lost: &[f32; 6], twist: &[f32; 6], damping: f32) -> Option<f32> {
    let dot = |a: &[f32; 6]| a.iter().zip(twist).map(|(a, b)| a * b).sum::<f32>();
    let asked = dot(twist);
    if asked == 0.0 {
        return None;
    }
    Some(1.0 - (damping * damping * dot(solved) + dot(lost)) / asked)
}

/// [`share`] from the Jacobian's product with the solve's joint velocities, `jacobian` (6 rows of
/// one column per joint) times `qdot`, for a solve whose task-space identity rounds too far to
/// trust ([`TRUSTED`]). Out of line, as only solves with little or no damping near a singular pose
/// ask it.
#[inline(never)]
fn share_of_product(
    jacobian: &[f32],
    qdot: &[f32],
    lost: &[f32; 6],
    twist: &[f32; 6],
) -> Option<f32> {
    let n = qdot.len();
    let asked: f32 = twist.iter().map(|t| t * t).sum();
    if asked == 0.0 {
        return None;
    }
    let mut along = 0.0;
    for r in 0..6 {
        let row = &jacobian[r * n..(r + 1) * n];
        let given: f32 = row.iter().zip(qdot).map(|(a, b)| a * b).sum();
        along += (given - lost[r]) * twist[r];
    }
    Some(along / asked)
}

/// What a step slows or halts for: what the robot comes within `slow_within` of at the
/// configuration of `path`, the braking path from the state it would command at full speed, that
/// comes nearest: by its clearances `world`, or where the robot's own links halt it, the lesser of
/// those and `own`. Out of line, since most steps do neither.
#[inline(never)]
fn slowed_for(
    device: &Device,
    worlds: &Worlds,
    world: u32,
    path: &[f32],
    clearances: &[f32],
    own: Option<&[f32]>,
    o: &ServoOptions,
) -> Result<Vec<Contact>> {
    let n = device.robot().dof();
    let least = |k: usize| own.map_or(clearances[k], |own| clearances[k].min(own[k]));
    let nearest = (0..clearances.len())
        .min_by(|&a, &b| least(a).total_cmp(&least(b)))
        .expect("a braking path has BRAKE_SAMPLES configurations");
    // Finite, as `contacts` needs; a hair farther out where a GPU's clearances read nearer.
    let within = o.slow_within.clamp(0.0, f32::MAX) + GRAZE;
    let q = &path[nearest * n..(nearest + 1) * n];
    let mut near = device.contacts(worlds, &[world], q, within)?.swap_remove(0);
    // The robot's own links only halt a step, at contact: elsewhere they slow nothing.
    if own.is_none() {
        near.retain(|c| matches!(c, Contact::World { .. }));
    }
    Ok(near)
}

/// The state one period `dt` on from `state` that tracks the joint velocities `qdot`: within the
/// velocity, acceleration and jerk limits, reaching each velocity without overshooting it, and
/// braking a joint instead where braking any later would carry it past the end of its range.
/// Given `lost`, a Jacobian (6 rows of one column per joint) and a twist, it adds to the twist
/// what each joint it so brakes for the end `qdot` asks it toward, no longer moves the way `qdot`
/// asks, and would brake too on a step from the state it commands, would have given the hand at
/// its velocity in `qdot`. A joint still turning toward its end while it brakes is not held yet,
/// nor is one brought to rest a hair short of its end that the next step lets creep on.
fn command(
    robot: &Robot,
    state: &JointState,
    qdot: &[f32],
    dt: f32,
    mut lost: Option<(&[f32], &mut [f32; 6])>,
) -> JointState {
    let n = robot.dof();
    let (vmax, amax, jmax) = (
        robot.max_velocity(),
        robot.max_acceleration(),
        robot.max_jerk(),
    );
    let mut out = JointState::new(robot.dof());
    for j in 0..robot.dof() {
        let from = (state.position[j], state.velocity[j], state.acceleration[j]);
        let step = |wanted: f32| joint_step(from, wanted, amax[j], jmax[j], dt);
        let (lo, hi) = robot.bounds(j);
        let (mut p, mut v, mut a) = step(qdot[j].clamp(-vmax[j], vmax[j]));
        let rest = p + v.signum() * braking_distance(v, a, amax[j], jmax[j], dt);
        let braked = !(lo..=hi).contains(&rest);
        if braked {
            (p, v, a) = step(0.0);
        }
        out.position[j] = p.clamp(lo, hi);
        out.velocity[j] = if p < lo || p > hi { 0.0 } else { v };
        out.acceleration[j] = a;
        // The end it brakes for lies the way it is asked, not behind a joint turned back.
        let toward = (rest > hi && qdot[j] > 0.0) || (rest < lo && qdot[j] < 0.0);
        if braked
            && toward
            && out.velocity[j] * qdot[j] <= 0.0
            && let Some((jacobian, twist)) = lost.as_mut()
            && brakes_again(robot, &out, j, qdot[j], dt)
        {
            for r in 0..6 {
                twist[r] += jacobian[r * n + j] * qdot[j];
            }
        }
    }
    out
}

/// Whether a step from joint `j`'s commanded state in `out` toward the velocity `wanted` would be
/// braked for the end of its range, as [`command`] brakes one: no creeping on from where it is.
/// Out of line, as only joints braked at their ends ask it.
#[inline(never)]
fn brakes_again(robot: &Robot, out: &JointState, j: usize, wanted: f32, dt: f32) -> bool {
    let (vmax, amax, jmax) = (
        robot.max_velocity()[j],
        robot.max_acceleration()[j],
        robot.max_jerk()[j],
    );
    let from = (out.position[j], out.velocity[j], out.acceleration[j]);
    let (p, v, a) = joint_step(from, wanted.clamp(-vmax, vmax), amax, jmax, dt);
    let rest = p + v.signum() * braking_distance(v, a, amax, jmax, dt);
    let (lo, hi) = robot.bounds(j);
    !(lo..=hi).contains(&rest)
}

/// One joint's position, velocity and acceleration a period `dt` on from `from`, tracking the
/// velocity `wanted` within the acceleration and jerk limits `amax` and `jmax`.
#[inline(always)]
fn joint_step(
    from: (f32, f32, f32),
    wanted: f32,
    amax: f32,
    jmax: f32,
    dt: f32,
) -> (f32, f32, f32) {
    let (p0, v0, a0) = from;
    // The acceleration that reaches the wanted velocity without overshooting it: easing it to
    // zero at the jerk limit gains about a²/2j + a dt/2 more.
    let dv = wanted - v0;
    let settle = jmax * ((dt * dt / 4.0 + 2.0 * dv.abs() / jmax).sqrt() - dt / 2.0);
    let a = (dv.signum() * settle.min(dv.abs() / dt))
        .clamp(-amax, amax)
        .clamp(a0 - jmax * dt, a0 + jmax * dt);
    let v = v0 + a * dt;
    (p0 + v * dt, v, a)
}

/// The configurations from `state` to where it rests braking at the limits, `BRAKE_SAMPLES` of
/// them evenly spaced, flattened.
fn braking_path(robot: &Robot, state: &JointState, dt: f32) -> Vec<f32> {
    let (amax, jmax) = (robot.max_acceleration(), robot.max_jerk());
    let travel: Vec<f32> = (0..robot.dof())
        .map(|j| {
            let v = state.velocity[j];
            v.signum() * braking_distance(v, state.acceleration[j], amax[j], jmax[j], dt)
        })
        .collect();
    let mut path = Vec::with_capacity(BRAKE_SAMPLES * robot.dof());
    for k in 0..BRAKE_SAMPLES {
        let f = k as f32 / (BRAKE_SAMPLES - 1) as f32;
        for (j, travel) in travel.iter().enumerate() {
            let (lo, hi) = robot.bounds(j);
            path.push((state.position[j] + f * travel).clamp(lo, hi));
        }
    }
    path
}

/// At most how far a joint moving at `v` with acceleration `a` travels before it rests, braking
/// from one period `dt` on within acceleration `amax` and jerk `jmax`.
fn braking_distance(v: f32, a: f32, amax: f32, jmax: f32, dt: f32) -> f32 {
    let (v, a) = if v < 0.0 { (-v, -a) } else { (v, a) };
    // An acceleration that still speeds it up eases to zero first.
    let push = a.max(0.0);
    let v1 = v + push * push / (2.0 * jmax);
    // Then the deceleration, its jerk limited, is symmetric about its middle: it covers v1 T / 2.
    let brake = if v1 * jmax >= amax * amax {
        v1 / amax + amax / jmax
    } else {
        2.0 * (v1 / jmax).sqrt()
    };
    v1 * dt + v1 * push / jmax + v1 * brake / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use std::collections::HashMap;

    use crate::robot::{CollisionModel, RobotOptions};

    /// The share from the solve's task-space solution is the share of the twist its joint
    /// velocities give the hand, `J qdot`, to rounding: at random configurations of the Panda, at
    /// one stretched out where the solve gives the hand almost none, and for random twists.
    #[test]
    fn the_share_from_the_solve_is_the_jacobians_product() {
        let fingers = ["panda_finger_joint1", "panda_finger_joint2"].map(|j| (j.into(), 0.04));
        let options = RobotOptions {
            ee_links: vec!["ee_link".into()],
            lock_joints: HashMap::from(fingers),
            default_q: Some(vec![0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8]),
            collision_model: Some(CollisionModel::default()),
            ..Default::default()
        };
        let robot = Robot::load("assets/franka/franka_panda.urdf", &options).expect("the Panda");
        let n = robot.dof();
        let mut rng = Rng::new(5);
        let mut cases: Vec<(Vec<f32>, [f32; 6])> = (0..64)
            .map(|_| {
                let q = (0..n).map(|j| rng.range(robot.lower()[j], robot.upper()[j]));
                (q.collect(), std::array::from_fn(|_| rng.range(-0.3, 0.3)))
            })
            .collect();
        // Stretched out toward +x, as a servo to a target out of reach that way leaves it, and
        // asked to go on.
        let mut stretched = robot.default_q().to_vec();
        (stretched[1], stretched[3], stretched[5]) = (1.07, -0.467, 1.84);
        cases.push((stretched, [0.1, 0.0, 0.0, 0.0, 0.0, 0.0]));
        let mut reach = Reach::new(&robot);
        let mut least = f32::INFINITY;
        for (q, twist) in &cases {
            let damping = 0.05;
            let (qdot, solved, conditioning) = reach.velocity(&robot, 0, q, *twist, damping);
            assert!(conditioning >= TRUSTED, "at {q:?}: {conditioning}");
            let qdot = qdot.to_vec();
            let jacobian = reach.jacobian();
            let given: [f32; 6] = std::array::from_fn(|r| {
                let row = &jacobian[r * n..(r + 1) * n];
                row.iter().zip(&qdot).map(|(a, b)| a * b).sum()
            });
            let asked: f32 = twist.iter().map(|t| t * t).sum();
            let product = given.iter().zip(twist).map(|(g, t)| g * t).sum::<f32>() / asked;
            let from_solve = share(&solved, &[0.0; 6], twist, damping).expect("a twist");
            // To rounding: within a hundredth of the share a step stalls below. Along a servo to
            // a target out of reach the two differ by 1.3e-5 at most.
            assert!(
                (product - from_solve).abs() < 1e-4,
                "at {q:?}: {product} from the product, {from_solve} from the solve"
            );
            least = least.min(product);
        }
        assert!(
            least < 0.1,
            "a configuration where the hand gets little of the twist: {least}"
        );
    }
}
