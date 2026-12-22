//! Live motion: following a trajectory while the world changes ([`Follower`]), and servoing a
//! hand toward a target that moves ([`servo`]).
//!
//! A `Follower` checks the rest of its motion against the worlds it is given at every tick. When
//! the rest collides, it stops on the path it is on ([`Trajectory::stop`]), naming what it stops
//! for, checks the stop too, and reports itself blocked at rest. One that replans, for a trajectory
//! from `plan`, first plans again from the state the robot will be in once the planning time (and
//! a lead, for a controller elsewhere) has passed, starting in motion, and switches to the new
//! trajectory then; it stops where no plan arrives in time or the collision comes sooner than
//! that. One that holds an object checks and plans with it in the hand. `servo` takes one
//! control step toward a hand pose: damped least squares on the hand's Jacobian, within the
//! joints' velocity, acceleration and jerk limits, slowed and then braked to rest where braking
//! from the state it commands would bring the robot too close to an obstacle, and braking each
//! joint in time to rest within its range. A step that slows or halts names what for, and one whose
//! free joints can no longer bring the hand nearer says it is stalled.

use std::borrow::Cow;
use std::f32::consts::{PI, TAU};
use std::fmt;
use std::time::Duration;

use glam::Vec3;

use crate::constraint::{self, HandConstraint};
use crate::cpu::Reach;
use crate::device::{CollisionWeights, Contact, Device, Nearest, Worlds};
use crate::dynamics::Carried;
use crate::error::{Result, ensure_input};
use crate::held::{self, Held};
use crate::robot::Robot;
use crate::timing::{JointState, Trajectory};
use crate::trajopt::{Goal, PlanOptions, PlanProblem};
use crate::types::{Hand, Pose, StartMotion, WorldId};

/// How a [`Follower`] checks and replans.
#[derive(Clone, Debug)]
pub struct FollowerOptions {
    /// The time a replan may take (seconds): 50 ms. It starts from where the robot will be once
    /// this and `lead` have passed. A replan of a carry around what is in the way from rest may
    /// need more, as half a second.
    pub budget: f32,
    /// The time a replan has after its budget to reach the robot before it takes over (seconds): 0,
    /// for a controller in the same process. A controller elsewhere, sent each replan as
    /// [`FollowStatus::Replanned`] hands it over, needs about as long as sending takes. Only
    /// replans wait for it: a stop, a re-anchor and a collision take effect at the tick that
    /// reports them, and each drops a replan sent before. On `Stopping`, `Collides` or `Blocked`
    /// such a controller stops the robot itself; on `Reanchored` it takes up
    /// [`Follower::trajectory`] from [`Follower::began`] as soon as it can.
    pub lead: f32,
    /// Spacing in time of the checks along the rest of the motion (seconds), at least 1 ms: 20 ms.
    pub check_every: f32,
    /// Where the hands must stay along replans ([`HandConstraint`]), as the trajectory was planned
    /// to keep them. A replan that would start where they break stops instead.
    pub constraints: Vec<HandConstraint>,
    /// Objects the hands hold along the motion ([`Held`]), as the trajectory was planned holding
    /// them: empty, nothing. The rest of the motion is checked with them in the hands, and
    /// replans carry them; at most one of them has a mass to time. As for a problem's `holding`,
    /// the robot and the devices its ticks are given are those that do not hold them, and what
    /// they may touch is named with [`Touch::held`](crate::Touch::held). A tick holds them as a
    /// call does, on the device that the device it is given keeps for them in the order its
    /// worlds take: the first tick or call to hold them so builds it. On a GPU that builds
    /// kernels too where no call there has held so yet, as the plan the trajectory came from has.
    /// Where more hands than one hold one ([`Held::also`]), replans keep each at its grasp, as
    /// under `constraints` that pin them.
    pub holding: Vec<Held>,
    /// How far a joint of the measured state a tick is given may be from where the trajectory has
    /// it at that tick (radians, or meters for a prismatic joint) before the follower holds the
    /// robot there, or with [`Keeps::Goal`] plans again from the measured state: 0.2. Set it above
    /// how far the robot lags its commands at speed. Within it, as a servo settles short under
    /// load, plans continue from the trajectory's own states, so commands do not step.
    pub tolerance: f32,
    /// What it keeps where the rest of its motion collides or the robot is measured past
    /// `tolerance`: [`Keeps::Path`].
    pub keeps: Keeps,
}

/// What a [`Follower`] keeps where the rest of its motion collides, or the robot is measured past
/// [`FollowerOptions::tolerance`]: the trajectory's path, or only its goal. `Path` is right for any
/// trajectory; `Goal` only for one from [`crate::plan`], whose path was the planner's choice. A
/// tool path ([`crate::follow`]) or a joined motion ([`crate::join()`]) must keep its path, as the
/// hand's straight move to a grasp or away from it must, and the follower cannot tell where a
/// trajectory came from: the caller says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Keeps {
    /// The trajectory's path: it stops on it where the rest collides ([`FollowStatus::Stopping`]),
    /// and holds the robot where it is measured past `tolerance` ([`FollowStatus::Blocked`]).
    /// Right for any trajectory.
    #[default]
    Path,
    /// The trajectory's goal: it plans a new free-space motion to where the trajectory ends, from
    /// the path ([`FollowStatus::Replanned`]) or from where the robot is measured
    /// ([`FollowStatus::Reanchored`]), and stops on the path where none is found in time. For a
    /// trajectory from [`crate::plan`] only, as the new motion leaves the path, with the default
    /// [`PlanOptions`]. `budget`, `lead` and `constraints` shape these plans only.
    /// The new motion uses full joint speed scale and no hand-speed caps.
    Goal,
}

impl Default for FollowerOptions {
    fn default() -> Self {
        Self {
            budget: 0.05,
            lead: 0.0,
            check_every: 0.02,
            constraints: vec![],
            holding: vec![],
            tolerance: 0.2,
            keeps: Keeps::default(),
        }
    }
}

/// What a [`Follower`] did at a tick.
#[derive(Clone, Debug, PartialEq)]
pub enum FollowStatus {
    /// The remaining motion is clear. Any pending replan is still scheduled.
    Following,
    /// The rest of the motion collided; `trajectory` takes over at `at` (seconds, on the caller's
    /// clock), from the state the old one reaches then. Until then the follower keeps commanding
    /// the old one, which [`Follower::trajectory`] returns. A later `Replanned` replaces this one.
    Replanned {
        /// When the new trajectory takes over.
        at: f32,
        /// The new trajectory, which begins at `at`.
        trajectory: Trajectory,
    },
    /// The pending replan now collides. Cancel its takeover and continue the original trajectory.
    ReplanDiscarded,
    /// No way around in time, or none sought ([`Keeps::Path`]): stopping on its path, the stop
    /// clear.
    Stopping {
        /// What the rest of the motion collided with where it was first found to, which the stop
        /// is for, as [`Device::contacts`] lists it: nearest first, its obstacles numbered as in
        /// the worlds given to the tick the stop began at. The same at every tick of the stop
        /// while the stop is clear. Where a GPU device's check finds a graze its CPU threads put
        /// a hair outside, the nearest contact, less than 0.1 mm away.
        contacts: Vec<Contact>,
    },
    /// The motion it is on collides at `at` (seconds, on the caller's clock) and it found no stop
    /// within the limits that ends short of it: stop the robot some other way.
    Collides {
        /// When the robot collides.
        at: f32,
        /// What it collides with then, as [`Device::contacts`] lists it, its obstacles numbered as
        /// in the worlds given to this tick; at a graze, as for [`FollowStatus::Stopping`].
        contacts: Vec<Contact>,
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

impl fmt::Display for FollowStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FollowStatus::Following => write!(f, "following"),
            FollowStatus::Replanned { at, .. } => {
                write!(f, "replanned: a new trajectory takes over at {at:.3} s")
            }
            FollowStatus::ReplanDiscarded => {
                write!(f, "replan discarded, following the original trajectory")
            }
            FollowStatus::Stopping { contacts } => {
                write!(f, "stopping on its path{}", Nearest(contacts))
            }
            FollowStatus::Collides { at, contacts } => {
                write!(f, "collides at {at:.3} s{}", Nearest(contacts))
            }
            FollowStatus::Arrived => write!(f, "arrived at the goal"),
            FollowStatus::Blocked => write!(f, "blocked short of the goal"),
            FollowStatus::Reanchored { off } => {
                write!(
                    f,
                    "reanchored to the measured state, {off:.4} rad (or m) off the trajectory at \
                     its farthest joint"
                )
            }
        }
    }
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

/// Follows a trajectory as the world changes, stopping on its path, or replanning it, where the
/// rest collides.
#[derive(Clone, Debug)]
pub struct Follower {
    robot: Robot,
    world: WorldId,
    goal: Vec<f32>,
    trajectory: Trajectory,
    began: f32,
    mode: Mode,
    o: FollowerOptions,
    /// What it holds as mass, where the robot keeps torque limits.
    carried: Option<Carried>,
}

#[derive(Clone, Debug)]
enum Mode {
    /// A replan, if any, and the time it takes over.
    Following(Option<(Trajectory, f32)>),
    Stopping(Vec<Contact>),
    Held,
}

impl Mode {
    fn clear(&self) -> FollowStatus {
        match self {
            Self::Following(_) => FollowStatus::Following,
            Self::Stopping(contacts) => FollowStatus::Stopping {
                contacts: contacts.clone(),
            },
            Self::Held => FollowStatus::Blocked,
        }
    }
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
    /// (seconds, on the caller's clock), toward where it ends. Where it replans, constraints the
    /// goal of its replans breaks are refused here, before a replan would fail with the robot
    /// moving. Times are single precision:
    /// count them from a recent origin, as the seconds since the loop started, since they hold a
    /// millisecond only below about 16,000 s (4.5 h).
    pub fn try_new(
        robot: &Robot,
        world: WorldId,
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
        constraint::check(robot, &o.constraints, "the follower")?;
        let mut o = o;
        held::check_holding_on(robot, &o.holding, "the follower")?;
        // Hands that hold one together stay at their grasps, as constraints of the follower's.
        if let Cow::Owned(pinned) = held::pinned(&o.holding, &o.constraints) {
            o.constraints = pinned;
        }
        let points = &trajectory.control_points;
        let goal = points[points.len() - trajectory.dof..].to_vec();
        // A replan's goal must keep them, or planning refuses it with the robot moving.
        if o.keeps == Keeps::Goal
            && let Some(why) = constraint::breach(robot, &o.constraints, &goal)
        {
            return Err(crate::error::input!(
                "the trajectory's goal breaks the follower's constraints: {why}"
            ));
        }
        Ok(Self {
            robot: robot.clone(),
            world,
            goal,
            trajectory,
            began: now,
            mode: Mode::Following(None),
            carried: held::carried(robot, &o.holding)?,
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
    /// Measured positions follow the start joint limits (`RobotOptions::limit_tolerance`). An
    /// off-path measurement cancels a pending takeover even if planning from the measurement fails.
    /// First, when the measured state is farther from the trajectory than the tolerance, a new
    /// trajectory from it ([`FollowStatus::Reanchored`]), or a hold there where it does not
    /// replan; then, when the rest of the motion collides in `worlds`, a replan from the state the
    /// robot will be in at `now + budget + lead`, or a controlled stop when none is found in time,
    /// the collision comes sooner or it does not replan. A tick that replans takes as long as the
    /// plan does, up to `budget`.
    /// If a pending replan collides and the original path is clear, this tick reports
    /// [`FollowStatus::ReplanDiscarded`] and continues on the original path.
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
        let measured = measured
            .map(|m| {
                let position = measured_position(&self.robot, m)?;
                ensure_input!(
                    m.velocity.len() == n && m.velocity.iter().all(|x| x.is_finite()),
                    "a measured state needs {n} finite velocities"
                );
                Result::Ok((position, m.velocity.as_slice()))
            })
            .transpose()?;
        let takeover = match &mut self.mode {
            Mode::Following(next) => next.take_if(|(_, at)| now >= *at),
            Mode::Stopping(_) | Mode::Held => None,
        };
        let (trajectory, began) = takeover
            .as_ref()
            .map_or((&self.trajectory, self.began), |(next, at)| (next, *at));
        let duration = trajectory.duration();
        let t = (now - began).max(0.0);
        let mut state = JointState::new(n);
        trajectory.at(t.min(duration), &mut state);
        if let Some((position, velocity)) = measured {
            let off = (0..n)
                .map(|j| {
                    let d = position[j] - state.position[j];
                    if self.robot.continuous()[j] {
                        (d + PI).rem_euclid(TAU) - PI
                    } else {
                        d
                    }
                    .abs()
                })
                .fold(0.0, f32::max);
            if off > self.o.tolerance {
                if let Mode::Following(next) = &mut self.mode {
                    *next = None;
                }
                return self.reanchor(device, worlds, now, position.into_owned(), velocity, off);
            }
        }
        if let Some((next, at)) = takeover {
            self.trajectory = next;
            self.began = at;
        }
        if t >= duration {
            let status = match self.mode {
                Mode::Following(_) => FollowStatus::Arrived,
                Mode::Stopping(_) | Mode::Held => FollowStatus::Blocked,
            };
            return Ok(Tick { state, status });
        }
        let holder = self.holder(device, worlds)?;
        let checked = holder.as_ref().unwrap_or(device);
        // The rest of the motion: this trajectory up to a pending replan's takeover, then the
        // replan.
        let mut rest = vec![Stretch {
            trajectory: &self.trajectory,
            began: self.began,
            from: t,
            to: duration,
        }];
        if let Mode::Following(Some((next, at))) = &self.mode {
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
            return Ok(Tick {
                state,
                status: self.mode.clear(),
            });
        };
        let Mode::Following(next) = &mut self.mode else {
            return Ok(Tick {
                state,
                status: hit.collides(),
            });
        };
        // A pending replan that collides, as where what it went around has moved since, is
        // dropped, and the rest of the motion is this trajectory alone: where that is clear, it is
        // followed on; where it collides, it is planned again as at any tick, from where this
        // trajectory is no sooner than `budget + lead` on and before where it collides.
        if next.take().is_some() {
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
                        status: FollowStatus::ReplanDiscarded,
                    });
                }
            }
        }
        let start = t + self.o.budget + self.o.lead;
        let mut from = JointState::new(n);
        self.trajectory.at(start.min(duration), &mut from);
        // Between the states its plan was checked at, the trajectory may stray past a bound.
        let inside =
            || constraint::breach(&self.robot, &self.o.constraints, &from.position).is_none();
        if self.o.keeps == Keeps::Goal
            && self.began + start < hit.at
            && start < duration
            && inside()
        {
            let motion = StartMotion {
                velocity: from.velocity.clone(),
                acceleration: from.acceleration.clone(),
            };
            let problem = PlanProblem {
                ongoing: None,
                world: self.world,
                start: from.position.clone(),
                goal: Goal::Joints(self.goal.clone()),
                start_motion: Some(motion.clone()),
                hold: vec![],
                constraints: self.o.constraints.clone(),
                holding: self.o.holding.clone(),
                tool_offsets: vec![],
            };
            let options = PlanOptions {
                time_budget: Some(Duration::from_secs_f32(self.o.budget.max(1e-3))),
                ..PlanOptions::default()
            };
            let planned = crate::plan(device, worlds, &[problem], &options)?;
            if let Ok(planned) = planned.at(0)
                && let Ok(next) = Trajectory::moving_by(
                    &self.robot,
                    planned.path,
                    &motion,
                    /* thorough */ true,
                    self.carried.as_ref(),
                )
            {
                let at = self.began + start;
                self.mode = Mode::Following(Some((next.clone(), at)));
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
        let braking = |evenly| {
            let carried = self.carried.as_ref();
            let stop = self
                .trajectory
                .stop_carrying(&self.robot, t, carried, evenly);
            stop.ok()
        };
        let Some(mut stop) = braking(/* evenly */ false) else {
            return Ok(Tick {
                state,
                status: hit.collides(),
            });
        };
        let collision = |stop: &Trajectory| {
            let rest = Stretch {
                trajectory: stop,
                began: now,
                from: 0.0,
                to: stop.duration(),
            };
            self.first_collision(checked, worlds, &[rest])
        };
        let mut collides = collision(&stop)?;
        // The soonest stop can travel a little farther than one that brakes evenly.
        if collides.is_some()
            && let Some(even) = braking(/* evenly */ true)
            && collision(&even)?.is_none()
        {
            (stop, collides) = (even, None);
        }
        stop.at(0.0, &mut state);
        self.trajectory = stop;
        self.began = now;
        self.mode = Mode::Stopping(hit.contacts);
        let status = match collides {
            Some(hit) => hit.collides(),
            None => self.mode.clear(),
        };
        Ok(Tick { state, status })
    }

    /// A new trajectory to the goal from the measured state, taking over now: from its
    /// position (within the joint ranges) and its velocity (within the limits), planned within the
    /// budget. If planning fails to find a path, the state breaks the constraints, or the
    /// follower keeps its path, it holds the robot at rest where measured.
    fn reanchor(
        &mut self,
        device: &Device,
        worlds: &Worlds,
        now: f32,
        position: Vec<f32>,
        velocity: &[f32],
        off: f32,
    ) -> Result<Tick> {
        let n = self.robot.dof();
        let velocity: Vec<f32> = (0..n)
            .map(|j| {
                let most = self.robot.max_velocity()[j];
                velocity[j].clamp(-most, most)
            })
            .collect();
        let moving = velocity.iter().any(|&v| v != 0.0);
        let motion = StartMotion {
            velocity,
            acceleration: vec![0.0; n],
        };
        let inside = constraint::breach(&self.robot, &self.o.constraints, &position).is_none();
        let planned = if self.o.keeps == Keeps::Goal && inside {
            let problem = PlanProblem {
                ongoing: None,
                world: self.world,
                start: position.clone(),
                goal: Goal::Joints(self.goal.clone()),
                start_motion: moving.then(|| motion.clone()),
                hold: vec![],
                constraints: self.o.constraints.clone(),
                holding: self.o.holding.clone(),
                tool_offsets: vec![],
            };
            let options = PlanOptions {
                time_budget: Some(Duration::from_secs_f32(self.o.budget.max(1e-3))),
                ..PlanOptions::default()
            };
            let result = crate::plan(device, worlds, &[problem], &options)?;
            result.at(0).ok().and_then(|planned| {
                let path = planned.path;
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
            self.mode = Mode::Following(None);
            self.began = now;
            self.trajectory.at(0.0, &mut state);
            return Ok(Tick {
                state,
                status: FollowStatus::Reanchored { off },
            });
        }
        // Held where it is: a motion that does not move, at the measured position.
        let still: Vec<f32> = position.iter().copied().cycle().take(7 * n).collect();
        self.trajectory = Trajectory::capped(&self.robot, &still, 1.0, &[], self.carried.as_ref())?;
        self.mode = Mode::Held;
        self.began = now;
        state.position = position;
        Ok(Tick {
            state,
            status: FollowStatus::Blocked,
        })
    }

    /// The device the rest of the motion is checked on where the follower holds objects:
    /// `device`'s robot holding them in the order `worlds` take, as `device` keeps it for every
    /// call that holds them so. `None` where it holds nothing, and `device` checks.
    fn holder(&self, device: &Device, worlds: &Worlds) -> Result<Option<Device>> {
        if self.o.holding.is_empty() {
            return Ok(None);
        }
        held::check_holding(device.robot(), worlds, &self.o.holding, || {
            "the follower".into()
        })?;
        let mut built = held::sets_holders(device, worlds, &[&self.o.holding])?;
        Ok(Some(built.remove(0)))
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
        let mut near =
            device.contacts(worlds, &[self.world], &q[i * n..(i + 1) * n], GRAZE, &[])?;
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

/// Gain from the pose's error to the hand's velocity (1/s).
const GAIN: f32 = 4.0;
/// Caps on the hand's speed (m/s) and on how fast it turns (rad/s).
const LINEAR: f32 = 0.1;
const ANGULAR: f32 = 0.5;
/// The least damping of the least-squares solve. Along a direction the arm moves the hand in
/// weakly, with singular value `s`, the solve gives the hand `s² / (s² + damping²)` of the motion
/// asked, so more damping reads steps near a singular pose as [`ServoStatus::Stalled`] sooner,
/// with the hand still creeping on. The hand's weakest direction is damped by more where the
/// joints could not follow what this much asks along it: by the least that keeps the speed asked
/// of them within their velocity limits, and its change within their acceleration and jerk
/// limits, on the way into the singular pose. So with a fifth of this a step away from singular
/// poses is nearly the undamped one, and the arms tried (two Pandas, a UR5e, chains with a slide
/// and with a mimic follower) still come to rest at full stretch toward a target out of reach,
/// stalled once; crossing a singular pose the hand can pass its speed caps for some steps, by up
/// to 1.3 times. With none at all the solve is singular at a singular pose: the status changes
/// back and forth there, hundreds of times on some reaches, and the hand passes its caps by up to
/// 2.4 times.
const DAMPING: f32 = 0.05;

/// What a servo step runs with: the hand that moves, the control period (seconds), and the
/// constants above, which the crate's tests vary.
#[derive(Clone, Copy, Debug)]
struct ServoSettings {
    hand: Hand,
    dt: f32,
    gain: f32,
    linear: f32,
    angular: f32,
    damping: f32,
}

impl ServoSettings {
    /// Hand `hand`'s settings at a control period of `dt`, the constants as they are.
    fn new(hand: Hand, dt: f32) -> Self {
        Self {
            hand,
            dt,
            gain: GAIN,
            linear: LINEAR,
            angular: ANGULAR,
            damping: DAMPING,
        }
    }
}

/// Clearance where the hand would come to rest, braking from the state [`servo`] commands, below
/// which it slows (meters), and at which it brakes to rest instead, as MoveIt Servo's scene
/// thresholds.
const SLOW_WITHIN: f32 = 0.02;
const HALT_WITHIN: f32 = 0.002;

/// What a servo step did.
#[derive(Clone, Debug, PartialEq)]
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

impl fmt::Display for ServoStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ServoStatus::Normal => write!(f, "moving toward the target"),
            ServoStatus::Slowing { clearance } => {
                write!(f, "slowing for {:.1} mm of clearance", 1e3 * clearance)
            }
            ServoStatus::Halted { clearance } => {
                write!(f, "halting with {:.1} mm of clearance", 1e3 * clearance)
            }
            ServoStatus::Arrived => write!(f, "at the target"),
            ServoStatus::Stalled => write!(f, "stalled short of the target"),
        }
    }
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
    /// What it slows or halts for, nearest first: what the robot comes within 2 cm of at the
    /// configuration that comes nearest on the braking path that decided it, from the state it
    /// would command at full speed ([`Device::contacts`]); at a graze, within 0.1 mm more, as a GPU
    /// device's clearances and its CPU threads' may differ. Pairs of the robot's own links only
    /// where they halted it, at contact; otherwise only the world's obstacles. Empty for a step
    /// that does neither.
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

/// One servo step of hand `hand` from `state` toward `target`, in world `world` of `worlds`: the
/// joint state to command for the next `dt` seconds that best follows the hand velocity the pose's
/// error asks for, within the joints' velocity, acceleration and jerk limits. `dt` is the period
/// the caller's loop runs at: a step takes its joints that far along, so a loop that runs more
/// often than it says moves the hand faster than its caps. The hand moves at 4 times the pose's
/// error per second, within 0.1 m/s and 0.5 rad/s. It is slowed where braking from that state
/// would bring the robot within 2 cm of an obstacle and braked to rest where it would bring it
/// within 2 mm, and each joint brakes in time to rest within its range. A step that slows or halts
/// lists what for ([`ServoStep::contacts`]); one whose free joints give the hand under a hundredth
/// of the motion asked is [`ServoStatus::Stalled`]. Measured positions follow the start joint
/// limits (`RobotOptions::limit_tolerance`).
pub fn servo(
    device: &Device,
    worlds: &Worlds,
    world: WorldId,
    state: &JointState,
    hand: Hand,
    target: Pose,
    dt: f32,
) -> Result<ServoStep> {
    let o = ServoSettings::new(hand, dt);
    servo_with(device, worlds, world, state, target, &o)
}

/// The measured position, borrowed unless a joint just beyond its limit needs clamping.
fn measured_position<'a>(robot: &Robot, state: &'a JointState) -> Result<Cow<'a, [f32]>> {
    let mut position = Cow::Borrowed(state.position.as_slice());
    robot.correct_position(&state.position, "measured position", |j, value| {
        position.to_mut()[j] = value;
    })?;
    Ok(position)
}

/// A servo's corrected position and the measured derivatives that go with it.
#[derive(Clone, Copy)]
struct ServoState<'a> {
    position: &'a [f32],
    velocity: &'a [f32],
    acceleration: &'a [f32],
}

impl<'a> From<&'a JointState> for ServoState<'a> {
    fn from(state: &'a JointState) -> Self {
        Self {
            position: &state.position,
            velocity: &state.velocity,
            acceleration: &state.acceleration,
        }
    }
}

/// [`servo`] with settings `o`.
fn servo_with(
    device: &Device,
    worlds: &Worlds,
    world: WorldId,
    state: &JointState,
    target: Pose,
    o: &ServoSettings,
) -> Result<ServoStep> {
    let robot = device.robot();
    let n = robot.dof();
    let position = measured_position(robot, state)?;
    ensure_input!(
        state.velocity.len() == n && state.acceleration.len() == n,
        "a state of {n} joints, got {} positions, {} velocities and {} accelerations",
        state.position.len(),
        state.velocity.len(),
        state.acceleration.len()
    );
    let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
    ensure_input!(
        finite(&state.velocity) && finite(&state.acceleration),
        "a finite state, got {state:?}"
    );
    ensure_input!(
        target.position.is_finite() && target.rotation.is_finite(),
        "a finite target, got {target:?}"
    );
    robot.check_hand(o.hand, "the servo hand argument names ")?;
    ensure_input!(
        o.dt > 0.0 && o.dt.is_finite(),
        "servo needs a finite positive period, got {} s",
        o.dt
    );
    let state = ServoState {
        position: &position,
        ..ServoState::from(state)
    };
    let q = state.position;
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
    let (full, share) = full_speed(robot, state, twist, at_target, o);
    let brake = command(robot, state, &vec![0.0; n], o.dt);
    let mut configs = q.to_vec();
    for s in [&full, &brake] {
        configs.extend(braking_path(robot, s, o.dt));
    }
    let items = vec![world; configs.len() / n];
    // Clearances are exact up to the margin: as far out as it slows for.
    let exact = CollisionWeights {
        margin: SLOW_WITHIN,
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
    let (out, mut status) = if (ahead < now && ahead <= HALT_WITHIN) || self_contact {
        let clearance = braking.min(self_braking);
        (brake, ServoStatus::Halted { clearance })
    } else if ahead < now && ahead < SLOW_WITHIN {
        // As fast as an even deceleration to rest at the halt clearance allows, so it gets there.
        let scale = ((ahead - HALT_WITHIN) / (SLOW_WITHIN - HALT_WITHIN)).sqrt();
        let (out, _) = full_speed(robot, state, twist.map(|t| t * scale), at_target, o);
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
            slowed_for(device, worlds, world, path, &e.world_clearance[full], own)?
        }
        ServoStatus::Normal | ServoStatus::Arrived | ServoStatus::Stalled => Vec::new(),
    };
    Ok(ServoStep {
        state: out,
        status,
        error,
        contacts,
    })
}

/// The state at full speed toward `twist` from `state`: the one [`command`] gives for the joint
/// velocities that best move the hand at `twist` within what each joint may be asked
/// ([`in_place_of`]), none at the target; and the [`share`] of `twist` they give the hand (`None`
/// at the target). Out of line, so the solve's buffers take no room in [`servo_with`]'s frame.
// With it, `slowed_for` and `joint_step` left to the compiler, the `servo_step` example's steps
// without spheres took 1% to 2% longer on an M3 Max and its slowing steps 1% on a Ryzen AI Max+
// 395, at one codegen unit; at sixteen, none.
#[inline(never)]
fn full_speed(
    robot: &Robot,
    state: ServoState<'_>,
    twist: [f32; 6],
    at_target: bool,
    o: &ServoSettings,
) -> (JointState, Option<f32>) {
    let mut qdot = vec![0.0; robot.dof()];
    if at_target {
        return (command(robot, state, &qdot, o.dt), None);
    }
    let mut reach = Reach::new(robot);
    let bound = |j: usize, wanted: f32| in_place_of(robot, state, j, wanted, o.dt);
    let q = state.position;
    reach.velocity(robot, o.hand.0, q, twist, o.damping, bound, &mut qdot);
    // The solve weighs the twist's linear and angular parts as one, and near a weak direction
    // gives more of one for less of the other: the joints not held are slowed as one where
    // the hand would pass either cap.
    let n = robot.dof();
    let held = reach.held();
    let mut given = [0.0f32; 6];
    for (r, given) in given.iter_mut().enumerate() {
        let row = &reach.jacobian()[r * n..(r + 1) * n];
        for j in 0..n {
            *given += row[j] * if held[j].is_nan() { qdot[j] } else { held[j] };
        }
    }
    let linear = Vec3::new(given[0], given[1], given[2]).length();
    let angular = Vec3::new(given[3], given[4], given[5]).length();
    let within = (o.linear / linear).min(o.angular / angular);
    if within < 1.0 {
        for j in (0..n).filter(|&j| held[j].is_nan()) {
            qdot[j] *= within;
        }
    }
    // A held joint is asked what got it held, which `track` clips or brakes as the solve took
    // it to.
    let full = track(robot, state, &qdot, o.dt);
    // What each joint gives the hand: what it is asked, within its velocity limit, but for a
    // joint braked for an end of its range that no longer turns the way asked and would be
    // braked again on a step from the state commanded: that one, what its braking leaves it. A
    // joint still turning toward its end while it brakes is not held there yet, nor is one
    // brought to rest a hair short of its end that the next step lets creep on.
    for (j, &held) in reach.held().iter().enumerate() {
        let vmax = robot.max_velocity()[j];
        let stopped = !held.is_nan()
            && braked_for_end(robot, state, j, qdot[j], o.dt).is_some()
            && full.velocity[j] * qdot[j] <= 0.0
            && braked_for_end(robot, (&full).into(), j, qdot[j], o.dt).is_some();
        qdot[j] = if stopped {
            held
        } else {
            qdot[j].clamp(-vmax, vmax)
        };
    }
    (full, share(reach.jacobian(), &qdot, &twist))
}

/// The velocity joint `j` will have a period on in place of `wanted`, where [`command`] would not
/// take it there from `state`: its velocity limit, or what braking for an end of its range
/// leaves it ([`braked_for_end`]). `None` for a velocity `command` follows as asked.
fn in_place_of(
    robot: &Robot,
    state: ServoState<'_>,
    j: usize,
    wanted: f32,
    dt: f32,
) -> Option<f32> {
    let vmax = robot.max_velocity()[j];
    let within = wanted.clamp(-vmax, vmax);
    braked_for_end(robot, state, j, wanted, dt).or_else(|| (within != wanted).then_some(within))
}

/// The velocity joint `j` will have a period on from `state` where, asked `wanted`, [`command`]
/// would brake it for the end of its range it is asked toward: what braking leaves it.
fn braked_for_end(
    robot: &Robot,
    state: ServoState<'_>,
    j: usize,
    wanted: f32,
    dt: f32,
) -> Option<f32> {
    let (vmax, amax, jmax) = (
        robot.max_velocity()[j],
        robot.max_acceleration()[j],
        robot.max_jerk()[j],
    );
    let from = (state.position[j], state.velocity[j], state.acceleration[j]);
    let [lo, hi] = robot.bounds(j);
    let (p, v, a) = joint_step(from, wanted.clamp(-vmax, vmax), amax, jmax, dt);
    let rest = p + v.signum() * braking_distance(v, a, amax, jmax, dt);
    let toward = (rest > hi && wanted > 0.0) || (rest < lo && wanted < 0.0);
    toward.then(|| joint_step(from, 0.0, amax, jmax, dt).1)
}

/// The share of the hand's `twist` asked of a step that the joint velocities `qdot` give it along
/// that twist: `jacobian` (6 rows of one column per joint) times `qdot`, dotted with `twist`, over
/// `twist` dotted with itself, linear and angular parts unweighted as the solve weighs them.
/// `None` for a step asked no motion.
fn share(jacobian: &[f32], qdot: &[f32], twist: &[f32; 6]) -> Option<f32> {
    let n = qdot.len();
    let asked: f32 = twist.iter().map(|t| t * t).sum();
    if asked == 0.0 {
        return None;
    }
    let mut along = 0.0;
    for r in 0..6 {
        let row = &jacobian[r * n..(r + 1) * n];
        let given: f32 = row.iter().zip(qdot).map(|(a, b)| a * b).sum();
        along += given * twist[r];
    }
    Some(along / asked)
}

/// What a step slows or halts for: what the robot comes within [`SLOW_WITHIN`] of at the
/// configuration of `path`, the braking path from the state it would command at full speed, that
/// comes nearest: by its clearances `world`, or where the robot's own links halt it, the lesser of
/// those and `own`. Out of line, since most steps do neither, as [`full_speed`] says.
#[inline(never)]
fn slowed_for(
    device: &Device,
    worlds: &Worlds,
    world: WorldId,
    path: &[f32],
    clearances: &[f32],
    own: Option<&[f32]>,
) -> Result<Vec<Contact>> {
    let n = device.robot().dof();
    let least = |k: usize| own.map_or(clearances[k], |own| clearances[k].min(own[k]));
    let nearest = (0..clearances.len())
        .min_by(|&a, &b| least(a).total_cmp(&least(b)))
        .expect("a braking path has BRAKE_SAMPLES configurations");
    // Finite, as `contacts` needs; a hair farther out where a GPU's clearances read nearer.
    let within = SLOW_WITHIN + GRAZE;
    let q = &path[nearest * n..(nearest + 1) * n];
    let mut near = device
        .contacts(worlds, &[world], q, within, &[])?
        .swap_remove(0);
    // The robot's own links only halt a step, at contact: elsewhere they slow nothing.
    if own.is_none() {
        near.retain(|c| matches!(c, Contact::World { .. }));
    }
    Ok(near)
}

/// The state one period `dt` on from `state` that tracks the joint velocities `qdot`: within the
/// velocity, acceleration and jerk limits, reaching each velocity without overshooting it, and
/// braking a joint instead where braking any later would carry it past the end of its range.
fn command(robot: &Robot, state: ServoState<'_>, qdot: &[f32], dt: f32) -> JointState {
    let (vmax, amax, jmax) = (
        robot.max_velocity(),
        robot.max_acceleration(),
        robot.max_jerk(),
    );
    let mut out = JointState::new(robot.dof());
    for j in 0..robot.dof() {
        let from = (state.position[j], state.velocity[j], state.acceleration[j]);
        let step = |wanted: f32| joint_step(from, wanted, amax[j], jmax[j], dt);
        let [lo, hi] = robot.bounds(j);
        let (mut p, mut v, mut a) = step(qdot[j].clamp(-vmax[j], vmax[j]));
        let rest = p + v.signum() * braking_distance(v, a, amax[j], jmax[j], dt);
        if !(lo..=hi).contains(&rest) {
            (p, v, a) = step(0.0);
        }
        out.position[j] = p.clamp(lo, hi);
        out.velocity[j] = if p < lo || p > hi { 0.0 } else { v };
        out.acceleration[j] = a;
    }
    out
}

/// [`command`] for joint velocities solved together: the joints move toward `qdot` as one, so the
/// hand's motion turns toward the one asked along a straight line and not by each joint's own
/// pace. Each joint's change of velocity is the same share of what it is asked, the least any
/// joint's limits allow (its acceleration limit, and reaching its velocity without overshooting
/// it); the accelerations that gives are approached by one share too, the least any joint's jerk
/// limit allows. A joint never accelerates toward its velocity harder than it would alone, and
/// one `command` would brake for an end of its range is braked as there, apart from the rest.
fn track(robot: &Robot, state: ServoState<'_>, qdot: &[f32], dt: f32) -> JointState {
    let n = robot.dof();
    let (vmax, amax, jmax) = (
        robot.max_velocity(),
        robot.max_acceleration(),
        robot.max_jerk(),
    );
    let from = |j: usize| (state.position[j], state.velocity[j], state.acceleration[j]);
    let asked = |j: usize| qdot[j].clamp(-vmax[j], vmax[j]);
    let rests_past = |j: usize, (p, v, a): (f32, f32, f32)| {
        let [lo, hi] = robot.bounds(j);
        let rest = p + v.signum() * braking_distance(v, a, amax[j], jmax[j], dt);
        !(lo..=hi).contains(&rest)
    };
    let braked = |j: usize| rests_past(j, joint_step(from(j), asked(j), amax[j], jmax[j], dt));
    // The share of its change of velocity every joint makes this period.
    let mut share = 1.0f32;
    for j in (0..n).filter(|&j| !braked(j)) {
        let change = asked(j) - state.velocity[j];
        if change != 0.0 {
            // As `alone` paces it, written so a change too small for an `f32` there is whole.
            let settle =
                2.0 * dt / ((dt * dt / 4.0 + 2.0 * change.abs() / jmax[j]).sqrt() + dt / 2.0);
            share = share.min(settle).min(amax[j] * dt / change.abs());
        }
    }
    // And the share of the way to those accelerations.
    let toward = |j: usize| share * (asked(j) - state.velocity[j]) / dt;
    let mut reach = 1.0f32;
    for j in (0..n).filter(|&j| !braked(j)) {
        let change = (toward(j) - state.acceleration[j]).abs();
        if change > jmax[j] * dt {
            reach = reach.min(jmax[j] * dt / change);
        }
    }
    let mut out = JointState::new(n);
    for j in 0..n {
        let (p0, v0, a0) = from(j);
        let mut next = joint_step(from(j), 0.0, amax[j], jmax[j], dt);
        if !braked(j) {
            let change = asked(j) - v0;
            let own = alone(change, amax[j], jmax[j], dt);
            let mut a = a0 + reach * (toward(j) - a0);
            // No harder toward its velocity than alone: an acceleration it could not shed in time.
            a = if change >= 0.0 {
                a.min(own.max(a0 - jmax[j] * dt))
            } else {
                a.max(own.min(a0 + jmax[j] * dt))
            };
            let v = v0 + a * dt;
            let together = (p0 + v * dt, v, a);
            if !rests_past(j, together) {
                next = together;
            }
        }
        let [lo, hi] = robot.bounds(j);
        let (p, v, a) = next;
        out.position[j] = p.clamp(lo, hi);
        out.velocity[j] = if p < lo || p > hi { 0.0 } else { v };
        out.acceleration[j] = a;
    }
    out
}

/// The acceleration with which one joint alone makes for a velocity `change` away: reaching it
/// without overshooting it, since easing an acceleration to zero at the jerk limit gains about
/// a²/2j + a dt/2 more, and within its acceleration limit.
fn alone(change: f32, amax: f32, jmax: f32, dt: f32) -> f32 {
    let settle = jmax * ((dt * dt / 4.0 + 2.0 * change.abs() / jmax).sqrt() - dt / 2.0);
    (change.signum() * settle.min(change.abs() / dt)).clamp(-amax, amax)
}

/// One joint's position, velocity and acceleration a period `dt` on from `from`, tracking the
/// velocity `wanted` within the acceleration and jerk limits `amax` and `jmax`. In line, as
/// [`full_speed`] says.
#[inline(always)]
fn joint_step(
    from: (f32, f32, f32),
    wanted: f32,
    amax: f32,
    jmax: f32,
    dt: f32,
) -> (f32, f32, f32) {
    let (p0, v0, a0) = from;
    let a = alone(wanted - v0, amax, jmax, dt).clamp(a0 - jmax * dt, a0 + jmax * dt);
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
            let [lo, hi] = robot.bounds(j);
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
    use crate::fixtures;
    use crate::robot::RobotOptions;
    use crate::world::World;

    /// The crate's Panda ([`fixtures::panda_options`]) with its 10 cm tool frame as the hand and
    /// the ready pose as its default configuration.
    fn panda_options() -> RobotOptions {
        let ready = [0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8].iter().enumerate();
        RobotOptions {
            ee_links: vec!["ee_link".into()],
            default_q: ready
                .map(|(k, &q)| (format!("panda_joint{}", k + 1), q))
                .collect(),
            ..fixtures::panda_options()
        }
    }

    fn panda() -> Robot {
        Robot::load(fixtures::PANDA, &panda_options()).unwrap()
    }

    /// The Panda with every joint locked where its default configuration has it, the fingers
    /// open, but `free`, and where that starts.
    fn panda_moving_only(free: &str) -> (Robot, Vec<f32>) {
        let mut options = panda_options();
        let ready = std::mem::take(&mut options.default_q);
        options.lock_joints.extend(ready);
        let start = options
            .lock_joints
            .remove(free)
            .expect("a joint of the Panda");
        let robot = Robot::load(fixtures::PANDA, &options).unwrap();
        (robot, vec![start])
    }

    /// Steps of hand 0 with `o` from `start`, at rest, toward `target` in an empty world, until
    /// one arrives, at most `count`.
    fn steps(
        robot: &Robot,
        start: &[f32],
        target: Pose,
        count: usize,
        o: &ServoSettings,
    ) -> Vec<ServoStep> {
        let device = Device::cpu(robot).unwrap();
        let worlds = device.upload(&[World::default()]).unwrap();
        let mut state = JointState {
            position: start.to_vec(),
            ..JointState::new(start.len())
        };
        let mut steps = vec![];
        for _ in 0..count {
            let step = servo_with(&device, &worlds, WorldId(0), &state, target, o).unwrap();
            state = step.state.clone();
            let arrived = step.status == ServoStatus::Arrived;
            steps.push(step);
            if arrived {
                break;
            }
        }
        steps
    }

    /// Without damping, the solve's task-space identity does not hold where the hand's Jacobian
    /// is singular: what the joints give the hand is measured from the Jacobian instead. A finger
    /// alone cannot move the hand toward a target ahead of it, nor the wrist's roll alone one above
    /// it.
    #[test]
    fn servo_without_damping_stalls_where_the_joints_cannot_move_the_hand() {
        let undamped = ServoSettings {
            damping: 0.0,
            ..ServoSettings::new(Hand(0), 0.01)
        };
        // A finger the fixture locks, the first by name.
        let finger = fixtures::panda_options().lock_joints.into_keys().min();
        let finger = finger.expect("the fixture locks the fingers");
        for (joint, toward) in [
            (finger.as_str(), Vec3::new(0.05, 0.0, 0.0)),
            ("panda_joint7", Vec3::new(0.0, 0.0, 0.1)),
        ] {
            let (robot, start) = panda_moving_only(joint);
            let hand = robot.ee_pose(&start, Hand(0));
            let target = Pose::new(hand.position + toward, hand.rotation);
            let steps = steps(&robot, &start, target, 200, &undamped);
            for (k, step) in steps.iter().enumerate() {
                assert_eq!(step.status, ServoStatus::Stalled, "{joint}, step {k}");
            }
        }
    }

    /// A fortieth of the gain: its last millimeters ask joint speeds under rest's, and every step
    /// until it arrives is normal.
    #[test]
    fn a_slow_approach_is_normal_until_it_arrives() {
        let robot = panda();
        let start = robot.default_q().to_vec();
        let hand = robot.ee_pose(&start, Hand(0));
        let slow = ServoSettings {
            gain: 0.1,
            ..ServoSettings::new(Hand(0), 0.01)
        };
        let target = Pose::new(hand.position + Vec3::new(0.03, 0.02, -0.02), hand.rotation);
        let steps = steps(&robot, &start, target, 6000, &slow);
        let (last, before) = steps.split_last().unwrap();
        assert_eq!(last.status, ServoStatus::Arrived, "it arrives");
        assert!(
            before.iter().all(|s| s.status == ServoStatus::Normal),
            "{:?}",
            before.iter().map(|s| &s.status).collect::<Vec<_>>()
        );
    }

    /// With a fifth of the damping, a servo toward a target out of reach stretches out and stalls
    /// there once, the hand never backing away: near the singular pose the solve's weakest
    /// direction is damped by what the joints can follow. Without that they arrive at full stretch
    /// too fast to stop, the solve turns over and the hand swings back 0.29 m.
    #[test]
    fn servo_with_little_damping_stalls_once_short_of_a_target_out_of_reach() {
        let robot = panda();
        let start = robot.default_q().to_vec();
        let hand = robot.ee_pose(&start, Hand(0));
        let target = Pose::new(hand.position + Vec3::new(1.5, 0.0, 0.0), hand.rotation);
        let o = ServoSettings {
            damping: 0.01,
            ..ServoSettings::new(Hand(0), 0.01)
        };
        let steps = steps(&robot, &start, target, 2500, &o);
        let stalled = steps
            .iter()
            .position(|s| s.status == ServoStatus::Stalled)
            .expect("it stalls");
        assert!(
            steps[..stalled]
                .iter()
                .all(|s| s.status == ServoStatus::Normal)
                && steps[stalled..]
                    .iter()
                    .all(|s| s.status == ServoStatus::Stalled),
            "normal, then stalled from step {stalled} on"
        );
        // The hand never backs away from the target: by no more than the default damping's run is
        // held to at its end.
        let mut least = f32::INFINITY;
        for (k, step) in steps.iter().enumerate() {
            least = least.min(step.error);
            assert!(
                step.error - least < 1e-4,
                "step {k}: {} m away, having come {least} m near",
                step.error
            );
        }
        assert!(least > 0.5, "the target is out of reach: {least} m");
    }
}
