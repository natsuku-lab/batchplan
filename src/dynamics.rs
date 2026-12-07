//! Rigid-body dynamics for joint torque limits: the robot's moving links as rigid bodies, each
//! with the mass of the fixed links it carries, and the recursive Newton-Euler algorithm over
//! them.
//!
//! Timing needs the torque along a path `q(s)` as `τ = A s̈ + B ṡ² + G`, the form TOPP-RA solves
//! (as toppra and Drake write it): with `q̇ = q′ ṡ` and `q̈ = q′ s̈ + q″ ṡ²`,
//! `A = M(q) q′`, `B = M(q) q″ + C(q, q′) q′` and `G = g(q)`. One kinematics pass and one sweep
//! over the bodies give all three ([`Dynamics::coefficients`]): `A` is the inverse dynamics at no
//! velocity and acceleration `q′`, `B` at velocity `q′` and acceleration `q″`, both without
//! gravity, and `G` gravity's alone. Everything is in the robot's frame, from the link frames
//! [`Robot::fk_into`] computes, so no joint transform is applied twice.
//!
//! A joint that follows another by a curve `z = c(q_d)` (a mimic, or a closed loop's passive
//! joint) moves at `ż = c′ q̇_d` and `z̈ = c′ q̈_d + c″ q̇_d²`, and its torque counts toward its
//! driver's as `c′ τ_z`: the generalized force of the cut tree by virtual work. Armature adds
//! `armature z̈` to its joint's torque.

use anyhow::{Result, bail};
use glam::{Mat3, Vec3};

use crate::description::{Curve, LinkMass, RobotDescription};
use crate::error::{self, ensure_input, input};
use crate::robot::{Fk, Robot, RobotOptions, Transform};
use crate::world::Obstacle;

/// How [`Robot::load`] keeps joint torques within their limits ([`RobotOptions::torque`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorqueOptions {
    /// Gravity's acceleration in the robot's frame, m/s²: (0, 0, -9.81) for a robot standing
    /// upright. A robot mounted on a wall or tilted has gravity along another direction.
    pub gravity: Vec3,
}

impl Default for TorqueOptions {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, 0.0, -9.81),
        }
    }
}

/// A rigid body's mass and how it is spread, in a frame: its mass (kg), its centre of mass, and
/// its inertia tensor about the centre of mass in the frame's axes (kg m²).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inertial {
    /// Kilograms.
    pub mass: f32,
    /// Meters, in the frame.
    pub centre_of_mass: Vec3,
    /// About the centre of mass, in the frame's axes, kg m²: symmetric.
    pub inertia: Mat3,
}

impl Inertial {
    /// A body of nothing: no mass, no inertia.
    pub const MASSLESS: Inertial = Inertial {
        mass: 0.0,
        centre_of_mass: Vec3::ZERO,
        inertia: Mat3::ZERO,
    };

    /// A solid of `mass` kg filling `shape` evenly, in the frame `shape` is given in: its centre
    /// of mass at the shape's centre and its inertia the shape's, turned with it. For a held
    /// object whose mass is known and whose density may be taken as even. A distance grid has no
    /// solid to fill: an `Error::Input`, as is a mass that is negative or not finite.
    pub fn solid(mass: f32, shape: &Obstacle) -> error::Result<Inertial> {
        ensure_input!(
            mass.is_finite() && mass >= 0.0,
            "a mass must be finite and at least 0 kg, got {mass}"
        );
        let diagonal = match *shape {
            Obstacle::Cuboid {
                half_extents: h, ..
            } => {
                Vec3::new(
                    h.y * h.y + h.z * h.z,
                    h.x * h.x + h.z * h.z,
                    h.x * h.x + h.y * h.y,
                ) * (mass / 3.0)
            }
            Obstacle::Sphere { radius, .. } => Vec3::splat(0.4 * mass * radius * radius),
            Obstacle::Cylinder {
                radius,
                half_height: h,
                ..
            } => {
                let across = mass * (3.0 * radius * radius + 4.0 * h * h) / 12.0;
                Vec3::new(across, across, 0.5 * mass * radius * radius)
            }
            Obstacle::Capsule {
                radius: r,
                half_length: h,
                ..
            } => {
                // The cylinder and the two hemispheres share the mass by volume; each hemisphere's
                // centre of mass lies 3r/8 past its flat face.
                let (cylinder, ball) = (2.0 * h * r * r, 4.0 / 3.0 * r * r * r);
                let (mc, ms) = (
                    mass * cylinder / (cylinder + ball),
                    mass * ball / (cylinder + ball),
                );
                let across = mc * (3.0 * r * r + 4.0 * h * h) / 12.0
                    + ms * (0.4 * r * r + h * h + 0.75 * h * r);
                Vec3::new(across, across, mc * 0.5 * r * r + ms * 0.4 * r * r)
            }
            Obstacle::Sdf { .. } => {
                return Err(input!(
                    "a distance grid has no solid to spread a mass through"
                ));
            }
        };
        let pose = shape.pose();
        // Worlds take a rotation within rounding of unit length, and normalise it.
        let turn = Mat3::from_quat(pose.rotation.normalize());
        Ok(Inertial {
            mass,
            centre_of_mass: pose.position,
            inertia: turn * Mat3::from_diagonal(diagonal) * turn.transpose(),
        })
    }

    /// The same body in a frame where the one it is given in is `frame`.
    pub(crate) fn moved(&self, frame: &Transform) -> Inertial {
        Inertial {
            mass: self.mass,
            centre_of_mass: frame.rot * self.centre_of_mass + frame.trans,
            inertia: frame.rot * self.inertia * frame.rot.transpose(),
        }
    }

    /// The two bodies, given in one frame, as one.
    pub(crate) fn with(&self, other: &Inertial) -> Inertial {
        let mass = self.mass + other.mass;
        if mass <= 0.0 {
            return Inertial {
                inertia: self.inertia + other.inertia,
                ..Inertial::MASSLESS
            };
        }
        let centre = (self.centre_of_mass * self.mass + other.centre_of_mass * other.mass) / mass;
        let shifted =
            |body: &Inertial| body.inertia + shift(body.mass, body.centre_of_mass - centre);
        Inertial {
            mass,
            centre_of_mass: centre,
            inertia: shifted(self) + shifted(other),
        }
    }

    /// `None` where it is a body, else what is wrong with it.
    pub(crate) fn fault(&self) -> Option<String> {
        let finite = self.mass.is_finite()
            && self.centre_of_mass.is_finite()
            && self.inertia.to_cols_array().iter().all(|v| v.is_finite());
        let i = self.inertia;
        let largest = i.to_cols_array().iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let symmetric = (i - i.transpose())
            .to_cols_array()
            .iter()
            .all(|v| v.abs() <= 1e-5 * largest);
        let diagonal = [i.x_axis.x, i.y_axis.y, i.z_axis.z];
        if !finite {
            Some(format!(
                "a mass of {} kg, a centre of mass at {} and an inertia {i} that are not all \
                 finite",
                self.mass, self.centre_of_mass
            ))
        } else if self.mass < 0.0 || diagonal.iter().any(|&d| d < 0.0) {
            Some(format!(
                "a mass of {} kg and an inertia {i}: neither may be negative",
                self.mass
            ))
        } else if !symmetric {
            Some(format!("an inertia {i} that is not symmetric"))
        } else {
            None
        }
    }
}

/// The inertia a point mass `mass` at `offset` adds about the origin: the parallel-axis term.
fn shift(mass: f32, offset: Vec3) -> Mat3 {
    let outer = Mat3::from_cols(offset * offset.x, offset * offset.y, offset * offset.z);
    (Mat3::from_diagonal(Vec3::splat(offset.dot(offset))) - outer) * mass
}

/// What a robot knows of its masses and torque limits, beside its kinematics.
#[derive(Clone, Debug, Default)]
pub(crate) struct Model {
    /// Per link: its mass as its description gives it.
    pub(crate) links: Vec<LinkMass>,
    /// Per link: its joint's armature (kg m², or kg for a prismatic joint).
    pub(crate) armature: Vec<f32>,
    /// Per joint (as the robot numbers them): the least and the greatest torque (or force) its
    /// motor gives; infinite where there is no limit.
    pub(crate) torque: Vec<[f32; 2]>,
    /// Gravity, where the robot keeps its torque limits ([`RobotOptions::torque`]).
    pub(crate) gravity: Option<Vec3>,
}

impl Model {
    /// The model of `robot`, built from `desc` with options `o`. With torque limits asked for,
    /// an error where the description leaves a moving link's mass unknown, gives no mass at all,
    /// or no joint a torque limit.
    pub(crate) fn new(desc: &RobotDescription, robot: &Robot, o: &RobotOptions) -> Result<Model> {
        let links = robot
            .links
            .iter()
            .map(|link| {
                let desc = desc.links.iter().find(|l| l.name == link.name);
                desc.map_or(LinkMass::Massless, |l| l.mass.clone())
            })
            .collect();
        let armature = robot
            .links
            .iter()
            .map(|link| {
                let joint = desc.joints.iter().find(|j| j.child == link.name);
                joint
                    .filter(|_| link.joint.actuation().is_some())
                    .map_or(0.0, |j| j.armature)
            })
            .collect();
        let mut torque = vec![];
        for name in robot.joint_names() {
            let given = o.joint_limits.get(name).and_then(|l| l.torque);
            if let Some(t) = given
                && !(t.is_finite() && t > 0.0)
            {
                bail!("joint_limits gives '{name}' a torque limit of {t}");
            }
            let own = desc.joints.iter().find(|j| &j.name == name);
            torque.push(match given {
                Some(t) => [-t, t],
                None => own.map_or([f32::NEG_INFINITY, f32::INFINITY], |j| j.torque),
            });
        }
        let mut model = Model {
            links,
            armature,
            torque,
            gravity: None,
        };
        let Some(options) = o.torque else {
            return Ok(model);
        };
        if !options.gravity.is_finite() {
            bail!("gravity must be finite, got {}", options.gravity);
        }
        for mass in &mut model.links {
            *mass = mass.resolved();
        }
        let carried = carried_by_joints(robot);
        let unknown: Vec<String> = (robot.links.iter().zip(&model.links).zip(&carried))
            .filter_map(|((link, mass), carried)| match mass {
                LinkMass::Unknown(why) if *carried => Some(format!("'{}' ({why})", link.name)),
                LinkMass::Given(_)
                | LinkMass::Massless
                | LinkMass::Unknown(_)
                | LinkMass::Solids { .. } => None,
            })
            .collect();
        if !unknown.is_empty() {
            bail!(
                "torque limits need every moving link's mass, and the description leaves these \
                 unknown: {}",
                unknown.join(", ")
            );
        }
        let mass: f32 = (model.links.iter().zip(&carried))
            .filter(|(_, carried)| **carried)
            .map(|(mass, _)| match mass {
                LinkMass::Given(inertial) => inertial.mass,
                LinkMass::Massless | LinkMass::Unknown(_) | LinkMass::Solids { .. } => 0.0,
            })
            .sum();
        if mass <= 0.0 {
            bail!(
                "torque limits need the links' masses, and the description gives its moving links \
                 none"
            );
        }
        if model
            .torque
            .iter()
            .all(|t| t.iter().all(|v| v.is_infinite()))
        {
            bail!(
                "torque limits are asked for, and no joint has one: the description gives none; \
                 give them in RobotOptions::joint_limits"
            );
        }
        model.gravity = Some(options.gravity);
        Ok(model)
    }
}

/// Per link of `robot`, whether a moving joint carries it.
fn carried_by_joints(robot: &Robot) -> Vec<bool> {
    let mut carried = vec![false; robot.links.len()];
    for (i, link) in robot.links.iter().enumerate() {
        carried[i] = link.joint.actuation().is_some() || link.parent.is_some_and(|p| carried[p]);
    }
    carried
}

/// An object a hand holds as mass: the link it is fixed to and its mass in that link's frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Carried {
    pub(crate) link: usize,
    pub(crate) inertial: Inertial,
}

/// A moving link as a rigid body, with the fixed links it carries.
#[derive(Clone, Debug)]
struct Body {
    link: usize,
    /// The body that carries it; `None` where a fixed chain holds it to the base.
    parent: Option<usize>,
    dof: usize,
    curve: Curve,
    prismatic: bool,
    armature: f32,
    /// In the link's frame.
    inertial: Inertial,
}

/// The robot as rigid bodies, for its torques. Built per call: a locked joint's new value or an
/// attached object changes what each body carries.
#[derive(Clone, Debug)]
pub(crate) struct Dynamics {
    bodies: Vec<Body>,
    gravity: Vec3,
    dof: usize,
}

/// One body's motion and the wrenches its subtree exerts, in the three sweeps: `A`'s, `B`'s and
/// gravity's.
#[derive(Clone, Copy, Default)]
struct State {
    origin: Vec3,
    /// Angular velocity (`B`'s sweep alone moves).
    spin: Vec3,
    /// Angular accelerations and the accelerations of the origin, `A`'s and `B`'s.
    turning: [Vec3; 2],
    speeding: [Vec3; 2],
    /// Force and moment about the origin, per sweep.
    force: [Vec3; 3],
    moment: [Vec3; 3],
    /// The joint's motion per unit of its driver, and its accelerations in `A`'s and `B`'s sweep.
    slope: f32,
    accelerations: [f32; 2],
}

/// What [`Dynamics::coefficients`] reuses from one configuration to the next.
pub(crate) struct Workspace {
    fk: Fk,
    states: Vec<State>,
}

/// One body's motion and subtree wrench in a single-sweep inverse dynamics pass
/// ([`Dynamics::inverse`]).
#[derive(Clone, Copy, Default)]
struct InverseState {
    origin: Vec3,
    spin: Vec3,
    turning: Vec3,
    speeding: Vec3,
    force: Vec3,
    moment: Vec3,
    slope: f32,
    acceleration: f32,
}

/// What [`Dynamics::inverse`] reuses across calls on the same thread without allocating.
#[derive(Default)]
pub(crate) struct InverseWorkspace {
    fk: Fk,
    states: Vec<InverseState>,
}

impl InverseWorkspace {
    fn ensure(&mut self, links: usize, bodies: usize) {
        self.fk.ensure(links);
        if self.states.len() < bodies {
            self.states.resize(bodies, InverseState::default());
        }
    }
}

impl Dynamics {
    /// `robot`'s bodies, carrying `carried` too; `None` where the robot keeps no torque limits.
    pub(crate) fn new(robot: &Robot, carried: Option<&Carried>) -> Option<Dynamics> {
        let model = &robot.dynamics;
        let gravity = model.gravity?;
        // Per link, the body it is part of and its frame in that body's.
        let mut owner: Vec<Option<usize>> = Vec::with_capacity(robot.links.len());
        let mut frame: Vec<Transform> = Vec::with_capacity(robot.links.len());
        let mut bodies: Vec<Body> = vec![];
        for (i, link) in robot.links.iter().enumerate() {
            let above = link.parent.and_then(|p| owner[p]);
            match link.joint.actuation() {
                Some((dof, curve)) => {
                    bodies.push(Body {
                        link: i,
                        parent: above,
                        dof,
                        curve,
                        prismatic: matches!(link.joint, crate::robot::JointKind::Prismatic { .. }),
                        armature: model.armature.get(i).copied().unwrap_or(0.0),
                        inertial: Inertial::MASSLESS,
                    });
                    owner.push(Some(bodies.len() - 1));
                    frame.push(Transform::IDENTITY);
                }
                None => {
                    owner.push(above);
                    let at = link
                        .parent
                        .map_or(Transform::IDENTITY, |p| frame[p].mul(&link.origin));
                    frame.push(at);
                }
            }
            if let (Some(b), Some(LinkMass::Given(mass))) = (owner[i], model.links.get(i)) {
                bodies[b].inertial = bodies[b].inertial.with(&mass.moved(&frame[i]));
            }
        }
        if let Some(c) = carried
            && let Some(b) = owner.get(c.link).copied().flatten()
        {
            bodies[b].inertial = bodies[b].inertial.with(&c.inertial.moved(&frame[c.link]));
        }
        Some(Dynamics {
            bodies,
            gravity,
            dof: robot.dof(),
        })
    }

    pub(crate) fn workspace(&self, robot: &Robot) -> Workspace {
        Workspace {
            fk: Fk::new(robot.links.len()),
            states: vec![State::default(); self.bodies.len()],
        }
    }

    /// `A`, `B` and `G` (see the module's notes) at configuration `q` of a path whose first and
    /// second derivatives there are `first` and `second`, written to `out` in that order
    /// (`[3, dof]`).
    pub(crate) fn coefficients(
        &self,
        robot: &Robot,
        q: &[f32],
        first: &[f32],
        second: &[f32],
        ws: &mut Workspace,
        out: &mut [f32],
    ) {
        let n = self.dof;
        robot.fk_into(q, &mut ws.fk);
        let fk = &ws.fk;
        let states = &mut ws.states[..];
        // Base to tip: each body's motion, then the wrench its own mass needs.
        for (b, body) in self.bodies.iter().enumerate() {
            let i = body.link;
            let (rot, origin, axis) = (fk.rot[i], fk.pos[i], fk.axis[i]);
            let slope = fk.rate(i, &body.curve);
            let (d1, d2) = (first[body.dof], second[body.dof]);
            let rate = slope * d1;
            let accelerations = [
                slope * d1,
                slope * d2 + body.curve.second(q[body.dof]) * d1 * d1,
            ];
            let parent = match body.parent {
                Some(p) => states[p],
                None => State {
                    origin,
                    ..State::default()
                },
            };
            let r = origin - parent.origin;
            let w = parent.spin;
            let (spin, turning, speeding) = if body.prismatic {
                (
                    w,
                    parent.turning,
                    [
                        parent.speeding[0] + parent.turning[0].cross(r) + axis * accelerations[0],
                        parent.speeding[1]
                            + parent.turning[1].cross(r)
                            + w.cross(w.cross(r))
                            + 2.0 * w.cross(axis * rate)
                            + axis * accelerations[1],
                    ],
                )
            } else {
                (
                    w + axis * rate,
                    [
                        parent.turning[0] + axis * accelerations[0],
                        parent.turning[1] + axis * accelerations[1] + w.cross(axis * rate),
                    ],
                    [
                        parent.speeding[0] + parent.turning[0].cross(r),
                        parent.speeding[1] + parent.turning[1].cross(r) + w.cross(w.cross(r)),
                    ],
                )
            };
            let m = body.inertial.mass;
            let c = rot * body.inertial.centre_of_mass;
            let inertia = rot * body.inertial.inertia * rot.transpose();
            let force = [
                m * (speeding[0] + turning[0].cross(c)),
                m * (speeding[1] + turning[1].cross(c) + spin.cross(spin.cross(c))),
                -m * self.gravity,
            ];
            let moment = [
                inertia * turning[0] + c.cross(force[0]),
                inertia * turning[1] + spin.cross(inertia * spin) + c.cross(force[1]),
                c.cross(force[2]),
            ];
            states[b] = State {
                origin,
                spin,
                turning,
                speeding,
                force,
                moment,
                slope,
                accelerations,
            };
        }
        // Tip to base: each joint's torque from its subtree's wrench, passed on to its parent.
        out[..3 * n].fill(0.0);
        for (b, body) in self.bodies.iter().enumerate().rev() {
            let s = states[b];
            let axis = fk.axis[body.link];
            for k in 0..3 {
                let mut torque = if body.prismatic {
                    axis.dot(s.force[k])
                } else {
                    axis.dot(s.moment[k])
                };
                if k < 2 {
                    torque += body.armature * s.accelerations[k];
                }
                out[k * n + body.dof] += s.slope * torque;
            }
            if let Some(p) = body.parent {
                let arm = s.origin - states[p].origin;
                for k in 0..3 {
                    states[p].force[k] += s.force[k];
                    states[p].moment[k] += s.moment[k] + arm.cross(s.force[k]);
                }
            }
        }
    }

    /// The torques that move the robot through `q` at velocities `velocity` and accelerations
    /// `acceleration` against gravity, into `out` (single-sweep Featherstone RNEA with base
    /// acceleration `-gravity`).
    pub(crate) fn inverse(
        &self,
        robot: &Robot,
        q: &[f32],
        velocity: &[f32],
        acceleration: &[f32],
        ws: &mut InverseWorkspace,
        out: &mut [f32],
    ) {
        let n = self.dof;
        ws.ensure(robot.links.len(), self.bodies.len());
        robot.fk_into(q, &mut ws.fk);
        let fk = &ws.fk;
        let states = &mut ws.states[..self.bodies.len()];
        let base_accel = -self.gravity;
        // Base to tip: each body's motion (with `-gravity` folded into base acceleration) and
        // the wrench its own inertia requires.
        for (b, body) in self.bodies.iter().enumerate() {
            let i = body.link;
            let (rot, origin, axis) = (fk.rot[i], fk.pos[i], fk.axis[i]);
            let slope = fk.rate(i, &body.curve);
            let (d1, d2) = (velocity[body.dof], acceleration[body.dof]);
            let rate = slope * d1;
            let joint_accel = slope * d2 + body.curve.second(q[body.dof]) * d1 * d1;
            let (p_origin, w, p_turning, p_speeding) = match body.parent {
                Some(p) => {
                    let parent = states[p];
                    (parent.origin, parent.spin, parent.turning, parent.speeding)
                }
                None => (origin, Vec3::ZERO, Vec3::ZERO, base_accel),
            };
            let r = origin - p_origin;
            let (spin, turning, speeding) = if body.prismatic {
                (
                    w,
                    p_turning,
                    p_speeding
                        + p_turning.cross(r)
                        + w.cross(w.cross(r))
                        + 2.0 * w.cross(axis * rate)
                        + axis * joint_accel,
                )
            } else {
                (
                    w + axis * rate,
                    p_turning + axis * joint_accel + w.cross(axis * rate),
                    p_speeding + p_turning.cross(r) + w.cross(w.cross(r)),
                )
            };
            let m = body.inertial.mass;
            let c = rot * body.inertial.centre_of_mass;
            let inertia = rot * body.inertial.inertia * rot.transpose();
            let force = m * (speeding + turning.cross(c) + spin.cross(spin.cross(c)));
            let moment = inertia * turning + spin.cross(inertia * spin) + c.cross(force);
            states[b] = InverseState {
                origin,
                spin,
                turning,
                speeding,
                force,
                moment,
                slope,
                acceleration: joint_accel,
            };
        }
        // Tip to base: project each subtree wrench onto the joint axis and add motor armature.
        out[..n].fill(0.0);
        for (b, body) in self.bodies.iter().enumerate().rev() {
            let s = states[b];
            let axis = fk.axis[body.link];
            let mut torque = if body.prismatic {
                axis.dot(s.force)
            } else {
                axis.dot(s.moment)
            };
            torque += body.armature * s.acceleration;
            out[body.dof] += s.slope * torque;
            if let Some(p) = body.parent {
                let arm = s.origin - states[p].origin;
                states[p].force += s.force;
                states[p].moment += s.moment + arm.cross(s.force);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::rng::Rng;
    use crate::robot::{CollisionModel, RobotOptions};

    #[test]
    fn inverse_matches_three_sweep_coefficients_at_nonzero_motion() {
        let mut options = RobotOptions {
            ee_links: vec!["ee_link".into()],
            lock_joints: HashMap::from([
                ("panda_finger_joint1".into(), 0.04),
                ("panda_finger_joint2".into(), 0.04),
            ]),
            collision_model: Some(
                CollisionModel::load("assets/franka/panda_collision.json").unwrap(),
            ),
            torque: Some(TorqueOptions::default()),
            ..Default::default()
        };
        let robot = Robot::load("assets/franka/franka_panda.urdf", &options).unwrap();
        let dynamics = robot.cached_dynamics.as_deref().expect("torque enabled");
        let n = robot.dof();
        let mut coeff_ws = dynamics.workspace(&robot);
        let mut inv_ws = InverseWorkspace::default();
        let mut coeff = vec![0.0; 3 * n];
        let mut direct = vec![0.0; n];
        let mut rng = Rng::new(7);
        for _ in 0..32 {
            let q: Vec<f32> = (0..n)
                .map(|j| rng.range(robot.lower[j] * 0.8, robot.upper[j] * 0.8))
                .collect();
            let v: Vec<f32> = (0..n).map(|_| rng.range(-1.5, 1.5)).collect();
            let a: Vec<f32> = (0..n).map(|_| rng.range(-3.0, 3.0)).collect();
            dynamics.coefficients(&robot, &q, &v, &a, &mut coeff_ws, &mut coeff);
            dynamics.inverse(&robot, &q, &v, &a, &mut inv_ws, &mut direct);
            for j in 0..n {
                let reference = coeff[n + j] + coeff[2 * n + j];
                assert!(
                    (direct[j] - reference).abs() < 1e-4,
                    "joint {j}: single-sweep {} != three-sweep {reference}",
                    direct[j]
                );
            }
        }
        // Also verify with a prismatic locked joint freed on the Panda fingers (mass + prismatic).
        options.lock_joints.clear();
        let with_fingers = Robot::load("assets/franka/franka_panda.urdf", &options).unwrap();
        let dyn_f = with_fingers
            .cached_dynamics
            .as_deref()
            .expect("torque enabled");
        let nf = with_fingers.dof();
        let mut cws = dyn_f.workspace(&with_fingers);
        let mut cbuf = vec![0.0; 3 * nf];
        let mut dbuf = vec![0.0; nf];
        let q: Vec<f32> = (0..nf)
            .map(|j| rng.range(with_fingers.lower[j] * 0.5, with_fingers.upper[j] * 0.5))
            .collect();
        let v: Vec<f32> = (0..nf).map(|_| rng.range(-0.5, 0.5)).collect();
        let a: Vec<f32> = (0..nf).map(|_| rng.range(-1.0, 1.0)).collect();
        dyn_f.coefficients(&with_fingers, &q, &v, &a, &mut cws, &mut cbuf);
        dyn_f.inverse(&with_fingers, &q, &v, &a, &mut inv_ws, &mut dbuf);
        for j in 0..nf {
            let reference = cbuf[nf + j] + cbuf[2 * nf + j];
            assert!(
                (dbuf[j] - reference).abs() < 1e-4,
                "prismatic+revolute joint {j}: {} != {reference}",
                dbuf[j]
            );
        }
    }
}
