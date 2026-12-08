//! Clearance certificates for intervals on the executed spline clock.

use crate::robot::{Fk, JointKind};
use crate::{Contact, Device, JointState, Robot, Trajectory, WorldId, Worlds, cpu, pairs};

#[derive(Debug)]
pub(super) enum Failure {
    Collision { time: f32, contacts: Vec<Contact> },
    Precision { time: f32, pair: Contact },
    Uncertified,
}

struct Lever {
    link: usize,
    joint: usize,
    slope: f64,
    rounding: f64,
    radius: Option<f64>,
}

/// Bounds for the sphere centers on each link, including the device's attached shapes.
pub(super) struct Sweep<'a> {
    robot: &'a Robot,
    scene: &'a cpu::CpuWorld,
    chains: Vec<Vec<Lever>>,
    grid_slopes: Vec<(f64, f64)>,
    pad: f64,
    // Indices into each chain's cumulative travel, below the pair's shared ancestor.
    relative: Vec<[usize; 2]>,
    prefix: Vec<Vec<f64>>,
    travel: Vec<f64>,
    state: JointState,
    fk: Fk,
    region: Option<&'a crate::constraint::Region>,
}

impl<'a> Sweep<'a> {
    fn new(
        device: &'a Device,
        worlds: &'a Worlds,
        world: WorldId,
        ranges: &[(f64, f64)],
        region: Option<&'a crate::constraint::Region>,
    ) -> Option<Self> {
        let robot = device.robot();
        let mut chains = Vec::new();
        let mut scale = 1.0_f64;
        for (i, &[first, count]) in robot.sphere_ranges.iter().enumerate() {
            let spheres = &robot.spheres[first as usize..(first + count) as usize];
            if spheres.is_empty() {
                chains.push(vec![]);
                continue;
            }
            let mut reach = spheres
                .iter()
                .map(|s| s.center.as_dvec3().length())
                .fold(0., f64::max);
            let mut chain = Vec::new();
            let mut at = Some(i);
            while let Some(k) = at {
                let link = &robot.links[k];
                if let Some((joint, curve)) = link.joint.actuation() {
                    let x = ranges[joint].0.abs().max(ranges[joint].1.abs());
                    let c = curve.0.map(f64::from);
                    let slope = ((4. * c[4].abs() * x + 3. * c[3].abs()) * x + 2. * c[2].abs()) * x
                        + c[1].abs();
                    let rounding = if curve == crate::description::Curve::IDENTITY {
                        0.
                    } else {
                        // Absolute Horner roundoff at both poses, including cancellation in a
                        // polynomial mimic joint.
                        let magnitude = c.iter().rev().fold(0., |y: f64, &k| y * x + k.abs());
                        16. * f64::from(f32::EPSILON) * magnitude
                    };
                    let radius = match link.joint {
                        JointKind::Prismatic { .. } => {
                            let ((a, b), _) = pairs::joint_values(robot, k, |j| ranges[j])?;
                            reach += a.abs().max(b.abs());
                            None
                        }
                        JointKind::Revolute { .. } => Some(reach),
                        JointKind::Fixed => unreachable!("actuated joint"),
                    };
                    chain.push(Lever {
                        link: k,
                        joint,
                        slope,
                        rounding,
                        radius,
                    });
                }
                reach += link.origin.trans.as_dvec3().length();
                at = link.parent;
            }
            scale = scale.max(reach);
            chains.push(chain);
        }
        // A user-supplied trilinear grid need not be a unit-Lipschitz distance field. Each
        // partial derivative is a convex blend of neighbouring sample differences. Outside
        // the box the field additionally measures the distance to its clamped point.
        let scene = device.contact_world(worlds, world);
        for (_, o) in worlds[world.0].iter() {
            scale = scale.max(o.pose.position.as_dvec3().length());
        }
        let grid_slopes = scene
            .grids
            .iter()
            .map(|g| {
                *g.sweep_slope.get_or_init(|| {
                    let grid = &g.grid;
                    let [nx, ny, _] = grid.dims.map(|v| v as usize);
                    let strides = [1, nx, nx * ny];
                    let mut max = [0.0_f64; 3];
                    let mut magnitude = 0_f64;
                    for (i, &v) in grid.values.iter().enumerate() {
                        let decode = |b| f64::from(half::f16::from_bits(b).to_f32());
                        magnitude = magnitude.max(decode(v).abs());
                        let coords = [i % nx, i / nx % ny, i / (nx * ny)];
                        for a in 0..3 {
                            if coords[a] + 1 < grid.dims[a] as usize {
                                max[a] = max[a].max(
                                    (decode(v) - decode(grid.values[i + strides[a]])).abs()
                                        / f64::from(grid.voxel),
                                );
                            }
                        }
                    }
                    (
                        1. + max[0].hypot(max[1]).hypot(max[2]),
                        32. * f64::from(f32::EPSILON) * magnitude,
                    )
                })
            })
            .collect();
        let relative = robot
            .self_link_pairs
            .iter()
            .map(|lp| {
                let a = &chains[lp.a as usize];
                let b = &chains[lp.b as usize];
                let common = a
                    .iter()
                    .rev()
                    .zip(b.iter().rev())
                    .take_while(|(x, y)| x.link == y.link)
                    .count();
                [a.len() - common, b.len() - common]
            })
            .collect();
        let prefix = chains.iter().map(|c| vec![0.; c.len() + 1]).collect();
        // Roundoff in the f32 FK and basis at both ends of a moving interval.
        let depth = robot.links.iter().map(|l| l.chain.len()).max().unwrap_or(0);
        let pad = 32. * f64::from(f32::EPSILON) * scale * (1. + depth as f64);
        Some(Self {
            robot,
            scene,
            chains,
            grid_slopes,
            pad,
            relative,
            prefix,
            travel: vec![0.; robot.dof()],
            state: JointState::new(robot.dof()),
            fk: Fk::new(robot.links.len()),
            region,
        })
    }

    fn interval(
        &mut self,
        curve: &Trajectory,
        lo: f32,
        hi: f32,
        depth: u32,
        pairs: Option<&[usize]>,
    ) -> Result<(), Failure> {
        let mid = lo.midpoint(hi);
        self.travel.fill(0.);
        curve.travel_bounds(lo, hi, &mut self.travel);
        let mut largest = 0_f64;
        for (prefix, chain) in self.prefix.iter_mut().zip(&self.chains) {
            let mut sum = 0.;
            for (value, lever) in prefix[1..].iter_mut().zip(chain) {
                let q = self.travel[lever.joint];
                let travel = if q == 0. {
                    0.
                } else {
                    q * lever.slope + lever.rounding
                };
                sum += lever
                    .radius
                    .map_or(travel, |r| pairs::revolute_displacement(r, travel));
                *value = sum;
            }
            largest = largest.max(sum);
        }
        let motion = |j: usize| *self.prefix[j].last().expect("zero prefix");
        let pad = self.pad;
        curve.position_into(mid, &mut self.state.position);
        self.robot.fk_into(&self.state.position, &mut self.fk);
        let fk = &self.fk;
        if self.region.is_some_and(|region| !region.contains(fk)) {
            return Err(Failure::Uncertified);
        }
        let check_pins =
            self.region.is_some() && (hi - lo > 0.005 || self.travel.iter().any(|&v| v > 0.02));
        let mut remaining = Vec::new();
        let mut near = cpu::nearby(
            self.robot,
            self.scene,
            fk,
            pairs,
            |pair| {
                let bound = match pair {
                    cpu::Pair::World { link, grid } => {
                        if motion(link) == 0. {
                            0.
                        } else {
                            let (slope, rounding) = grid.map_or((1., 0.), |j| self.grid_slopes[j]);
                            (motion(link) + pad) * slope + rounding
                        }
                    }
                    cpu::Pair::Links { index, a, b } => {
                        if motion(a) + motion(b) == 0. {
                            0.
                        } else {
                            let [i, j] = self.relative[index];
                            self.prefix[a][i] + self.prefix[b][j] + pad
                        }
                    }
                };
                if bound == 0. {
                    0.
                } else {
                    (bound as f32).next_up()
                }
            },
            |index| remaining.push(index),
        );
        if near.first().is_some_and(|c| c.distance() < 0.) {
            near.retain(|c| c.distance() < 0.);
            return Err(Failure::Collision {
                time: mid,
                contacts: near,
            });
        }
        if near.is_empty() && !check_pins {
            return Ok(());
        }
        if (largest <= pad && !check_pins) || mid == lo || mid == hi || depth == 32 {
            return Err(near
                .into_iter()
                .next()
                .map_or(Failure::Uncertified, |pair| Failure::Precision {
                    time: mid,
                    pair,
                }));
        }
        // A pair ruled out anywhere on the parent interval stays ruled out on both halves.
        self.interval(curve, lo, mid, depth + 1, Some(&remaining))?;
        self.interval(curve, mid, hi, depth + 1, Some(&remaining))
    }
}

pub(super) fn certify_region(
    d: &Device,
    w: &Worlds,
    id: WorldId,
    curve: &Trajectory,
    region: Option<&crate::constraint::Region>,
) -> Result<(), Failure> {
    Sweep::for_curve(d, w, id, curve, region)?.check(curve)
}

impl<'a> Sweep<'a> {
    pub(super) fn for_curve(
        d: &'a Device,
        w: &'a Worlds,
        id: WorldId,
        curve: &Trajectory,
        region: Option<&'a crate::constraint::Region>,
    ) -> Result<Self, Failure> {
        let mut ranges = vec![(f64::INFINITY, f64::NEG_INFINITY); curve.dof];
        curve.joint_ranges(&mut ranges);
        Self::new(d, w, id, &ranges, region).ok_or(Failure::Uncertified)
    }
    pub(super) fn check(&mut self, curve: &Trajectory) -> Result<(), Failure> {
        for (time, q) in [(0., curve.start()), (curve.duration(), curve.end())] {
            let fk = self.robot.fk(&q);
            if self.region.is_some_and(|r| !r.contains(&fk)) {
                return Err(Failure::Uncertified);
            }
            let contacts = cpu::contacts(self.robot, self.scene, &fk, 0.);
            if !contacts.is_empty() {
                return Err(Failure::Collision { time, contacts });
            }
        }
        let result = self.interval(curve, 0., curve.duration(), 0, None);
        if matches!(result, Err(Failure::Precision { .. })) {
            // A near-tangent interval can reach floating-point resolution. Once that happens no
            // other interval can certify the path. Look for a named contact on the remaining
            // clock, but never accept a path on these probes.
            let mut q = JointState::new(curve.dof);
            if let Err(Failure::Precision { time, .. }) = &result {
                // Search both sides of the unresolved time for a penetrating witness, from one
                // representable time step out to the ends of the command.
                let mut delta = time.next_up() - time;
                while delta.is_finite() && delta <= curve.duration() {
                    for at in [time - delta, time + delta] {
                        if !(0. ..=curve.duration()).contains(&at) {
                            continue;
                        }
                        curve.at(at, &mut q);
                        let contacts =
                            cpu::contacts(self.robot, self.scene, &self.robot.fk(&q.position), 0.);
                        if !contacts.is_empty() {
                            return Err(Failure::Collision { time: at, contacts });
                        }
                    }
                    delta *= 2.;
                }
            }
            for span in curve.clock_knots().windows(2) {
                for k in 0..4 {
                    let time = span[0] + (span[1] - span[0]) * (k as f32 * 0.25);
                    curve.at(time, &mut q);
                    let contacts =
                        cpu::contacts(self.robot, self.scene, &self.robot.fk(&q.position), 0.);
                    if !contacts.is_empty() {
                        return Err(Failure::Collision { time, contacts });
                    }
                }
            }
        }
        result
    }
}
