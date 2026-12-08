//! Clearance certificates for intervals on the executed spline clock.

use crate::robot::JointKind;
use crate::{
    Contact, Device, JointState, Robot, RobotPart, Shape, Trajectory, WorldId, WorldPart, Worlds,
    cpu, held, pairs,
};

#[derive(Debug)]
pub(super) enum Failure {
    Collision { time: f32, contacts: Vec<Contact> },
    Uncertified,
}

struct Lever {
    joint: usize,
    slope: f64,
    radius: Option<f64>,
}

/// Bounds for the sphere centers on each link, including the device's attached shapes.
struct Sweep<'a> {
    robot: &'a Robot,
    scene: &'a cpu::CpuWorld,
    chains: Vec<Vec<Lever>>,
    parts: Vec<RobotPart>,
    grid_slope: f64,
    scale: f64,
}

impl<'a> Sweep<'a> {
    fn new(
        device: &'a Device,
        worlds: &'a Worlds,
        world: WorldId,
        ranges: &[(f64, f64)],
    ) -> Option<Self> {
        let robot = device.robot();
        let mut chains = Vec::new();
        let mut scale = 1.0_f64;
        for (i, &[first, count]) in robot.sphere_ranges.iter().enumerate() {
            let spheres = &robot.spheres[first as usize..(first + count) as usize];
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
                        joint,
                        slope,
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
        let mut grid_slope = 1.0_f64;
        for (_, o) in worlds[world.0].iter() {
            scale = scale.max(o.pose.position.as_dvec3().length());
            if let Shape::Sdf { grid } = &o.shape {
                let [nx, ny, _] = grid.dims.map(|v| v as usize);
                let strides = [1, nx, nx * ny];
                let mut max = [0.0_f64; 3];
                for (i, &v) in grid.values.iter().enumerate() {
                    let coords = [i % nx, i / nx % ny, i / (nx * ny)];
                    for a in 0..3 {
                        if coords[a] + 1 < grid.dims[a] as usize {
                            let decode = |b| f64::from(half::f16::from_bits(b).to_f32());
                            max[a] = max[a].max(
                                (decode(v) - decode(grid.values[i + strides[a]])).abs()
                                    / f64::from(grid.voxel),
                            );
                        }
                    }
                }
                grid_slope = grid_slope.max(1. + max[0].hypot(max[1]).hypot(max[2]));
            }
        }
        Some(Self {
            robot,
            scene: device.contact_world(worlds, world),
            chains,
            parts: robot.links.iter().map(|l| held::part(&l.name)).collect(),
            grid_slope,
            scale,
        })
    }

    fn interval(&self, curve: &Trajectory, lo: f32, hi: f32, depth: u32) -> Result<(), Failure> {
        let mid = lo.midpoint(hi);
        let mut travel = vec![0.; self.robot.dof()];
        curve.travel_bounds(lo, hi, &mut travel);
        let motion: Vec<f64> = self
            .chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|l| {
                        let angle = travel[l.joint] * l.slope;
                        l.radius
                            .map_or(angle, |r| pairs::revolute_displacement(r, angle))
                    })
                    .sum()
            })
            .collect();
        let largest = motion.iter().copied().fold(0., f64::max);
        let mut q = JointState::new(self.robot.dof());
        curve.at(mid, &mut q);
        // Leave room for the evaluated f32 FK and basis at both ends of a moving interval.
        let pad = 32.
            * f64::from(f32::EPSILON)
            * self.scale
            * (1.
                + self
                    .robot
                    .links
                    .iter()
                    .map(|l| l.chain.len())
                    .max()
                    .unwrap_or(0) as f64);
        let margin = |bound: f64| if bound == 0. { 0. } else { bound + pad };
        let cutoff = margin(largest * 2.0_f64.max(self.grid_slope)) as f32;
        let fk = self.robot.fk(&q.position);
        let mut near = cpu::contacts(self.robot, self.scene, &fk, cutoff.next_up());
        if near.first().is_some_and(|c| c.distance() < 0.) {
            near.retain(|c| c.distance() < 0.);
            return Err(Failure::Collision {
                time: mid,
                contacts: near,
            });
        }
        let bound = |part: &RobotPart| {
            self.parts
                .iter()
                .zip(&motion)
                .filter(|(p, _)| *p == part)
                .map(|(_, v)| *v)
                .fold(0., f64::max)
        };
        let clear = near.iter().all(|c| {
            let movement = match c {
                Contact::World {
                    part,
                    against: WorldPart::Obstacle(_),
                    ..
                } => bound(part) * self.grid_slope,
                Contact::World { .. } => return false,
                Contact::SelfCollision { parts: [a, b], .. } => bound(a) + bound(b),
            };
            f64::from(c.distance()) >= margin(movement)
        });
        if clear {
            return Ok(());
        }
        if largest <= pad || mid == lo || mid == hi || depth == 32 {
            return Err(Failure::Uncertified);
        }
        let left = self.interval(curve, lo, mid, depth + 1);
        if matches!(left, Err(Failure::Collision { .. })) {
            return left;
        }
        self.interval(curve, mid, hi, depth + 1)?;
        left
    }
}

pub(super) fn certify(
    d: &Device,
    w: &Worlds,
    id: WorldId,
    curve: &Trajectory,
) -> Result<(), Failure> {
    let mut ranges = vec![(f64::INFINITY, f64::NEG_INFINITY); curve.dof];
    curve.joint_ranges(&mut ranges);
    let sweep = Sweep::new(d, w, id, &ranges).ok_or(Failure::Uncertified)?;
    for (time, q) in [(0., curve.start()), (curve.duration(), curve.end())] {
        let contacts = cpu::contacts(d.robot(), sweep.scene, &d.robot().fk(&q), 0.);
        if !contacts.is_empty() {
            return Err(Failure::Collision { time, contacts });
        }
    }
    sweep.interval(curve, 0., curve.duration(), 0)
}
