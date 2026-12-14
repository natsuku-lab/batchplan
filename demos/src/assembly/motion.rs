//! Sample timed paths in physical time, including the two finger slides and the nozzle slide.
//! The controlled joints are either the four arm joints or every joint on the tool plate.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use batchplan::glam::{Quat, Vec3};
use batchplan::{
    Contact, Device, Hand, HandSpeed, IkOptions, IkProblem, ObstacleId, PlanOptions, PlanProblem,
    Pose, Robot, RobotPart, TaskFailure, TaskStep, Timing, ToolPath, ToolPathOptions, Touch,
    Trajectory, World, WorldId, WorldPart, Worlds,
};

use super::arm::{self, Arm, OPEN, PARKED};
use super::cell::Cell;

#[derive(Clone)]
pub(super) struct Sample {
    pub time: f32,
    pub q: Vec<f32>,
    pub poses: Vec<Pose>,
    pub marks: Vec<f32>,
}

pub(super) struct Cycle {
    pub cell: Cell,
    pub frames: Vec<Sample>,
    pub stop: Option<TaskFailure>,
    shoulder_contact: Option<Contact>,
    pub part: usize,
    /// The held object's frame in the tool, measured at the end of the approach.
    pub load: Option<Pose>,
}

impl Cycle {
    pub fn new(arm: &Arm, cell: Cell) -> Self {
        let mut q = arm.device.robot().default_q().to_vec();
        if arm.full.robot().dof() > q.len() {
            q.extend([OPEN, OPEN, PARKED]);
        }
        let start = Sample {
            time: 0.0,
            q,
            poses: cell.starts.clone(),
            marks: vec![0.0; cell.parts.len()],
        };
        Self {
            cell,
            frames: vec![start],
            stop: None,
            shoulder_contact: None,
            part: 0,
            load: None,
        }
    }

    pub fn current(&self) -> &Sample {
        self.frames
            .last()
            .expect("each cycle has an initial sample")
    }

    pub fn joints(&self) -> &[f32] {
        &self.current().q[..4]
    }

    pub fn world(&self) -> World {
        self.cell.world(&self.current().poses)
    }

    fn dwell(&mut self, duration: f32) {
        let mut end = self.current().clone();
        end.time += duration;
        self.frames.push(end);
    }

    pub fn append(&mut self, robot: &Robot, path: &Trajectory) -> Result<()> {
        path.check(robot, None)?;
        let start = self.current();
        let time = start.time;
        let matches = path
            .start()
            .iter()
            .zip(&start.q)
            .all(|(a, b)| (a - b).abs() <= 1e-6);
        ensure!(
            matches,
            "discontinuous start at {time} s in {}",
            self.cell.label
        );
        let samples = path.sample(30.0)?;
        let positions = samples
            .positions
            .chunks_exact(robot.dof())
            .enumerate()
            .skip(1);
        for (i, q) in positions {
            let mut sample = self.current().clone();
            sample.q[..q.len()].copy_from_slice(q);
            sample.time = time + (i as f32 * samples.dt).min(samples.duration);
            if let Some(offset) = self.load {
                sample.poses[self.part] = robot.ee_pose(q, Hand(0)).mul_pose(offset);
            }
            self.frames.push(sample);
        }
        Ok(())
    }

    fn route(&mut self, dev: &Device, worlds: &Worlds, problem: PlanProblem) -> Result<()> {
        let robot = dev.robot();
        let batch = batchplan::plan(dev, worlds, &[problem], &PlanOptions::default())?;
        let plan = batch
            .at(0)
            .map_err(|why| anyhow::anyhow!("{} in {}", why, self.cell.label))?;
        if let Some(path) = plan.trajectory {
            self.append(robot, path)
        } else {
            self.append(
                robot,
                &Trajectory::time(robot, plan.path, &Timing::default())?,
            )
        }
    }

    pub fn home(&mut self, arm: &Arm) -> Result<()> {
        let dev = &arm.device;
        let dest = dev.robot().default_q();
        let worlds = dev.upload(&[self.world()])?;
        self.route(dev, &worlds, PlanProblem::new(self.joints(), dest))
    }

    fn actuate(&mut self, arm: &Arm, world: &World, values: &HashMap<String, f32>) -> Result<()> {
        let mut target = self.current().q.clone();
        let mut hold = vec![];
        for (i, name) in arm.full.robot().joint_names().iter().enumerate() {
            if let Some(value) = values.get(name) {
                target[i] = *value;
            } else {
                hold.push(i);
            }
        }
        let mut problem = PlanProblem::new(self.current().q.as_slice(), target);
        problem.hold = hold;
        let worlds = arm.full.upload(std::slice::from_ref(world))?;
        self.route(&arm.full, &worlds, problem)
    }

    pub fn grip(&mut self, arm: &Arm, mut world: World, id: ObstacleId, gap: f32) -> Result<()> {
        if arm.full.robot().dof() == 4 {
            self.dwell(if gap == OPEN { 0.12 } else { 0.15 });
            return Ok(());
        }
        // Only the two fingers may touch the housing. Keep rim, pins and guides checked.
        world[id].touch.push(Touch::new(["front_jaw", "back_jaw"]));
        self.actuate(arm, &world, &arm::fingers(gap))
    }

    /// A fixed obstacle has the same id in every step, including the withdrawal world.
    pub fn interference(&self) -> Option<(&str, ObstacleId)> {
        let candidate = self.stop.as_ref()?.candidates.first()?;
        let mut contacts = self.shoulder_contact.iter().chain(candidate.contacts());
        contacts.find_map(|contact| {
            if let Contact::World {
                part: RobotPart::Link(name),
                against: WorldPart::Obstacle(id),
                ..
            } = contact
                && self.cell.fixed.get(*id).is_some()
            {
                return Some((name.as_str(), *id));
            }
            None
        })
    }

    /// The limited shoulder cannot wrap and the elbow has just one branch. Every angle
    /// from here to the pickup must occur. No downstream joint can move the upper link.
    fn check_shoulder(&mut self, dev: &Device, goal: f32, still: &mut Sample) -> Result<()> {
        let worlds = [WorldId(0); 101];
        let mut samples = self.joints().repeat(worlds.len());
        for (i, q) in samples.chunks_exact_mut(dev.robot().dof()).enumerate() {
            q[0] += (goal - q[0]) * i as f32 / (worlds.len() - 1) as f32;
        }
        let fixed = dev.upload(std::slice::from_ref(&self.cell.fixed))?;
        let contacts = dev.contacts(&fixed, &worlds, &samples, 0.0, &[])?;
        let mut deepest = 0.0;
        let poses = samples.chunks_exact(dev.robot().dof()).zip(contacts);
        for (q, hits) in poses {
            for hit in hits {
                if let Contact::World {
                    part: RobotPart::Link(link),
                    against: WorldPart::Obstacle(id),
                    ..
                } = &hit
                    && link == "upper"
                    && self.cell.fixed[*id].name.as_deref() == Some("divider")
                    && hit.distance() < deepest
                {
                    deepest = hit.distance();
                    self.shoulder_contact = Some(hit);
                    still.q[0] = q[0];
                }
            }
        }
        Ok(())
    }

    /// Keep one diagnostic pose. Use the closest IK seed for a reach miss. For a failed
    /// transit, only move the shoulder if a necessary angle hits the divider.
    pub fn reject(
        &mut self,
        arm: &Arm,
        failure: TaskFailure,
        target: Pose,
        ik: &IkOptions,
    ) -> Result<()> {
        let mut still = self.current().clone();
        let dev = &arm.device;
        let mut request = IkProblem::new(target);
        request.seed = Some(self.joints().to_vec());
        let candidates =
            batchplan::solve_ik(dev, &dev.upload(&[World::default()])?, &[request], ik)?;
        let closest = candidates
            .seeds(0)
            .min_by(|a, b| a.position_error.total_cmp(&b.position_error))
            .context("no diagnostic IK seed")?;
        if failure.step() == TaskStep::Transit {
            self.check_shoulder(dev, closest.q[0], &mut still)?;
            if let Some(offset) = self.load {
                still.poses[self.part] =
                    dev.robot().ee_pose(&still.q[..4], Hand(0)).mul_pose(offset);
            }
        } else {
            still.q[..4].copy_from_slice(closest.q);
            if let Some(offset) = self.load {
                still.poses[self.part] = target.mul_pose(offset);
                if still.q.len() > 4 {
                    still.q[4..6].fill(OPEN);
                }
            }
        }
        still.time = 0.0;
        self.frames = vec![still];
        self.stop = Some(failure);
        Ok(())
    }

    /// Index the extended tip over each well, lower it, trace 14 mm, then raise it clear.
    pub fn dispense(&mut self, arm: &Arm, ik: &IkOptions) -> Result<()> {
        let fixed = self.world();
        let slide = |height| HashMap::from([("extend".into(), height)]);
        self.actuate(arm, &fixed, &slide(0.0))?;
        let robot = arm.device.robot().relock(&slide(0.0))?;
        let dev = arm.device.with_robot(&robot)?;
        let worlds = dev.upload(std::slice::from_ref(&fixed))?;
        let offset = Pose::new(arm::mm([32.0, 0.0, 27.0]), Quat::IDENTITY);
        let wells: Vec<Vec3> = self
            .current()
            .poses
            .iter()
            .map(|pose| pose.position + arm::mm([0.0, -1.0, 7.4]))
            .collect();
        let queries: Vec<IkProblem> = wells
            .iter()
            .map(|&p| {
                let mut query =
                    IkProblem::new(Pose::new(p + arm::mm([-7.0, 0.0, 20.0]), arm::DOWN));
                query.seed = Some(self.joints().to_vec());
                query.tool_offsets = vec![Some(offset)];
                query
            })
            .collect();
        let hovers = batchplan::solve_ik(&dev, &worlds, &queries, ik)?;
        let options = ToolPathOptions {
            step: 0.0015,
            precision: 0.00004,
            rotation_precision: 0.0004,
        };
        for (i, p) in wells.into_iter().enumerate() {
            let solutions = hovers.at(i).context("cannot reach the start of a bead")?;
            let q = self.joints();
            self.route(&dev, &worlds, PlanProblem::new(q, solutions.nearest(q)))?;
            for (x, z, speed) in [(-7.0, 0.0, 0.14), (7.0, 0.0, 0.035), (7.0, 20.0, 0.14)] {
                let goal = Pose::new(p + arm::mm([x, 0.0, z]), arm::DOWN);
                let mut request = ToolPath::new(self.joints(), Hand(0), vec![goal]);
                request.tool_offset = Some(offset);
                let strokes = batchplan::follow(&dev, &worlds, &[request], &options)?;
                let stroke = &strokes[0];
                ensure!(
                    stroke.stopped.is_none() && stroke.fraction >= 1.0,
                    "incomplete stroke on J{} ({:?})",
                    i + 1,
                    stroke.stopped
                );
                let limit = HandSpeed {
                    hand: Hand(0),
                    linear: Some(speed),
                    angular: None,
                    near: None,
                    tool_offset: Some(offset),
                };
                let timing = Timing {
                    hand_speeds: vec![limit],
                    ..Default::default()
                };
                let first = self.frames.len();
                self.append(&robot, &Trajectory::time(&robot, &stroke.path, &timing)?)?;
                if x > 0.0 && z == 0.0 {
                    for sample in &mut self.frames[first..] {
                        let tip = robot.ee_pose(&sample.q[..4], Hand(0)).mul_pose(offset);
                        sample.marks[i] = (0.5 + (tip.position.x - p.x) / 0.014).clamp(0.0, 1.0);
                    }
                }
            }
        }
        self.actuate(arm, &fixed, &slide(PARKED))
    }
}
