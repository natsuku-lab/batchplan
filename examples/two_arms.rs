//! Hold and Pack on two Franka Pandas mounted 70 cm apart, facing +x, on our seeded instances.
//! On an RTX Pro 6000, cuArms reports a 42 to 57% reduction in median tabletop makespan after
//! refinement. Table IV gives Hold's first plan at 0.48 s and its first to final makespan as
//! 5.46 to 2.37 s. Pack's first plan took 2.96 s and its makespan fell from 12.02 to 6.96 s.
//! Both tasks solved 45/45 of the paper's instances.
//! <https://cuarms.github.io/assets/paper/cuarms-paper.pdf>
//!
//! Each row gives medians over scenes where both schedules replay clear. Both clocks stop after
//! the last transfer, before replay. Makespans use Panda joint limits and omit finger motion time.
//! `alone_s` is the longer of the arms' times with the other arm still, a reference for how near
//! the paired plan comes to an arm working alone. A fresh paired solve can find shorter paths,
//! so that reference is not a lower bound. Hold lifts one cube per arm, with two distractors in
//! a four-cube scene. Pack puts every cube down and withdraws both hands.
//!
//!   cargo run --release --example two_arms -- [--cpu] [--objects 2|4] [--seeds N]

#[path = "common/mod.rs"]
mod common;

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use batchplan::glam::Vec3;
use batchplan::rng::Rng;
use batchplan::{
    Contact, Device, GripperCalibration, Hand, HandPath, Held, IkProblem, Obstacle, ObstacleId,
    PlanProblem, Pose, Robot, Sequence, ShapeGraspOptions, Timing, ToolPath, Touch, Trajectory,
    World, WorldId, Worlds,
};

/// Our fixture uses 5 cm cubes, within the Panda's 8 cm pad opening.
const HALF: f32 = 0.025;

/// Replay at most 1/32 rad apart, the plan and join collision resolution.
const SPACING: f32 = 1.0 / 32.0;

fn cube_in(robot: &Robot, hand: Hand) -> Result<Held> {
    let prefix = ["left_", "right_"][hand.0];
    let closed = common::panda_closed()
        .into_iter()
        .map(|(j, q)| (format!("{prefix}{j}"), q));
    let gripper = robot.gripper(hand, &GripperCalibration::new(0.08, 0.0, closed.collect()))?;
    let object = Obstacle::cuboid(Vec3::ZERO, Vec3::splat(HALF));
    // The support lies one half-side below the cube centre. Pick one top grasp for all rungs.
    let options = ShapeGraspOptions {
        floor: Some(-HALF),
        ..Default::default()
    };
    let grasps = batchplan::grasps(&object, &gripper, &options)?;
    let grasp = grasps
        .into_iter()
        .min_by(|a, b| {
            a.rotation
                .angle_between(common::upright(0.0))
                .total_cmp(&b.rotation.angle_between(common::upright(0.0)))
        })
        .context("cube needs a top grasp")?;
    Ok(Held {
        hand,
        object,
        grasp,
        locked: gripper.locked_at(2.0 * HALF),
        parts: vec![],
        also: vec![],
        touch_links: vec![],
        carries: vec![],
        payload: None,
        spheres: Default::default(),
    })
}

fn samples(robot: &Robot, trajectory: &Trajectory) -> Result<Vec<f32>> {
    // The norm of the joint velocity limits bounds the speed along the joint-space path.
    let speed = robot
        .max_velocity()
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    Ok(trajectory.sample(speed / SPACING)?.positions)
}

/// On a contact stroke, world 0 allows finger contact and world 1 also allows the palm at
/// the stationary grasp or release. Elsewhere world 0 has no free-cube contact exemption.
#[derive(Clone, Copy)]
enum GripBoundary {
    Grasp,
    Release,
}

fn first_contact(
    device: &Device,
    worlds: &Worlds,
    holding: &[Held],
    q: &[f32],
    boundary: Option<GripBoundary>,
) -> Result<Option<Contact>> {
    let count = q.len() / device.robot().dof();
    let mut item_world = vec![WorldId(0); count];
    if let Some(boundary) = boundary {
        let at = match boundary {
            GripBoundary::Grasp => count - 1,
            GripBoundary::Release => 0,
        };
        item_world[at] = WorldId(1);
    }
    let contacts = device.contacts(worlds, &item_world, q, 0.0, &vec![holding; count])?;
    Ok(contacts.into_iter().flatten().next())
}

/// Our tabletop is 18 cm above the bases and the flat tray is one cube-side thick.
const TABLE_Z: f32 = 0.18;
/// Approach and lift traverse two cube sides, leaving the fingers clear of neighbouring cubes.
const STROKE: f32 = 4.0 * HALF;

#[derive(Clone)]
struct Scene {
    world: World,
    table: ObstacleId,
    tray: ObstacleId,
    cubes: Vec<ObstacleId>,
    slots: Vec<Pose>,
}

impl Scene {
    fn new(seed: u64, objects: usize) -> Self {
        let mut rng = Rng::new(seed);
        let mut world = World::default();
        // Table x = 0.2..0.8, y = -0.6..0.6. The tray spans the centre line, x = 0.34..0.66.
        let table = world.add(Obstacle::cuboid(
            Vec3::new(0.5, 0.0, TABLE_Z - HALF),
            Vec3::new(0.3, 0.6, HALF),
        ));
        let tray = world.add(Obstacle::cuboid(
            Vec3::new(0.5, 0.0, TABLE_Z + HALF),
            Vec3::new(0.16, 0.22, HALF),
        ));
        let mut cubes = vec![];
        let mut slots = vec![];
        for i in 0..objects {
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            // Two columns 16 cm apart. The 2 cm jitter leaves clearance around each 5 cm cube.
            let x = 0.42 + (i / 2) as f32 * 0.16;
            let at = Vec3::new(
                x + rng.range(-0.02, 0.02),
                side * rng.range(0.33, 0.46),
                TABLE_Z + HALF,
            );
            cubes.push(world.add(Obstacle::cuboid(at, Vec3::splat(HALF))));
            // Each arm has a row 13 cm from the centre of the tray.
            slots.push(common::tray(
                Vec3::new(x, side * 0.13, TABLE_Z + 3.0 * HALF),
                0.0,
            ));
        }
        Self {
            world,
            table,
            tray,
            cubes,
            slots,
        }
    }
}

/// One stop-to-stop motion and the scene it must clear. Replay is outside first-plan time.
struct Motion {
    trajectory: Trajectory,
    holding: Vec<Held>,
    worlds: Arc<Worlds>,
    boundary: Option<GripBoundary>,
}

struct Episode<'a> {
    device: &'a Device,
    grips: &'a [Held; 2],
    scene: Scene,
    q: Vec<f32>,
    holding: Vec<Held>,
    motions: Vec<Motion>,
}

impl Episode<'_> {
    fn straight(
        &self,
        worlds: &Worlds,
        world: WorldId,
        goals: &[(Hand, Pose)],
    ) -> Result<Vec<f32>> {
        let (hand, goal) = goals[0];
        let mut path = ToolPath::new(&self.q[..], hand, vec![goal]);
        path.world = world;
        path.also = goals[1..]
            .iter()
            .map(|&(h, p)| HandPath::new(h, vec![p]))
            .collect();
        path.holding.clone_from(&self.holding);
        let result =
            batchplan::follow(self.device, worlds, &[path], &Default::default())?.remove(0);
        if let Some(why) = result.stopped {
            anyhow::bail!("straight move: {why}");
        }
        Ok(result.path)
    }

    /// Transit to the approach pose(s) by joint planning, then descend along the straight path(s).
    /// On departure only the straight path is needed. Grip changes are stops on both rungs.
    fn move_hands(
        &mut self,
        goals: &[(Hand, Pose)],
        descend: bool,
        touching: &[ObstacleId],
    ) -> Result<()> {
        let robot = self.device.robot();
        let mut world = self.scene.world.clone();
        for held in &self.holding {
            // A resting cube's sphere cover overhangs it by its fitting tolerance. Allow that
            // plus the straight path's endpoint precision at either support.
            for id in [self.scene.table, self.scene.tray] {
                world[id].touch.push(Touch {
                    clearance: Some(
                        -held.spheres.tolerance - batchplan::ToolPathOptions::default().precision,
                    ),
                    ..Touch::held(held.hand)
                });
            }
        }
        let mut paths = vec![];
        let mut checked_in = vec![];
        if descend {
            let worlds = Arc::new(self.device.upload(std::slice::from_ref(&world))?);
            let mut targets = vec![None; robot.hands()];
            for &(hand, mut pose) in goals {
                pose.position.z += STROKE;
                targets[hand.0] = Some(pose);
            }
            let ik = IkProblem {
                targets,
                seed: Some(self.q.clone()),
                holding: self.holding.clone(),
                ..IkProblem::new(Pose::IDENTITY)
            };
            let solved = batchplan::solve_ik(self.device, &worlds, &[ik], &Default::default())?;
            let goal = solved.at(0).context("approach IK")?.nearest(&self.q);
            let hold = if let [(hand, _)] = goals {
                robot.hand_joints(Hand(1 - hand.0))
            } else {
                vec![]
            };
            let problem = PlanProblem {
                hold,
                holding: self.holding.clone(),
                ..PlanProblem::new(&self.q[..], goal)
            };
            let planned = batchplan::plan(self.device, &worlds, &[problem], &Default::default())?;
            let path = planned
                .at(0)
                .map_err(|why| anyhow::anyhow!("transit: {why}"))?
                .path;
            self.q.copy_from_slice(&path[path.len() - robot.dof()..]);
            paths.push(path.to_vec());
            checked_in.push((worlds, None));
        }
        let (worlds, boundary) = if touching.is_empty() {
            let worlds = match checked_in.first() {
                Some((transit, _)) => Arc::clone(transit),
                None => Arc::new(self.device.upload(&[world])?),
            };
            (worlds, None)
        } else {
            let mut at_grip = world.clone();
            for (&id, &(hand, _)) in touching.iter().zip(goals) {
                world[id].touch.push(Touch::new(robot.finger_links(hand)));
                at_grip[id].touch.push(Touch::new(robot.hand_links(hand)));
            }
            let boundary = if descend {
                GripBoundary::Grasp
            } else {
                GripBoundary::Release
            };
            (
                Arc::new(self.device.upload(&[world, at_grip])?),
                Some(boundary),
            )
        };
        // Follow must reach the contact endpoint. Replay checks the palm at every other sample.
        let stroke_world = WorldId(usize::from(boundary.is_some()));
        paths.push(self.straight(&worlds, stroke_world, goals)?);
        if paths.len() > 1 {
            // Stop above the cube: the full descent is vertical, even at the start of the stroke.
            let sequence = Sequence {
                paths,
                blends: vec![0.0],
                holding: self.holding.clone(),
                constraints: vec![],
                world: stroke_world,
            };
            paths = batchplan::join(self.device, &worlds, &[sequence])?
                .remove(0)
                .paths;
        }
        checked_in.push((worlds, boundary));
        // A zero-radius join keeps a separate rest-to-rest motion in each phase's world.
        let motions = paths.into_iter().zip(checked_in);
        for (path, (worlds, boundary)) in motions {
            let trajectory = Trajectory::time(robot, &path, &Timing::default())?;
            self.q = trajectory.end();
            self.motions.push(Motion {
                trajectory,
                holding: self.holding.clone(),
                worlds,
                boundary,
            });
        }
        Ok(())
    }

    fn transfer(&mut self, indices: &[usize], pack: bool) -> Result<()> {
        let robot = self.device.robot();
        let mut goals = vec![];
        let mut cubes = vec![];
        for &i in indices {
            let hand = Hand(i % 2);
            let id = self.scene.cubes[i];
            cubes.push(id);
            goals.push((
                hand,
                self.grips[hand.0].hand_pose(self.scene.world[id].pose),
            ));
        }
        self.move_hands(&goals, /* descend */ true, &cubes)?;
        for (&i, (hand, goal)) in indices.iter().zip(&mut goals) {
            self.scene.world.remove(self.scene.cubes[i])?;
            self.holding.push(self.grips[hand.0].clone());
            goal.position.z += STROKE;
        }
        self.move_hands(&goals, /* descend */ false, &[])?;
        if pack {
            for (&i, (hand, goal)) in indices.iter().zip(&mut goals) {
                *goal = self.grips[hand.0].hand_pose(self.scene.slots[i]);
            }
            self.move_hands(&goals, /* descend */ true, &[])?;
            let mut placed = vec![];
            for (hand, goal) in &mut goals {
                let held = &self.grips[hand.0];
                let object = held.object.placed(held.object_pose(robot, &self.q));
                placed.push(self.scene.world.add(object));
                goal.position.z += STROKE;
            }
            self.holding
                .retain(|held| !goals.iter().any(|(h, _)| *h == held.hand));
            self.move_hands(&goals, /* descend */ false, &placed)?;
        }
        Ok(())
    }
}

fn ladder(device: &Device, grips: &[Held; 2], scene: &Scene, pack: bool) -> Result<[f64; 5]> {
    let episode = || Episode {
        device,
        grips,
        scene: scene.clone(),
        q: device.robot().default_q().to_vec(),
        holding: vec![],
        motions: vec![],
    };
    // Hold ends with one cube in each hand; in a four-cube scene the other pair are obstacles.
    let count = if pack { scene.cubes.len() } else { 2 };
    let mut serial = episode();
    let mut serial_hand = |hand: Hand| -> Result<usize> {
        for i in (hand.0..count).step_by(2) {
            serial.transfer(&[i], pack)?;
        }
        Ok(serial.motions.len())
    };
    let start = Instant::now();
    let second_arm = serial_hand(Hand(0))?;
    serial_hand(Hand(1))?;
    let serial_ms = start.elapsed().as_secs_f64() * 1e3;
    let mut paired = episode();
    let start = Instant::now();
    for i in (0..count).step_by(2) {
        paired.transfer(&[i, i + 1], pack)?;
    }
    let paired_ms = start.elapsed().as_secs_f64() * 1e3;
    let replay = |motions: &[Motion]| -> Result<f64> {
        let mut seconds = 0.0;
        for m in motions {
            let q = samples(device.robot(), &m.trajectory)?;
            if let Some(contact) = first_contact(device, &m.worlds, &m.holding, &q, m.boundary)? {
                anyhow::bail!("replay contact: {contact}");
            }
            seconds += f64::from(m.trajectory.duration());
        }
        Ok(seconds)
    };
    let (left, right) = serial.motions.split_at(second_arm);
    let left = replay(left).context("serial left arm")?;
    let right = replay(right).context("serial right arm")?;
    let paired_s = replay(&paired.motions).context("paired arms")?;
    Ok([
        serial_ms,
        paired_ms,
        left + right,
        paired_s,
        left.max(right),
    ])
}

fn main() -> Result<()> {
    // Five independent scenes by default: an odd sample with an observed middle instance.
    let (mut objects, mut seeds, mut cpu) = (2, 5u64, false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cpu" => cpu = true,
            "--objects" => objects = args.next().context("--objects needs 2 or 4")?.parse()?,
            "--seeds" => seeds = args.next().context("--seeds needs a count")?.parse()?,
            _ => anyhow::bail!("unknown argument {arg}"),
        }
    }
    ensure!(
        matches!(objects, 2 | 4) && seeds > 0,
        "expected 2 or 4 objects and a positive seed count"
    );
    let robot = common::two_pandas()?;
    let device = if cpu {
        Device::cpu(&robot)?
    } else {
        common::gpu(&robot)?
    };
    let grips = [cube_in(&robot, Hand(0))?, cube_in(&robot, Hand(1))?];
    device.warmup()?;
    // Exercise the one-hand and two-hand attachments and their kernels before starting the clock.
    if let Err(why) = ladder(
        &device,
        &grips,
        &Scene::new(0, objects),
        /* pack */ true,
    ) {
        eprintln!("warmup: {why:#}");
    }
    println!("{}", device.name());
    println!("task cubes solved serial_ms paired_ms serial_s paired_s alone_s");
    for (name, pack) in [("Hold", false), ("Pack", true)] {
        let mut rows = vec![];
        for seed in 0..seeds {
            match ladder(&device, &grips, &Scene::new(seed, objects), pack) {
                Ok(row) => {
                    let [_, _, serial, paired, _] = row;
                    if paired > serial {
                        eprintln!(
                            "{name} seed {seed}: paired {paired:.6} s exceeds serial {serial:.6} s"
                        );
                    }
                    rows.push(row);
                }
                Err(e) => eprintln!("{name} seed {seed}: {e:#}"),
            }
        }
        print!("{name} {objects} {}/{seeds}", rows.len());
        for column in 0..5 {
            let mut values: Vec<_> = rows.iter().map(|row| row[column]).collect();
            values.sort_by(f64::total_cmp);
            if values.is_empty() {
                print!(" -");
            } else {
                let mid = (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0;
                print!(" {mid:.3}");
            }
        }
        println!();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use batchplan::JointState;

    use super::*;

    #[test]
    fn crossing_arms_keep_both_cubes_clear() -> Result<()> {
        let robot = common::two_pandas()?;
        let device = Device::cpu(&robot)?;
        let worlds = device.upload(&[World::default()])?;
        let cubes = [cube_in(&robot, Hand(0))?, cube_in(&robot, Hand(1))?];
        // Opposite sides of the centre line, with staggered heights so the end itself is clear.
        let targets = [Vec3::new(0.5, -0.10, 0.38), Vec3::new(0.4, 0.10, 0.22)];
        let problem = IkProblem {
            targets: targets
                .map(|p| Some(Pose::new(p, common::upright(0.0))))
                .to_vec(),
            holding: cubes.to_vec(),
            seed: Some(robot.default_q().to_vec()),
            ..IkProblem::new(Pose::IDENTITY)
        };
        let ik = batchplan::solve_ik(&device, &worlds, &[problem], &common::fixture_ik())?;
        let start = robot.default_q();
        let goal = ik
            .at(0)
            .context("the crossed goals are in reach")?
            .nearest(start);
        for (hand, sign) in [(Hand(0), 1.0), (Hand(1), -1.0)] {
            assert!(
                sign * robot.ee_pose(start, hand).position.y > 0.0
                    && sign * robot.ee_pose(goal, hand).position.y < 0.0,
                "each hand crosses the centre line"
            );
        }
        let plan = |goal: Vec<f32>, hold: Vec<usize>| -> Result<Trajectory> {
            let problem = PlanProblem {
                hold,
                holding: cubes.to_vec(),
                ..PlanProblem::new(start, goal)
            };
            let result = batchplan::plan(&device, &worlds, &[problem], &Default::default())?;
            let path = result.at(0).map_err(|why| anyhow::anyhow!("{why}"))?.path;
            Ok(Trajectory::time(&robot, path, &Timing::default())?)
        };
        let mut own = vec![];
        for hand in [Hand(0), Hand(1)] {
            let frozen = robot.hand_joints(Hand(1 - hand.0));
            let mut one = goal.to_vec();
            for &j in &frozen {
                one[j] = start[j];
            }
            own.push(plan(one, frozen)?);
        }
        // Play each independent path on its own joints, stretching both to finish together.
        let mut merged = samples(&robot, &own[0])?;
        let steps = merged.len() / robot.dof() - 1;
        let mut state = JointState::new(robot.dof());
        for (i, q) in merged.chunks_mut(robot.dof()).enumerate() {
            for (hand, motion) in own.iter().enumerate() {
                motion.at(i as f32 / steps as f32 * motion.duration(), &mut state);
                for j in robot.hand_joints(Hand(hand)) {
                    q[j] = state.position[j];
                }
            }
        }
        assert!(
            first_contact(&device, &worlds, &cubes, &merged, None)?.is_some(),
            "independent paths must collide when merged"
        );
        let paired = plan(goal.to_vec(), vec![])?;
        let checked = samples(&robot, &paired)?;
        assert!(
            first_contact(&device, &worlds, &cubes, &checked, None)?.is_none(),
            "the crossed plan must keep both arms and cubes clear"
        );
        Ok(())
    }
}
