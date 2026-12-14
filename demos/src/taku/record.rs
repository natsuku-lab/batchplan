//! Draw the active plan in green, including the untraveled part until a stop replaces it.

use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use batchplan::glam::{Quat, Vec3};
use batchplan::{Device, Held, JointState, Trajectory, World};
use rerun::Color;

use super::{bakery, model};
use crate::Args;

pub(super) enum Cargo {
    Cartons,
    Rolls,
}

impl Cargo {
    fn load(&self, rec: &rerun::RecordingStream, root: &str, held: &Held) -> Result<()> {
        let parts: Vec<_> = std::iter::once(&held.object)
            .chain(&held.parts)
            .enumerate()
            .collect();
        let orange = Color::from_rgb(241, 122, 42);
        let steel = Color::from_rgb(179, 200, 209);
        let shell = match self {
            Self::Cartons => orange,
            Self::Rolls => steel,
        };
        rec.log_static(
            format!("{root}/load/body"),
            &crate::boxes(&parts, |_| shell),
        )?;
        let path = format!("{root}/load/cargo");
        match self {
            Self::Cartons => {
                let centers = [-0.107, 0., 0.107].map(|y| [0., y, 0.0465]);
                rec.log_static(
                    path,
                    &rerun::Boxes3D::from_centers_and_half_sizes(
                        centers,
                        [[0.036, 0.0235, 0.0335]; 3],
                    )
                    .with_colors([crate::wood()])
                    .with_fill_mode(rerun::FillMode::Solid),
                )?;
            }
            Self::Rolls => {
                let z = held.carries[0].pose.position.z;
                let centers = [-0.103, 0., 0.103]
                    .into_iter()
                    .flat_map(|x| [-0.057, 0.057].map(move |y| [x, y, z]));
                rec.log_static(
                    path,
                    &rerun::Ellipsoids3D::from_half_sizes([[0.041, 0.052, bakery::ROLL_RADIUS]; 6])
                        .with_centers(centers)
                        .with_colors([Color::from_rgb(216, 144, 57)])
                        .with_fill_mode(rerun::FillMode::Solid),
                )?;
            }
        }
        Ok(())
    }

    fn fixture(&self, id: usize) -> Color {
        match (self, id) {
            (Self::Cartons, 0 | 1) | (Self::Rolls, 0) => crate::wood(),
            (Self::Cartons, 3) | (Self::Rolls, 2) => Color::from_rgb(29, 129, 125),
            (Self::Rolls, 4) => Color::from_rgb(241, 122, 42),
            (Self::Rolls, 5..=9) => Color::from_rgb(173, 195, 205),
            (Self::Cartons, _) | (Self::Rolls, _) => crate::slate(),
        }
    }
}

pub(super) struct Delivery {
    name: &'static str,
    world: Box<dyn Fn(f32) -> World>,
    legs: Vec<(f32, Trajectory)>,
    goal: Vec3,
}

impl Delivery {
    pub(super) fn new(
        name: &'static str,
        goal: Vec3,
        world: impl Fn(f32) -> World + 'static,
    ) -> Self {
        Self {
            name,
            world: Box::new(world),
            legs: vec![],
            goal,
        }
    }

    // A brake can take over before the end of a leg. Waiting at a stop leaves a gap.
    pub(super) fn add(&mut self, begin: f32, tr: Trajectory) {
        self.legs.push((begin, tr));
    }

    pub(super) fn duration(&self) -> f32 {
        self.legs.last().map_or(0., |(t, tr)| t + tr.duration())
    }
}

pub(super) fn show(
    args: &Args,
    name: &'static str,
    device: &Device,
    held: &Held,
    cargo: Cargo,
    runs: &[Delivery],
) -> Result<()> {
    let robot = device.robot();
    let rec = args.recording(name)?;
    let grip = (held.grasp.position + held.also[0].grasp.position) * 0.5;
    let roots: Vec<_> = runs
        .iter()
        .map(|run| format!("world/{}", run.name))
        .collect();

    let green = Color::from_rgb(61, 255, 132);
    let mut state = JointState::new(robot.dof());
    let mut active = vec![None; runs.len()];
    let end = runs.iter().map(Delivery::duration).fold(0., f32::max);
    for (i, run) in runs.iter().enumerate() {
        let q = run.legs.last().context("empty delivery")?.1.end();
        let error = held.object_pose(robot, &q).position.distance(run.goal);
        println!(
            "{}: {:.2} s, {:.2} mm from target",
            run.name,
            run.duration(),
            1000. * error
        );
        ensure!(error < 0.002, "missed the destination");
        let root = &roots[i];
        let rotation = match cargo {
            Cargo::Cartons => Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            Cargo::Rolls => Quat::IDENTITY,
        };
        let offset = Vec3::new(4.3, -1.35, 0.) * i as f32;
        rec.log_static(
            root.as_str(),
            &rerun::Transform3D::from_translation_rotation(
                offset.to_array(),
                crate::quaternion(rotation),
            ),
        )?;
        cargo.load(&rec, root, held)?;
        rec.log_static(
            format!("{root}/load/grip"),
            &rerun::Points3D::new([grip.to_array()])
                .with_colors([green])
                .with_radii([0.02]),
        )?;
    }
    let links = model::meshes(&rec, &roots)?;
    let clock = Instant::now();
    for frame in 0..=(end * 30.).ceil() as usize {
        let t = frame as f32 / 30.;
        rec.set_duration_secs("time", t);

        for (i, run) in runs.iter().enumerate() {
            let root = &roots[i];
            let world = (run.world)(t);
            let items: Vec<_> = world.iter().map(|(id, o)| (id.0, o)).collect();
            rec.log(
                format!("{root}/fixtures"),
                &crate::boxes(&items, |k| cargo.fixture(k)),
            )?;
            let (leg, (start, tr)) = run
                .legs
                .iter()
                .enumerate()
                .rev()
                .find(|(_, (s, _))| *s <= t)
                .context("delivery must start at time zero")?;
            if active[i] != Some(leg) {
                let samples = tr.sample(30.)?;
                let path: Vec<_> = samples
                    .positions
                    .chunks_exact(samples.dof)
                    .map(|q| {
                        let p = held.object_pose(robot, q);
                        (p.position + p.rotation * grip).to_array()
                    })
                    .collect();
                rec.log(
                    format!("{root}/plan"),
                    &rerun::LineStrips3D::new([path])
                        .with_colors([green])
                        .with_radii([0.009]),
                )?;
                active[i] = Some(leg);
            }
            tr.at((t - start).min(tr.duration()), &mut state);
            let q = &state.position;
            rec.log(
                format!("{root}/load"),
                &crate::transform(&held.object_pose(robot, q)),
            )?;
            for link in &links {
                let pose = robot.link_pose(q, link).context("Taku link pose")?;
                rec.log(format!("{root}/taku/{link}"), &crate::transform(&pose))?;
            }
        }
        // The live viewer follows the latest sample. File exports can run at full speed.
        if args.save.is_none() {
            let due = Duration::from_secs_f32(t + 1. / 30.);
            std::thread::sleep(due.saturating_sub(clock.elapsed()));
        }
    }
    Ok(())
}
