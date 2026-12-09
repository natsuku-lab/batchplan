//! Five reBot B601 arms tack-weld an inclined bicycle frame. Each arm leaves its rest pose, stops
//! at its tacks for their dwells and returns. Which arm takes which tack, and in which order, is
//! searched in `many_arm_weld/search.rs` using tables of the planned legs. `plan` times and
//! certifies the stops it finds ([`batchplan::Goal::Stops`]), and the motion is replayed at 5 ms.
//!
//!   scripts/fetch_rebot.sh
//!   scripts/fetch_bicycle_frame.sh
//!   cargo run --release --example many_arm_weld
//!   cargo run --release --example many_arm_weld -- --cpu --arms 2 --seed 2441
//!   cargo run --release --example many_arm_weld -- --arms 8 --reach
//!
//!   cargo run --release --example many_arm_weld -- --schedules 100000
//!
//! The makespan includes travel, welding and waiting. The default seed replays the five stations'
//! recorded dwells. Another seed draws new ones from 0.6 to 1.6 s. Reach times include all 50
//! calls, successful or otherwise. Fetching the bicycle geometry requires uv.

use std::f32::consts::PI;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use batchplan::rng::Rng;
use batchplan::{
    CollisionModel, Device, Hand, IkOptions, IkProblem, IkSeed, JointLimits, Obstacle, Part,
    PlanOptions, PlanProblem, Pose, Robot, RobotOptions, SdfOptions, SphereOptions, Timing,
    Trajectory, World, WorldId, Worlds,
};
use glam::{Quat, Vec3};

#[path = "many_arm_weld/search.rs"]
mod search;

const ARM: &str = "data/rebot/DM/urdf/ReBot_Arm_DM_torch.urdf";
const FRAME: &str = "data/bicycle/frame.xml";
const DEMO_SEED: u64 = 2441;
const HZ: f32 = 200.0;
const STANDOFF: f32 = 0.014;

fn jig() -> Pose {
    Pose::new(
        Vec3::new(0.0, -0.180, 0.205),
        Quat::from_rotation_x(-55_f32.to_radians()),
    )
}

// Pedestal top centres and base yaw, with the dropout stations at either end of the list.
fn mounts(count: usize) -> Vec<Pose> {
    let stations = [
        (-0.720, -0.430, 43.99489_f32),
        (0.078, -0.600, 102.28597),
        (0.900, 0.090, 167.84853),
        (-0.105, 0.660, -94.74346),
        (-0.730, 0.180, -39.98692),
        (-0.4248, -0.5546, 65.0),
        (0.5841, 0.6608, -135.0),
        (-0.6431, 0.6549, -45.0),
    ];
    let all = [0, 1, 2, 3, 4, 5, 6, 7];
    // The two-arm cell uses the front-left and head-tube pedestals to reach all five clusters.
    let ids: &[usize] = match count {
        2 => &[5, 2],
        3 => &[1, 2, 4],
        4 => &[0, 1, 2, 3],
        _ => &all[..count],
    };
    ids.iter()
        .map(|&i| {
            let (x, y, yaw) = if count == 2 && i == 5 {
                (-0.360, -0.470, 65.0)
            } else {
                stations[i]
            };
            Pose::new(
                Vec3::new(x, y, 0.310),
                Quat::from_rotation_z(yaw.to_radians()),
            )
        })
        .collect()
}

const FINGERS: [(&str, f32); 2] = [("finger_left", 0.013), ("finger_right", -0.013)];

fn arm_model() -> Result<CollisionModel> {
    let started = Instant::now();
    let single = Robot::load(
        ARM,
        &RobotOptions {
            ee_links: vec!["wire_tip".into()],
            lock_joints: FINGERS.map(|(j, v)| (j.into(), v)).into(),
            spheres: SphereOptions {
                budget: Some(192),
                voxel_size: 0.004,
                ..Default::default()
            },
            sphere_tolerances: [("torch".into(), 0.005)].into(),
            ..Default::default()
        },
    )?;
    let model = single.collision_model().clone();
    println!(
        "Single-arm fit: {} spheres in {:.3} s",
        model.spheres.values().map(Vec::len).sum::<usize>(),
        started.elapsed().as_secs_f64()
    );
    Ok(model)
}

// The arms named, each with its number in the cell and its mount: all of them, one or two.
fn robot(model: &CollisionModel, arms: &[(usize, Pose)]) -> Result<Robot> {
    let parts: Vec<_> = arms
        .iter()
        .map(|&(i, base)| Part {
            path: ARM.into(),
            prefix: format!("arm{i}_"),
            base,
        })
        .collect();
    let models: Vec<_> = parts.iter().map(|p| (p.prefix.as_str(), model)).collect();
    let mut options = RobotOptions {
        ee_links: parts
            .iter()
            .map(|p| format!("{}wire_tip", p.prefix))
            .collect(),
        collision_model: Some(CollisionModel::assemble(&models)),
        max_acceleration: 8.0,
        max_jerk: 80.0,
        ..Default::default()
    };
    for p in &parts {
        for (name, v) in FINGERS {
            options.lock_joints.insert(format!("{}{name}", p.prefix), v);
        }
        let yaw = if p.base.position.x < -0.7 {
            p.base.position.y.signum() * 0.35
        } else {
            0.0
        };
        for (j, v) in [yaw, -1.48, -1.90, 1.06, 0.08, 1.1].into_iter().enumerate() {
            let name = format!("{}joint{}", p.prefix, j + 1);
            options.default_q.insert(name.clone(), v);
            options.joint_limits.insert(
                name,
                JointLimits {
                    velocity: Some(2.6),
                    ..Default::default()
                },
            );
        }
    }
    Ok(Robot::assemble(&parts, &options)?)
}

// The jig, the frame and the pedestals. Each robot adds the links it always rests on.
fn scene(mounts: &[Pose]) -> Result<World> {
    let grids = SdfOptions {
        voxel: 0.005,
        padding: 0.075,
    };
    let mut world = World::load("examples/many_arm_weld/jig.xml", &grids)?;
    let frame = World::load(FRAME, &grids)
        .context("loading the frame from scripts/fetch_bicycle_frame.sh")?;
    for (_, tube) in frame.iter() {
        world.add(tube.transformed(jig()));
    }
    for p in mounts {
        for (z, h, x, y) in [
            (0.008, 0.008, 0.155, 0.147),
            (0.147, 0.131, 0.119, 0.114),
            (0.283, 0.005, 0.127, 0.122),
            (0.299, 0.011, 0.141, 0.135),
        ] {
            world.add(Obstacle::cuboid(
                Vec3::new(p.position.x, p.position.y, z),
                Vec3::new(x, y, h),
            ));
        }
    }
    Ok(world)
}

// Frame coordinates in metres, the six taught joint angles at the original pedestal and the dwell
// in twentieths of a second.
#[derive(serde::Deserialize)]
struct Site {
    name: String,
    point: Vec3,
    joints: [f32; 6],
    dwell_ticks: u16,
    extra_pedestal: Option<usize>,
}

struct Cell {
    device: Device,
    worlds: Worlds,
    chains: Vec<Vec<usize>>,
}

impl Cell {
    fn new(device: Device, scene: &World) -> Result<Self> {
        let mut world = scene.clone();
        world.add_always_touching(device.robot());
        let worlds = device.upload(&[world])?;
        let chains = (0..device.robot().hands())
            .map(|i| device.robot().hand_joints(Hand(i)))
            .collect();
        Ok(Self {
            device,
            worlds,
            chains,
        })
    }
    fn clear(&self, states: &[f32]) -> Result<bool> {
        let items = vec![WorldId(0); states.len() / self.device.robot().dof()];
        Ok(self
            .device
            .clearance(&self.worlds, &items, states, &[])?
            .iter()
            .all(|v| v.world >= 0.0 && v.self_collision >= 0.0))
    }
    fn scene(&self) -> search::Scene<'_> {
        search::Scene {
            device: &self.device,
            worlds: &self.worlds,
            world: WorldId(0),
        }
    }
}

// Roll and tilt are free at a tack. Try the preceding torch orientation first, then aim the wire
// towards the tube from different angles. All IK solutions include the other arms and the jig.
fn weld_pose(
    cell: &Cell,
    arm: usize,
    point: Vec3,
    base: Pose,
    seed: &[f32],
) -> Result<Option<Vec<f32>>> {
    let robot = cell.device.robot();
    let previous = robot.ee_pose(seed, Hand(arm)).rotation;
    let inward = (point - base.position).normalize();
    let mut rng = Rng::new(41);
    for round in 0..8 {
        let problems: Vec<_> = (0..32)
            .map(|i| {
                let rotation = if i == 0 && round == 0 {
                    previous
                } else {
                    let axis = match i % 3 {
                        0 => inward,
                        1 => -Vec3::Z,
                        _ => Vec3::ZERO,
                    };
                    let direction =
                        (axis + Vec3::new(rng.normal(), rng.normal(), rng.normal())).normalize();
                    Quat::from_rotation_arc(Vec3::Z, direction)
                        * Quat::from_rotation_z(rng.range(-PI, PI))
                };
                let mut targets = vec![None; robot.hands()];
                targets[arm] = Some(Pose::new(point - rotation * Vec3::Z * STANDOFF, rotation));
                IkProblem {
                    targets,
                    seed: Some(seed.to_vec()),
                    ..IkProblem::new(Pose::IDENTITY)
                }
            })
            .collect();
        let options = IkOptions {
            seeds: 16,
            kept: 6,
            iterations: 50,
            position_tolerance: 0.0005,
            ..Default::default()
        };
        let solved = batchplan::solve_ik(&cell.device, &cell.worlds, &problems, &options)?;
        let cost = |s: &IkSeed<'_>| {
            let travel = cell.chains[arm]
                .iter()
                .map(|&j| (s.q[j] - seed[j]).powi(2))
                .sum::<f32>();
            travel + 400.0 * (0.005 - s.world_clearance.min(s.self_clearance)).max(0.0)
        };
        let solutions = (0..problems.len())
            .flat_map(|i| solved.seeds(i))
            .filter(|s| s.success);
        if let Some(best) = solutions.min_by(|a, b| cost(a).total_cmp(&cost(b))) {
            return Ok(Some(cell.chains[arm].iter().map(|&j| best.q[j]).collect()));
        }
    }
    Ok(None)
}

// Each tack with the arms that may take it and the pose of each: the station's arm and the extra
// pedestal's in the larger cells, the two nearest arms that reach it in the smaller.
fn targets(cell: &Cell, mounts: &[Pose], seed: u64) -> Result<Vec<(Vec3, search::Target)>> {
    let robot = cell.device.robot();
    let rest = robot.default_q();
    let mut rng = Rng::new(seed);
    let mut targets = Vec::new();
    let stations: [Vec<Site>; 5] = serde_json::from_str(include_str!("many_arm_weld/tacks.json"))?;
    for (station, sites) in stations.iter().enumerate() {
        for site in sites {
            let point = jig().position + jig().rotation * site.point;
            // Each extra pedestal serves a distinct set of bosses or cable stops. Splitting
            // adjacent tacks on a single tube can leave two idle torches blocking one another.
            let candidates: Vec<usize> = if mounts.len() >= 5 {
                site.extra_pedestal
                    .filter(|&i| i < mounts.len())
                    .into_iter()
                    .chain([station])
                    .collect()
            } else {
                let mut nearest: Vec<_> = (0..mounts.len()).collect();
                nearest.sort_by(|&a, &b| {
                    mounts[a]
                        .position
                        .distance_squared(point)
                        .total_cmp(&mounts[b].position.distance_squared(point))
                });
                nearest
            };
            let mut poses = vec![Vec::new(); mounts.len()];
            let mut reached = 0;
            for arm in candidates {
                let mut nominal = rest.to_vec();
                for (&j, v) in cell.chains[arm].iter().zip(site.joints) {
                    nominal[j] = v;
                }
                let tip = robot.ee_pose(&nominal, Hand(arm));
                let error = (tip.position + tip.rotation * Vec3::Z * STANDOFF).distance(point);
                let taught_here = error < 0.0008 && cell.clear(&nominal)?;
                let solution = if taught_here {
                    Some(site.joints.to_vec())
                } else {
                    weld_pose(cell, arm, point, mounts[arm], rest)?
                };
                if let Some(joints) = solution {
                    poses[arm].push(joints);
                    reached += 1;
                    if reached == 2 {
                        break;
                    }
                }
            }
            ensure!(
                reached > 0,
                "no arm can reach {} at station {}",
                site.name,
                station + 1
            );
            let twentieths = if seed == DEMO_SEED {
                site.dwell_ticks
            } else {
                12 + u16::try_from(rng.next_u64() % 21).expect("below 21")
            };
            let dwell = f32::from(twentieths) / 20.0;
            targets.push((point, search::Target { poses, dwell }));
        }
    }
    Ok(targets)
}

fn endpoint(cell: &Cell, mounts: &[Pose], rng: &mut Rng) -> Result<Vec<f32>> {
    let robot = cell.device.robot();
    let mut q = robot.default_q().to_vec();
    for (arm, chain) in cell.chains.iter().enumerate() {
        let mut found = false;
        for _ in 0..10_000 {
            for &j in chain {
                let [lo, hi] = robot.bounds(j);
                q[j] = rng.range(lo, hi);
            }
            let point = robot.ee_pose(&q, Hand(arm)).position;
            // Inside the ring and within 35 cm of the clamped frame's longitudinal midline.
            let local = jig()
                .inverse()
                .mul_pose(Pose::new(point, Quat::IDENTITY))
                .position;
            let near = Vec3::new(local.x.clamp(-0.43, 0.42), 0.0, 0.26);
            if local.distance(near) < 0.35
                && point.truncate().length() < mounts[arm].position.truncate().length() - 0.15
                && cell.clear(&q)?
            {
                found = true;
                break;
            }
        }
        ensure!(found, "could not draw a free reach for arm {}", arm + 1);
    }
    Ok(q)
}

fn reach(planner: &Cell, check: &Cell, mounts: &[Pose], seed: u64) -> Result<()> {
    let mut rng = Rng::new(seed);
    let mut times = Vec::new();
    let mut durations = Vec::new();
    let mut first = None;
    for _ in 0..50 {
        let p = PlanProblem::new(
            endpoint(check, mounts, &mut rng)?,
            endpoint(check, mounts, &mut rng)?,
        );
        let options = PlanOptions {
            rng_seed: seed,
            ..Default::default()
        };
        let clock = Instant::now();
        let plans = batchplan::plan(&planner.device, &planner.worlds, &[p], &options)?;
        times.push(clock.elapsed().as_secs_f64() * 1000.0);
        if let Ok(solution) = plans.at(0) {
            let timed;
            let t = if let Some(t) = solution.trajectory {
                t
            } else {
                timed =
                    Trajectory::time(planner.device.robot(), solution.path, &Timing::default())?;
                &timed
            };
            ensure!(
                check.clear(&t.sample(HZ)?.positions)?,
                "reach replay collided"
            );
            first.get_or_insert_with(|| times.iter().sum::<f64>());
            durations.push(t.duration());
        }
    }
    let solved = durations.len();
    times.sort_by(f64::total_cmp);
    println!(
        "Reach: {solved}/50 solved, median {:.2} ms, worst {:.2} ms",
        times[24].midpoint(times[25]),
        times[49]
    );
    if let Some(first) = first {
        durations.sort_by(f32::total_cmp);
        let duration = durations[(solved - 1) / 2].midpoint(durations[solved / 2]);
        println!(
            "First plan {first:.2} ms, total planning {:.3} s, median motion {duration:.3} s",
            times.iter().sum::<f64>() / 1000.
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut arms = 5;
    let mut seed = DEMO_SEED;
    let mut cpu = false;
    let mut reaching = false;
    // On ten four-arm, 40-target welds, 200,000 schedules per chain brought both mean and
    // median makespan below the published 16.56 s. See docs/benchmarks.md.
    let mut schedules = 200_000;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cpu" => cpu = true,
            "--reach" => reaching = true,
            "--schedules" => {
                schedules = args.next().context("--schedules needs a count")?.parse()?;
            }
            "--seed" => seed = args.next().context("--seed needs an integer")?.parse()?,
            "--arms" => arms = args.next().context("--arms needs a count")?.parse()?,
            _ => bail!(
                "unknown argument {arg} (use --cpu, --reach, --schedules N, --arms N or --seed K)"
            ),
        }
    }
    ensure!((2..=8).contains(&arms), "--arms must be 2 to 8");
    ensure!(
        Path::new(ARM).is_file() && Path::new(FRAME).is_file(),
        "missing welding cell data; run scripts/fetch_rebot.sh and scripts/fetch_bicycle_frame.sh from the repository root"
    );
    let mounts = mounts(arms);
    let numbered: Vec<_> = mounts.iter().copied().enumerate().collect();
    let model = arm_model()?;
    let robot = robot(&model, &numbered)?;
    let scene = scene(&mounts)?;
    let check = Cell::new(Device::cpu(&robot)?, &scene)?;
    let gpu = if cpu {
        None
    } else {
        Some(Cell::new(Device::gpu(&robot)?, &scene)?)
    };
    let planner = gpu.as_ref().unwrap_or(&check);
    println!(
        "{arms} arms, {} joints, {}, seed {seed}",
        robot.dof(),
        planner.device.name()
    );
    if reaching {
        return reach(planner, &check, &mounts, seed);
    }
    let clock = Instant::now();
    let targets = targets(&check, &mounts, seed)?;
    let (points, targets): (Vec<_>, Vec<_>) = targets.into_iter().unzip();
    // What the search asks of one arm, and of two: the arm by itself among the jig and the
    // frame, and each two arms by themselves.
    let mut alone = Vec::with_capacity(arms);
    for &arm in &numbered {
        alone.push(Cell::new(
            check.device.with_robot(&self::robot(&model, &[arm])?)?,
            &scene,
        )?);
    }
    let mut pairs = Vec::new();
    for a in 0..arms {
        for b in a + 1..arms {
            let two = self::robot(&model, &[numbered[a], numbered[b]])?;
            pairs.push((
                (a, b),
                Cell::new(check.device.with_robot(&two)?, &World::default())?,
            ));
        }
    }
    let cell = search::Cell {
        all: planner.scene(),
        alone: alone.iter().map(Cell::scene).collect(),
        pairs: pairs
            .iter()
            .map(|(pair, two)| (*pair, two.scene()))
            .collect(),
    };
    let options = PlanOptions {
        clearance: 0.007,
        rng_seed: 42,
        ..Default::default()
    };
    let effort = search::Effort {
        home: true,
        moves: 400_000,
        schedules,
        chains: 8,
        certified: 8,
        seed,
    };
    let found = search::search(&cell, robot.default_q(), &targets, &options, &effort)?;
    let total = clock.elapsed().as_secs_f64();
    let samples = found.trajectory.sample(HZ)?;
    ensure!(
        check.clear(&samples.positions)?,
        "the schedule collides on replay"
    );
    for (arm, (order, stops)) in found.order.iter().zip(&found.stops).enumerate() {
        let mut rows = samples.positions.chunks_exact(robot.dof()).enumerate();
        let mut tacks = Vec::new();
        for (&tack, stop) in order
            .iter()
            .zip(stops.iter().filter(|stop| stop.dwell > 0.0))
        {
            let (k, q) = rows
                .find(|(_, q)| {
                    check.chains[arm]
                        .iter()
                        .zip(&stop.joints)
                        .all(|(&j, &v)| q[j] == v)
                })
                .with_context(|| format!("arm {} never rested at tack {}", arm + 1, tack + 1))?;
            let tip = robot.ee_pose(q, Hand(arm));
            #[expect(
                clippy::cast_precision_loss,
                reason = "the sample index in a short weld"
            )]
            let arrival = k as f32 * samples.dt;
            tacks.push(format!("{} at {arrival:.3} s", tack + 1));
            ensure!(
                (tip.position + tip.rotation * Vec3::Z * STANDOFF).distance(points[tack]) < 0.001,
                "arm {} misses tack {}",
                arm + 1,
                tack + 1
            );
        }
        println!("arm {}: tacks {}", arm + 1, tacks.join(", "));
    }
    let [legs, tables, anneal, certify] = found.seconds;
    println!(
        "{} tacks, {} legs planned ({} for the arm alone) in {legs:.3} s, tables in {tables:.3} s",
        targets.len(),
        found.legs.0,
        found.legs.1
    );
    println!(
        "{} schedules on each of {} chains in {anneal:.3} s, {} of {} certified in {certify:.3} s",
        effort.schedules, effort.chains, found.certified.0, found.certified.1
    );
    println!(
        "Makespan {:.3} s (simulated {:.1} s), found in {total:.2} s",
        found.trajectory.duration(),
        found.simulated
    );
    println!(
        "Whole schedule clear at 5 ms ({} samples)",
        samples.positions.len() / robot.dof()
    );
    Ok(())
}

#[cfg(test)]
#[path = "common/mod.rs"]
mod common;

#[test]
fn an_arriving_cart_waits_for_a_longer_move_to_cross_its_stop() -> Result<()> {
    let bases = [(0.0, 0.0), (1.12, 0.23)];
    let robot = common::planar_carts(&bases, vec!["cart0".into(), "cart1".into()])?;
    let all = Cell::new(Device::cpu(&robot)?, &World::default())?;
    let one = common::planar_carts(&bases[..1], vec!["cart0".into()])?;
    let one = Cell::new(Device::cpu(&one)?, &World::default())?;
    let cell = search::Cell {
        all: all.scene(),
        alone: vec![one.scene(); 2],
        pairs: vec![((0, 1), all.scene())],
    };
    // The first cart passes the second's stop after the second could already be resting there.
    let targets = [
        search::Target {
            poses: vec![vec![vec![1.4, 0.]], vec![]],
            dwell: 0.0,
        },
        search::Target {
            poses: vec![vec![], vec![vec![0., -0.23]]],
            dwell: 0.5,
        },
    ];
    let effort = search::Effort {
        moves: 0,
        schedules: 0,
        chains: 1,
        certified: 1,
        home: false,
        seed: 1,
    };
    let found = search::search(
        &cell,
        robot.default_q(),
        &targets,
        &PlanOptions::default(),
        &effort,
    )?;
    let clock = found.trajectory.duration();
    let alone = search::search(
        &cell,
        robot.default_q(),
        &targets[..1],
        &PlanOptions::default(),
        &effort,
    )?;
    assert!(
        clock > alone.trajectory.duration() + 0.2,
        "parking across the long move delays the second cart's dwell"
    );
    assert!(
        found.simulated > alone.simulated + 0.2,
        "the search must predict the wait when ranking schedules: {} s with both carts, {} s with one",
        found.simulated,
        alone.simulated
    );
    Ok(())
}

#[test]
fn a_cart_can_wait_at_a_tack_without_welding_it_twice() -> Result<()> {
    let bases = [(-1.0, 0.0), (1.0, 0.0)];
    let robot = common::planar_carts(&bases, vec!["cart0".into(), "cart1".into()])?;
    let all = Cell::new(Device::cpu_threads(&robot, 2)?, &World::default())?;
    let single = common::planar_carts(&bases[..1], vec!["cart0".into()])?;
    let one = Cell::new(all.device.with_robot(&single)?, &World::default())?;
    let cell = search::Cell {
        all: all.scene(),
        alone: vec![one.scene(); 2],
        pairs: vec![((0, 1), all.scene())],
    };

    // Both carts weld the same two points on the rail. The first also has a tack 30 cm
    // off the rail where it can clear the crossing before that tack's weld.
    let tack = |arm: usize, x: f32, y: f32, dwell| {
        let mut poses = vec![vec![]; bases.len()];
        poses[arm].push(vec![x - bases[arm].0, y]);
        search::Target { poses, dwell }
    };
    let targets = [
        tack(0, 0.0, 0.0, 1.0),
        tack(1, -0.3, 0.0, 0.5),
        tack(0, -0.3, 0.0, 0.25),
        tack(1, 0.0, 0.0, 0.25),
        tack(0, 0.0, 0.3, 0.25),
    ];
    let effort = search::Effort {
        home: false,
        moves: 120,
        schedules: 1_000,
        chains: 2,
        certified: 2,
        seed: 1,
    };
    let found = search::search(
        &cell,
        robot.default_q(),
        &targets,
        &PlanOptions::default(),
        &effort,
    )?;
    let side = &targets[4].poses[0][0];
    let dwells: Vec<_> = found.stops[0]
        .iter()
        .filter(|stop| stop.joints == *side)
        .map(|stop| stop.dwell)
        .collect();
    assert_eq!(
        dwells,
        [0.0, targets[4].dwell],
        "the cart steps off the rail, then returns to weld"
    );
    let mut welded: Vec<_> = found.order.into_iter().flatten().collect();
    welded.sort_unstable();
    assert_eq!(
        welded,
        [0, 1, 2, 3, 4],
        "the wait must not consume or repeat a target"
    );
    Ok(())
}
