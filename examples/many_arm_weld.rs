//! Five reBot B601 arms tack-weld an inclined bicycle frame. Each arm dwells at its first tack,
//! moves directly between its tacks and finally parks. Each call to `plan` moves one chain on the
//! assembled robot against the other arms’ ongoing motion. The finished motion is
//! replayed at 5 ms. Refinement tries other visit orders and keeps the shortest clear schedule.
//!
//!   scripts/fetch_rebot.sh
//!   scripts/fetch_bicycle_frame.sh
//!   cargo run --release --example many_arm_weld
//!   cargo run --release --example many_arm_weld -- --cpu --arms 2 --seed 2441
//!   cargo run --release --example many_arm_weld -- --arms 8 --reach
//!
//!   cargo run --release --example many_arm_weld -- --refine 2
//!
//! Move times include planning and timing each leg. The makespan includes travel, welding and waiting. The serial run
//! uses the same tacks and dwell times. The default seed replays the five stations' recorded
//! dwells. Another seed draws new ones from 0.6 to 1.6 s. Reach times include all 50 calls,
//! successful or otherwise. Fetching the bicycle geometry requires uv.

use std::f32::consts::PI;
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use batchplan::rng::Rng;
use batchplan::{
    CollisionModel, Device, Hand, IkOptions, IkProblem, IkSeed, JointLimits, JointState, Obstacle,
    Part, PlanOptions, PlanProblem, Pose, Robot, RobotOptions, SdfOptions, SphereOptions, Timing,
    Trajectory, World, WorldId, Worlds,
};
use glam::{Quat, Vec3};

const ARM: &str = "data/rebot/DM/urdf/ReBot_Arm_DM_torch.urdf";
const FRAME: &str = "data/bicycle/frame.xml";
const DEMO_SEED: u64 = 2441;
const HZ: usize = 200;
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

fn robot(mounts: &[Pose]) -> Result<Robot> {
    let fingers = [("finger_left", 0.013), ("finger_right", -0.013)];
    let started = Instant::now();
    let single = Robot::load(
        ARM,
        &RobotOptions {
            ee_links: vec!["wire_tip".into()],
            lock_joints: fingers.map(|(j, v)| (j.into(), v)).into(),
            spheres: SphereOptions {
                budget: Some(192),
                voxel_size: 0.004,
                ..Default::default()
            },
            sphere_tolerances: [("torch".into(), 0.005)].into(),
            ..Default::default()
        },
    )?;
    let model = single.collision_model();
    println!(
        "Single-arm fit: {} spheres in {:.3} s",
        model.spheres.values().map(Vec::len).sum::<usize>(),
        started.elapsed().as_secs_f64()
    );
    let parts: Vec<_> = mounts
        .iter()
        .enumerate()
        .map(|(i, &base)| Part {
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
        for (name, v) in fingers {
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

fn scene(mounts: &[Pose], robot: &Robot) -> Result<World> {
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
    world.add_always_touching(robot);
    Ok(world)
}

// Frame coordinates in metres and the six taught joint angles at the original pedestal.
#[derive(serde::Deserialize)]
struct Site {
    name: String,
    point: Vec3,
    joints: [f32; 6],
    dwell_ticks: usize,
    extra_pedestal: Option<usize>,
}

struct Cell {
    device: Device,
    worlds: Worlds,
    chains: Vec<Vec<usize>>,
}

impl Cell {
    fn new(device: Device, world: &World) -> Result<Self> {
        let worlds = device.upload(std::slice::from_ref(world))?;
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
}

#[derive(Clone)]
struct Tack {
    point: Vec3,
    joints: Vec<f32>,
    dwell: usize,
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

fn routes(cell: &Cell, mounts: &[Pose], seed: u64) -> Result<Vec<Vec<Tack>>> {
    let robot = cell.device.robot();
    let mut rng = Rng::new(seed);
    let mut rest = robot.default_q().to_vec();
    let mut routes: Vec<Vec<Tack>> = (0..mounts.len()).map(|_| Vec::new()).collect();
    let stations: [Vec<Site>; 5] = serde_json::from_str(include_str!("many_arm_weld/tacks.json"))?;
    for (station, sites) in stations.iter().enumerate() {
        for site in sites {
            let point = jig().position + jig().rotation * site.point;
            // Each extra pedestal serves a distinct set of bosses or cable stops. Splitting
            // adjacent tacks on a single tube can leave two idle torches blocking one another.
            let candidates = if mounts.len() >= 5 {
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
            let mut assigned = false;
            for arm in candidates {
                let mut q = if routes[arm].is_empty() {
                    rest.clone()
                } else {
                    robot.default_q().to_vec()
                };
                if let Some(last) = routes[arm].last() {
                    for (&j, &v) in cell.chains[arm].iter().zip(&last.joints) {
                        q[j] = v;
                    }
                }
                let mut nominal = q.clone();
                for (&j, v) in cell.chains[arm].iter().zip(site.joints) {
                    nominal[j] = v;
                }
                let tip = robot.ee_pose(&nominal, Hand(arm));
                let error = (tip.position + tip.rotation * Vec3::Z * STANDOFF).distance(point);
                let taught_here = error < 0.0008 && cell.clear(&nominal)?;
                let solution = if taught_here {
                    Some(site.joints.to_vec())
                } else {
                    weld_pose(cell, arm, point, mounts[arm], &q)?
                };
                if let Some(joints) = solution {
                    if routes[arm].is_empty() {
                        for (&j, &v) in cell.chains[arm].iter().zip(&joints) {
                            rest[j] = v;
                        }
                    }
                    routes[arm].push(Tack {
                        point,
                        joints,
                        dwell: (if seed == DEMO_SEED {
                            site.dwell_ticks
                        } else {
                            12 + (rng.next_u64() % 21) as usize
                        }) * HZ
                            / 20,
                    });
                    assigned = true;
                    break;
                }
            }
            ensure!(
                assigned,
                "no arm can reach {} at station {}",
                site.name,
                station + 1
            );
        }
    }
    Ok(routes)
}

#[derive(Clone)]
struct Move {
    arm: usize,
    start: usize,
    finish: usize,
    ms: f64,
    waited: bool,
}

#[derive(Clone)]
struct Schedule {
    moves: Vec<Move>,
    end: usize,
    plan_ms: f64,
    visits: usize,
}

// Each order owns one controller clock. A weld release submits a new goal with the other
// joints' current command, including the time it has already run.
struct Events<'a> {
    routes: &'a [Vec<Tack>],
    start: Vec<f32>,
    next: Vec<usize>,
    ready: Vec<usize>,
    command: Option<(Trajectory, usize)>,
    blocked: Vec<bool>,
    singles: bool,
    schedule: Schedule,
    serial: bool,
}

impl<'a> Events<'a> {
    fn new(cell: &Cell, routes: &'a [Vec<Tack>], serial: bool) -> Self {
        let mut start = cell.device.robot().default_q().to_vec();
        let mut ready = vec![0; routes.len()];
        for (a, route) in routes.iter().enumerate() {
            if let Some(t) = route.first() {
                for (&j, &v) in cell.chains[a].iter().zip(&t.joints) {
                    start[j] = v;
                }
                ready[a] = t.dwell + if serial { 0 } else { a * 3 * HZ / 20 };
            }
        }
        Self {
            routes,
            start,
            next: vec![0; routes.len()],
            ready,
            command: None,
            blocked: vec![false; routes.len()],
            singles: false,
            serial,
            schedule: Schedule {
                moves: vec![],
                end: 0,
                plan_ms: 0.,
                visits: 0,
            },
        }
    }

    fn event(&self, cell: &Cell) -> Option<(Vec<usize>, usize, PlanProblem)> {
        let active = (0..self.routes.len())
            .filter(|&i| !self.blocked[i] && self.next[i] < self.routes[i].len());
        let arm = active.min_by_key(|&i| {
            if self.serial {
                (i, 0)
            } else {
                (self.ready[i], i)
            }
        })?;
        let k = self.next[arm];
        let time = if self.serial {
            self.schedule.end + self.routes[arm][k].dwell
        } else {
            self.ready[arm].max(self.command.as_ref().map_or(0, |(_, at)| *at))
        };
        let mut q = self.start.clone();
        let mut ongoing = None;
        if let Some((running, epoch)) = &self.command {
            let elapsed = (time - epoch) as f32 / HZ as f32;
            let mut state = JointState::new(q.len());
            running.at(elapsed, &mut state);
            q = state.position;
            if elapsed < running.duration() {
                ongoing = Some((running.clone(), elapsed));
            }
        }
        let mut arms = vec![arm];
        if !self.serial && !self.singles && ongoing.is_none() {
            arms.extend((0..self.routes.len()).filter(|&i| {
                i != arm
                    && !self.blocked[i]
                    && self.next[i] < self.routes[i].len()
                    && self.ready[i] <= time
            }));
        }
        let mut goal = q.clone();
        let mut busy = vec![true; q.len()];
        for &a in &arms {
            for (c, &j) in cell.chains[a].iter().enumerate() {
                goal[j] = self.routes[a]
                    .get(self.next[a] + 1)
                    .map_or_else(|| cell.device.robot().default_q()[j], |t| t.joints[c]);
                busy[j] = false;
            }
        }
        let hold = busy
            .iter()
            .enumerate()
            .filter_map(|(j, &held)| held.then_some(j))
            .collect();
        Some((
            arms,
            time,
            PlanProblem {
                hold,
                ongoing,
                ..PlanProblem::new(q, goal)
            },
        ))
    }

    fn accept(
        &mut self,
        cell: &Cell,
        arms: &[usize],
        time: usize,
        path: Trajectory,
        ms: f64,
    ) -> Result<()> {
        let samples = path.sample(HZ as f32)?;
        ensure!(
            cell.clear(&samples.positions)?,
            "planned motion collides on replay"
        );
        let robot = cell.device.robot();
        let n = robot.dof();
        let initial = path.start();
        let goal = path.end();
        for &arm in arms {
            let chain = &cell.chains[arm];
            let k = self.next[arm];
            let tip = robot.ee_pose(&initial, Hand(arm));
            ensure!(
                (tip.position + tip.rotation * Vec3::Z * STANDOFF)
                    .distance(self.routes[arm][k].point)
                    < 0.001,
                "arm {} missed tack {}",
                arm + 1,
                k + 1
            );
            let moving = |row: &[f32], at: &[f32]| chain.iter().any(|&j| row[j] != at[j]);
            let begin = samples
                .positions
                .chunks_exact(n)
                .position(|q| moving(q, &initial))
                .unwrap_or(0)
                .saturating_sub(1);
            let finish = samples
                .positions
                .chunks_exact(n)
                .rposition(|q| moving(q, &goal))
                .map_or(0, |i| i + 1);
            let end = time + finish;
            self.schedule.moves.push(Move {
                arm,
                start: time + begin,
                finish: end,
                ms,
                waited: !self.serial && time + begin > self.ready[arm] + 1,
            });
            self.schedule.end = self.schedule.end.max(end);
            self.schedule.visits += 1;
            self.next[arm] += 1;
            if let Some(t) = self.routes[arm].get(k + 1) {
                self.ready[arm] = end + t.dwell;
            }
        }
        self.schedule.plan_ms += ms;
        self.blocked.fill(false);
        self.singles = false;
        self.command = Some((path, time));
        Ok(())
    }
}

fn schedules(
    planner: &Cell,
    check: &Cell,
    orders: &[Vec<Vec<Tack>>],
    serial: bool,
    until: Option<Instant>,
) -> Result<Vec<Result<Schedule>>> {
    let mut events: Vec<_> = orders
        .iter()
        .map(|r| Events::new(planner, r, serial))
        .collect();
    let mut stopped: Vec<Option<anyhow::Error>> = (0..orders.len()).map(|_| None).collect();
    loop {
        let mut jobs = vec![];
        let mut requests = vec![];
        for (i, e) in events.iter().enumerate() {
            if stopped[i].is_none()
                && let Some((a, t, p)) = e.event(planner)
            {
                jobs.push((i, a, t));
                requests.push(p);
            }
        }
        if jobs.is_empty() {
            break;
        }
        if until.is_some_and(|d| Instant::now() >= d) {
            for (i, _, _) in jobs {
                stopped[i] = Some(anyhow::anyhow!("refinement deadline reached"));
            }
            break;
        }
        let now = Instant::now();
        let options = PlanOptions {
            clearance: 0.007,
            rng_seed: 42,
            time_budget: until.map(|d| d.saturating_duration_since(now)),
            ..Default::default()
        };
        let plans = batchplan::plan(&planner.device, &planner.worlds, &requests, &options)?;
        let ms = now.elapsed().as_secs_f64() * 1000.;
        for ((i, arms, time), answer) in jobs.into_iter().zip(plans.iter()) {
            let e = &mut events[i];
            match answer {
                Ok(a) => {
                    let t = match a.trajectory {
                        Some(t) => t.clone(),
                        None => {
                            Trajectory::time(planner.device.robot(), a.path, &Timing::default())?
                        }
                    };
                    if let Err(why) = e.accept(check, &arms, time, t, ms) {
                        stopped[i] = Some(why);
                    }
                }
                Err(_) if arms.len() > 1 => e.singles = true,
                Err(why) => {
                    e.blocked[arms[0]] = true;
                    if e.serial
                        || !(0..e.routes.len())
                            .any(|a| !e.blocked[a] && e.next[a] < e.routes[a].len())
                    {
                        stopped[i] = Some(anyhow::anyhow!(
                            "arm {} at {:.3} s: {why}",
                            arms[0] + 1,
                            time as f64 / HZ as f64
                        ));
                    }
                }
            }
        }
    }
    Ok(events
        .into_iter()
        .zip(stopped)
        .map(|(e, why)| {
            if let Some(why) = why {
                return Err(why);
            }
            if let Some((last, _)) = e.command {
                ensure!(
                    last.end()
                        .iter()
                        .zip(planner.device.robot().default_q())
                        .all(|(a, b)| (a - b).abs() < 1e-5),
                    "an arm missed park"
                );
            }
            Ok(e.schedule)
        })
        .collect())
}

fn first(planner: &Cell, check: &Cell, jobs: &[Vec<Tack>], serial: bool) -> Result<Schedule> {
    schedules(planner, check, &[jobs.to_vec()], serial, None)?.remove(0)
}

// Keep the initial tack and the same park. The first alternative always visits the nearest
// remaining joint goal. Later alternatives exchange two visits on each eligible route.
fn alternative(jobs: &[Vec<Tack>], k: usize, rng: &mut Rng) -> Vec<Vec<Tack>> {
    let mut out = jobs.to_vec();
    for route in &mut out {
        if route.len() < 3 {
            continue;
        }
        if k == 0 {
            for t in 1..route.len() - 1 {
                let travel = |i: usize| {
                    route[t - 1]
                        .joints
                        .iter()
                        .zip(&route[i].joints)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max)
                };
                let nearest = (t..route.len())
                    .min_by(|&a, &b| travel(a).total_cmp(&travel(b)))
                    .expect("a remaining tack");
                route.swap(t, nearest);
            }
        } else {
            let i = 1 + rng.next_u64() as usize % (route.len() - 1);
            let j = 1 + rng.next_u64() as usize % (route.len() - 1);
            route.swap(i, j);
        }
    }
    out
}

fn refinement(
    planner: Arc<Cell>,
    check: Arc<Cell>,
    jobs: Vec<Vec<Tack>>,
    mut best: Schedule,
    budget: Duration,
) -> Result<(Schedule, Vec<Vec<Tack>>)> {
    if budget.is_zero() {
        return Ok((best, jobs));
    }
    let until = Instant::now()
        .checked_add(budget)
        .context("refinement deadline exceeds clock range")?;
    let (send, receive) = mpsc::channel();
    let mut selected = jobs.clone();
    std::thread::spawn(move || {
        let work = || -> Result<()> {
            let mut rng = Rng::new(42);
            let mut index = 0;
            while Instant::now() < until {
                let orders: Vec<_> = (index..index + 4)
                    .map(|k| alternative(&jobs, k, &mut rng))
                    .collect();
                index += orders.len();
                let answers = schedules(
                    &planner,
                    &check,
                    &orders,
                    /* serial */ false,
                    Some(until),
                )?;
                for (order, answer) in orders.into_iter().zip(answers) {
                    if let Ok(result) = answer
                        && (Instant::now() >= until || send.send(Ok((result, order))).is_err())
                    {
                        return Ok(());
                    }
                }
            }
            Ok(())
        };
        if let Err(error) = work() {
            let _ = send.send(Err(error));
        }
    });
    while let Ok(candidate) = receive.recv_timeout(until.saturating_duration_since(Instant::now()))
    {
        let (candidate, order) = candidate?;
        if candidate.end < best.end {
            best = candidate;
            selected = order;
        }
    }
    Ok((best, selected))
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
                check.clear(&t.sample(HZ as f32)?.positions)?,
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
    let mut refine = Duration::ZERO;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cpu" => cpu = true,
            "--reach" => reaching = true,
            "--refine" => {
                let seconds = args.next().context("--refine needs seconds")?.parse()?;
                refine =
                    Duration::try_from_secs_f64(seconds).context("invalid refinement budget")?;
            }
            "--seed" => seed = args.next().context("--seed needs an integer")?.parse()?,
            "--arms" => arms = args.next().context("--arms needs a count")?.parse()?,
            _ => bail!(
                "unknown argument {arg} (use --cpu, --reach, --refine SECONDS, --arms N or --seed K)"
            ),
        }
    }
    ensure!((2..=8).contains(&arms), "--arms must be 2 to 8");
    ensure!(
        Path::new(ARM).is_file() && Path::new(FRAME).is_file(),
        "missing welding cell data; run scripts/fetch_rebot.sh and scripts/fetch_bicycle_frame.sh from the repository root"
    );
    let mounts = mounts(arms);
    let robot = robot(&mounts)?;
    let world = scene(&mounts, &robot)?;
    let check = Arc::new(Cell::new(Device::cpu(&robot)?, &world)?);
    let planner = if cpu {
        Arc::clone(&check)
    } else {
        Arc::new(Cell::new(Device::gpu(&robot)?, &world)?)
    };
    println!(
        "{arms} arms, {} joints, {}, seed {seed}",
        robot.dof(),
        planner.device.name()
    );
    if reaching {
        return reach(&planner, &check, &mounts, seed);
    }
    let clock = Instant::now();
    let jobs = routes(&check, &mounts, seed)?;
    let parallel = first(&planner, &check, &jobs, /* serial */ false)?;
    println!(
        "First plan {:.2} ms, makespan {:.3} s",
        clock.elapsed().as_secs_f64() * 1000.0,
        parallel.end as f64 / HZ as f64
    );
    let (parallel, selected) = refinement(
        Arc::clone(&planner),
        Arc::clone(&check),
        jobs,
        parallel,
        refine,
    )?;
    let total_ms = clock.elapsed().as_secs_f64() * 1000.0;
    let serial = first(&planner, &check, &selected, /* serial */ true)?;
    let mut overlaps = 0;
    let mut waits = 0;
    let mut range = (f64::INFINITY, 0.0_f64);
    for m in &parallel.moves {
        let overlapped = parallel
            .moves
            .iter()
            .any(|other| other.arm != m.arm && other.start < m.finish && m.start < other.finish);
        let travel = if overlapped { "overlapped" } else { "solo" };
        let dispatch = if m.waited { "waited" } else { "on time" };
        println!(
            "arm {} at {:.3} s: {:.2} ms, {travel}, {dispatch}",
            m.arm + 1,
            m.start as f64 / HZ as f64,
            m.ms
        );
        overlaps += usize::from(overlapped);
        waits += usize::from(m.waited);
        range = (range.0.min(m.ms), range.1.max(m.ms));
    }
    println!(
        "{} tacks, {} moves, {overlaps} overlaps, {waits} waits",
        parallel.visits,
        parallel.moves.len()
    );
    println!(
        "Makespan {:.3} s, one arm at a time {:.3} s",
        parallel.end as f64 / HZ as f64,
        serial.end as f64 / HZ as f64
    );
    println!(
        "Planning {total_ms:.2} ms total, selected legs {:.2} ms, {:.2} to {:.2} ms per move",
        parallel.plan_ms, range.0, range.1
    );
    println!(
        "Whole composed motion clear at 5 ms ({} samples)",
        parallel.end + 1
    );
    Ok(())
}

#[cfg(test)]
#[path = "common/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use super::*;

    fn cross(bases: &[(f32, f32)]) -> Result<Schedule> {
        let robot = common::planar_carts(bases, vec!["cart0".into(), "cart1".into()])?;
        let device = Device::cpu(&robot)?;
        let cell = Cell::new(device, &World::default())?;
        let mut routes = vec![];
        for (arm, goal) in [[1.0, 0.0], [0.0, 1.0]].into_iter().enumerate() {
            let mut q = robot.default_q().to_vec();
            let mut route = vec![];
            let release = HZ - arm * 3 * HZ / 20 + usize::from(arm == 1 && bases[1].1 < 0.);
            for (joints, dwell) in [([0.0, 0.0], release), (goal, HZ)] {
                for (&j, &v) in cell.chains[arm].iter().zip(&joints) {
                    q[j] = v;
                }
                let tip = robot.ee_pose(&q, Hand(arm));
                route.push(Tack {
                    point: tip.position + tip.rotation * Vec3::Z * STANDOFF,
                    joints: joints.to_vec(),
                    dwell,
                });
            }
            routes.push(route);
        }
        first(&cell, &cell, &routes, /* serial */ false)
    }

    #[test]
    fn crossing_in_flight_waits_until_clear() -> Result<()> {
        let run = cross(&[(-0.5, 0.0), (0.0, -0.5)])?;
        assert!(
            run.moves[1].waited,
            "the two tool spheres cross at the same time"
        );
        assert_eq!(
            run.visits, 4,
            "both arms must finish both tacks and park after waiting"
        );
        Ok(())
    }

    #[test]
    fn separated_travel_keeps_both_schedules() -> Result<()> {
        let run = cross(&[(-0.5, 0.0), (0.0, 0.5)])?;
        assert_eq!(
            run.moves[0].start, run.moves[1].start,
            "both arms must leave as soon as their dwell ends"
        );
        assert_eq!(
            run.visits, 4,
            "both arms must finish both tacks during the composed schedule"
        );
        Ok(())
    }
}
