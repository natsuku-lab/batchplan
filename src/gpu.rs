//! wgpu backend: one WGSL source runs on Vulkan (AMD, NVIDIA, Intel), Metal and DX12.

use std::any::Any;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use wgpu::util::DeviceExt;

use crate::constraint::{CONSTRAINT_WEIGHT, Region};
use crate::cpu::{self, CpuWorlds};
use crate::device::{Backend, CollisionWeights, Evaluation, Worlds};
use crate::edges::Search;
use crate::error::{Error, Result};
use crate::ik::{IkBatch, IkSettings};
use crate::lanes::Lanes;
use crate::robot::{CLUSTER_SIZE, JointKind, Robot};
use crate::sdf::{self, DepthImage, Layout, Occlusion, Occupancy, RobotMask, SdfGrid, Weighing};
use crate::trajopt::{self, LINE_SEARCH, MAX_HISTORY, PlanSettings};
use crate::types::{JointPaths, WorldId};
use crate::world::{self, Shape, World};

const WORKGROUP: u32 = 64;
const _: () = assert!(
    LINE_SEARCH.len() <= 4,
    "traj_search prices the line-search steps in the components of one vec4"
);
/// Robots with at most this many pairs of links checked for self-collision get one block of
/// generated code per pair, with every frame in private variables; more pairs place frames in
/// `aux` (or `wg_frames`) and loop over the pairs buffer, so the code grows with links rather
/// than pairs.
const UNROLLED_LINK_PAIRS: usize = 64;
/// Floats stored per used link when frames live in `aux` or `wg_frames`: world bounding sphere
/// center (3), the first two rotation columns (6; the third is their cross product), and
/// translation (3).
const FRAME_FLOATS: usize = 12;
/// Lanes per configuration in the collision kernels built for small batches (`LANES` in
/// kernels.wgsl).
const SHARED_LANES: u32 = 8;
const _: () = assert!(
    SHARED_LANES <= 8 && SHARED_LANES.is_power_of_two(),
    "subgroup reductions unroll shifts 4, 2 and 1"
);
/// Invocations a collision dispatch should reach: batches that reach it with one lane per
/// configuration use the single-lane kernels.
const LANE_TARGET: usize = 1 << 15;

/// Lanes per configuration for a dispatch of `configurations`.
fn lanes_for(configurations: usize) -> u32 {
    if configurations * (SHARED_LANES as usize) <= LANE_TARGET {
        SHARED_LANES
    } else {
        1
    }
}

/// IK configurations per collision sphere up to which single-arm IK that pushes away from
/// obstacles keeps `SHARED_LANES` lanes past the `lanes_for` bound: 64 with subgroup reductions
/// (`lanes_subgroup.wgsl`) and 25 with workgroup-memory barriers (`lanes_workgroup.wgsl`).
const IK_SHARED_PER_SPHERE: usize = 25;
const IK_SHARED_PER_SPHERE_SUBGROUP: usize = 64;

/// Lanes per configuration for IK that pushes away from obstacles, on `configurations` of `robot`.
///
/// Lanes split a configuration's sphere checks, while lane 0 solves the least-squares step (and on
/// register-frame robots every lane runs kinematics). Measured with one lane and eight subgroup
/// lanes on screening (keeping `lanes_for` on refinement) in tabletop clutter across 1–5 UR5e arms
/// (all hands and one hand named) and 399-sphere Panda on an M4 Pro (Metal) and a Radeon 8060S
/// (RADV):
/// - One arm keeps eight lanes to 64 configurations per sphere with subgroups (25 without),
///   taking 17% less time on M4 Pro and 27% less on Radeon at 300 targets of 399 spheres while
///   switching to one lane by 1,000 targets (160/sphere) where one lane wins on M4 Pro.
/// - Two arms keep eight lanes to `25 * hands / 2` configurations per sphere (25 for two named
///   hands, preserving 7–15% Radeon wins on 398-sphere two-arm IK; 12 for one named hand, cutting
///   M4 Pro by 10–29% and Radeon by 5–18% where unmoved arms' spheres are masked).
/// - Three or more arms (or three+ hands on one arm) fall straight to `lanes_for`: past 4,096
///   configurations, one-lane screening beat eight subgroup lanes on every 3–5 arm batch on both
///   GPUs, cutting latency by 14–61% on M4 Pro and 19–75% on Radeon.
fn ik_lanes(configurations: usize, robot: &Robot, subgroups: bool) -> u32 {
    let arms = robot.hands().max(robot.dof() / 6);
    let per_sphere = match arms {
        0 | 1 => {
            if subgroups {
                IK_SHARED_PER_SPHERE_SUBGROUP
            } else {
                IK_SHARED_PER_SPHERE
            }
        }
        2 => IK_SHARED_PER_SPHERE * robot.hands() / 2,
        _ => 0,
    };
    if configurations <= per_sphere * robot.spheres.len() {
        SHARED_LANES
    } else {
        lanes_for(configurations)
    }
}
/// Storage buffers in bind group 0: bindings 1..=9 are read-only, 10..=12 read-write (see
/// kernels.wgsl).
const READ_ONLY_STORAGE: u32 = 9;
const READ_WRITE_STORAGE: u32 = 3;
/// Upper bounds on work per queue submission, to stay clear of driver watchdogs.
const EVAL_CHUNK: usize = 1 << 18;
const IK_ITERS_PER_SUBMIT: u32 = 16;
/// Steps of IK per pass and per submission at most, however few items take them: a step of a
/// batch too small to fill the GPU takes as long as one of a batch that does.
const IK_MOST_STEPS: u32 = 64;
const IK_CHUNK: usize = 1 << 16;
/// The largest general buffer kept for later calls, how many are, and their combined byte cap.
/// Together with the single kept frames buffer (`KEPT_FRAMES_BYTES`), total kept memory per device
/// stays capped at 20 MiB (`SPARE_TOTAL_BYTES` + `KEPT_FRAMES_BYTES`). In 3-round alternated A/B
/// runs on an M4 Pro (Metal) and a Radeon 8060S (RADV) across `latency` and cluttered `trajopt`,
/// raising the cap to 24 MiB or 80 MiB produced no measurable gain over 20 MiB.
const SPARE_BYTES: u64 = 1 << 20;
const SPARE_BUFFERS: usize = 64;
const SPARE_TOTAL_BYTES: u64 = 1 << 22;
/// Threshold below which uploaded host buffers reuse spare GPU storage via `queue.write_buffer`
/// rather than `create_buffer_init` (output-only and staging buffers reuse up to `SPARE_BYTES`).
const SMALL_UPLOAD_BYTES: u64 = 1 << 16;
/// What the buffers of stored frames are made for (`aux`, where frames live there): the one kind
/// past `SPARE_BYTES` a device keeps, one buffer of it, up to `KEPT_FRAMES_BYTES`.
const FRAMES_USAGE: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST);
/// The largest frames buffer kept: the power of two above the largest of the calls where keeping
/// one was measured to pay, `evaluate` of 8,192 configurations of two Pandas (9 MiB), `trajopt` of
/// 256 four-seed Panda plans (13.9 MiB) and `evaluate` of 4,096 of four UR5es (6 MiB) and of eight
/// (12 MiB), and far below what a trajectory chunk at the binding limit asks for. Kept, the
/// evaluate calls took 1.52, 1.51 and 5.43 ms on an M4 Pro where a buffer made for each call took
/// 1.73, 1.72 and 5.76 (four rounds alternated); on a Radeon 8060S as long.
const KEPT_FRAMES_BYTES: u64 = 1 << 24;
/// Upper bounds on trajectory optimization rounds per queue submission: bounded by sphere-samples
/// (`TRAJ_SPHERE_SAMPLES_PER_SUBMIT`) so a full `TRAJ_CHUNK` (8,192 paths, 516,096 samples) of a
/// dense robot stays far below driver watchdogs (measured single submission: 34.5 ms on 399-sphere
/// Panda and 156.5 ms on 1,020-sphere two-UR5e on M4 Pro; 18.3 ms and 61.9 ms on Radeon 8060S,
/// versus ~1.1-5.0 s if 32 rounds ran in one submission) while medium Panda batches coalesce up to
/// `TRAJ_MOST_ITERS` rounds when no deadline is set (`TRAJ_ITERS_PER_SUBMIT` with a deadline).
const TRAJ_ITERS_PER_SUBMIT: u32 = 8;
const TRAJ_MOST_ITERS: u32 = 32;
const TRAJ_SPHERE_SAMPLES_PER_SUBMIT: usize = 128_000_000;
const TRAJ_CHUNK: usize = 1 << 13;

/// Rounds of trajectory optimization packed into one queue submission, bounded by
/// `TRAJ_SPHERE_SAMPLES_PER_SUBMIT` across `samples` and `spheres` so large high-sphere chunks
/// cannot stall the GPU past driver watchdogs.
fn traj_iters_per_submit(samples: usize, spheres: usize, has_deadline: bool) -> u32 {
    let work = samples.saturating_mul(spheres.max(1)).max(1);
    let most = if has_deadline {
        TRAJ_ITERS_PER_SUBMIT
    } else {
        TRAJ_MOST_ITERS
    };
    (TRAJ_SPHERE_SAMPLES_PER_SUBMIT / work).clamp(1, most as usize) as u32
}

/// A `vec4<f32>` on the shader side.
type Vec4 = [f32; 4];

/// Declares a struct shared with the kernels once: the `#[repr(C)]` Rust struct and its WGSL
/// declaration come from the same field list, so host and shader layouts cannot drift apart.
/// Field types must also be WGSL type names (`u32`, `i32`, `f32` or `Vec4`).
macro_rules! shader_struct {
    ($(#[$doc:meta])* $rust:ident => $wgsl:ident { $($field:ident: $ty:ident),* $(,)? }) => {
        $(#[$doc])*
        #[repr(C)]
        #[derive(Clone, Copy, Default, Pod, Zeroable)]
        struct $rust {
            $($field: $ty),*
        }

        impl $rust {
            const WGSL: &'static str =
                concat!("struct ", stringify!($wgsl), " {\n", $("    ", stringify!($field), ": ", stringify!($ty), ",\n",)* "}\n");
        }
    };
}

shader_struct! {
    /// Per-call constants (`P` in kernels.wgsl).
    GpuParams => Params {
        n_dof: u32, n_items: u32, points: u32, iterations: u32,
        w_world: f32, w_self: f32, margin: f32, self_margin: f32,
        acceleration_weight: f32, velocity_weight: f32, initial_step: f32, history: u32,
        damping: f32, rotation_weight: f32, max_step: f32, collision_step: f32,
        samples: u32, constraints: u32, constraint_weight: f32, held: u32,
        per_target: u32, first_seed: u32, kept: u32, chosen: u32,
        position_tolerance: f32, rotation_tolerance: f32, frames_offset: u32, frozen_offset: u32,
    }
}

shader_struct! {
    /// One kinematic link: joint origin rotation columns (`c0.w` holds the link's self-collision
    /// buffer) and translation, and joint axis. A moving joint's value is its curve of `q[dof]`,
    /// `trans.w + axis.w x + curve.x x² + curve.y x³ + curve.z x⁴` (`x` itself unless it mimics
    /// another joint). `bound` is the sphere (center in the link frame, radius) around the link's
    /// collision spheres and their self-collision buffers, which are spheres
    /// `first_sphere..first_sphere + n_spheres`.
    /// `parent` packs the parent link index in its low 16 bits (`0xffff` at a root) and the
    /// link's compact frame slot in its high 16 bits; `joint_info` packs the joint kind in its low
    /// two bits (`0` fixed, `1` revolute, `2` prismatic) and its DOF above them, used when frames
    /// live in `aux` or `wg_frames`.
    GpuLink => Link {
        c0: Vec4, c1: Vec4, c2: Vec4, trans: Vec4, axis: Vec4, curve: Vec4, bound: Vec4,
        first_sphere: u32, n_spheres: u32, parent: u32, joint_info: u32,
    }
}

shader_struct! {
    /// Collision sphere: center xyz and radius in `c`, plus `self_buf` for self-collision.
    /// Per-link spatial cluster bounding spheres follow the links' spheres in the same buffer
    /// (`self_buf` zero, radius already including any positive self-collision buffer).
    GpuSphere => Sphere { c: Vec4, self_buf: f32, pad0: u32, pad1: u32, pad2: u32 }
}

shader_struct! {
    /// One step of building a grid (`G` in grids.wgsl). The grid: `origin` (w: the voxel size) and
    /// `nx * ny * nz = points` points. A depth image: the camera's position, the rows of its
    /// rotation's inverse (`to_camera*`) and its columns (`from_camera*`), the intrinsics (fx, fy,
    /// cx, cy), its size, whether a robot mask is given, what hidden space is (`behind`) and how
    /// far behind a surface the band reaches (`band`). `map` marks a map update. A transform pass
    /// runs along the `lines` of `axis`.
    GpuGridParams => GridParams {
        origin: Vec4, camera: Vec4, intrinsics: Vec4,
        to_camera0: Vec4, to_camera1: Vec4, to_camera2: Vec4,
        from_camera0: Vec4, from_camera1: Vec4, from_camera2: Vec4,
        nx: u32, ny: u32, nz: u32, points: u32,
        axis: u32, lines: u32, width: u32, height: u32,
        has_robot: u32, behind: u32, map: u32, band: f32,
    }
}

/// Obstacle kinds as stored in `GpuObstacle::center.w`.
const CUBOID: u32 = 0;
const SPHERE: u32 = 1;
const CYLINDER: u32 = 2;
const CAPSULE: u32 = 3;
const SDF: u32 = 4;

shader_struct! {
    /// `center.w` is the kind (`CUBOID`, `SPHERE`, ...). `half` holds the half extents of a cuboid,
    /// the radius (x) and half height or half length (y) of the round kinds, or a distance grid's
    /// origin (xyz) and voxel size (w). r0..r2 are the world-from-local rotation columns; a grid's
    /// `r1.w` is what its values outside its box may lie below the distance to it. A grid
    /// has `nx * ny * nz` points, two per `world_data` word from word `grid`. The links that may
    /// touch the obstacle are a bit set in `world_data` from word `r0.w` (a float, exact below
    /// 2^24, since touch sets come first): its length in words, then link `l` bit `l % 32` of the
    /// `l / 32`-th word. Word 0 holds no set, so `r0.w` is 0 when no link may touch the obstacle.
    /// Per-link guarded clearances (`Touch::clearance`) sit in `world_data` from word `r2.w` (0
    /// when none): its length in links, then `bitcast<u32>(clearance)` per link (`FAR` where
    /// unguarded).
    GpuObstacle => Obstacle {
        center: Vec4, half: Vec4, r0: Vec4, r1: Vec4, r2: Vec4,
        nx: u32, ny: u32, nz: u32, grid: u32,
    }
}

/// Rounds of a loop written out at most: longer ones stay loops.
const WRITTEN_OUT: usize = 32;

/// `source` with its loops of a known count written out: the body of each `for (var x = 0u; x <
/// count; x++) {` once per round, with `x` its number, where `count` is a number, the joints (`n`,
/// `P.n_dof` or `MAX_DOF`: `dof`), `DOF4` (`dof.div_ceil(4)`), `STAGED` or `STAGES`
/// (`staged_joints`), `HANDS` (`hands`) or `LINE_STEPS`, up to `WRITTEN_OUT`, and the body neither
/// breaks nor continues. Written out, every index into the kernels' private arrays over the joints
/// is a constant, so they stay in registers: Metal and RADV do not unroll these loops themselves,
/// even with constant counts and no loop counters. With them left as loops, plans of 16 problems
/// took 1.34-1.36x as long on a Radeon 8060S and IK of up to 100 targets 1.03-1.14x on an M4 Pro;
/// with only the stacked hands' loops over four joints to a vector (`DOF4`) left, IK of two hands
/// that share joints took 1.04-1.07x on the M4 Pro (six rounds alternated with this build). The
/// source keeps its loops, to read beside `cpu.rs`.
fn loops_written_out(source: &str, dof: usize, hands: usize, staged: usize) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let count = |bound: &str| {
        let rounds = match bound {
            "n" | "P.n_dof" | "MAX_DOF" => dof,
            "DOF4" => dof.div_ceil(4),
            "STAGED" => staged,
            "STAGES" => dof.div_ceil(staged),
            "HANDS" => hands,
            "LINE_STEPS" => LINE_SEARCH.len(),
            literal => literal.strip_suffix('u')?.parse().ok()?,
        };
        (rounds <= WRITTEN_OUT).then_some(rounds)
    };
    let mut out = String::with_capacity(source.len() * 2);
    write_out(&lines, &count, &mut out);
    out
}

/// The variable and rounds of a loop [`loops_written_out`] writes out, from its first line.
fn counted<'a>(line: &'a str, count: &dyn Fn(&str) -> Option<usize>) -> Option<(&'a str, usize)> {
    let rest = line.trim_start().strip_prefix("for (var ")?;
    let (variable, rest) = rest.split_once(" = 0u; ")?;
    let rest = rest.strip_prefix(variable)?.strip_prefix(" < ")?;
    let (bound, rest) = rest.split_once("; ")?;
    (rest == format!("{variable}++) {{")).then_some((variable, count(bound)?))
}

/// `text` with `name`, where it stands alone (no letter, digit, underscore or member dot beside
/// it), replaced by `value`, appended to `out`.
fn renamed(text: &str, name: &str, value: &str, out: &mut String) {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut from = 0;
    while let Some(found) = text[from..].find(name) {
        let (start, end) = (from + found, from + found + name.len());
        let before = text[..start].chars().next_back();
        let alone = !before.is_some_and(|c| word(c) || c == '.')
            && !text[end..].chars().next().is_some_and(word);
        out.push_str(&text[from..start]);
        out.push_str(if alone { value } else { name });
        from = end;
    }
    out.push_str(&text[from..]);
}

/// [`loops_written_out`] for `lines`, appended to `out`; `count` gives a bound's rounds.
fn write_out(lines: &[&str], count: &dyn Fn(&str) -> Option<usize>, out: &mut String) {
    let depth = |line: &str| {
        let braces = |brace: char| line.chars().filter(|&c| c == brace).count() as isize;
        braces('{') - braces('}')
    };
    let mut at = 0;
    while at < lines.len() {
        let line = lines[at];
        at += 1;
        let Some((variable, rounds)) = counted(line, count) else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        // The body: the lines up to the brace that closes the loop.
        let (first, mut open) = (at, 1);
        while open > 0 {
            open += depth(lines[at]);
            at += 1;
        }
        let (body, close) = (&lines[first..at - 1], lines[at - 1]);
        let mut inner = String::new();
        write_out(body, count, &mut inner);
        let leaves = |l: &&str| l.contains("break;") || l.contains("continue;");
        if body.iter().any(leaves) {
            out.extend([line, "\n", &inner, close, "\n"]);
            continue;
        }
        let indent = &line[..line.len() - line.trim_start().len()];
        for round in 0..rounds {
            out.extend([indent, "{\n"]);
            renamed(&inner, variable, &format!("{round}u"), out);
            out.extend([indent, "}\n"]);
        }
    }
}

/// Links whose placed frames are stored when frames live in `aux` or `wg_frames`: links with
/// spheres, links in self-collision pairs, links driven by an actuated joint, and end-effector
/// links. Returns each link's compact slot index and the count of stored links.
fn stored_links(robot: &Robot) -> (Vec<Option<usize>>, usize) {
    let nl = robot.links.len();
    let mut used = vec![false; nl];
    for (i, l) in robot.links.iter().enumerate() {
        if (robot.sphere_ranges[i][1] > 0 && !l.chain.is_empty()) || l.joint.actuation().is_some() {
            used[i] = true;
        }
    }
    for lp in &robot.self_link_pairs {
        used[lp.a as usize] = true;
        used[lp.b as usize] = true;
    }
    for &ee in &robot.ee_links {
        used[ee] = true;
    }
    let mut slot = vec![None; nl];
    let mut count = 0;
    for (i, &u) in used.iter().enumerate() {
        if u {
            slot[i] = Some(count);
            count += 1;
        }
    }
    (slot, count)
}

/// Bytes of workgroup memory the frames of a robot with `n_stored` stored links take in the
/// multi-lane (`SHARED_LANES`) collision kernels (`wg_frames`): those of each configuration a
/// workgroup holds.
fn wg_frame_bytes(n_stored: usize) -> usize {
    (WORKGROUP / SHARED_LANES) as usize * n_stored * FRAME_FLOATS * 4
}

/// Whether `robot`'s GPU kernels store placed link frames in `aux` (or `wg_frames`) and loop over
/// `self_link_pairs` instead of unrolling one block per pair: true when a robot has more than
/// `UNROLLED_LINK_PAIRS` checked link pairs, or when any of its own (non-attached) links spans
/// multiple spatial clusters (`> CLUSTER_MIN` spheres). Checking `has_robot_clusters()` lets
/// high-sphere robots with `<= 64` link pairs (such as two UR5e arms a metre apart at budget
/// 1,024, 60 pairs: GPU `evaluate` 175 → 19.3 ms on RADV and 396 → 52.5 ms on Metal, GPU IK
/// 196 → 22.2 ms and 389 → 35.5 ms) take the clustered relative-frame path without changing a bare
/// robot's kernel layout when an object of any size is attached.
fn uses_frames(robot: &Robot) -> bool {
    robot.self_link_pairs.len() > UNROLLED_LINK_PAIRS || robot.has_robot_clusters()
}

/// Whether `robot`'s GPU kernels and buffers use the clustered relative-frame layout: frames live
/// in `aux` and either a link spans multiple clusters or an object is attached. Keeping
/// `!robot.attached.is_empty()` in the predicate ensures attaching a small vs multi-cluster object
/// produces identical WGSL and never recompiles shaders, while single-cluster bare robots stay on
/// `!HAS_CLUSTERS` so multi-lane stepping kernels keep their flat world-frame pair loop (keeping
/// `self_pair_collision` out of multi-lane `ik_main`, where it costs +0.34–0.65 ms on Metal
/// two-Pandas at 1 and 10 targets) and reporting kernels run `self_pair_clearance`.
fn uses_clusters(robot: &Robot) -> bool {
    uses_frames(robot) && (robot.has_clusters || !robot.attached.is_empty())
}

/// 32-bit hash of the actuated DOFs moving any link in `link_ids` (`1u << (dof & 31)`),
/// conservative above 32 DOF.
fn dof_mask(robot: &Robot, link_ids: &[usize]) -> u32 {
    link_ids.iter().fold(0u32, |mask, &idx| {
        match robot.links[idx].joint.actuation() {
            Some((d, _)) => mask | (1u32 << (d & 31)),
            None => mask,
        }
    })
}

/// Whether `robot`'s multi-lane collision kernels keep their workgroup's frames in workgroup
/// memory: where they fit with `grads` (`staged` joints a thread) and `partial` in half the
/// adapter's `room`, so that a second workgroup fits beside each. Eight UR5es' 37 KiB in the 64
/// KiB of a Radeon 8060S (RADV) took IK of 100 targets 334 ms where their frames in device memory
/// took 141, and `evaluate` of 4,096 configurations 9.4 ms where it took 3.4 (four rounds
/// alternated).
///
/// Frames always in device memory, measured the same way, were never slower on the Radeon (plans
/// of 16 problems for two Pandas 47.5 ms against 58.1, `evaluate` of 4,096 configurations of four
/// UR5es 0.69 against 1.08) and mixed on an M4 Pro: IK with the push at 10 targets for two Pandas
/// 5.00 against 4.46 ms, but their plans of 16 problems 112.7 against 128.3 and four UR5es'
/// `evaluate` of 4,096 1.70 against 2.38.
fn use_wg_frames(robot: &Robot, staged: usize, room: u32) -> bool {
    if !uses_frames(robot) {
        return false;
    }
    let (_, n_stored) = stored_links(robot);
    let others = WORKGROUP as usize * (staged * 4 + 16);
    wg_frame_bytes(n_stored) + others <= room as usize / 2
}

/// The robot-specific part of the kernels: forward kinematics, the end effector's Jacobian,
/// projecting a link's collision wrench onto its ancestor joints, and the collision cost, written
/// out link by link. For a robot whose frames are not stored (`uses_frames`: at most
/// `UNROLLED_LINK_PAIRS` checked link pairs and no link of its own split into clusters), each
/// link's frame (`rot_i`, `pos_i`) is its own private variable indexed only by constants, so it
/// stays in registers; for the others, compact placed frames (bounding center, two rotation
/// columns, translation for used links only) live in `aux` (and in `wg_frames` when `wg_frames` is
/// true and `LANES > 1`) in workgroup-coalesced slices, avoiding private arrays indexed at run time
/// and register spills.
/// Sphere and sphere-pair ranges are read from the buffers, so robots that differ only in their
/// spheres, as in those of what they hold, share kernels.
#[cfg(test)]
fn robot_wgsl(robot: &Robot) -> String {
    robot_wgsl_with(robot, false)
}

fn robot_wgsl_with(robot: &Robot, wg_frames: bool) -> String {
    robot_wgsl_inner(robot, wg_frames, /* guarded */ false)
}

fn robot_wgsl_inner(robot: &Robot, wg_frames: bool, guarded: bool) -> String {
    use std::fmt::Write;
    let links = &robot.links;
    let nl = links.len();
    let dof = robot.dof();
    let pairs = robot.self_link_pairs.len();
    let frames_in_aux = uses_frames(robot);
    let wg_frames = frames_in_aux && wg_frames;
    let (link_slots, n_stored) = stored_links(robot);
    let mut w =
        format!("const MAX_DOF: u32 = {dof}u;\nconst FRAMES_IN_AUX: bool = {frames_in_aux};\n");
    // Joint motion per unit of the actuated joint: the multiplier for a linear curve, the curve's
    // slope at the current configuration for others.
    let nonlinear = |i: usize| {
        links[i]
            .joint
            .actuation()
            .is_some_and(|(_, c)| !c.is_linear())
    };
    let nonlinear_links: Vec<(usize, usize)> = links
        .iter()
        .enumerate()
        .filter_map(|(i, l)| {
            l.joint
                .actuation()
                .filter(|(_, c)| !c.is_linear())
                .map(|(d, _)| (i, d))
        })
        .collect();
    let has_nonlinear_mimics = !nonlinear_links.is_empty();
    let clustered = uses_clusters(robot);
    if frames_in_aux {
        let _ = writeln!(
            w,
            "const CLUSTER_SIZE: u32 = {CLUSTER_SIZE}u;\nconst N_LINK_PAIRS: u32 = {pairs}u;\nconst HAS_CLUSTERS: bool = {clustered};\nconst HAS_NONLINEAR_MIMICS: bool = {has_nonlinear_mimics};"
        );
    }
    let rate = |i: usize| {
        if !nonlinear(i) {
            format!("links[{i}u].axis.w")
        } else if frames_in_aux {
            format!("link_rate({i}u)")
        } else {
            format!("rate_{i}")
        }
    };

    if frames_in_aux {
        let mut depth = vec![1usize; nl];
        for (i, l) in links.iter().enumerate() {
            if let Some(p) = l.parent {
                depth[i] = depth[p] + 1;
            }
        }
        let max_depth = depth.into_iter().max().unwrap_or(1);
        let wg_decl = if wg_frames {
            format!(
                "var<workgroup> wg_frames: array<f32, {}u>;\n",
                wg_frame_bytes(n_stored) / 4
            )
        } else {
            String::new()
        };
        let (tile_body, store_body, bound_body, rot_body, pos_body, barrier_body) = if wg_frames {
            (
                format!(
                    "    let stride = WORKGROUP / LANES;\n    if (LANES > 1u) {{\n        return cfg % stride;\n    }}\n    return P.frames_offset + (cfg / stride) * (N_STORED * {FRAME_FLOATS}u * stride) + (cfg % stride);"
                ),
                r"    let stride = WORKGROUP / LANES;
    let bc = r * bound.xyz + p;
    let b = tile + slot * (3u * stride);
    let f = tile + (N_STORED * 3u + slot * 9u) * stride;
    if (LANES > 1u) {
        wg_frames[b] = bc.x;
        wg_frames[b + stride] = bc.y;
        wg_frames[b + 2u * stride] = bc.z;
        wg_frames[f] = r[0].x;
        wg_frames[f + stride] = r[0].y;
        wg_frames[f + 2u * stride] = r[0].z;
        wg_frames[f + 3u * stride] = r[1].x;
        wg_frames[f + 4u * stride] = r[1].y;
        wg_frames[f + 5u * stride] = r[1].z;
        wg_frames[f + 6u * stride] = p.x;
        wg_frames[f + 7u * stride] = p.y;
        wg_frames[f + 8u * stride] = p.z;
    } else {
        aux[b] = bc.x;
        aux[b + stride] = bc.y;
        aux[b + 2u * stride] = bc.z;
        aux[f] = r[0].x;
        aux[f + stride] = r[0].y;
        aux[f + 2u * stride] = r[0].z;
        aux[f + 3u * stride] = r[1].x;
        aux[f + 4u * stride] = r[1].y;
        aux[f + 5u * stride] = r[1].z;
        aux[f + 6u * stride] = p.x;
        aux[f + 7u * stride] = p.y;
        aux[f + 8u * stride] = p.z;
    }",
                r"    let stride = WORKGROUP / LANES;
    let b = tile + slot * (3u * stride);
    if (LANES > 1u) {
        return vec3<f32>(wg_frames[b], wg_frames[b + stride], wg_frames[b + 2u * stride]);
    }
    return vec3<f32>(aux[b], aux[b + stride], aux[b + 2u * stride]);",
                r"    let stride = WORKGROUP / LANES;
    let f = tile + (N_STORED * 3u + slot * 9u) * stride;
    if (LANES > 1u) {
        let c0 = vec3<f32>(wg_frames[f], wg_frames[f + stride], wg_frames[f + 2u * stride]);
        let c1 = vec3<f32>(wg_frames[f + 3u * stride], wg_frames[f + 4u * stride], wg_frames[f + 5u * stride]);
        return mat3x3<f32>(c0, c1, cross(c0, c1));
    }
    let c0 = vec3<f32>(aux[f], aux[f + stride], aux[f + 2u * stride]);
    let c1 = vec3<f32>(aux[f + 3u * stride], aux[f + 4u * stride], aux[f + 5u * stride]);
    return mat3x3<f32>(c0, c1, cross(c0, c1));",
                r"    let stride = WORKGROUP / LANES;
    let f = tile + (N_STORED * 3u + slot * 9u + 6u) * stride;
    if (LANES > 1u) {
        return vec3<f32>(wg_frames[f], wg_frames[f + stride], wg_frames[f + 2u * stride]);
    }
    return vec3<f32>(aux[f], aux[f + stride], aux[f + 2u * stride]);",
                "    if (LANES > 1u) {\n        workgroupBarrier();\n    }",
            )
        } else {
            (
                format!(
                    "    let stride = WORKGROUP / LANES;\n    return P.frames_offset + (cfg / stride) * (N_STORED * {FRAME_FLOATS}u * stride) + (cfg % stride);"
                ),
                r"    let stride = WORKGROUP / LANES;
    let bc = r * bound.xyz + p;
    let b = tile + slot * (3u * stride);
    aux[b] = bc.x;
    aux[b + stride] = bc.y;
    aux[b + 2u * stride] = bc.z;
    let f = tile + (N_STORED * 3u + slot * 9u) * stride;
    aux[f] = r[0].x;
    aux[f + stride] = r[0].y;
    aux[f + 2u * stride] = r[0].z;
    aux[f + 3u * stride] = r[1].x;
    aux[f + 4u * stride] = r[1].y;
    aux[f + 5u * stride] = r[1].z;
    aux[f + 6u * stride] = p.x;
    aux[f + 7u * stride] = p.y;
    aux[f + 8u * stride] = p.z;",
                r"    let stride = WORKGROUP / LANES;
    let b = tile + slot * (3u * stride);
    return vec3<f32>(aux[b], aux[b + stride], aux[b + 2u * stride]);",
                r"    let stride = WORKGROUP / LANES;
    let f = tile + (N_STORED * 3u + slot * 9u) * stride;
    let c0 = vec3<f32>(aux[f], aux[f + stride], aux[f + 2u * stride]);
    let c1 = vec3<f32>(aux[f + 3u * stride], aux[f + 4u * stride], aux[f + 5u * stride]);
    return mat3x3<f32>(c0, c1, cross(c0, c1));",
                r"    let stride = WORKGROUP / LANES;
    let f = tile + (N_STORED * 3u + slot * 9u + 6u) * stride;
    return vec3<f32>(aux[f], aux[f + stride], aux[f + 2u * stride]);",
                "    if (LANES > 1u) {\n        storageBarrier();\n    }",
            )
        };
        let _ = write!(
            w,
            r"const N_STORED: u32 = {n_stored}u;
const MAX_DEPTH: u32 = {max_depth}u;
{wg_decl}
fn frame_tile(cfg: u32) -> u32 {{
{tile_body}
}}

fn store_frame(tile: u32, slot: u32, r: mat3x3<f32>, p: vec3<f32>, bound: vec4<f32>) {{
{store_body}
}}

fn frame_bound(tile: u32, slot: u32) -> vec3<f32> {{
{bound_body}
}}

fn frame_rot(tile: u32, slot: u32) -> mat3x3<f32> {{
{rot_body}
}}

fn frame_pos(tile: u32, slot: u32) -> vec3<f32> {{
{pos_body}
}}

fn fk_barrier() {{
{barrier_body}
}}
"
        );
        if !nonlinear_links.is_empty() {
            w += "\nfn link_rate(l: u32) -> f32 {\n    switch l {\n";
            for &(i, d) in &nonlinear_links {
                let _ = writeln!(
                    w,
                    "        case {i}u: {{ let lk = links[{i}u]; let x = q[{d}u]; return lk.axis.w + x * (2.0 * lk.curve.x + x * (3.0 * lk.curve.y + x * 4.0 * lk.curve.z)); }}"
                );
            }
            w += "        default: {}\n    }\n    return links[l].axis.w;\n}\n";
        }
        // Walk the tree depth-first reusing frame slots so fk() holds only O(branch depth) frames.
        let mut fk_children: Vec<Vec<usize>> = vec![vec![]; nl];
        let mut fk_roots = Vec::new();
        for (i, l) in links.iter().enumerate() {
            if let Some(p) = l.parent {
                fk_children[p].push(i);
            } else {
                fk_roots.push(i);
            }
        }
        let mut fk_slots = vec![1usize; nl];
        for i in (0..nl).rev() {
            fk_children[i].sort_by(|&a, &b| fk_slots[b].cmp(&fk_slots[a]));
            let mut need = 1usize;
            for (idx, &c) in fk_children[i].iter().enumerate() {
                need = need.max(if idx == 0 {
                    fk_slots[c]
                } else {
                    1 + fk_slots[c]
                });
            }
            fk_slots[i] = need;
        }
        let max_fk_slots = fk_roots.iter().map(|&r| fk_slots[r]).max().unwrap_or(1);
        w += "\n// Every used link's frame, root first, written into `aux` or `wg_frames`.\nfn fk(cfg: u32) {\n";
        w += "    let tile = frame_tile(cfg);\n";
        for s in 0..max_fk_slots {
            let _ = writeln!(w, "    var r_{s}: mat3x3<f32>;\n    var p_{s}: vec3<f32>;");
        }
        struct FkWalk<'a> {
            links: &'a [crate::robot::Link],
            children: &'a [Vec<usize>],
            link_slots: &'a [Option<usize>],
        }
        impl FkWalk<'_> {
            fn emit(
                &self,
                w: &mut String,
                node: usize,
                pslot: Option<usize>,
                slot: usize,
                visited: &mut usize,
            ) {
                *visited += 1;
                let l = &self.links[node];
                let (prot, ppos) = pslot.map_or((String::new(), String::new()), |p| {
                    (format!("r_{p} * "), format!(" + p_{p}"))
                });
                let _ = writeln!(w, "    {{\n        let l = links[{node}u];");
                let _ = writeln!(
                    w,
                    "        let jrot = {prot}mat3x3<f32>(l.c0.xyz, l.c1.xyz, l.c2.xyz);"
                );
                let _ = writeln!(w, "        let jpos = {prot}l.trans.xyz{ppos};");
                if let Some((dof, curve)) = l.joint.actuation() {
                    if !curve.is_linear() {
                        let _ = writeln!(w, "        let x = q[{dof}u];");
                        w.push_str("        let v = l.trans.w + x * (l.axis.w + x * (l.curve.x + x * (l.curve.y + x * l.curve.z)));\n");
                    } else {
                        let _ = writeln!(w, "        let v = l.axis.w * q[{dof}u] + l.trans.w;");
                    }
                }
                match l.joint {
                    JointKind::Revolute { .. } => {
                        let _ = writeln!(
                            w,
                            "        r_{slot} = jrot * rodrigues(l.axis.xyz, v);\n        p_{slot} = jpos;"
                        );
                    }
                    JointKind::Prismatic { .. } => {
                        let _ = writeln!(
                            w,
                            "        r_{slot} = jrot;\n        p_{slot} = jpos + jrot * l.axis.xyz * v;"
                        );
                    }
                    JointKind::Fixed => {
                        let _ = writeln!(w, "        r_{slot} = jrot;\n        p_{slot} = jpos;");
                    }
                }
                if let Some(store_idx) = self.link_slots[node] {
                    let _ = writeln!(
                        w,
                        "        store_frame(tile, {store_idx}u, r_{slot}, p_{slot}, l.bound);"
                    );
                }
                w.push_str("    }\n");
                for &c in self.children[node].iter().skip(1) {
                    self.emit(w, c, Some(slot), slot + 1, visited);
                }
                if let Some(&first) = self.children[node].first() {
                    self.emit(w, first, Some(slot), slot, visited);
                }
            }
        }
        let walk = FkWalk {
            links,
            children: &fk_children,
            link_slots: &link_slots,
        };
        let mut visited = 0;
        for &r in &fk_roots {
            walk.emit(&mut w, r, None, 0, &mut visited);
        }
        debug_assert_eq!(
            visited, nl,
            "the links form a tree, so the walk from its roots reaches each once"
        );
        w += "}\n";
    } else {
        for i in 0..nl {
            let _ = writeln!(
                w,
                "var<private> rot_{i}: mat3x3<f32>;\nvar<private> pos_{i}: vec3<f32>;"
            );
            if nonlinear(i) {
                let _ = writeln!(w, "var<private> rate_{i}: f32;");
            }
        }
        w += "\nfn fk_barrier() {}\n";
        w += "\n// Every link's frame, root first.\nfn fk(cfg: u32) {\n    _ = cfg;\n";
        for (i, l) in links.iter().enumerate() {
            let (prot, ppos) = l.parent.map_or((String::new(), String::new()), |p| {
                (format!("rot_{p} * "), format!(" + pos_{p}"))
            });
            let _ = writeln!(w, "    {{\n        let l = links[{i}u];");
            let _ = writeln!(
                w,
                "        let jrot = {prot}mat3x3<f32>(l.c0.xyz, l.c1.xyz, l.c2.xyz);"
            );
            let _ = writeln!(w, "        let jpos = {prot}l.trans.xyz{ppos};");
            if let Some((dof, _)) = l.joint.actuation() {
                if nonlinear(i) {
                    let _ = writeln!(w, "        let x = q[{dof}u];");
                    w += "        let v = l.trans.w + x * (l.axis.w + x * (l.curve.x + x * (l.curve.y + x * l.curve.z)));\n";
                    let _ = writeln!(
                        w,
                        "        rate_{i} = l.axis.w + x * (2.0 * l.curve.x + x * (3.0 * l.curve.y + x * 4.0 * l.curve.z));"
                    );
                } else {
                    let _ = writeln!(w, "        let v = l.axis.w * q[{dof}u] + l.trans.w;");
                }
            }
            let _ = match l.joint {
                JointKind::Revolute { .. } => {
                    writeln!(
                        w,
                        "        rot_{i} = jrot * rodrigues(l.axis.xyz, v);\n        pos_{i} = jpos;"
                    )
                }
                JointKind::Prismatic { .. } => {
                    writeln!(
                        w,
                        "        rot_{i} = jrot;\n        pos_{i} = jpos + jrot * l.axis.xyz * v;"
                    )
                }
                JointKind::Fixed => {
                    writeln!(w, "        rot_{i} = jrot;\n        pos_{i} = jpos;")
                }
            };
            w += "    }\n";
        }
        w += "}\n";
    }

    // Hand h's frame, Jacobian and joints, each a switch with hand 0 as the default case.
    let hands = &robot.ee_links;
    let _ = writeln!(w, "\nconst HANDS: u32 = {}u;", hands.len());
    // IK solves hands that share joints as one system (`ik_step`), whose Jacobian is a single
    // value for other robots, as its factor in `chol` (`STACK_CHOL`) is: their kernels never touch
    // either, one hand's system being a `Chol6`.
    let stacked = robot.hands_share_joints();
    let stack = if stacked { 6 * hands.len() } else { 6 };
    // When hands share joints and the joint-space normal matrix (dof x dof) fits `<= 12`, solve
    // `(J^T J + d^2 I)` in primal form without `stack_jac`; the null-space push reduces to
    // `d^2 (J^T J + d^2 I)^-1 g`. Generated with constant indices so `chol` stays in registers:
    // written as ordinary WGSL loops over `chol`, two-hand IK (`latency`, 1 to 1,000 targets,
    // 3 alternated rounds) took 1.14-1.27x longer on an M4 Pro (1.60/1.81/3.20/13.76 ms vs
    // 1.29/1.42/2.80/11.55 ms) and 1.93-2.39x longer on a Radeon 8060S (1.31/1.47/2.37/9.49 ms vs
    // 0.55/0.61/1.18/4.92 ms). Omitted when false so non-primal robots compile the exact same WGSL
    // as before.
    let primal_stack = cpu::use_primal_stack(robot);
    let dof4 = dof.div_ceil(4);
    let _ = writeln!(
        w,
        "const STACKED: bool = {stacked};\nconst STACK: u32 = {stack}u;\nconst STACK_JAC4: u32 = {}u;\nconst STACK_CHOL: u32 = {}u;",
        if stacked && !primal_stack {
            stack * dof4
        } else {
            1
        },
        if primal_stack {
            dof * (dof + 1) / 2
        } else if stacked {
            stack * stack
        } else {
            1
        },
    );
    if primal_stack {
        w += "const PRIMAL_STACK: bool = true;\n";
        let tri = |i: usize, j: usize| i * (i + 1) / 2 + j;
        w += "\nfn primal_init(d2: f32) {\n";
        for i in 0..dof {
            for j in 0..=i {
                let val = if i == j { "d2" } else { "0.0" };
                let _ = writeln!(w, "    chol[{}u] = {val};", tri(i, j));
            }
        }
        w += "}\n\nfn primal_add_jac() {\n";
        for i in 0..dof {
            for j in 0..=i {
                let _ = writeln!(
                    w,
                    "    chol[{}u] += dot(jac_p[{i}u], jac_p[{j}u]) + dot(jac_o[{i}u], jac_o[{j}u]);",
                    tri(i, j)
                );
            }
        }
        w += "}\n\nfn primal_factor() {\n";
        for i in 0..dof {
            for j in 0..=i {
                let idx = tri(i, j);
                let _ = write!(w, "    {{ var s = chol[{idx}u]");
                for k in 0..j {
                    let _ = write!(w, " - chol[{}u] * chol[{}u]", tri(i, k), tri(j, k));
                }
                if i == j {
                    let _ = writeln!(w, "; chol[{idx}u] = 1.0 / sqrt(max(s, 1e-12)); }}");
                } else {
                    let _ = writeln!(w, "; chol[{idx}u] = s * chol[{}u]; }}", tri(j, j));
                }
            }
        }
        w += "}\n\nfn primal_solve(b: array<f32, MAX_DOF>) -> array<f32, MAX_DOF> {\n    var x = b;\n";
        for i in 0..dof {
            let _ = write!(w, "    {{ var s = x[{i}u]");
            for k in 0..i {
                let _ = write!(w, " - chol[{}u] * x[{k}u]", tri(i, k));
            }
            let _ = writeln!(w, "; x[{i}u] = s * chol[{}u]; }}", tri(i, i));
        }
        for i in (0..dof).rev() {
            let _ = write!(w, "    {{ var s = x[{i}u]");
            for k in (i + 1)..dof {
                let _ = write!(w, " - chol[{}u] * x[{k}u]", tri(k, i));
            }
            let _ = writeln!(w, "; x[{i}u] = s * chol[{}u]; }}", tri(i, i));
        }
        w += "    return x;\n}\n";
    }
    let cases = |w: &mut String, body: &dyn Fn(&mut String, usize)| {
        w.push_str("    switch h {\n");
        for (h, &ee) in hands.iter().enumerate().skip(1) {
            let _ = writeln!(w, "        case {h}u: {{");
            body(w, ee);
            w.push_str("        }\n");
        }
        w.push_str("        default: {\n");
        body(w, hands[0]);
        w.push_str("        }\n    }\n");
    };
    // FXC needs a return after the switch even when its default case returns.
    if frames_in_aux {
        let slot_of = |i: usize| link_slots[i].expect("referenced link is stored");
        for (name, ty, getter) in [
            ("ee_pos", "vec3<f32>", "frame_pos"),
            ("ee_rot", "mat3x3<f32>", "frame_rot"),
        ] {
            let _ = writeln!(
                w,
                "\nfn {name}(cfg: u32, h: u32) -> {ty} {{\n    let tile = frame_tile(cfg);\n    switch h {{"
            );
            for (h, &ee) in hands.iter().enumerate().skip(1) {
                let s = slot_of(ee);
                let _ = writeln!(w, "        case {h}u: {{ return {getter}(tile, {s}u); }}");
            }
            let _ = writeln!(
                w,
                "        default: {{}}\n    }}\n    return {getter}(tile, {}u);\n}}",
                slot_of(hands[0])
            );
        }
        w += "\n// Hand h's Jacobian into `jac_p` and `jac_o` (rotation columns scaled by\n";
        w += "// P.rotation_weight), its moving joints root first, mimic joints adding into their leader.\n";
        w += "fn ee_jacobian(cfg: u32, h: u32) {\n";
        w += "    let tile = frame_tile(cfg);\n";
        w += "    jac_p = array<vec3<f32>, MAX_DOF>();\n";
        w += "    jac_o = array<vec3<f32>, MAX_DOF>();\n";
        cases(&mut w, &|w, ee| {
            let _ = writeln!(w, "            let ep = frame_pos(tile, {}u);", slot_of(ee));
            for (i, d) in robot.chain(ee) {
                let s = slot_of(i);
                let _ = writeln!(
                    w,
                    "            {{\n            let m = {};\n            let a = frame_rot(tile, {s}u) * links[{i}u].axis.xyz;",
                    rate(i)
                );
                if matches!(links[i].joint, JointKind::Prismatic { .. }) {
                    w.push_str(
                        "            let jp = m * a;\n            let jo = vec3<f32>(0.0);\n",
                    );
                } else {
                    let _ = writeln!(
                        w,
                        "            let jp = m * cross(a, ep - frame_pos(tile, {s}u));\n            let jo = m * a * P.rotation_weight;"
                    );
                }
                let _ = writeln!(
                    w,
                    "            jac_p[{d}u] += jp;\n            jac_o[{d}u] += jo;"
                );
                w.push_str("            }\n");
            }
        });
        w += "}\n";
    } else {
        for (name, ty, field) in [
            ("ee_pos", "vec3<f32>", "pos"),
            ("ee_rot", "mat3x3<f32>", "rot"),
        ] {
            let _ = writeln!(
                w,
                "\nfn {name}(cfg: u32, h: u32) -> {ty} {{\n    _ = cfg;\n    switch h {{"
            );
            for (h, &ee) in hands.iter().enumerate().skip(1) {
                let _ = writeln!(w, "        case {h}u: {{ return {field}_{ee}; }}");
            }
            let _ = writeln!(
                w,
                "        default: {{}}\n    }}\n    return {field}_{};\n}}",
                hands[0]
            );
        }
        w += "\n// Hand h's Jacobian into `jac_p` and `jac_o` (rotation columns scaled by\n";
        w += "// P.rotation_weight), its moving joints root first, mimic joints adding into their leader.\n";
        w += "fn ee_jacobian(cfg: u32, h: u32) {\n";
        w += "    _ = cfg;\n";
        w += "    jac_p = array<vec3<f32>, MAX_DOF>();\n";
        w += "    jac_o = array<vec3<f32>, MAX_DOF>();\n";
        cases(&mut w, &|w, ee| {
            for (i, d) in robot.chain(ee) {
                let _ = writeln!(
                    w,
                    "            {{\n            let m = {};\n            let a = rot_{i} * links[{i}u].axis.xyz;",
                    rate(i)
                );
                if matches!(links[i].joint, JointKind::Prismatic { .. }) {
                    w.push_str(
                        "            let jp = m * a;\n            let jo = vec3<f32>(0.0);\n",
                    );
                } else {
                    let _ = writeln!(
                        w,
                        "            let jp = m * cross(a, pos_{ee} - pos_{i});\n            let jo = m * a * P.rotation_weight;"
                    );
                }
                let _ = writeln!(
                    w,
                    "            jac_p[{d}u] += jp;\n            jac_o[{d}u] += jo;"
                );
                w.push_str("            }\n");
            }
        });
        w += "}\n";
    }
    w += "\n// Marks in `moving` the joints hand h moves.\nfn mark_moving(h: u32) {\n";
    cases(&mut w, &|w, ee| {
        for (_, d) in robot.chain(ee) {
            let _ = writeln!(w, "            moving[{d}u] = true;");
        }
    });
    w += "}\n";

    let project_joint = |w: &mut String, indent: &str, i: usize, f: &str, m: &str| match links[i]
        .joint
    {
        JointKind::Revolute { dof, .. } => {
            let _ = writeln!(
                w,
                "{indent}grad[{dof}u] += {} * dot(rot_{i} * links[{i}u].axis.xyz, {m} - cross(pos_{i}, {f}));",
                rate(i)
            );
        }
        JointKind::Prismatic { dof, .. } => {
            let _ = writeln!(
                w,
                "{indent}grad[{dof}u] += {} * dot(rot_{i} * links[{i}u].axis.xyz, {f});",
                rate(i)
            );
        }
        JointKind::Fixed => {}
    };

    if frames_in_aux {
        // A private array indexed at run time in a loop, as `grad[d]` in `add_link_wrench`'s walk
        // up the tree would be, is refused by DX12's FXC and spilled by RADV.
        w += "\n// Adds `v` to `grad[d]`, indexing `grad` only by constants.\n";
        w += "fn add_grad(d: u32, v: f32) {\n    switch d {\n";
        for d in 0..dof {
            let _ = writeln!(w, "        case {d}u: {{ grad[{d}u] += v; }}");
        }
        w += "        default: {}\n    }\n}\n";
        let cur_rate = if nonlinear_links.is_empty() {
            "links[cur].axis.w"
        } else {
            "link_rate(cur)"
        };
        let _ = write!(
            w,
            r"
// Projects link `start`'s world wrench (force, moment about origin) onto its ancestor joints in
// `grad`, walking parents through `links` and reading frames from `aux` or `wg_frames`.
fn add_link_wrench(tile: u32, start: u32, fi: vec3<f32>, mi: vec3<f32>) {{
    var cur = start;
    for (var step = 0u; step < MAX_DEPTH; step++) {{
        if (cur == 0xffffu) {{
            break;
        }}
        let info = links[cur].joint_info;
        let pword = links[cur].parent;
        let kind = info & 3u;
        if (kind != 0u) {{
            let d = info >> 2u;
            let sl = pword >> 16u;
            let ax = frame_rot(tile, sl) * links[cur].axis.xyz;
            let r = {cur_rate};
            if (kind == 1u) {{
                add_grad(d, r * dot(ax, mi - cross(frame_pos(tile, sl), fi)));
            }} else {{
                add_grad(d, r * dot(ax, fi));
            }}
        }}
        cur = pword & 0xffffu;
    }}
}}

struct LinkWorld {{
    cost: f32,
    wmin: f32,
    f: vec3<f32>,
    m: vec3<f32>,
    hit: bool,
}}

fn link_world_collision(
    tile: u32,
    node: u32,
    range: vec2<u32>,
    world_gate: f32,
    w_world: f32,
    margin: f32,
    lane: u32,
) -> LinkWorld {{
    var res = LinkWorld(0.0, FAR, vec3<f32>(0.0), vec3<f32>(0.0), false);
    let sl = links[node].parent >> 16u;
    let bc = frame_bound(tile, sl);
    let rad = links[node].bound.w;
    let word = node >> 5u;
    let bit = 1u << (node & 31u);
    var have_frame = false;
    var r = mat3x3<f32>();
    var p = vec3<f32>(0.0);
"
        );
        if guarded {
            let _ = writeln!(
                w,
                r"    for (var k = 0u; k < range.y; k++) {{
        let o = obstacles[range.x + k];
        let touch = u32(o.r0.w);
        if (touch != 0u && word < world_data[touch]
            && (world_data[touch + word + 1u] & bit) != 0u) {{
            continue;
        }}
        var pair_clear = 0.0;
        var pair_margin = margin;
        var pair_gate = world_gate;
        let guard_off = u32(o.r2.w);
        if (guard_off != 0u && node < world_data[guard_off]) {{
            let gc = bitcast<f32>(world_data[guard_off + 1u + node]);
            if (gc < 1e20) {{
                pair_clear = gc;
                pair_margin = select(0.0, margin, gc > 0.0);
                pair_gate = max(pair_margin, 0.0);
            }}
        }}
        var gap = 0.0;
        var skip = false;
        if (HAS_GRIDS && u32(o.center.w) == SDF) {{
            let raw = grid_gap(o, bc, rad);
            gap = raw - pair_clear;
            skip = (pair_clear >= 0.0 || raw > 0.0) && gap > pair_gate;
        }} else {{
            gap = obstacle_distance(o, bc).w - rad - pair_clear;
            skip = gap > pair_gate;
        }}
        if (skip) {{
            res.wmin = min(res.wmin, gap);
            continue;
        }}
        if (!have_frame) {{
            r = frame_rot(tile, sl);
            p = frame_pos(tile, sl);
            have_frame = true;
        }}
        let first = links[node].first_sphere;
        for (var s = first + lane; s < first + links[node].n_spheres; s += LANES) {{
            let sp = spheres[s];
            let c = r * sp.c.xyz + p;
            let dg = obstacle_distance(o, c);
            let d = dg.w - sp.c.w - pair_clear;
            res.wmin = min(res.wmin, d);
            let pen = pair_margin - d;
            if (pen > 0.0) {{
                res.cost += w_world * pen * pen;
                let f = -2.0 * w_world * pen * dg.xyz;
                res.f += f;
                res.m += cross(c, f);
                res.hit = true;
            }}
        }}
    }}
    return res;
}}

// Distance-only twin of `link_world_collision` for stored-frame `!gradient` calls (`clearance`,
// `traj_costs`): keeping the scalar branch out of `link_world_collision` avoids a runtime branch
// and extra register pressure in non-inlined MSL calls (restoring 2.3% on 1,000-target 399-sphere
// Panda IK and cutting two-Panda trajopt by 3.6% on M4 Pro, 3 rounds alternated). Held to CPU by
// `evaluate_matches_cpu_for_every_obstacle_kind` in tests/gpu.rs.
fn link_world_collision_cost(
    tile: u32,
    node: u32,
    range: vec2<u32>,
    world_gate: f32,
    w_world: f32,
    margin: f32,
    lane: u32,
) -> vec2<f32> {{
    var cost = 0.0;
    var wmin = FAR;
    let sl = links[node].parent >> 16u;
    let bc = frame_bound(tile, sl);
    let rad = links[node].bound.w;
    let word = node >> 5u;
    let bit = 1u << (node & 31u);
    var have_frame = false;
    var r = mat3x3<f32>();
    var p = vec3<f32>(0.0);
    for (var k = 0u; k < range.y; k++) {{
        let o = obstacles[range.x + k];
        let touch = u32(o.r0.w);
        if (touch != 0u && word < world_data[touch]
            && (world_data[touch + word + 1u] & bit) != 0u) {{
            continue;
        }}
        var pair_clear = 0.0;
        var pair_margin = margin;
        var pair_gate = world_gate;
        let guard_off = u32(o.r2.w);
        if (guard_off != 0u && node < world_data[guard_off]) {{
            let gc = bitcast<f32>(world_data[guard_off + 1u + node]);
            if (gc < 1e20) {{
                pair_clear = gc;
                pair_margin = select(0.0, margin, gc > 0.0);
                pair_gate = max(pair_margin, 0.0);
            }}
        }}
        var gap = 0.0;
        var skip = false;
        if (HAS_GRIDS && u32(o.center.w) == SDF) {{
            let raw = grid_gap(o, bc, rad);
            gap = raw - pair_clear;
            skip = (pair_clear >= 0.0 || raw > 0.0) && gap > pair_gate;
        }} else {{
            gap = obstacle_distance_prim_scalar(o, bc) - rad - pair_clear;
            skip = gap > pair_gate;
        }}
        if (skip) {{
            wmin = min(wmin, gap);
            continue;
        }}
        if (!have_frame) {{
            r = frame_rot(tile, sl);
            p = frame_pos(tile, sl);
            have_frame = true;
        }}
        let first = links[node].first_sphere;
        for (var s = first + lane; s < first + links[node].n_spheres; s += LANES) {{
            let sp = spheres[s];
            let c = r * sp.c.xyz + p;
            let d = obstacle_distance_scalar(o, c) - sp.c.w - pair_clear;
            wmin = min(wmin, d);
            let pen = pair_margin - d;
            if (pen > 0.0) {{
                cost += w_world * pen * pen;
            }}
        }}
    }}
    return vec2<f32>(cost, wmin);
}}"
            );
        } else {
            let _ = writeln!(
                w,
                r"    for (var k = 0u; k < range.y; k++) {{
        let o = obstacles[range.x + k];
        let touch = u32(o.r0.w);
        if (touch != 0u && word < world_data[touch]
            && (world_data[touch + word + 1u] & bit) != 0u) {{
            continue;
        }}
        var gap = 0.0;
        if (HAS_GRIDS && u32(o.center.w) == SDF) {{
            gap = grid_gap(o, bc, rad);
        }} else {{
            gap = obstacle_distance(o, bc).w - rad;
        }}
        if (gap > world_gate) {{
            res.wmin = min(res.wmin, gap);
            continue;
        }}
        if (!have_frame) {{
            r = frame_rot(tile, sl);
            p = frame_pos(tile, sl);
            have_frame = true;
        }}
        let first = links[node].first_sphere;
        for (var s = first + lane; s < first + links[node].n_spheres; s += LANES) {{
            let sp = spheres[s];
            let c = r * sp.c.xyz + p;
            let dg = obstacle_distance(o, c);
            let d = dg.w - sp.c.w;
            res.wmin = min(res.wmin, d);
            let pen = margin - d;
            if (pen > 0.0) {{
                res.cost += w_world * pen * pen;
                let f = -2.0 * w_world * pen * dg.xyz;
                res.f += f;
                res.m += cross(c, f);
                res.hit = true;
            }}
        }}
    }}
    return res;
}}

// Distance-only twin of `link_world_collision` for stored-frame `!gradient` calls (`clearance`,
// `traj_costs`): keeping the scalar branch out of `link_world_collision` avoids a runtime branch
// and extra register pressure in non-inlined MSL calls (restoring 2.3% on 1,000-target 399-sphere
// Panda IK and cutting two-Panda trajopt by 3.6% on M4 Pro, 3 rounds alternated). Held to CPU by
// `evaluate_matches_cpu_for_every_obstacle_kind` in tests/gpu.rs.
fn link_world_collision_cost(
    tile: u32,
    node: u32,
    range: vec2<u32>,
    world_gate: f32,
    w_world: f32,
    margin: f32,
    lane: u32,
) -> vec2<f32> {{
    var cost = 0.0;
    var wmin = FAR;
    let sl = links[node].parent >> 16u;
    let bc = frame_bound(tile, sl);
    let rad = links[node].bound.w;
    let word = node >> 5u;
    let bit = 1u << (node & 31u);
    var have_frame = false;
    var r = mat3x3<f32>();
    var p = vec3<f32>(0.0);
    for (var k = 0u; k < range.y; k++) {{
        let o = obstacles[range.x + k];
        let touch = u32(o.r0.w);
        if (touch != 0u && word < world_data[touch]
            && (world_data[touch + word + 1u] & bit) != 0u) {{
            continue;
        }}
        var gap = 0.0;
        if (HAS_GRIDS && u32(o.center.w) == SDF) {{
            gap = grid_gap(o, bc, rad);
        }} else {{
            gap = obstacle_distance_prim_scalar(o, bc) - rad;
        }}
        if (gap > world_gate) {{
            wmin = min(wmin, gap);
            continue;
        }}
        if (!have_frame) {{
            r = frame_rot(tile, sl);
            p = frame_pos(tile, sl);
            have_frame = true;
        }}
        let first = links[node].first_sphere;
        for (var s = first + lane; s < first + links[node].n_spheres; s += LANES) {{
            let sp = spheres[s];
            let c = r * sp.c.xyz + p;
            let d = obstacle_distance_scalar(o, c) - sp.c.w;
            wmin = min(wmin, d);
            let pen = margin - d;
            if (pen > 0.0) {{
                cost += w_world * pen * pen;
            }}
        }}
    }}
    return vec2<f32>(cost, wmin);
}}"
            );
        }
    }

    if pairs > 0 {
        w += r"
struct SelfPair {
    cost: f32,
    smin: f32,
    f: vec3<f32>,
    m: vec3<f32>,
    hit: bool,
}
";
    }
    if frames_in_aux && pairs > 0 {
        w += r"
// Self-collision between links `la` and `lb`, whose link bounding spheres cleared `gate` and which
// `RobotBuffers` oriented with `links[la].bound.w >= links[lb].bound.w`. Tests `la`'s spatial
// clusters (when `HAS_CLUSTERS`) and spheres against `lb`'s bounds (matching cpu.rs and lanes.rs)
// in `lb`'s local frame so inner spheres need no transform and the accumulated wrench transforms
// back to world once. Returns force and moment about the origin on `lb` (`la` takes `-f`, `-m`).
fn self_pair_collision(
    la: u32,
    lb: u32,
    ra: mat3x3<f32>,
    pa: vec3<f32>,
    rb: mat3x3<f32>,
    pb: vec3<f32>,
    gate: f32,
    w_self: f32,
    self_margin: f32,
    smin_in: f32,
    gradient: bool,
    clearance: bool,
    x_sign: f32,
    lane: u32,
) -> SelfPair {
    var res = SelfPair(0.0, smin_in, vec3<f32>(0.0), vec3<f32>(0.0), false);
    let rbt = transpose(rb);
    let r_rel = rbt * ra;
    let t_rel = rbt * (pa - pb);
    let x_loc = x_sign * rbt[0];
    let first_a = links[la].first_sphere;
    let na = links[la].n_spheres;
    let buf_a = links[la].c0.w;
    let buf_b = links[lb].c0.w;
    let bb_loc = links[lb].bound;
    var f_loc = vec3<f32>(0.0);
    var m_loc = vec3<f32>(0.0);
    let slack_gate = gate + 1e-5;
    let need_cost = gradient || w_self > 0.0;
";
        if clustered {
            let own = robot.links.len() - robot.attached.len();
            let (single_own, total_own) =
                robot
                    .self_link_pairs
                    .iter()
                    .fold((0usize, 0usize), |(s, t), lp| {
                        let (a, b) = (lp.a as usize, lp.b as usize);
                        if a < own && b < own {
                            let single =
                                robot.cluster_ranges[a][1] == 1 && robot.cluster_ranges[b][1] == 1;
                            (s + usize::from(single), t + 1)
                        } else {
                            (s, t)
                        }
                    });
            // Stride outer spheres when at least three quarters of own-robot link pairs are
            // single-cluster (saves 8x outer transforms on `duo_768` and `two_arms`, where only
            // `base` splits into clusters), and inner spheres when more pairs involve multi-cluster
            // links (`two_ur5e_1024`, dense Panda) so all lanes share the outer sphere-vs-cluster
            // prune without Metal SIMDgroup divergence. Own-robot pairs only, so held objects never
            // change the generated WGSL.
            let stride_outer = single_own * 4 >= total_own * 3 && total_own > 0;
            let (ia_loop, ib_loop) = if stride_outer {
                (
                    "for (var ia = a_start + lane; ia < a_end; ia += LANES)",
                    "for (var ib = b_start; ib < b_end; ib++)",
                )
            } else {
                (
                    "for (var ia = a_start; ia < a_end; ia++)",
                    "for (var ib = b_start + lane; ib < b_end; ib += LANES)",
                )
            };
            let _ = write!(
                w,
                r"    let first_b = links[lb].first_sphere;
    let nb = links[lb].n_spheres;
    let ca_info = pairs[2u * N_LINK_PAIRS + la];
    let cb_info = pairs[2u * N_LINK_PAIRS + lb];
    let nca = ca_info.y;
    let ncb = cb_info.y;
    let single = nca == 1u && ncb == 1u;
    let a_step = select(CLUSTER_SIZE, na, nca == 1u);
    let b_step = select(CLUSTER_SIZE, nb, ncb == 1u);
    for (var ca_i = 0u; ca_i < nca; ca_i++) {{
        var cl_a = vec4<f32>(0.0);
        var ca_c = vec3<f32>(0.0);
        if (!single) {{
            cl_a = spheres[ca_info.x + ca_i].c;
            ca_c = r_rel * cl_a.xyz + t_rel;
        }}
        if (nca > 1u) {{
            if (clearance) {{
                let cut = select(res.smin + 1e-5, max(slack_gate, res.smin + 1e-5), need_cost);
                if (length(ca_c - bb_loc.xyz) - cl_a.w - bb_loc.w > cut) {{
                    continue;
                }}
            }} else {{
                let d_ab = ca_c - bb_loc.xyz;
                let reach = slack_gate + cl_a.w + bb_loc.w;
                if (dot(d_ab, d_ab) > reach * reach) {{
                    continue;
                }}
            }}
        }}
        let a_start = first_a + ca_i * CLUSTER_SIZE;
        let a_end = min(a_start + a_step, first_a + na);
        for (var cb_i = 0u; cb_i < ncb; cb_i++) {{
            var cl_b = bb_loc;
            if (ncb > 1u) {{
                cl_b = spheres[cb_info.x + cb_i].c;
                if (clearance) {{
                    let cut = select(res.smin + 1e-5, max(slack_gate, res.smin + 1e-5), need_cost);
                    if (length(ca_c - cl_b.xyz) - cl_a.w - cl_b.w > cut) {{
                        continue;
                    }}
                }} else {{
                    let d_cc = ca_c - cl_b.xyz;
                    let reach = slack_gate + cl_a.w + cl_b.w;
                    if (dot(d_cc, d_cc) > reach * reach) {{
                        continue;
                    }}
                }}
            }}
            let b_start = first_b + cb_i * CLUSTER_SIZE;
            let b_end = min(b_start + b_step, first_b + nb);
            {ia_loop} {{
                let sa = spheres[ia].c;
                let ra_s = sa.w + buf_a;
                let p_a = r_rel * sa.xyz + t_rel;
                if (clearance) {{
                    let cut = select(res.smin + 1e-5, max(slack_gate, res.smin + 1e-5), need_cost);
                    if (length(p_a - cl_b.xyz) - cl_b.w - ra_s > cut) {{
                        continue;
                    }}
                }} else {{
                    let d_sb = p_a - cl_b.xyz;
                    let reach = slack_gate + cl_b.w + ra_s;
                    if (dot(d_sb, d_sb) > reach * reach) {{
                        continue;
                    }}
                }}
                {ib_loop} {{
                    let sb = spheres[ib].c;
                    let rsum = ra_s + (sb.w + buf_b);
                    let diff = p_a - sb.xyz;
                    var dist = 0.0;
                    if (clearance) {{
                        dist = length(diff);
                    }} else {{
                        let thresh = self_margin + rsum + 1e-5;
                        let d2 = dot(diff, diff);
                        if (thresh <= 0.0 || d2 >= thresh * thresh) {{
                            continue;
                        }}
                        dist = sqrt(d2);
                    }}
                    let d = dist - rsum;
                    res.smin = min(res.smin, d);
                    let pen = self_margin - d;
                    if (pen > 0.0) {{
                        res.cost += w_self * pen * pen;
                        if (gradient) {{
                            var u_loc = x_loc;
                            if (dist > 1e-9) {{
                                u_loc = diff / dist;
                            }}
                            let g_loc = 2.0 * w_self * pen * u_loc;
                            f_loc += g_loc;
                            m_loc += cross(sb.xyz, g_loc);
                            res.hit = true;
                        }}
                    }}
                }}
            }}
        }}
    }}
"
            );
        } else {
            w += r"    let first = links[lb].first_sphere;
    for (var ia = first_a; ia < first_a + na; ia++) {
        let sa = spheres[ia].c;
        let ra_s = sa.w + buf_a;
        let p_a = r_rel * sa.xyz + t_rel;
        if (clearance) {
            let cut = select(res.smin + 1e-5, max(slack_gate, res.smin + 1e-5), need_cost);
            if (length(p_a - bb_loc.xyz) - bb_loc.w - ra_s > cut) {
                continue;
            }
        } else {
            let d_sb = p_a - bb_loc.xyz;
            let reach = slack_gate + bb_loc.w + ra_s;
            if (dot(d_sb, d_sb) > reach * reach) {
                continue;
            }
        }
        for (var ib = first + lane; ib < first + links[lb].n_spheres; ib += LANES) {
            let sb = spheres[ib].c;
            let rsum = ra_s + (sb.w + buf_b);
            let diff = p_a - sb.xyz;
            var dist = 0.0;
            if (clearance) {
                dist = length(diff);
            } else {
                let thresh = self_margin + rsum + 1e-5;
                let d2 = dot(diff, diff);
                if (thresh <= 0.0 || d2 >= thresh * thresh) {
                    continue;
                }
                dist = sqrt(d2);
            }
            let d = dist - rsum;
            res.smin = min(res.smin, d);
            let pen = self_margin - d;
            if (pen > 0.0) {
                res.cost += w_self * pen * pen;
                if (gradient) {
                    var u_loc = x_loc;
                    if (dist > 1e-9) {
                        u_loc = diff / dist;
                    }
                    let g_loc = 2.0 * w_self * pen * u_loc;
                    f_loc += g_loc;
                    m_loc += cross(sb.xyz, g_loc);
                    res.hit = true;
                }
            }
        }
    }
";
        }
        w += r"    if (gradient && res.hit) {
        let f_b = rb * f_loc;
        let m_b = rb * m_loc + cross(pb, f_b);
        res.f = f_b;
        res.m = m_b;
    }
    return res;
}
";
        if !clustered {
            w += r"
// Self-collision for clearance-reporting kernels on single-cluster stored-frame robots:
// same tighter-link local frame and per-sphere bound pruning as `self_pair_collision`,
// with the outer sphere loop strided by `LANES` so shared-lane kernels do not repeat outer
// placements and bound tests on every lane while `LANES = 1` runs the same loop nest.
fn self_pair_clearance(
    tile: u32,
    la: u32,
    lb: u32,
    sb_slot: u32,
    ra: mat3x3<f32>,
    pa: vec3<f32>,
    rb: mat3x3<f32>,
    pb: vec3<f32>,
    gate: f32,
    w_self: f32,
    self_margin: f32,
    smin_in: f32,
    gradient: bool,
    x_sign: f32,
    lane: u32,
) -> SelfPair {
    var res = SelfPair(0.0, smin_in, vec3<f32>(0.0), vec3<f32>(0.0), false);
    let rbt = transpose(rb);
    let r_rel = rbt * ra;
    let t_rel = rbt * (pa - pb);
    let x_loc = x_sign * rbt[0];
    let first = links[la].first_sphere;
    let first_b = links[lb].first_sphere;
    let nb = links[lb].n_spheres;
    let buf_a = links[la].c0.w;
    let buf_b = links[lb].c0.w;
    let bb_loc = links[lb].bound;
    var f_loc = vec3<f32>(0.0);
    var m_loc = vec3<f32>(0.0);
    let slack_gate = gate + 1e-5;
    let need_cost = w_self != 0.0;
    for (var ia = first + lane; ia < first + links[la].n_spheres; ia += LANES) {
        let sa = spheres[ia].c;
        let ra_s = sa.w + buf_a;
        let p_a = r_rel * sa.xyz + t_rel;
        let cut = select(res.smin + 1e-5, max(slack_gate, res.smin + 1e-5), need_cost);
        if (length(p_a - bb_loc.xyz) - bb_loc.w - ra_s > cut) {
            continue;
        }
        for (var ib = first_b; ib < first_b + nb; ib++) {
            let sb = spheres[ib].c;
            let rsum = ra_s + (sb.w + buf_b);
            let diff = p_a - sb.xyz;
            let dist = length(diff);
            let d = dist - rsum;
            res.smin = min(res.smin, d);
            if (need_cost) {
                let pen = self_margin - d;
                if (pen > 0.0) {
                    res.cost += w_self * pen * pen;
                    if (gradient) {
                        var u_loc = x_loc;
                        if (dist > 1e-9) {
                            u_loc = diff / dist;
                        }
                        let g_loc = 2.0 * w_self * pen * u_loc;
                        f_loc += g_loc;
                        m_loc += cross(sb.xyz, g_loc);
                        res.hit = true;
                    }
                }
            }
        }
    }
    if (gradient && res.hit) {
        var f_b = vec3<f32>(0.0);
        var m_b = vec3<f32>(0.0);
        if (LANES > 1u) {
            let rb_h = frame_rot(tile, sb_slot);
            let pb_h = frame_pos(tile, sb_slot);
            f_b = rb_h * f_loc;
            m_b = rb_h * m_loc + cross(pb_h, f_b);
        } else {
            f_b = rb * f_loc;
            m_b = rb * m_loc + cross(pb, f_b);
        }
        res.f = f_b;
        res.m = m_b;
    }
    return res;
}
";
        }
    } else if pairs > 0 {
        w += r"
// Self-collision between links `la` and `lb` when frames live in registers, whose link bounding
// spheres cleared `gate`. Transforms `la`'s spheres once into `lb`'s local frame with per-sphere
// bound pruning and squared-distance rejection when `clearance` is false, striding the outer
// sphere loop by `LANES`. Returns force and moment about the origin on `lb` (`la` takes `-f`,
// `-m`).
fn self_pair_reg(
    la: u32,
    lb: u32,
    ra: mat3x3<f32>,
    pa: vec3<f32>,
    rb: mat3x3<f32>,
    pb: vec3<f32>,
    gate: f32,
    w_self: f32,
    self_margin: f32,
    smin_in: f32,
    gradient: bool,
    clearance: bool,
    x_sign: f32,
    lane: u32,
) -> SelfPair {
    var res = SelfPair(0.0, smin_in, vec3<f32>(0.0), vec3<f32>(0.0), false);
    let rbt = transpose(rb);
    let r_rel = rbt * ra;
    let t_rel = rbt * (pa - pb);
    let x_loc = x_sign * vec3<f32>(rb[0].x, rb[1].x, rb[2].x);
    let first = links[la].first_sphere;
    let first_b = links[lb].first_sphere;
    let nb = links[lb].n_spheres;
    let buf_a = links[la].c0.w;
    let buf_b = links[lb].c0.w;
    let bb_loc = links[lb].bound;
    var f_loc = vec3<f32>(0.0);
    var m_loc = vec3<f32>(0.0);
    let slack_gate = gate + 1e-5;
    let need_cost = w_self != 0.0;
    for (var ia = first + lane; ia < first + links[la].n_spheres; ia += LANES) {
        let sa = spheres[ia].c;
        let ra_s = sa.w + buf_a;
        let p_a = r_rel * sa.xyz + t_rel;
        if (clearance) {
            let cut = select(res.smin + 1e-5, max(slack_gate, res.smin + 1e-5), need_cost);
            if (length(p_a - bb_loc.xyz) - bb_loc.w - ra_s > cut) {
                continue;
            }
        } else {
            let d_sb = p_a - bb_loc.xyz;
            let reach = slack_gate + bb_loc.w + ra_s;
            if (dot(d_sb, d_sb) > reach * reach) {
                continue;
            }
        }
        for (var ib = first_b; ib < first_b + nb; ib++) {
            let sb = spheres[ib].c;
            let rsum = ra_s + (sb.w + buf_b);
            let diff = p_a - sb.xyz;
            var dist = 0.0;
            if (clearance) {
                dist = length(diff);
            } else {
                let thresh = self_margin + rsum + 1e-5;
                let d2 = dot(diff, diff);
                if (thresh <= 0.0 || d2 >= thresh * thresh) {
                    continue;
                }
                dist = sqrt(d2);
            }
            let d = dist - rsum;
            res.smin = min(res.smin, d);
            if (!clearance || need_cost) {
                let pen = self_margin - d;
                if (pen > 0.0) {
                    res.cost += w_self * pen * pen;
                    if (gradient) {
                        var u_loc = x_loc;
                        if (dist > 1e-9) {
                            u_loc = diff / dist;
                        }
                        let g_loc = 2.0 * w_self * pen * u_loc;
                        f_loc += g_loc;
                        m_loc += cross(sb.xyz, g_loc);
                        res.hit = true;
                    }
                }
            }
        }
    }
    if (gradient && res.hit) {
        let f_b = rb * f_loc;
        let m_b = rb * m_loc + cross(pb, f_b);
        res.f = f_b;
        res.m = m_b;
    }
    return res;
}
";
    }

    // Track a 32-bit moving-joint mask only on clustered multi-hand robots so single-hand IK skips
    // immobile links and pairs: enabling it on single-cluster bare two-Pandas added ~0.20 ms
    // (+4.5%) on Metal at 1 and 10 targets when both hands are targeted.
    let use_move_mask = clustered && robot.hands() > 1;
    if use_move_mask {
        w += "\n// 32-bit hash of `moving` (`1u << (j & 31u)`), so collision() in IK can skip links and\n";
        w += "// pairs whose moving joints are all unset (conservative above 32 DOF).\n";
        w += "var<private> moving_mask: u32;\n";
        w += "fn set_move_mask() {\n    moving_mask = 0u;\n";
        for d in 0..dof {
            let bit = 1u32 << (d & 31);
            let _ = writeln!(w, "    if (moving[{d}u]) {{ moving_mask |= {bit}u; }}");
        }
        w += "}\n";
    }

    if frames_in_aux {
        w += r"
// Collision cost of the configuration last passed to fk(); with `gradient`, adds d(cost)/dq into
// `grad`. Returns (cost, world clearance, self clearance). Callers pass `gradient` as a constant,
// and `specialize_kernels` writes their `clearance` and `ik_only` in as constants, so the compiler
// drops unused branches from each kernel. With `ik_only`, links and self-collision pairs that no
// joint in `moving_mask` moves are skipped (their gradient on every moving joint is identically
// zero). Lane `lane` of LANES takes every LANES-th
// sphere of a link and every LANES-th inner sphere of a cluster pair: all lanes run the same code
// on different spheres. Each returns its part; group_collision and group_grad combine the lanes.
fn collision(
    cfg: u32,
    world: u32,
    w_world: f32,
    w_self: f32,
    margin: f32,
    self_margin: f32,
    gradient: bool,
    clearance: bool,
    ik_only: bool,
    lane: u32,
) -> vec3<f32> {
    var cost = 0.0;
    var wmin = FAR;
    var smin = FAR;
";
    } else {
        w += r"
// Collision cost of the configuration last passed to fk(); with `gradient`, adds d(cost)/dq into
// `grad`. Returns (cost, world clearance, self clearance). Callers pass `gradient` as a constant,
// and `specialize_kernels` writes `clearance` in as a constant, so the compiler drops unused
// branches from each kernel. Lane `lane` of LANES takes every LANES-th sphere of a link and every
// LANES-th outer sphere of a pair of links: all lanes run the same code on different spheres.
// Each returns its part; group_collision and group_grad combine the lanes.
fn collision(
    cfg: u32,
    world: u32,
    w_world: f32,
    w_self: f32,
    margin: f32,
    self_margin: f32,
    gradient: bool,
    clearance: bool,
    lane: u32,
) -> vec3<f32> {
    var cost = 0.0;
    var wmin = FAR;
    var smin = FAR;
";
    }
    if frames_in_aux {
        w += "    let tile = frame_tile(cfg);\n";
    } else {
        w += "    _ = cfg;\n";
    }
    let chain_masks: Vec<u32> = links.iter().map(|l| dof_mask(robot, &l.chain)).collect();
    let all_moving_mask: u32 = robot
        .ee_links
        .iter()
        .fold(0u32, |mask, &ee| mask | dof_mask(robot, &links[ee].chain));
    if use_move_mask {
        let _ = writeln!(
            w,
            "    let partial_ik = ik_only && moving_mask != {all_moving_mask}u;"
        );
    }
    // World collision walks each moving subtree leaves-first, so that one running wrench per
    // active branch (`wf_s`, `wm_s`) takes children into parents and projects each joint once.
    let has_spheres: Vec<bool> = (0..nl)
        .map(|i| robot.sphere_ranges[i][1] > 0 && !links[i].chain.is_empty())
        .collect();
    let mut active = has_spheres.clone();
    let mut children: Vec<Vec<usize>> = vec![vec![]; nl];
    let mut roots = Vec::new();
    for i in (0..nl).rev() {
        if !active[i] {
            continue;
        }
        match links[i].parent {
            Some(p) if !links[p].chain.is_empty() => {
                active[p] = true;
                children[p].push(i);
            }
            _ => roots.push(i),
        }
    }
    roots.reverse();
    let mut subtree_has_joint = vec![false; nl];
    let mut slots_needed = vec![1usize; nl];
    for i in (0..nl).rev() {
        if !active[i] {
            continue;
        }
        children[i].reverse();
        subtree_has_joint[i] = links[i].joint.actuation().is_some()
            || children[i].iter().any(|&c| subtree_has_joint[c]);
        // Put the heaviest joint-bearing child first so it reuses the parent's accumulator slot.
        children[i].sort_by(|&a, &b| {
            (slots_needed[b], subtree_has_joint[b]).cmp(&(slots_needed[a], subtree_has_joint[a]))
        });
        let mut need = 1usize;
        for (idx, &c) in children[i].iter().enumerate() {
            let child_need = if idx == 0 || !subtree_has_joint[c] {
                slots_needed[c]
            } else {
                1 + slots_needed[c]
            };
            need = need.max(child_need);
        }
        slots_needed[i] = need;
    }
    let max_slots = roots.iter().map(|&r| slots_needed[r]).max().unwrap_or(0);
    if !roots.is_empty() {
        w += "    let range = world_ranges[world];\n";
        w += "    // An obstacle farther from a link's bounding sphere than the margin cannot add cost through\n";
        w += "    // the link's spheres; the gap bounds their clearance from below, a distance grid's by its\n";
        w += "    // box (grid_gap). Links no joint moves are not checked against the world (see `collision`\n";
        w += "    // in cpu.rs).\n";
        w += "    {\n";
        w += "        let world_gate = max(margin, 0.0);\n";
        for s in 0..max_slots {
            let _ = writeln!(
                w,
                "        var wf_{s} = vec3<f32>(0.0);\n        var wm_{s} = vec3<f32>(0.0);\n        var wh_{s} = false;"
            );
        }
        struct WorldWalk<'a> {
            robot: &'a Robot,
            has_spheres: &'a [bool],
            chain_masks: &'a [u32],
            children: &'a [Vec<usize>],
            subtree_has_joint: &'a [bool],
            link_slots: &'a [Option<usize>],
            frames_in_aux: bool,
            use_move_mask: bool,
            guarded: bool,
        }
        impl WorldWalk<'_> {
            fn emit(&self, w: &mut String, node: usize, slot: usize) {
                for (idx, &c) in self.children[node].iter().enumerate() {
                    if idx == 0 || !self.subtree_has_joint[c] {
                        self.emit(w, c, slot);
                    } else {
                        let next = slot + 1;
                        let _ = writeln!(
                            w,
                            "        if (gradient) {{ wf_{next} = vec3<f32>(0.0); wm_{next} = vec3<f32>(0.0); wh_{next} = false; }}"
                        );
                        self.emit(w, c, next);
                        let _ = writeln!(
                            w,
                            "        if (gradient && wh_{next}) {{ wf_{slot} += wf_{next}; wm_{slot} += wm_{next}; wh_{slot} = true; }}"
                        );
                    }
                }
                if self.has_spheres[node] {
                    if self.frames_in_aux {
                        if self.use_move_mask {
                            let cmask = self.chain_masks[node];
                            let _ = write!(
                                w,
                                r"        if (!partial_ik || ({cmask}u & moving_mask) != 0u) {{
            if (gradient) {{
                let lw = link_world_collision(tile, {node}u, range, world_gate, w_world, margin, lane);
                cost += lw.cost;
                wmin = min(wmin, lw.wmin);
                if (lw.hit) {{
                    wf_{slot} += lw.f;
                    wm_{slot} += lw.m;
                    wh_{slot} = true;
                }}
            }} else {{
                let lw = link_world_collision_cost(tile, {node}u, range, world_gate, w_world, margin, lane);
                cost += lw.x;
                wmin = min(wmin, lw.y);
            }}
        }}
"
                            );
                        } else {
                            let _ = write!(
                                w,
                                r"        {{
            if (gradient) {{
                let lw = link_world_collision(tile, {node}u, range, world_gate, w_world, margin, lane);
                cost += lw.cost;
                wmin = min(wmin, lw.wmin);
                if (lw.hit) {{
                    wf_{slot} += lw.f;
                    wm_{slot} += lw.m;
                    wh_{slot} = true;
                }}
            }} else {{
                let lw = link_world_collision_cost(tile, {node}u, range, world_gate, w_world, margin, lane);
                cost += lw.x;
                wmin = min(wmin, lw.y);
            }}
        }}
"
                            );
                        }
                    } else if self.guarded {
                        // The link's word and bit in a touch set.
                        let (word, bit) = (node / 32, 1u32 << (node % 32));
                        let _ = write!(
                            w,
                            r"        {{
            let bl = links[{node}u].bound;
            let bc = rot_{node} * bl.xyz + pos_{node};
            for (var k = 0u; k < range.y; k++) {{
                let o = obstacles[range.x + k];
                let touch = u32(o.r0.w);
                if (touch != 0u && {word}u < world_data[touch]
                    && (world_data[touch + {word}u + 1u] & {bit}u) != 0u) {{
                    continue;
                }}
                var pair_clear = 0.0;
                var pair_margin = margin;
                var pair_gate = world_gate;
                let guard_off = u32(o.r2.w);
                if (guard_off != 0u && {node}u < world_data[guard_off]) {{
                    let gc = bitcast<f32>(world_data[guard_off + 1u + {node}u]);
                    if (gc < 1e20) {{
                        pair_clear = gc;
                        pair_margin = select(0.0, margin, gc > 0.0);
                        pair_gate = max(pair_margin, 0.0);
                    }}
                }}
                var gap = 0.0;
                var skip = false;
                if (HAS_GRIDS && u32(o.center.w) == SDF) {{
                    let raw = grid_gap(o, bc, bl.w);
                    gap = raw - pair_clear;
                    skip = (pair_clear >= 0.0 || raw > 0.0) && gap > pair_gate;
                }} else if (gradient) {{
                    gap = obstacle_distance(o, bc).w - bl.w - pair_clear;
                    skip = gap > pair_gate;
                }} else {{
                    gap = obstacle_distance_prim_scalar(o, bc) - bl.w - pair_clear;
                    skip = gap > pair_gate;
                }}
                if (skip) {{
                    wmin = min(wmin, gap);
                    continue;
                }}
                let first = links[{node}u].first_sphere;
                for (var s = first + lane; s < first + links[{node}u].n_spheres; s += LANES) {{
                    let sp = spheres[s];
                    let c = rot_{node} * sp.c.xyz + pos_{node};
                    if (gradient) {{
                        let dg = obstacle_distance(o, c);
                        let d = dg.w - sp.c.w - pair_clear;
                        wmin = min(wmin, d);
                        let pen = pair_margin - d;
                        if (pen > 0.0) {{
                            cost += w_world * pen * pen;
                            let f = -2.0 * w_world * pen * dg.xyz;
                            wf_{slot} += f;
                            wm_{slot} += cross(c, f);
                            wh_{slot} = true;
                        }}
                    }} else {{
                        let d = obstacle_distance_scalar(o, c) - sp.c.w - pair_clear;
                        wmin = min(wmin, d);
                        let pen = pair_margin - d;
                        if (pen > 0.0) {{
                            cost += w_world * pen * pen;
                        }}
                    }}
                }}
            }}
        }}
"
                        );
                    } else {
                        // The link's word and bit in a touch set.
                        let (word, bit) = (node / 32, 1u32 << (node % 32));
                        let _ = write!(
                            w,
                            r"        {{
            let bl = links[{node}u].bound;
            let bc = rot_{node} * bl.xyz + pos_{node};
            for (var k = 0u; k < range.y; k++) {{
                let o = obstacles[range.x + k];
                let touch = u32(o.r0.w);
                if (touch != 0u && {word}u < world_data[touch]
                    && (world_data[touch + {word}u + 1u] & {bit}u) != 0u) {{
                    continue;
                }}
                var gap = 0.0;
                if (HAS_GRIDS && u32(o.center.w) == SDF) {{
                    gap = grid_gap(o, bc, bl.w);
                }} else if (gradient) {{
                    gap = obstacle_distance(o, bc).w - bl.w;
                }} else {{
                    gap = obstacle_distance_prim_scalar(o, bc) - bl.w;
                }}
                if (gap > world_gate) {{
                    wmin = min(wmin, gap);
                    continue;
                }}
                let first = links[{node}u].first_sphere;
                for (var s = first + lane; s < first + links[{node}u].n_spheres; s += LANES) {{
                    let sp = spheres[s];
                    let c = rot_{node} * sp.c.xyz + pos_{node};
                    if (gradient) {{
                        let dg = obstacle_distance(o, c);
                        let d = dg.w - sp.c.w;
                        wmin = min(wmin, d);
                        let pen = margin - d;
                        if (pen > 0.0) {{
                            cost += w_world * pen * pen;
                            let f = -2.0 * w_world * pen * dg.xyz;
                            wf_{slot} += f;
                            wm_{slot} += cross(c, f);
                            wh_{slot} = true;
                        }}
                    }} else {{
                        let d = obstacle_distance_scalar(o, c) - sp.c.w;
                        wmin = min(wmin, d);
                        let pen = margin - d;
                        if (pen > 0.0) {{
                            cost += w_world * pen * pen;
                        }}
                    }}
                }}
            }}
        }}
"
                        );
                    }
                }
                let link = &self.robot.links[node];
                if let Some((dof, curve)) = link.joint.actuation() {
                    let rate = if curve.is_linear() {
                        format!("links[{node}u].axis.w")
                    } else if self.frames_in_aux {
                        format!("link_rate({node}u)")
                    } else {
                        format!("rate_{node}")
                    };
                    let _ = writeln!(w, "        if (gradient && wh_{slot}) {{");
                    if self.frames_in_aux {
                        let sl = self.link_slots[node].expect("joint link is stored");
                        match link.joint {
                            JointKind::Revolute { .. } => {
                                let _ = writeln!(
                                    w,
                                    "            grad[{dof}u] += {rate} * dot(frame_rot(tile, {sl}u) * links[{node}u].axis.xyz, wm_{slot} - cross(frame_pos(tile, {sl}u), wf_{slot}));"
                                );
                            }
                            JointKind::Prismatic { .. } => {
                                let _ = writeln!(
                                    w,
                                    "            grad[{dof}u] += {rate} * dot(frame_rot(tile, {sl}u) * links[{node}u].axis.xyz, wf_{slot});"
                                );
                            }
                            JointKind::Fixed => {}
                        }
                    } else {
                        match link.joint {
                            JointKind::Revolute { .. } => {
                                let _ = writeln!(
                                    w,
                                    "            grad[{dof}u] += {rate} * dot(rot_{node} * links[{node}u].axis.xyz, wm_{slot} - cross(pos_{node}, wf_{slot}));"
                                );
                            }
                            JointKind::Prismatic { .. } => {
                                let _ = writeln!(
                                    w,
                                    "            grad[{dof}u] += {rate} * dot(rot_{node} * links[{node}u].axis.xyz, wf_{slot});"
                                );
                            }
                            JointKind::Fixed => {}
                        }
                    }
                    w.push_str("        }\n");
                }
            }
        }
        let walk = WorldWalk {
            robot,
            has_spheres: &has_spheres,
            chain_masks: &chain_masks,
            children: &children,
            subtree_has_joint: &subtree_has_joint,
            link_slots: &link_slots,
            frames_in_aux,
            use_move_mask,
            guarded,
        };
        for (idx, &root) in roots.iter().enumerate() {
            if idx > 0 {
                w += "        if (gradient) { wf_0 = vec3<f32>(0.0); wm_0 = vec3<f32>(0.0); wh_0 = false; }\n";
            }
            walk.emit(&mut w, root, 0);
        }
        w += "    }\n";
    }
    if frames_in_aux && (!use_move_mask || (roots.is_empty() && pairs == 0)) {
        w += "    _ = ik_only;\n";
    }
    if pairs > 0 {
        w += "    // Likewise for link pairs whose bounding spheres are farther apart than the self margin.\n";
        w += "    let gate = max(self_margin, 0.0);\n";
        if !frames_in_aux {
            let own = nl - robot.attached.len();
            let mut paired = vec![false; nl];
            for lp in &robot.self_link_pairs {
                paired[lp.a as usize] = true;
                paired[lp.b as usize] = true;
            }
            w += "    if (clearance || w_self != 0.0) {\n";
            for (i, &used) in paired.iter().enumerate() {
                if used {
                    let _ = writeln!(
                        w,
                        "        let bl_{i} = links[{i}u].bound;\n        let bc_{i} = rot_{i} * bl_{i}.xyz + pos_{i};\n        let br_{i} = bl_{i}.w;"
                    );
                }
            }
            for lp in &robot.self_link_pairs {
                let (a0, b0) = (lp.a as usize, lp.b as usize);
                // Orient own-robot pairs so the outer strided loop takes the link with at least
                // `SHARED_LANES` spheres (else more spheres, else the looser bound); pairs with an
                // attached object keep their order so objects of any size share the same shader.
                let swap = if a0 < own && b0 < own {
                    let (na, nb) = (robot.sphere_ranges[a0][1], robot.sphere_ranges[b0][1]);
                    if na < SHARED_LANES || nb < SHARED_LANES {
                        na < nb
                    } else {
                        robot.link_bounds[a0][3] < robot.link_bounds[b0][3]
                    }
                } else {
                    false
                };
                let (a, b) = if swap { (b0, a0) } else { (a0, b0) };
                let x_sign = if swap { "-1.0" } else { "1.0" };
                let common = links[a]
                    .chain
                    .iter()
                    .zip(&links[b].chain)
                    .take_while(|(x, y)| x == y)
                    .count();
                let only_a = &links[a].chain[common..];
                let only_b = &links[b].chain[common..];
                let mut project = String::new();
                if !only_a.is_empty() || !only_b.is_empty() {
                    project += "                if (gradient && sp.hit) {\n";
                    for &i in only_a {
                        project_joint(&mut project, "                    ", i, "-sp.f", "-sp.m");
                    }
                    for &i in only_b {
                        project_joint(&mut project, "                    ", i, "sp.f", "sp.m");
                    }
                    project += "                }\n";
                }
                // For small own-robot link pairs (<= 80 sphere pairs, e.g. Panda's 2–5-sphere
                // links) in multi-lane stepping kernels (`!clearance && LANES > 1u`), a flat
                // world-frame loop keeps all 8 lanes busy and avoids `self_pair_reg`'s 3x3
                // relative-frame setup and register pressure on NVIDIA. Own-robot pairs only, so
                // held objects never alter the WGSL; `clearance` keeps one path across lane counts.
                let flat_branch = if a0 < own && b0 < own && lp.count <= 80 {
                    let nb_c = robot.sphere_ranges[b][1];
                    let total_c = lp.count;
                    let (need_a, need_b) = (!only_a.is_empty(), !only_b.is_empty());
                    let mut fproj = String::new();
                    if need_a || need_b {
                        fproj += "                    if (gradient && hit) {\n";
                        for &i in only_a {
                            project_joint(&mut fproj, "                        ", i, "-fb", "ma");
                        }
                        for &i in only_b {
                            project_joint(&mut fproj, "                        ", i, "fb", "mb");
                        }
                        fproj += "                    }\n";
                    }
                    format!(
                        r"                }} else if (!clearance && LANES > 1u) {{
                    let first_a = links[{a}u].first_sphere;
                    let buf_a = links[{a}u].c0.w;
                    let first_b = links[{b}u].first_sphere;
                    let buf_b = links[{b}u].c0.w;
                    var fb = vec3<f32>(0.0);
                    var ma = vec3<f32>(0.0);
                    var mb = vec3<f32>(0.0);
                    var hit = false;
                    let p_iters = ({total_c}u + (LANES - 1u) - lane) / LANES;
                    for (var pi = 0u; pi < p_iters; pi++) {{
                        let p = lane + pi * LANES;
                        let sa = spheres[first_a + p / {nb_c}u].c;
                        let sb = spheres[first_b + p % {nb_c}u].c;
                        let ca = rot_{a} * sa.xyz + pos_{a};
                        let cb = rot_{b} * sb.xyz + pos_{b};
                        let diff = ca - cb;
                        let rsum = (sa.w + buf_a) + (sb.w + buf_b);
                        let thresh = self_margin + rsum + 1e-5;
                        let d2 = dot(diff, diff);
                        if (thresh <= 0.0 || d2 >= thresh * thresh) {{
                            continue;
                        }}
                        let dist = sqrt(d2);
                        let pen = self_margin - (dist - rsum);
                        if (pen > 0.0) {{
                            cost += w_self * pen * pen;
                            if (gradient) {{
                                var u = vec3<f32>({x_sign}, 0.0, 0.0);
                                if (dist > 1e-9) {{
                                    u = diff / dist;
                                }}
                                let g = 2.0 * w_self * pen * u;
                                fb += g;
                                ma -= cross(ca, g);
                                mb += cross(cb, g);
                                hit = true;
                            }}
                        }}
                    }}
{fproj}"
                    )
                } else {
                    String::new()
                };
                let _ = write!(
                    w,
                    r"        {{
            let dv = bc_{a0} - bc_{b0};
            let bsum = br_{a0} + br_{b0};
            var near = false;
            if (clearance) {{
                let gap = length(dv) - bsum;
                if (gap > gate) {{
                    smin = min(smin, gap);
                }} else {{
                    near = true;
                }}
            }} else {{
                let reach = gate + bsum;
                near = dot(dv, dv) <= reach * reach;
            }}
            if (near) {{
                if (clearance && !gradient) {{
                    // Single flat world-frame loop in `clearance_main`: a nested loop lets Metal
                    // hoist/reassociate `ca` against `pos_b` differently between `LANES = 1` and
                    // `LANES = 8` by 2 ULPs.
                    let first_a = links[{a}u].first_sphere;
                    let na = links[{a}u].n_spheres;
                    let buf_a = links[{a}u].c0.w;
                    let first_b = links[{b}u].first_sphere;
                    let nb = links[{b}u].n_spheres;
                    let buf_b = links[{b}u].c0.w;
                    let total = na * nb;
                    let p_iters = (total + (LANES - 1u) - lane) / LANES;
                    for (var pi = 0u; pi < p_iters; pi++) {{
                        let p = lane + pi * LANES;
                        let sa = spheres[first_a + p / nb].c;
                        let sb = spheres[first_b + p % nb].c;
                        let ca = rot_{a} * sa.xyz + pos_{a};
                        let cb = rot_{b} * sb.xyz + pos_{b};
                        let d = length(ca - cb) - (sa.w + buf_a) - (sb.w + buf_b);
                        smin = min(smin, d);
                    }}
{flat_branch}                }} else {{
                    let sp = self_pair_reg({a}u, {b}u, rot_{a}, pos_{a}, rot_{b}, pos_{b}, gate, w_self, self_margin, smin, gradient, clearance, {x_sign}, lane);
                    cost += sp.cost;
                    smin = sp.smin;
{project}                }}
            }}
        }}
"
                );
            }
            w += "    }\n";
        } else {
            // Too many pairs to write out (or a multi-cluster link): world bounding centers are
            // read from `aux` or `wg_frames`, and full frames only when a pair's bounds clear the
            // gate. Because `LANES`, `HAS_CLUSTERS` and each call site's `clearance` are
            // compile-time constants, each pipeline compiles only one inner loop: clustered or
            // object-holding robots call `self_pair_collision` everywhere; single-cluster bare
            // robots call `self_pair_clearance` (outer sphere loop strided by `LANES`, same loop
            // nest at every lane count) in reporting kernels (`evaluate_main`, `clearance_main`),
            // the flat world-frame pair loop in multi-lane stepping kernels (keeping
            // `self_pair_collision` out of multi-lane `ik_main`, avoiding +0.34–0.65 ms on Metal
            // two-Pandas at 1 and 10 targets), and `self_pair_collision` in single-lane stepping
            // kernels (22% faster on Metal two-Pandas IK at 100 targets: 14.4 → 11.2 ms).
            // `self_pair_clearance` against the flat loop at shared lanes (two Pandas' `evaluate`
            // of 64 to 4,096 configurations): 18–28% faster unweighted on an M4 Pro (Metal) and
            // 15–27% on a Radeon 8060S (RADV), weighted within 3% and 2–11% faster; against
            // `self_pair_collision` at one lane (8,192 and 100,000): 20–31% and 16–33% faster
            // unweighted, weighted within 1.2% on Metal and 1.3% slower on RADV at 8,192
            // (+0.012 ms), the same at 100,000.
            let skip_immobile = if use_move_mask {
                "        if (partial_ik && (h1.x & moving_mask) == 0u) {\n            continue;\n        }\n"
            } else {
                ""
            };
            let clearance_branch = if clustered {
                "        if (LANES > 1u && !HAS_CLUSTERS) {"
            } else {
                r"        if (clearance) {
            let sp = self_pair_clearance(tile, ab.x, ab.y, sb_slot, ra, pa, rb, pb, gate, w_self, self_margin, smin, gradient, x_sign, lane);
            cost += sp.cost;
            smin = sp.smin;
            if (gradient && sp.hit) {
                add_link_wrench(tile, ab.x, -sp.f, -sp.m);
                add_link_wrench(tile, ab.y, sp.f, sp.m);
            }
        } else if (LANES > 1u && !HAS_CLUSTERS) {"
            };
            let _ = write!(
                w,
                r"    for (var l = 0u; l < N_LINK_PAIRS; l++) {{
        let h1 = pairs[2u * l + 1u];
{skip_immobile}        let h0 = pairs[2u * l];
        let sa_slot = h0.x >> 16u;
        let swapped = (h0.y & 0x80000000u) != 0u;
        let sb_slot = (h0.y >> 16u) & 0x7fffu;
        let dv = frame_bound(tile, sa_slot) - frame_bound(tile, sb_slot);
        let bsum = bitcast<f32>(h1.y);
        if (clearance) {{
            let gap = length(dv) - bsum;
            if (gap > gate) {{
                smin = min(smin, gap);
                continue;
            }}
        }} else {{
            let reach = gate + bsum;
            if (dot(dv, dv) > reach * reach) {{
                continue;
            }}
        }}
        let ab = h0 & vec2<u32>(0xffffu);
        let x_sign = select(1.0, -1.0, swapped);
        let ra = frame_rot(tile, sa_slot);
        let pa = frame_pos(tile, sa_slot);
        let rb = frame_rot(tile, sb_slot);
        let pb = frame_pos(tile, sb_slot);
{clearance_branch}
            let span = pairs[2u * N_LINK_PAIRS + l];
            var fb = vec3<f32>(0.0);
            var ma = vec3<f32>(0.0);
            var mb = vec3<f32>(0.0);
            var hit = false;
            for (var k = span.x + lane; k < span.x + span.y; k += LANES) {{
                let pr = pairs[k];
                let sa = spheres[pr.x];
                let sb = spheres[pr.y];
                let ca = ra * sa.c.xyz + pa;
                let cb = rb * sb.c.xyz + pb;
                let diff = ca - cb;
                let dist = length(diff);
                let d = dist - (sa.c.w + sa.self_buf) - (sb.c.w + sb.self_buf);
                smin = min(smin, d);
                let pen = self_margin - d;
                if (pen > 0.0) {{
                    cost += w_self * pen * pen;
                    if (gradient) {{
                        var u = vec3<f32>(x_sign, 0.0, 0.0);
                        if (dist > 1e-9) {{
                            u = diff / dist;
                        }}
                        let g = 2.0 * w_self * pen * u;
                        fb += g;
                        ma -= cross(ca, g);
                        mb += cross(cb, g);
                        hit = true;
                    }}
                }}
            }}
            if (gradient && hit) {{
                add_link_wrench(tile, ab.x, -fb, ma);
                add_link_wrench(tile, ab.y, fb, mb);
            }}
        }} else {{
            let sp = self_pair_collision(ab.x, ab.y, ra, pa, rb, pb, gate, w_self, self_margin, smin, gradient, clearance, x_sign, lane);
            cost += sp.cost;
            smin = sp.smin;
            if (gradient && sp.hit) {{
                add_link_wrench(tile, ab.x, -sp.f, -sp.m);
                add_link_wrench(tile, ab.y, sp.f, sp.m);
            }}
        }}
    }}
"
            );
        }
    } else {
        w += "    _ = clearance;\n";
    }
    w += "    return vec3<f32>(cost, wmin, smin);\n}\n";
    w
}

fn v4(v: Vec3, w: f32) -> [f32; 4] {
    [v.x, v.y, v.z, w]
}

#[derive(Clone)]
pub(crate) struct GpuBackend {
    robot: Robot,
    info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    kernels: Arc<Kernels>,
    /// Kernels built on this device. Every backend derived with `with_robot` shares them, so
    /// attaching and detaching objects compiles each robot shape once.
    built: Arc<Mutex<Built>>,
    buffers: RobotBuffers,
    /// The grid kernels, built on first use and shared like `built`.
    grids: Arc<OnceLock<GridKernels>>,
    grid_buffers: Arc<Mutex<GridBuffers>>,
    /// The robot prepared for the CPU's SIMD collision checks, which answer searches' edge checks.
    lanes: Arc<Lanes>,
    /// The device's CPU work (searches, preparing depth images) runs here, never on rayon's global
    /// pool, so a host's own parallel work cannot hold it past a time budget.
    pool: Arc<ThreadPool>,
    /// Small buffers of calls that are over, for the next small call: making a dozen costs a
    /// small IK call more than filling them. Shared by the backends `with_robot` derives.
    spare: Arc<Mutex<Vec<wgpu::Buffer>>>,
}

/// Building distance grids (grids.wgsl), which needs no robot.
struct GridKernels {
    layout: wgpu::BindGroupLayout,
    depth_occupancy: wgpu::ComputePipeline,
    depth_hits: wgpu::ComputePipeline,
    map_update: wgpu::ComputePipeline,
    /// `map_update` when one image decides ([`Weighing::Latest`]): built with its own `HIT` and
    /// `MISS`.
    map_update_latest: wgpu::ComputePipeline,
    edt_pass: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
}

impl GridKernels {
    fn new(device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Result<Self> {
        use crate::sdf::{
            CLAMP, HIT, LATEST_HIT, LATEST_MISS, MISS, OCCLUDED, SHADOWED, UNOBSERVED,
        };
        let source = [
            "alias Vec4 = vec4<f32>;\n",
            &format!("const WORKGROUP: u32 = {WORKGROUP}u;\n"),
            &format!(
                "override HIT: i32 = {HIT};\noverride MISS: i32 = {MISS};\nconst UNOBSERVED: i32 = {UNOBSERVED};\nconst SHADOWED: i32 = {SHADOWED};\nconst OCCLUDED: i32 = {OCCLUDED};\n"
            ),
            &format!("const CLAMP_LO: i32 = {};\nconst CLAMP_HI: i32 = {};\n", CLAMP.0, CLAMP.1),
            GpuGridParams::WGSL,
            include_str!("grids.wgsl"),
        ]
        .concat();
        let cannot = |e: wgpu::Error| {
            Error::Gpu(format!(
                "{} ({:?}) cannot build the grid kernels: {e}",
                info.name, info.backend
            ))
        };
        let module = scoped_module(device, info, "the grid kernels", || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("grids"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        })?;
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform)];
        entries.extend(
            (1..=2).map(|b| entry(b, wgpu::BufferBindingType::Storage { read_only: true })),
        );
        entries.extend(
            (3..=9).map(|b| entry(b, wgpu::BufferBindingType::Storage { read_only: false })),
        );
        entries.push(entry(
            10,
            wgpu::BufferBindingType::Storage { read_only: true },
        ));
        let (layout, pipeline_layout) = scoped(device, || {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("grids"),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            (layout, pipeline_layout)
        })
        .map_err(cannot)?;
        let latest = [
            ("HIT", f64::from(LATEST_HIT)),
            ("MISS", f64::from(LATEST_MISS)),
        ];
        let each: [(&str, &[(&str, f64)]); 6] = [
            ("depth_occupancy", &[]),
            ("depth_hits", &[]),
            ("map_update", &[]),
            ("map_update", &latest),
            ("edt_pass", &[]),
            ("finish", &[]),
        ];
        // Drivers compile each pipeline on the thread that asks for it: every pipeline is built on
        // a thread of its own.
        let built = together(each.into_iter().map(|(entry, constants)| {
            let (pipeline_layout, module) = (&pipeline_layout, &module);
            move || {
                scoped(device, || {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(entry),
                        layout: Some(pipeline_layout),
                        module,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants,
                            ..Default::default()
                        },
                        cache: None,
                    })
                })
            }
        }));
        let built: std::result::Result<Vec<_>, _> = built.into_iter().collect();
        let mut built = built.map_err(cannot)?.into_iter();
        let mut next = || built.next().expect("a pipeline for every entry");
        Ok(Self {
            depth_occupancy: next(),
            depth_hits: next(),
            map_update: next(),
            map_update_latest: next(),
            edt_pass: next(),
            finish: next(),
            layout,
        })
    }
}

/// Buffers for building grids, kept for the next build: wgpu zero-fills new buffers, which took
/// longer than the distance transform itself. Each grows to the largest size asked for.
#[derive(Default)]
struct GridBuffers(HashMap<&'static str, wgpu::Buffer>);

struct GridSizes {
    points: usize,
    edt: usize,
    pixels: usize,
    robot: usize,
    table: usize,
    readback: usize,
}

impl GridBuffers {
    /// Bindings 1 to 10 of grids.wgsl, plus a reusable staging buffer for reading back
    /// `sizes.readback` `u32` words.
    fn bindings(
        &mut self,
        device: &wgpu::Device,
        sizes: GridSizes,
    ) -> ([&wgpu::Buffer; 10], &wgpu::Buffer) {
        let words = [
            ("depth", sizes.pixels),
            ("robot", sizes.robot),
            ("bits", sizes.points.div_ceil(32)),
            ("to solid", sizes.edt),
            ("to free", sizes.edt),
            ("next solid", sizes.edt),
            ("next free", sizes.edt),
            ("envelope", sizes.edt),
            ("log-odds", sizes.points.div_ceil(4)),
            ("finishing table", sizes.table),
        ];
        for (name, len) in words {
            if self
                .0
                .get(name)
                .is_none_or(|b| b.size() < (len.max(4) * 4) as u64)
            {
                self.0.insert(name, storage_zeroed(device, name, len));
            }
        }
        let readback_bytes = (sizes.readback.max(1) * 4) as u64;
        if self
            .0
            .get("staging")
            .is_none_or(|b| b.size() < readback_bytes)
        {
            self.0.insert(
                "staging",
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("grid staging"),
                    size: readback_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            );
        }
        (words.map(|(name, _)| &self.0[name]), &self.0["staging"])
    }
}

/// The compiled kernels for one robot shape: one module, and its pipelines.
struct Kernels {
    layout0: wgpu::BindGroupLayout,
    ik_select: wgpu::ComputePipeline,
    traj_search: wgpu::ComputePipeline,
    lbfgs_direction: wgpu::ComputePipeline,
    /// The module and layout every pipeline is built from, for those built when first needed.
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    /// The kernels that check collision in worlds without distance grids or guarded touches.
    plain: Checks,
    /// Those for worlds with distance grids (`HAS_GRIDS` in kernels.wgsl), built when the device
    /// first uploads one (`GpuBackend::upload_worlds`).
    gridded: OnceLock<Checks>,
    /// Robot-specific WGSL with guarded-touch checks and its `(dof, hands, staged)` shape, kept to
    /// compile `guarded` lazily only if a guarded world is uploaded (zero shader change otherwise).
    guarded_source: String,
    shape: (usize, usize, usize),
    /// Whether the module uses WGSL subgroup reductions instead of workgroup-memory barriers.
    subgroups: bool,
    /// The module and collision kernels for worlds with guarded touches (and grids), built when
    /// the device first uploads one (`GpuBackend::upload_worlds`).
    guarded: OnceLock<GuardedChecks>,
    /// The `ik_offset_readout` pipeline for calls with a non-zero tool offset, built lazily from
    /// `module` on first use or in `build_all` (`LANES = 1`, no collision checks, so one pipeline
    /// covers plain, gridded and guarded worlds; `ik_main` is the same with or without tools).
    ik_offset_readout: OnceLock<wgpu::ComputePipeline>,
}

/// Separate shader module and pipelines for worlds with guarded touches, so unguarded worlds keep
/// their shader byte-for-byte free of guard code.
// Unmeasured; `a_guard_no_check_reads_leaves_every_result_as_it_was` holds it to the unguarded one.
struct GuardedChecks {
    module: wgpu::ShaderModule,
    checks: Checks,
}

/// The kernels that check collision, for worlds with distance grids or for worlds without.
struct Checks {
    /// One lane per configuration, for large batches and IK without the push (`ik_lanes`).
    single: CollisionKernels,
    /// SHARED_LANES per configuration, for batches too small to fill the GPU with one, which for IK
    /// depends on the robot (`ik_lanes`).
    shared: CollisionKernels,
    /// The trajectory kernels that keep constraints, for one lane and SHARED_LANES, built the
    /// first time a constrained path is optimized (`Kernels::constrain`).
    constrained: OnceLock<[TrajKernels; 2]>,
}

/// The per-sample trajectory kernels, built to keep constraints.
struct TrajKernels {
    traj_costs: wgpu::ComputePipeline,
    traj_samples: wgpu::ComputePipeline,
}

/// The kernels that check collision, built for one number of lanes per configuration.
struct CollisionKernels {
    evaluate: wgpu::ComputePipeline,
    clearance: wgpu::ComputePipeline,
    ik: wgpu::ComputePipeline,
    traj_costs: wgpu::ComputePipeline,
    traj_samples: wgpu::ComputePipeline,
}

/// What a pipeline is built for: `LANES`, `CONSTRAINED` and `HAS_GRIDS` in kernels.wgsl.
#[derive(Clone, Copy)]
struct Constants {
    lanes: u32,
    constrained: bool,
    grids: bool,
}

/// The entries of `CollisionKernels`, in its order.
const COLLISION: [&str; 5] = [
    "evaluate_main",
    "clearance_main",
    "ik_main",
    "traj_costs",
    "traj_samples",
];

/// The pipelines of `Checks` for worlds with distance grids (`grids`) or without, in the order
/// `Checks::from_built` takes them: the collision kernels for one lane and for SHARED_LANES.
fn check_entries(grids: bool) -> impl Iterator<Item = (&'static str, Constants)> {
    [1, SHARED_LANES].into_iter().flat_map(move |lanes| {
        let constants = Constants {
            lanes,
            constrained: false,
            grids,
        };
        COLLISION.map(|entry| (entry, constants))
    })
}

/// The trajectory kernels that keep constraints, for one lane and SHARED_LANES.
fn constrained_entries(grids: bool) -> impl Iterator<Item = (&'static str, Constants)> {
    [1, SHARED_LANES].into_iter().flat_map(move |lanes| {
        let constants = Constants {
            lanes,
            constrained: true,
            grids,
        };
        ["traj_costs", "traj_samples"].map(|entry| (entry, constants))
    })
}

fn next_pipeline(built: &mut impl Iterator<Item = wgpu::ComputePipeline>) -> wgpu::ComputePipeline {
    built.next().expect("a pipeline for every entry")
}

impl CollisionKernels {
    fn from_built(built: &mut impl Iterator<Item = wgpu::ComputePipeline>) -> Self {
        Self {
            evaluate: next_pipeline(built),
            clearance: next_pipeline(built),
            ik: next_pipeline(built),
            traj_costs: next_pipeline(built),
            traj_samples: next_pipeline(built),
        }
    }
}

impl TrajKernels {
    /// Both lane counts' kernels from `built`, in the order of `constrained_entries`.
    fn from_built(built: &mut impl Iterator<Item = wgpu::ComputePipeline>) -> [Self; 2] {
        [(); 2].map(|()| Self {
            traj_costs: next_pipeline(built),
            traj_samples: next_pipeline(built),
        })
    }
}

impl Checks {
    /// The checks from `built`, in the order of `check_entries`, then `constrained_entries` with
    /// `constrained`.
    fn from_built(
        built: &mut impl Iterator<Item = wgpu::ComputePipeline>,
        constrained: bool,
    ) -> Self {
        let (single, shared) = (
            CollisionKernels::from_built(built),
            CollisionKernels::from_built(built),
        );
        let kept = OnceLock::new();
        if constrained {
            kept.get_or_init(|| TrajKernels::from_built(built));
        }
        Self {
            single,
            shared,
            constrained: kept,
        }
    }

    /// The collision kernels for `lanes` (from `lanes_for` or `ik_lanes`).
    fn collision(&self, lanes: u32) -> &CollisionKernels {
        if lanes == 1 {
            &self.single
        } else {
            &self.shared
        }
    }

    /// The per-sample trajectory kernels for `lanes`: costs, then gradients, keeping constraints
    /// with `constrained`, once `Kernels::constrain` has built those.
    fn traj(&self, lanes: u32, constrained: bool) -> [&wgpu::ComputePipeline; 2] {
        if !constrained {
            let c = self.collision(lanes);
            return [&c.traj_costs, &c.traj_samples];
        }
        let built = self.constrained.get();
        let built = built.expect("a constrained path's kernels are built before it is optimized");
        let t = &built[usize::from(lanes != 1)];
        [&t.traj_costs, &t.traj_samples]
    }
}

impl Kernels {
    /// The kernels that check collision in worlds with guarded touches, distance grids or neither.
    fn checks(&self, grids: bool, guards: bool) -> &Checks {
        if guards {
            let built = self.guarded.get();
            return &built
                .expect("a device builds the kernels for guarded touches when it first uploads one")
                .checks;
        }
        if !grids {
            return &self.plain;
        }
        let built = self.gridded.get();
        built.expect("a device builds the kernels for grids when it first uploads one")
    }

    /// The pipelines of `entries`, each built on a thread of its own: drivers compile a pipeline
    /// on the thread that asks for it, and each takes a tenth of a second or more.
    fn build(
        &self,
        device: &wgpu::Device,
        info: &wgpu::AdapterInfo,
        what: &str,
        entries: impl Iterator<Item = (&'static str, Constants)>,
    ) -> Result<std::vec::IntoIter<wgpu::ComputePipeline>> {
        built_pipelines(device, info, &self.layout, &self.module, what, entries)
    }

    /// Builds the kernels that check collision in worlds with distance grids unless they are
    /// built, with those that keep constraints where the plain ones have them.
    fn build_gridded(&self, device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Result<()> {
        if self.gridded.get().is_some() {
            return Ok(());
        }
        let constrained = self.plain.constrained.get().is_some();
        let kept =
            constrained_entries(/* grids */ true).take(if constrained { usize::MAX } else { 0 });
        let entries = check_entries(/* grids */ true).chain(kept);
        let what = "the kernels for distance grids";
        let mut built = self.build(device, info, what, entries)?;
        let checks = Checks::from_built(&mut built, constrained);
        verify_checks_subgroups(info, self.subgroups, &checks, what)?;
        self.gridded.get_or_init(|| checks);
        Ok(())
    }

    /// Builds the module and kernels for worlds with guarded touches (and grids) unless they are
    /// built, with those that keep constraints where the plain ones have them.
    fn build_guarded(&self, device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Result<()> {
        if self.guarded.get().is_some() {
            return Ok(());
        }
        let module = compile_module(
            device,
            info,
            &self.guarded_source,
            self.shape,
            self.subgroups,
        )?;
        let constrained = self.plain.constrained.get().is_some();
        let kept =
            constrained_entries(/* grids */ true).take(if constrained { usize::MAX } else { 0 });
        let entries = check_entries(/* grids */ true).chain(kept);
        let what = "the kernels for guarded touches";
        let mut built = built_pipelines(device, info, &self.layout, &module, what, entries)?;
        let checks = Checks::from_built(&mut built, constrained);
        verify_checks_subgroups(info, self.subgroups, &checks, what)?;
        self.guarded
            .get_or_init(|| GuardedChecks { module, checks });
        Ok(())
    }

    /// The `ik_offset_readout` pipeline (`LANES = 1`), built lazily from the main module on first
    /// use.
    fn ik_offset_readout(
        &self,
        device: &wgpu::Device,
        info: &wgpu::AdapterInfo,
    ) -> Result<&wgpu::ComputePipeline> {
        if let Some(built) = self.ik_offset_readout.get() {
            return Ok(built);
        }
        let single = Constants {
            lanes: 1,
            constrained: false,
            grids: false,
        };
        let what = "the tool-offset IK readout kernel";
        let mut built = self.build(
            device,
            info,
            what,
            std::iter::once(("ik_offset_readout", single)),
        )?;
        let pipe = next_pipeline(&mut built);
        Ok(self.ik_offset_readout.get_or_init(|| pipe))
    }

    /// Builds the trajectory kernels that keep constraints for each kind of world whose kernels
    /// are built, side by side, unless they are built.
    fn constrain(&self, device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Result<()> {
        let kinds = [(Some(&self.plain), false), (self.gridded.get(), true)];
        let missing: Vec<(&Checks, bool)> = kinds
            .into_iter()
            .filter_map(|(checks, grids)| Some((checks?, grids)))
            .filter(|(checks, _)| checks.constrained.get().is_none())
            .collect();
        if !missing.is_empty() {
            let entries = missing
                .iter()
                .flat_map(|&(_, grids)| constrained_entries(grids));
            let what = "the constrained trajectory kernels";
            let mut built = self.build(device, info, what, entries)?;
            for (checks, _) in missing {
                let traj = TrajKernels::from_built(&mut built);
                verify_subgroup_pipelines(
                    info,
                    self.subgroups,
                    [&traj[1].traj_costs, &traj[1].traj_samples],
                    what,
                )?;
                checks.constrained.get_or_init(|| traj);
            }
        }
        if let Some(guarded) = self.guarded.get()
            && guarded.checks.constrained.get().is_none()
        {
            let what = "the constrained guarded trajectory kernels";
            let mut built = built_pipelines(
                device,
                info,
                &self.layout,
                &guarded.module,
                what,
                constrained_entries(/* grids */ true),
            )?;
            let traj = TrajKernels::from_built(&mut built);
            verify_subgroup_pipelines(
                info,
                self.subgroups,
                [&traj[1].traj_costs, &traj[1].traj_samples],
                what,
            )?;
            guarded.checks.constrained.get_or_init(|| traj);
        }
        Ok(())
    }
}

/// What each of `jobs` returns, in their order, each run on a thread of its own: for work a
/// driver does on the calling thread, such as compiling a pipeline.
fn together<T: Send>(jobs: impl Iterator<Item = impl FnOnce() -> T + Send>) -> Vec<T> {
    std::thread::scope(|s| {
        #[expect(
            clippy::needless_collect,
            reason = "every job starts before the first is waited for"
        )]
        let running: Vec<_> = jobs.map(|job| s.spawn(job)).collect();
        let done = running.into_iter().map(|thread| thread.join());
        done.map(|result| result.expect("the job does not panic"))
            .collect()
    })
}

/// The pipelines of `entries` from `module`, each built on a thread of its own (`together`), or
/// the first error, which says the adapter cannot build `what`.
fn built_pipelines(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    what: &str,
    entries: impl Iterator<Item = (&'static str, Constants)>,
) -> Result<std::vec::IntoIter<wgpu::ComputePipeline>> {
    let built = together(
        entries
            .map(|(entry, constants)| move || pipeline(device, layout, module, entry, constants)),
    );
    let built: std::result::Result<Vec<_>, _> = built.into_iter().collect();
    let built = built.map_err(|e| {
        Error::Gpu(format!(
            "{} ({:?}) cannot build {what}: {e}",
            info.name, info.backend
        ))
    })?;
    Ok(built.into_iter())
}

/// The pipeline for kernel `entry`, built for `constants`.
fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
    constants: Constants,
) -> std::result::Result<wgpu::ComputePipeline, wgpu::Error> {
    // Overrides left at their defaults (false) are not passed, so a module need not declare them.
    let flags = [
        ("CONSTRAINED", constants.constrained),
        ("HAS_GRIDS", constants.grids),
    ];
    let set = flags
        .into_iter()
        .filter(|&(_, on)| on)
        .map(|(name, _)| (name, 1.0));
    let constants: Vec<_> = std::iter::once(("LANES", f64::from(constants.lanes)))
        .chain(set)
        .collect();
    // A failure, wgpu's or the driver's, is an error, not a panic: wgpu keeps error scopes by
    // thread, and each pipeline is built on one of its own (`together`).
    let refused = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let built = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &constants,
            // Every kernel writes its workgroup memory before reading it.
            zero_initialize_workgroup_memory: false,
        },
        cache: None,
    });
    let invalid = pollster::block_on(scope.pop());
    let refused = pollster::block_on(refused.pop());
    match invalid.or(refused) {
        Some(error) => Err(error),
        None => Ok(built),
    }
}

/// The robot as the kernels read it.
#[derive(Clone)]
struct RobotBuffers {
    links: wgpu::Buffer,
    spheres: wgpu::Buffer,
    pairs: wgpu::Buffer,
    limits: wgpu::Buffer,
}

impl RobotBuffers {
    fn new(device: &wgpu::Device, robot: &Robot) -> Result<Self> {
        // Where frames are stored, a link's parent and its frame's slot share `GpuLink::parent`, 16
        // bits each: a field of its own would grow every robot's links from 128 bytes to 144.
        let links = robot.links.len();
        if uses_frames(robot) && links >= 0xffff {
            return Err(Error::Gpu(format!(
                "a robot of {links} links with stored GPU frames: the GPU kernels address at most \
                 65,534 links of such a robot"
            )));
        }
        let (slot, _) = stored_links(robot);
        let gpu_links: Vec<GpuLink> = robot
            .links
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let (axis, c, joint_info) = match l.joint {
                    JointKind::Fixed => (Vec3::ZERO, [0.0; 5], 0),
                    JointKind::Revolute {
                        dof, axis, curve, ..
                    } => (axis, curve.0, ((dof as u32) << 2) | 1),
                    JointKind::Prismatic {
                        dof, axis, curve, ..
                    } => (axis, curve.0, ((dof as u32) << 2) | 2),
                };
                let self_buf = if robot.sphere_ranges[i][1] > 0 {
                    robot.spheres[robot.sphere_ranges[i][0] as usize].self_buffer
                } else {
                    0.0
                };
                GpuLink {
                    c0: v4(l.origin.rot.x_axis, self_buf),
                    c1: v4(l.origin.rot.y_axis, 0.0),
                    c2: v4(l.origin.rot.z_axis, 0.0),
                    trans: v4(l.origin.trans, c[0]),
                    axis: v4(axis, c[1]),
                    curve: [c[2], c[3], c[4], 0.0],
                    bound: robot.link_bounds[i],
                    first_sphere: robot.sphere_ranges[i][0],
                    n_spheres: robot.sphere_ranges[i][1],
                    parent: ((slot[i].unwrap_or(0) as u32) << 16)
                        | l.parent.map_or(0xffff, |p| p as u32),
                    joint_info,
                }
            })
            .collect();
        let clustered = uses_clusters(robot);
        let cluster_offset = robot.spheres.len() as u32;
        let mut gpu_spheres: Vec<GpuSphere> = robot
            .spheres
            .iter()
            .map(|s| GpuSphere {
                c: v4(s.center, s.radius),
                self_buf: s.self_buffer,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            })
            .collect();
        let pair_mask = |lp: &crate::robot::LinkPair| -> u32 {
            let (a, b) = (lp.a as usize, lp.b as usize);
            let common = robot.links[a]
                .chain
                .iter()
                .zip(&robot.links[b].chain)
                .take_while(|(x, y)| x == y)
                .count();
            dof_mask(robot, &robot.links[a].chain[common..])
                | dof_mask(robot, &robot.links[b].chain[common..])
        };
        let frames_in_aux = uses_frames(robot);
        // Orient each stored-frame link pair with the looser bounding sphere first so
        // `self_pair_collision` and `self_pair_clearance` test the looser link against the
        // tighter link's bounds without a per-pair branch.
        let orient = |lp: &crate::robot::LinkPair| -> (u32, u32, bool) {
            let (a, b) = (lp.a as usize, lp.b as usize);
            if robot.link_bounds[a][3] < robot.link_bounds[b][3] {
                (lp.b, lp.a, true)
            } else {
                (lp.a, lp.b, false)
            }
        };
        let packed_header = |lp: &crate::robot::LinkPair| -> [[u32; 2]; 2] {
            let (la, lb, swapped) = orient(lp);
            let (a, b) = (la as usize, lb as usize);
            let sa = u32::try_from(slot[a].expect("paired link has a frame slot"))
                .expect("frame slot fits in u16");
            let sb = u32::try_from(slot[b].expect("paired link has a frame slot"))
                .expect("frame slot fits in u16");
            assert!(sb < 0x8000, "frame slot fits in 15 bits");
            let sb_packed = (sb << 16) | if swapped { 0x8000_0000 } else { 0 };
            let bsum = (robot.link_bounds[a][3] + robot.link_bounds[b][3]).to_bits();
            [[(sa << 16) | la, sb_packed | lb], [pair_mask(lp), bsum]]
        };
        let gpu_pairs: Vec<[u32; 2]> = if clustered {
            gpu_spheres.extend(robot.link_clusters.iter().map(|&c| GpuSphere {
                c,
                self_buf: 0.0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            }));
            // Each link pair as `[(sa_slot << 16) | la, (sb_slot << 16) | lb]` then
            // `[pair_mask, bsum.to_bits()]`, followed by each link's
            // `[first_cluster_in_spheres, n_clusters]`. No flat sphere-pair table is uploaded.
            robot
                .self_link_pairs
                .iter()
                .flat_map(packed_header)
                .chain(
                    robot
                        .cluster_ranges
                        .iter()
                        .map(|&[first, count]| [cluster_offset + first, count]),
                )
                .collect()
        } else if frames_in_aux {
            // Single-cluster stored-frame robots use the same packed pair headers so the hot
            // bounding-sphere rejection loop touches no `links[]` entries, followed by each pair's
            // `[first, count]` into the flat sphere-pair table (oriented to match `(la, lb)`).
            let skip = 3 * u32::try_from(robot.self_link_pairs.len())
                .expect("link pair count fits in u32");
            let flat = robot.self_link_pairs.iter().flat_map(|lp| {
                let (_, _, swapped) = orient(lp);
                let slice = &robot.self_pairs[lp.first as usize..(lp.first + lp.count) as usize];
                slice
                    .iter()
                    .map(move |&[a, b]| if swapped { [b, a] } else { [a, b] })
            });
            robot
                .self_link_pairs
                .iter()
                .flat_map(packed_header)
                .chain(
                    robot
                        .self_link_pairs
                        .iter()
                        .map(|lp| [skip + lp.first, lp.count]),
                )
                .chain(flat)
                .collect()
        } else {
            // Unrolled robots walk each link's sphere range directly in `self_pair_reg` and do
            // not read `pairs`.
            Vec::new()
        };
        // Continuous joints are unbounded. Their limits go up as `world::FAR`, which no joint
        // reaches, not as infinities: a shader may assume its floats finite, and then `clamp`
        // between infinities need not leave a value as it is.
        let gpu_limits: Vec<[f32; 2]> = (0..robot.dof())
            .map(|j| {
                let [lower, upper] = robot.bounds(j);
                [lower.max(-world::FAR), upper.min(world::FAR)]
            })
            .collect();

        Ok(Self {
            links: storage(device, "links", &gpu_links),
            spheres: storage(device, "spheres", &gpu_spheres),
            pairs: storage(device, "pairs", &gpu_pairs),
            limits: storage(device, "limits", &gpu_limits),
        })
    }
}

/// Which optional kernel variants `build_kernels` compiles into a robot's [`Kernels`].
#[derive(Clone, Copy)]
struct KernelFlags {
    grids: bool,
    guards: bool,
    subgroups: bool,
}

/// The kernels built on a device, by their robot-specific source, and whether the device has
/// uploaded a world that holds a distance grid, from when on every robot's kernels have pipelines
/// for grids too.
#[derive(Default)]
struct Built {
    kernels: HashMap<String, Arc<Kernels>>,
    grids: bool,
    guards: bool,
}

/// The kernels for `robot`'s shape, built on `device` unless `built` already holds them, with the
/// pipelines for distance grids where the device has uploaded one.
fn kernels_for(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    built: &Mutex<Built>,
    robot: &Robot,
    subgroups: bool,
) -> Result<Arc<Kernels>> {
    let room = device.limits().max_compute_workgroup_storage_size;
    kernels_staged(
        device,
        info,
        built,
        robot,
        staged_joints(robot.dof(), room),
        subgroups,
    )
}

/// [`kernels_for`], the lanes of a configuration passing each other `staged` joints a round.
fn kernels_staged(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    built: &Mutex<Built>,
    robot: &Robot,
    staged: usize,
    subgroups: bool,
) -> Result<Arc<Kernels>> {
    let room = device.limits().max_compute_workgroup_storage_size;
    let wg_frames = use_wg_frames(robot, staged, room);
    let stages = robot.dof().div_ceil(staged);
    let robot_source = format!(
        "{}const STAGED: u32 = {staged}u;\nconst STAGES: u32 = {stages}u;\n",
        robot_wgsl_with(robot, wg_frames),
    );
    let mut built = built
        .lock()
        .expect("no thread panics while holding the kernel cache");
    if let Some(kernels) = built.kernels.get(&robot_source) {
        return Ok(kernels.clone());
    }
    let guarded_source = format!(
        "{}const STAGED: u32 = {staged}u;\nconst STAGES: u32 = {stages}u;\n",
        robot_wgsl_inner(robot, wg_frames, /* guarded */ true),
    );
    let kernels = Arc::new(build_kernels(
        device,
        info,
        &robot_source,
        guarded_source,
        KernelFlags {
            grids: built.grids,
            guards: built.guards,
            subgroups,
        },
        (robot.dof(), robot.hands(), staged),
    )?);
    built.kernels.insert(robot_source, kernels.clone());
    Ok(kernels)
}

/// `kernels.wgsl` as a robot whose frames are stored (`frames_in_aux`) or whose stacked hands
/// solve in primal form (`primal_stack`) compiles it; every other robot compiles the file with
/// only the register-frame `collision` clearance flag added. Each rewrite asserts how many times
/// its text appears, so one that stops matching fails the first build of such a robot. The
/// rewrites stay out of the shared text because there, behind constants that fold them away for
/// the other robots, they can still cost those robots time on RADV: written into `kernels.wgsl`
/// (against `b5f5dc4`, which is without them), `frames_in_aux` made the Panda's GPU `plan` of 16
/// and 256 problems from its default configuration past a ball at each hand's halfway pose (4
/// seeds) 1.3 to 2.1% slower on a Radeon 8060S (RADV), and its GPU `solve_ik` of 1,000 reachable
/// targets 6.3 to 7.4% slower at the lower quartile, in two alternated rounds; on an M3 Max
/// (Metal) they moved under 1% either way. Keeping `primal_stack` out of shared `ik_step` leaves
/// every non-primal robot's compiled WGSL bit-identical. They can go into the shared text when
/// those runs read the same on RADV with them there.
fn specialize_kernels(
    source: &str,
    frames_in_aux: bool,
    use_move_mask: bool,
    primal_stack: bool,
) -> Cow<'_, str> {
    let replace_exact = |s: &mut String, from: &str, to: &str, expected: usize| {
        let count = s.matches(from).count();
        assert_eq!(
            count, expected,
            "specialize_kernels: expected {expected} match(es) for `{from}`, found {count}"
        );
        *s = s.replace(from, to);
    };
    let mut s = source.to_owned();
    if primal_stack {
        replace_exact(
            &mut s,
            "        } else if (STACKED) {\n\
             \x20           rows = stack_system(cfg, target_base);\n\
             \x20           var e: array<f32, STACK>;\n\
             \x20           var r = 0u;\n\
             \x20           for (var h = 0u; h < HANDS; h++) {\n\
             \x20               let t = target_base + h * 4u;\n\
             \x20               let gp = targets[t];\n\
             \x20               if (gp.w > 0.5) {\n\
             \x20                   let gr = mat3x3<f32>(targets[t + 1u].xyz, targets[t + 2u].xyz, targets[t + 3u].xyz);\n\
             \x20                   let ep = gp.xyz - ee_pos(cfg, h);\n\
             \x20                   let eo = rot_log(gr * transpose(ee_rot(cfg, h))).xyz * P.rotation_weight;\n\
             \x20                   e[r] = ep.x;\n\
             \x20                   e[r + 1u] = ep.y;\n\
             \x20                   e[r + 2u] = ep.z;\n\
             \x20                   e[r + 3u] = eo.x;\n\
             \x20                   e[r + 4u] = eo.y;\n\
             \x20                   e[r + 5u] = eo.z;\n\
             \x20                   r += 6u;\n\
             \x20               }\n\
             \x20           }\n\
             \x20           dq = stack_solve(e, rows);",
            "        } else if (PRIMAL_STACK) {\n\
             \x20           primal_init(P.damping * P.damping);\n\
             \x20           for (var h = 0u; h < HANDS; h++) {\n\
             \x20               let t = target_base + h * 4u;\n\
             \x20               let gp = targets[t];\n\
             \x20               if (gp.w > 0.5) {\n\
             \x20                   let gr = mat3x3<f32>(targets[t + 1u].xyz, targets[t + 2u].xyz, targets[t + 3u].xyz);\n\
             \x20                   let ep = gp.xyz - ee_pos(cfg, h);\n\
             \x20                   let eo = rot_log(gr * transpose(ee_rot(cfg, h))).xyz * P.rotation_weight;\n\
             \x20                   ee_jacobian(cfg, h);\n\
             \x20                   hold_columns();\n\
             \x20                   primal_add_jac();\n\
             \x20                   dq = add_dof(dq, jac_t(ep, eo));\n\
             \x20               }\n\
             \x20           }\n\
             \x20           primal_factor();\n\
             \x20           dq = primal_solve(dq);",
            1,
        );
        replace_exact(
            &mut s,
            "        if (pushes) {\n\
             \x20           var push: array<f32, MAX_DOF>;\n\
             \x20           if (HANDS == 1u) {\n\
             \x20               push = null_part(last_chol);\n\
             \x20           } else if (STACKED) {\n\
             \x20               var g4: array<vec4<f32>, DOF4>;\n\
             \x20               for (var k = 0u; k < DOF4; k++) {\n\
             \x20                   let i = k * 4u;\n\
             \x20                   var v = vec4<f32>(0.0);\n\
             \x20                   if (i < MAX_DOF) { v.x = grad[min(i, MAX_DOF - 1u)]; }\n\
             \x20                   if (i + 1u < MAX_DOF) { v.y = grad[min(i + 1u, MAX_DOF - 1u)]; }\n\
             \x20                   if (i + 2u < MAX_DOF) { v.z = grad[min(i + 2u, MAX_DOF - 1u)]; }\n\
             \x20                   if (i + 3u < MAX_DOF) { v.w = grad[min(i + 3u, MAX_DOF - 1u)]; }\n\
             \x20                   g4[k] = v;\n\
             \x20               }\n\
             \x20               var jg: array<f32, STACK>;\n\
             \x20               for (var r = 0u; r < rows; r++) {\n\
             \x20                   var s = 0.0;\n\
             \x20                   for (var k = 0u; k < DOF4; k++) {\n\
             \x20                       s += dot(stack_jac[r * DOF4 + k], g4[k]);\n\
             \x20                   }\n\
             \x20                   jg[r] = s;\n\
             \x20               }\n\
             \x20               push = stack_solve(jg, rows);\n\
             \x20           } else {\n\
             \x20               // The last hand's system is still in jac_p, jac_o and last_chol: its part first,\n\
             \x20               // then the others'.\n\
             \x20               push = null_part(last_chol);\n\
             \x20               for (var h = 0u; h < HANDS; h++) {\n\
             \x20                   if (targets[target_base + h * 4u].w > 0.5 && h != last) {\n\
             \x20                       push = add_dof(push, null_part(hand_system(cfg, h)));\n\
             \x20                   }\n\
             \x20               }\n\
             \x20           }\n\
             \x20           for (var j = 0u; j < n; j++) {\n\
             \x20               if (moving[j]) {\n\
             \x20                   dq[j] -= P.collision_step * (grad[j] - push[j]);\n\
             \x20               }\n\
             \x20           }\n\
             \x20       }",
            "        if (pushes) {\n\
             \x20           var touched = false;\n\
             \x20           for (var j = 0u; j < n; j++) {\n\
             \x20               if (moving[j] && grad[j] != 0.0) {\n\
             \x20                   touched = true;\n\
             \x20               }\n\
             \x20           }\n\
             \x20           if (touched) {\n\
             \x20               var g_in: array<f32, MAX_DOF>;\n\
             \x20               for (var j = 0u; j < n; j++) {\n\
             \x20                   g_in[j] = select(0.0, grad[j], moving[j]);\n\
             \x20               }\n\
             \x20               let null_dir = primal_solve(g_in);\n\
             \x20               let push_scale = P.collision_step * (P.damping * P.damping);\n\
             \x20               for (var j = 0u; j < n; j++) {\n\
             \x20                   if (moving[j]) {\n\
             \x20                       dq[j] -= push_scale * null_dir[j];\n\
             \x20                   }\n\
             \x20               }\n\
             \x20           }\n\
             \x20       }",
            1,
        );
    }
    if !frames_in_aux {
        // Register-frame `collision` takes `clearance` after `gradient`, leaving `lead` and the
        // `q`-loading loops untouched.
        replace_exact(
            &mut s,
            "collision(cfg, world, P.w_world, P.w_self, P.margin, P.self_margin, true, lane);",
            "collision(cfg, world, P.w_world, P.w_self, P.margin, P.self_margin, true, false, lane);",
            1,
        );
        replace_exact(
            &mut s,
            "collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, true, at.y);",
            "collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, true, true, at.y);",
            1,
        );
        replace_exact(
            &mut s,
            "collision(at.x, item_world[item], 0.0, 0.0, 0.0, 0.0, false, at.y);",
            "collision(at.x, item_world[item], 0.0, 0.0, 0.0, 0.0, false, true, at.y);",
            1,
        );
        replace_exact(
            &mut s,
            "collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, false, at.y);",
            "collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, false, false, at.y);",
            2,
        );
        replace_exact(
            &mut s,
            "collision(cfg, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, true, lane);",
            "collision(cfg, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, true, false, lane);",
            1,
        );
        return Cow::Owned(s);
    }
    // IK's push skips the links and link pairs no moving joint moves (`ik_only`) by the mask
    // `set_move_mask` takes of `moving` once `load_goals` has cleared the joints held; only
    // clustered robots of several hands have it (`robot_wgsl`).
    if use_move_mask {
        replace_exact(
            &mut s,
            "            if (aux[item * MAX_DOF + j] > 0.5) {\n                moving[j] = false;\n            }\n        }\n    }\n}",
            "            if (aux[item * MAX_DOF + j] > 0.5) {\n                moving[j] = false;\n            }\n        }\n    }\n    set_move_mask();\n}",
            1,
        );
    }
    // A stored-frame robot's `collision` takes two more constants after `gradient`: `clearance`,
    // whether the caller reads the clearances (only `evaluate_main` and `clearance_main` do), and
    // `ik_only`, for IK's push, which reads the gradient on moving joints alone. In order:
    // `ik_step`, `evaluate_main`, `clearance_main`, `traj_costs`' two (the cost alone) and
    // `sample_gradient`.
    replace_exact(
        &mut s,
        "collision(cfg, world, P.w_world, P.w_self, P.margin, P.self_margin, true, lane);",
        "collision(cfg, world, P.w_world, P.w_self, P.margin, P.self_margin, true, false, true, lane);",
        1,
    );
    replace_exact(
        &mut s,
        "collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, true, at.y);",
        "collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, true, true, false, at.y);",
        1,
    );
    replace_exact(
        &mut s,
        "collision(at.x, item_world[item], 0.0, 0.0, 0.0, 0.0, false, at.y);",
        "collision(at.x, item_world[item], 0.0, 0.0, 0.0, 0.0, false, true, false, at.y);",
        1,
    );
    replace_exact(
        &mut s,
        "collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, false, at.y);",
        "collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, false, false, false, at.y);",
        2,
    );
    replace_exact(
        &mut s,
        "collision(cfg, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, true, lane);",
        "collision(cfg, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, true, false, false, lane);",
        1,
    );
    // Where frames are stored, lane 0 alone runs FK and takes the IK step, and the other lanes
    // read the stored frames, not `q`, except that a gradient takes a non-linear mimic joint's rate
    // at `q` in every lane. So without such a joint `lead` gives the other lanes nothing, and `q`
    // is loaded in lane 0 alone: in `evaluate_main`, `ik_main` and `traj_samples`, which take a
    // gradient, unless HAS_NONLINEAR_MIMICS; in `clearance_main` and `traj_costs`' line search,
    // which take none, always. A kernel changed to read `q` past lane 0 must be changed here too.
    replace_exact(
        &mut s,
        "fn lead(lid: u32) {\n    let lanes = LANES;\n    if (lanes == 1u) {\n        return;\n    }",
        "fn lead(lid: u32) {\n    let lanes = LANES;\n    if (lanes == 1u || (FRAMES_IN_AUX && !HAS_NONLINEAR_MIMICS)) {\n        return;\n    }",
        1,
    );
    replace_exact(
        &mut s,
        "    for (var j = 0u; j < n; j++) {\n        q[j] = qbuf[item * n + j];\n        grad[j] = 0.0;\n    }",
        "    if (!FRAMES_IN_AUX || HAS_NONLINEAR_MIMICS || (valid && at.y == 0u)) {\n        for (var j = 0u; j < n; j++) {\n            q[j] = qbuf[item * n + j];\n        }\n    }\n    for (var j = 0u; j < n; j++) {\n        grad[j] = 0.0;\n    }",
        1,
    );
    replace_exact(
        &mut s,
        "    for (var j = 0u; j < n; j++) {\n        q[j] = qbuf[item * n + j];\n    }\n    if (!FRAMES_IN_AUX || (valid && at.y == 0u)) {\n        fk(at.x);\n    }",
        "    if (!FRAMES_IN_AUX || (valid && at.y == 0u)) {\n        for (var j = 0u; j < n; j++) {\n            q[j] = qbuf[item * n + j];\n        }\n        fk(at.x);\n    }",
        1,
    );
    replace_exact(
        &mut s,
        "    for (var j = 0u; j < n; j++) {\n        q[j] = qbuf[item * n + j];\n    }\n    let world = item_world[item];",
        "    if (!FRAMES_IN_AUX || HAS_NONLINEAR_MIMICS || (valid && at.y == 0u)) {\n        for (var j = 0u; j < n; j++) {\n            q[j] = qbuf[item * n + j];\n        }\n    }\n    let world = item_world[item];",
        1,
    );
    replace_exact(
        &mut s,
        "            if (step_going) {\n                load_candidate_q(item, span, w, alpha);\n                if (at.y == 0u) {\n                    fk(at.x);\n                }\n            }",
        "            if (step_going && at.y == 0u) {\n                load_candidate_q(item, span, w, alpha);\n                fk(at.x);\n            }",
        1,
    );
    replace_exact(
        &mut s,
        "        for (var j = 0u; j < n; j++) {\n            q[j] = w.x * qbuf[base + j] + w.y * qbuf[base + n + j] + w.z * qbuf[base + 2u * n + j] + w.w * qbuf[base + 3u * n + j];\n        }",
        "        if (!FRAMES_IN_AUX || HAS_NONLINEAR_MIMICS || at.y == 0u) {\n            for (var j = 0u; j < n; j++) {\n                q[j] = w.x * qbuf[base + j] + w.y * qbuf[base + n + j] + w.z * qbuf[base + 2u * n + j] + w.w * qbuf[base + 3u * n + j];\n            }\n        }",
        1,
    );
    Cow::Owned(s)
}

/// Assembles the full WGSL module source from `robot_source`, `kernels.wgsl`, the lane-reduction
/// file for `subgroups`, and `grid.wgsl`.
fn module_source(
    robot_source: &str,
    (dof, hands, staged): (usize, usize, usize),
    subgroups: bool,
) -> String {
    let frames_in_aux = robot_source.contains("const FRAMES_IN_AUX: bool = true;");
    let use_move_mask = robot_source.contains("fn set_move_mask()");
    let primal_stack = robot_source.contains("const PRIMAL_STACK: bool = true;");
    let lanes = if subgroups {
        include_str!("lanes_subgroup.wgsl")
    } else {
        include_str!("lanes_workgroup.wgsl")
    };
    let combined = format!("{}\n{lanes}", include_str!("kernels.wgsl"));
    let kernels = specialize_kernels(&combined, frames_in_aux, use_move_mask, primal_stack);
    // Constants and shared structs are generated from their Rust definitions.
    [
        "alias Vec4 = vec4<f32>;\n",
        &format!("const CUBOID: u32 = {CUBOID}u;\nconst SPHERE: u32 = {SPHERE}u;\n"),
        &format!("const CYLINDER: u32 = {CYLINDER}u;\nconst CAPSULE: u32 = {CAPSULE}u;\nconst SDF: u32 = {SDF}u;\n"),
        &format!("const WORKGROUP: u32 = {WORKGROUP}u;\n"),
        &format!("const IK_REST: f32 = {:?};\n", cpu::IK_REST),
        &format!(
            "const MAX_HISTORY: u32 = {MAX_HISTORY}u;\nconst LINE_STEPS: u32 = {}u;\n\
             fn line_search(c: u32) -> f32 {{\n    var steps = array<f32, {}>({});\n    return steps[c];\n}}\n",
            LINE_SEARCH.len(),
            LINE_SEARCH.len(),
            LINE_SEARCH.map(|a| format!("{a:?}")).join(", ")
        ),
        GpuParams::WGSL,
        GpuLink::WGSL,
        GpuSphere::WGSL,
        GpuObstacle::WGSL,
        robot_source,
        &loops_written_out(&kernels, dof, hands, staged),
        include_str!("grid.wgsl"),
    ]
    .concat()
}

/// Compiles `robot_source` with `kernels.wgsl`, the lane-reduction file for `subgroups`, and
/// `grid.wgsl` into a validated shader module ([`module_source`]).
fn compile_module(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    robot_source: &str,
    shape: (usize, usize, usize),
    subgroups: bool,
) -> Result<wgpu::ShaderModule> {
    let source = module_source(robot_source, shape, subgroups);
    // The module's validation and internal failures become errors with compiler messages, not
    // panics; each pipeline reports its own (`pipeline`).
    let descriptor = wgpu::ShaderModuleDescriptor {
        label: Some("batchplan kernels"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    };
    // Every check stays but the counter naga adds to each loop to stop one that never ends: bounds
    // checks on buffers and arrays, guards on integer division, and those for ray queries and mesh
    // shaders, which the kernels have none of.
    let checks = wgpu::ShaderRuntimeChecks {
        force_loop_bounding: false,
        ..wgpu::ShaderRuntimeChecks::checked()
    };
    scoped_module(device, info, "the kernels", || {
        #[expect(
            unsafe_code,
            reason = "wgpu builds shaders without its loop counters only for callers who vouch for them"
        )]
        // SAFETY: what is given up is naga's loop counters alone, which guard against loops that
        // never end; these kernels have none (`kernel_loops_are_counted`). Each loop is a `for`
        // over a `u32` whose body leaves the counter alone and whose step is `++`, `+= LANES` (1
        // or 8) or `+= WORKGROUP` (64) up to a bound, or `>>= 1u` down to zero. The bounds are
        // constants of the robot (MAX_DOF, DOF4, MAX_DEPTH, STAGED, STAGES, HANDS, STACK,
        // LINE_STEPS, MAX_HISTORY) or counts the host sets and checks before a dispatch: joints,
        // spheres, pairs and obstacles of buffers this backend sized (`RobotBuffers`,
        // `upload_worlds`); items within `u32` (`device::fits_batch`); shapes
        // (`Device::check_batch`); at least 7 control points (`Device::trajopt`,
        // `PlanSettings::check`, so `P.points - 3u` and `- 6u` do not wrap), at least one sample
        // per span and 1 to MAX_HISTORY steps of history (`PlanSettings::check`), which
        // `lbfgs_direction` keeps its count within; IK steps per pass up to `IK_MOST_STEPS`. A
        // step of one ends at any bound, so those to counts read at run time (a robot's link pairs
        // past those written out, a link's spatial clusters, a path's constraints, `P.per_target`,
        // `P.samples`) need no more than being `u32`. A loop that steps by a stride ends only
        // where its bound stays a stride below where the counter wraps: those over spheres, flat
        // pair ranges (`span.x + span.y`) and cluster slices (`b_end`, bounded by `first_b + nb`)
        // go to ranges of buffers this backend sized, and those over a path's samples and control
        // points to products no larger than the path's optimizer state, which `Device::trajopt`
        // keeps within half of `u32` (`trajopt::path_state`).
        unsafe {
            device.create_shader_module_trusted(descriptor, checks)
        }
    })
}

/// A robot's module from its robot-specific source, and its pipelines: those for distance grids
/// and guarded touches too where `flags` asks for them.
fn build_kernels(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    robot_source: &str,
    guarded_source: String,
    flags: KernelFlags,
    shape: (usize, usize, usize),
) -> Result<Kernels> {
    let KernelFlags {
        grids,
        guards,
        subgroups,
    } = flags;
    let module = compile_module(device, info, robot_source, shape, subgroups)?;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    let buffer_entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let mut entries = vec![buffer_entry(0, wgpu::BufferBindingType::Uniform)];
    let (ro, rw) = (
        1..=READ_ONLY_STORAGE,
        READ_ONLY_STORAGE + 1..=READ_ONLY_STORAGE + READ_WRITE_STORAGE,
    );
    entries
        .extend(ro.map(|b| buffer_entry(b, wgpu::BufferBindingType::Storage { read_only: true })));
    entries
        .extend(rw.map(|b| buffer_entry(b, wgpu::BufferBindingType::Storage { read_only: false })));
    let layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("main"),
        entries: &entries,
    });
    let pl_main = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout0)],
        immediate_size: 0,
    });
    let cannot = |e: wgpu::Error| {
        Error::Gpu(format!(
            "{} ({:?}) cannot build the kernels: {e}",
            info.name, info.backend
        ))
    };
    // The module's own failures first: every pipeline would repeat them.
    if let Some(e) = pollster::block_on(scope.pop()) {
        return Err(cannot(e));
    }
    let single = Constants {
        lanes: 1,
        constrained: false,
        grids: false,
    };
    let rest = ["ik_select", "traj_search", "lbfgs_direction"];
    let gridded = check_entries(/* grids */ true).take(if grids { 2 * COLLISION.len() } else { 0 });
    let entries = check_entries(/* grids */ false)
        .chain(rest.map(|entry| (entry, single)))
        .chain(gridded);
    let what = "the kernels";
    let mut built = built_pipelines(device, info, &pl_main, &module, what, entries)?;
    let plain = Checks::from_built(&mut built, /* constrained */ false);
    let (ik_select, traj_search, lbfgs_direction) = (
        next_pipeline(&mut built),
        next_pipeline(&mut built),
        next_pipeline(&mut built),
    );
    // On Metal (where wgpu exposes per-pipeline width via get_subgroup_size) or any adapter whose
    // reported minimum subgroup size is below SHARED_LANES, confirm every compiled subgroup-using
    // pipeline actually chose a power-of-two subgroup width of at least SHARED_LANES; otherwise
    // rebuild with the workgroup-memory fallback.
    if subgroups && (info.backend == wgpu::Backend::Metal || info.subgroup_min_size < SHARED_LANES)
    {
        let subgroup_pipes = [
            &plain.shared.evaluate,
            &plain.shared.clearance,
            &plain.shared.ik,
            &plain.shared.traj_costs,
            &plain.shared.traj_samples,
            &traj_search,
            &lbfgs_direction,
        ];
        let ok = subgroup_pipes
            .into_iter()
            .all(|p| p.get_subgroup_size().is_some_and(valid_subgroup_size));
        if !ok {
            return build_kernels(
                device,
                info,
                robot_source,
                guarded_source,
                KernelFlags {
                    subgroups: false,
                    ..flags
                },
                shape,
            );
        }
    }
    let kept = OnceLock::new();
    if grids {
        let checks = Checks::from_built(&mut built, /* constrained */ false);
        verify_checks_subgroups(info, subgroups, &checks, "the kernels for distance grids")?;
        kept.get_or_init(|| checks);
    }
    let kept_guards = OnceLock::new();
    if guards {
        let gmod = compile_module(device, info, &guarded_source, shape, subgroups)?;
        let mut gbuilt = built_pipelines(
            device,
            info,
            &pl_main,
            &gmod,
            "the kernels for guarded touches",
            check_entries(/* grids */ true),
        )?;
        let gchecks = Checks::from_built(&mut gbuilt, /* constrained */ false);
        verify_checks_subgroups(info, subgroups, &gchecks, "the kernels for guarded touches")?;
        kept_guards.get_or_init(|| GuardedChecks {
            module: gmod,
            checks: gchecks,
        });
    }
    Ok(Kernels {
        layout0,
        ik_select,
        traj_search,
        lbfgs_direction,
        module,
        layout: pl_main,
        plain,
        gridded: kept,
        guarded_source,
        shape,
        subgroups,
        guarded: kept_guards,
        ik_offset_readout: OnceLock::new(),
    })
}

/// Worlds in device memory: every world's obstacles, each world's `[first, count]` range of them,
/// and the distance grids they use, each stored once.
struct GpuWorlds {
    /// Whether a world holds a distance grid: their calls run the pipelines built for grids.
    grids: bool,
    /// Whether a world holds a guarded touch: their calls run the pipelines built for guards.
    guards: bool,
    obstacles: wgpu::Buffer,
    ranges: wgpu::Buffer,
    /// Distance grids and touch sets (`GpuObstacle`).
    data: wgpu::Buffer,
    /// The worlds as the CPU checks them, for searches.
    cpu: CpuWorlds,
}

/// Per-call buffers bound alongside the robot buffers.
struct CallBuffers<'call> {
    params: &'call wgpu::Buffer,
    worlds: &'call GpuWorlds,
    item_world: &'call wgpu::Buffer,
    targets: &'call wgpu::Buffer,
    q: &'call wgpu::Buffer,
    aux: &'call wgpu::Buffer,
    out: &'call wgpu::Buffer,
}

/// Whether an adapter is a software renderer, running the kernels on the CPU: Mesa's llvmpipe
/// (lavapipe), SwiftShader, or DX12's WARP ("Microsoft Basic Render Driver"), which every Windows
/// machine has. The CPU device is faster on the same cores. On a four-core machine WARP took 185 s
/// to warm up and had not finished one pick after 82 minutes, where the CPU device picks in 16 ms.
/// On a Raspberry Pi 5's four cores, llvmpipe solved 507 problems a second of the 512-problem
/// `bench`, the CPU device 1,772.
fn software(info: &wgpu::AdapterInfo) -> bool {
    info.device_type == wgpu::DeviceType::Cpu
}

/// Enumerates the compute backends. Initializing EGL alongside Vulkan can deadlock NVIDIA's
/// driver when devices are created and dropped concurrently.
fn adapters() -> Vec<wgpu::Adapter> {
    let descriptor = wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    };
    let backends = descriptor.backends;
    let instance = wgpu::Instance::new(descriptor);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    #[cfg(target_os = "linux")]
    {
        // Unloading and reloading the NVIDIA driver exhausts glibc's static TLS after 26
        // instances on 595.112.07. Keep the driver loaded but discover adapters afresh.
        static NVIDIA: OnceLock<wgpu::Instance> = OnceLock::new();
        let proprietary = |adapter: &wgpu::Adapter| {
            let info = adapter.get_info();
            info.vendor == 0x10de && info.driver == "NVIDIA"
        };
        if NVIDIA.get().is_none() && adapters.iter().any(proprietary) {
            let _ = NVIDIA.set(instance);
        }
    }
    adapters
}

/// Which of `adapters`, each with its limits, runs the kernels: the first whose name contains
/// `name` (any if `None`) and whose limits suffice, discrete GPUs before integrated ones before
/// the rest. OpenGL adapters are skipped, and software renderers unless they are named.
fn choose(adapters: &[(wgpu::AdapterInfo, wgpu::Limits)], name: Option<&str>) -> Result<usize> {
    let wanted = name.map(str::to_lowercase);
    let rank = |t: wgpu::DeviceType| match t {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        wgpu::DeviceType::Other => 4,
    };
    let mut rejected = vec![];
    let mut accepted = vec![];
    for (index, (info, _)) in adapters.iter().enumerate() {
        match &wanted {
            _ if info.backend == wgpu::Backend::Gl => {}
            Some(wanted) if !info.name.to_lowercase().contains(wanted) => {}
            None if software(info) => rejected.push(format!(
                "{} ({:?}) is a software renderer, which runs the kernels on the CPU slower \
                 than Device::cpu on the same cores: it is used only when named \
                 (Device::gpu_named)",
                info.name, info.backend
            )),
            _ => accepted.push(index),
        }
    }
    accepted.sort_by_key(|&index| rank(adapters[index].0.device_type));
    for index in accepted {
        let (info, limits) = &adapters[index];
        let unmet = unmet_limits(limits);
        if unmet.is_empty() {
            return Ok(index);
        }
        rejected.push(format!(
            "{} ({:?}) lacks {}",
            info.name,
            info.backend,
            unmet.join(", ")
        ));
    }
    Err(match (&rejected[..], name) {
        ([], Some(name)) => Error::Gpu(format!(
            "no Vulkan, Metal or DX12 adapter named like '{name}'"
        )),
        ([], None) => Error::Gpu("no Vulkan, Metal or DX12 adapter found".into()),
        _ => Error::Gpu(format!(
            "no GPU adapter can run the kernels:\n  {}",
            rejected.join("\n  ")
        )),
    })
}

impl GpuBackend {
    /// Uses the adapter `choose` picks among those this machine has, by `name` if given.
    pub(crate) fn new(robot: &Robot, name: Option<&str>) -> Result<Self> {
        let mut all = adapters();
        let described: Vec<_> = all.iter().map(|a| (a.get_info(), a.limits())).collect();
        let adapter = all.swap_remove(choose(&described, name)?);
        let info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let mut required_features = wgpu::Features::empty();
        let may_subgroup = can_use_subgroups(adapter.features(), &info);
        if may_subgroup {
            required_features |= wgpu::Features::SUBGROUP;
            if info.backend == wgpu::Backend::Metal {
                required_features |= wgpu::Features::COMPUTE_PIPELINE_SUBGROUP_SIZE;
            }
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("batchplan"),
            required_features,
            required_limits: adapter_limits,
            experimental_features: wgpu::ExperimentalFeatures::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor { label: None },
        }))
        .map_err(|e| Error::Gpu(format!("requesting GPU device: {e}")))?;

        let subgroups = may_subgroup
            && (info.backend != wgpu::Backend::Vulkan
                || vulkan_subgroups_are_full(&device, &queue, &info));
        let built = Arc::default();
        let kernels = kernels_for(&device, &info, &built, robot, subgroups)?;
        let buffers = RobotBuffers::new(&device, robot)?;
        let (grids, grid_buffers) = Default::default();
        let lanes = Arc::new(Lanes::new(robot));
        let pool = ThreadPoolBuilder::new()
            .thread_name(|i| format!("batchplan-gpu-{i}"))
            .build()
            .map_err(|e| Error::Threads(format!("starting the GPU device's threads: {e}")))?;
        let pool = Arc::new(pool);
        Ok(Self {
            robot: robot.clone(),
            info,
            device,
            queue,
            kernels,
            built,
            buffers,
            grids,
            grid_buffers,
            lanes,
            pool,
            spare: Arc::default(),
        })
    }

    fn params(&self, n_items: usize, w: &CollisionWeights) -> GpuParams {
        GpuParams {
            n_dof: self.robot.dof() as u32,
            n_items: n_items as u32,
            w_world: w.world,
            w_self: w.self_collision,
            margin: w.margin,
            self_margin: w.self_margin,
            ..Default::default()
        }
    }

    fn upload_worlds(&self, worlds: &[World]) -> Result<GpuWorlds> {
        let cpu = cpu::prepare(&self.robot, worlds)?;
        let mut obstacles = vec![];
        let mut ranges: Vec<[u32; 2]> = vec![];
        // Touch sets after a word that holds none, then each distinct distance grid once.
        let (mut touches, mut words): (Vec<u32>, Vec<u32>) = (vec![0], vec![]);
        let mut grid_offsets: HashMap<*const SdfGrid, u32> = HashMap::new();
        for (s, prepared) in worlds.iter().zip(&cpu) {
            let first = obstacles.len() as u32;
            for (id, o) in s.iter() {
                let k = id.0;
                let rotated = |kind: u32, half: [f32; 4], rotation: Quat| {
                    let r = world::frame(rotation);
                    GpuObstacle {
                        center: v4(o.pose.position, kind as f32),
                        half,
                        r0: v4(r.x_axis, 0.0),
                        r1: v4(r.y_axis, 0.0),
                        r2: v4(r.z_axis, 0.0),
                        ..Default::default()
                    }
                };
                let rotation = o.pose.rotation;
                obstacles.push(match o.shape {
                    Shape::Cuboid { half_extents } => {
                        rotated(CUBOID, v4(half_extents, 0.0), rotation)
                    }
                    Shape::Sphere { radius } => {
                        rotated(SPHERE, [radius, 0.0, 0.0, 0.0], Quat::IDENTITY)
                    }
                    Shape::Cylinder {
                        radius,
                        half_height,
                    } => rotated(CYLINDER, [radius, half_height, 0.0, 0.0], rotation),
                    Shape::Capsule {
                        radius,
                        half_length,
                    } => rotated(CAPSULE, [radius, half_length, 0.0, 0.0], rotation),
                    Shape::Sdf { ref grid } => {
                        let offset = *grid_offsets.entry(Arc::as_ptr(grid)).or_insert_with(|| {
                            let offset = words.len() as u32;
                            words.extend(grid.values.chunks(2).map(|pair| {
                                u32::from(pair[0])
                                    | u32::from(pair.get(1).copied().unwrap_or(0)) << 16
                            }));
                            offset
                        });
                        let [nx, ny, nz] = grid.dims;
                        let mut o = rotated(SDF, v4(grid.origin, grid.voxel), rotation);
                        o.r1[3] = grid.sunk();
                        GpuObstacle {
                            nx,
                            ny,
                            nz,
                            grid: offset,
                            ..o
                        }
                    }
                });
                let set = prepared.touch.row(k);
                if set.iter().any(|&w| w != 0) {
                    let last = obstacles.len() - 1;
                    obstacles[last].r0[3] = touches.len() as f32;
                    touches.push(2 * set.len() as u32);
                    touches.extend(set.iter().flat_map(|&w| [w as u32, (w >> 32) as u32]));
                }
                let guards = prepared.touch.guard_row(k);
                if guards.iter().any(|&g| g < 1e20) {
                    let last = obstacles.len() - 1;
                    obstacles[last].r2[3] = touches.len() as f32;
                    touches.push(guards.len() as u32);
                    touches.extend(guards.iter().map(|&g| g.to_bits()));
                }
            }
            ranges.push([first, obstacles.len() as u32 - first]);
        }
        if touches.len() > 1 << 24 {
            return Err(Error::Gpu(format!(
                "the worlds' touch sets take {} words, more than their offsets can address",
                touches.len()
            )));
        }
        for o in obstacles.iter_mut().filter(|o| o.center[3] == SDF as f32) {
            o.grid += touches.len() as u32;
        }
        touches.append(&mut words);
        let words = touches;
        let limits = self.device.limits();
        let bytes = (words.len() * 4) as u64;
        if bytes
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
        {
            return Err(Error::Gpu(format!(
                "the worlds' distance grids take {} MiB, more than {} can bind",
                bytes >> 20,
                self.info.name
            )));
        }
        let grids = !grid_offsets.is_empty();
        let guards = cpu.iter().any(|w| w.touch.has_guards());
        if grids {
            self.build_for_grids()?;
        }
        if guards {
            self.build_for_guards()?;
        }
        Ok(GpuWorlds {
            grids,
            guards,
            obstacles: storage(&self.device, "obstacles", &obstacles),
            ranges: storage(&self.device, "world ranges", &ranges),
            data: storage(&self.device, "world data", &words),
            cpu,
        })
    }

    /// Builds the pipelines for distance grids of every robot's kernels on the device, unless they
    /// are built, and those of robots it builds kernels for later: the first upload that holds a
    /// grid pays for them, never a call.
    fn build_for_grids(&self) -> Result<()> {
        let mut built = self
            .built
            .lock()
            .expect("no thread panics while holding the kernel cache");
        for kernels in built.kernels.values() {
            kernels.build_gridded(&self.device, &self.info)?;
        }
        built.grids = true;
        Ok(())
    }

    /// Builds the pipelines for guarded touches of every robot's kernels on the device, unless
    /// they are built, and those of robots it builds kernels for later.
    fn build_for_guards(&self) -> Result<()> {
        let mut built = self
            .built
            .lock()
            .expect("no thread panics while holding the kernel cache");
        for kernels in built.kernels.values() {
            kernels.build_guarded(&self.device, &self.info)?;
        }
        built.guards = true;
        Ok(())
    }

    /// The collision kernels that calls in `worlds` run: those for guarded touches or distance
    /// grids where one of the worlds uploaded holds them, and otherwise those whose guard and grid
    /// code folds away.
    fn checks_in(&self, worlds: &GpuWorlds) -> &Checks {
        self.kernels.checks(worlds.grids, worlds.guards)
    }

    /// A buffer of `usage` with room for `bytes`: best-fit among those kept from earlier calls up
    /// to `SPARE_BYTES`, or a kept frames buffer up to `KEPT_FRAMES_BYTES` (contents are whatever
    /// the prior call left), or a new one.
    fn lend(&self, usage: wgpu::BufferUsages, bytes: u64) -> wgpu::Buffer {
        let bytes = bytes.max(16);
        let target = bytes.next_power_of_two().max(256);
        if bytes <= SPARE_BYTES || (usage == FRAMES_USAGE && bytes <= KEPT_FRAMES_BYTES) {
            let mut spare = self.spare.lock().expect("no panic holds the spare buffers");
            let best = spare
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    b.usage() == usage
                        && b.size() >= bytes
                        && (usage == FRAMES_USAGE || b.size() <= target * 2)
                })
                .min_by_key(|(_, b)| b.size())
                .map(|(i, _)| i);
            if let Some(i) = best {
                // Preserve insertion order so `give_back`'s FIFO eviction drops the oldest spare
                // rather than a newer buffer swapped into slot `i`.
                return spare.remove(i);
            }
        }
        let size = if bytes <= SPARE_BYTES { target } else { bytes };
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Keeps reusable buffers up to `SPARE_BYTES` (bounded by `SPARE_BUFFERS` and
    /// `SPARE_TOTAL_BYTES`, evicting oldest general spares first so a large spike cannot wedge the
    /// pool), and the largest frames buffer up to `KEPT_FRAMES_BYTES`.
    fn give_back(&self, buffers: impl IntoIterator<Item = wgpu::Buffer>) {
        let mut spare = self.spare.lock().expect("no panic holds the spare buffers");
        for b in buffers {
            if b.usage() == FRAMES_USAGE && b.size() > SPARE_BYTES && b.size() <= KEPT_FRAMES_BYTES
            {
                match spare
                    .iter()
                    .position(|kept| kept.usage() == FRAMES_USAGE && kept.size() > SPARE_BYTES)
                {
                    Some(i) if spare[i].size() < b.size() => spare[i] = b,
                    Some(_) => {}
                    None => spare.push(b),
                }
            } else if b.size() <= SPARE_BYTES {
                let mut total: u64 = spare
                    .iter()
                    .filter(|kept| kept.size() <= SPARE_BYTES)
                    .map(|kept| kept.size())
                    .sum();
                let mut count = spare
                    .iter()
                    .filter(|kept| kept.size() <= SPARE_BYTES)
                    .count();
                while total + b.size() > SPARE_TOTAL_BYTES || count >= SPARE_BUFFERS {
                    let Some(oldest) = spare.iter().position(|kept| kept.size() <= SPARE_BYTES)
                    else {
                        break;
                    };
                    let evicted = spare.remove(oldest);
                    total -= evicted.size();
                    count -= 1;
                }
                if total + b.size() <= SPARE_TOTAL_BYTES && count < SPARE_BUFFERS {
                    spare.push(b);
                }
            }
        }
    }

    fn uses_frames(&self) -> bool {
        uses_frames(&self.robot)
    }

    fn frame_floats_per_cfg(&self) -> usize {
        stored_links(&self.robot).1 * FRAME_FLOATS
    }

    fn frame_floats(&self, configs: usize) -> usize {
        if self.uses_frames() {
            configs.next_multiple_of(WORKGROUP as usize) * self.frame_floats_per_cfg()
        } else {
            0
        }
    }

    fn max_aux_floats(&self) -> usize {
        let limits = self.device.limits();
        (limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            / 4)
        .min(u64::from(u32::MAX)) as usize
    }

    fn eval_chunk(&self) -> usize {
        if !self.uses_frames() {
            return EVAL_CHUNK;
        }
        let per_item = self.frame_floats_per_cfg();
        let pad = WORKGROUP as usize * per_item;
        let fits = (self.max_aux_floats().saturating_sub(pad) / per_item).max(1);
        EVAL_CHUNK.min(fits)
    }

    fn bind_main(&self, b: &CallBuffers) -> wgpu::BindGroup {
        let buffers = [
            b.params,
            &self.buffers.links,
            &self.buffers.spheres,
            &self.buffers.pairs,
            &self.buffers.limits,
            &b.worlds.obstacles,
            &b.worlds.ranges,
            b.item_world,
            b.targets,
            &b.worlds.data,
            b.q,
            b.aux,
            b.out,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, buf)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buf.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.kernels.layout0,
            entries: &entries,
        })
    }

    /// Submits `command` to the GPU, returning an error if the device was lost before submission
    /// so callers never wait on or read back work that did not run.
    fn submit(&self, command: wgpu::CommandBuffer) -> Result<()> {
        self.queue.submit([command]).map(|_| ()).ok_or_else(|| {
            Error::Gpu(format!(
                "{} ({:?}) lost the device; the work was not submitted",
                self.info.name, self.info.backend
            ))
        })
    }

    /// Blocks until the GPU has finished everything submitted so far.
    fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| Error::Gpu(e.to_string()))
    }

    /// Submits `enc` with copies of `parts` (buffers and their lengths in `T`s) into one staging
    /// buffer, and reads them all back after one wait.
    fn read_after<T: Pod, const N: usize>(
        &self,
        enc: wgpu::CommandEncoder,
        parts: [(&wgpu::Buffer, usize); N],
    ) -> Result<[Vec<T>; N]> {
        self.read_into(enc, parts, |parts: [&[T]; N]| parts.map(<[T]>::to_vec))
    }

    /// [`Self::read_after`], handing the parts to `take` where they are mapped rather than
    /// copying each out first.
    fn read_into<T: Pod, R, const N: usize>(
        &self,
        enc: wgpu::CommandEncoder,
        parts: [(&wgpu::Buffer, usize); N],
        take: impl FnOnce([&[T]; N]) -> R,
    ) -> Result<R> {
        let size = std::mem::size_of::<T>() as u64;
        let total: usize = parts.iter().map(|&(_, len)| len).sum();
        let bytes = (total as u64 * size).max(size);
        let staging = self.lend(
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            bytes,
        );
        let out = self.read_with_staging(enc, &staging, parts, take)?;
        self.give_back([staging]);
        Ok(out)
    }

    /// Submits `enc` with copies of `parts` into caller-supplied `staging`, maps and passes them
    /// to `take`, and unmaps before returning.
    fn read_with_staging<T: Pod, R, const N: usize>(
        &self,
        mut enc: wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        parts: [(&wgpu::Buffer, usize); N],
        take: impl FnOnce([&[T]; N]) -> R,
    ) -> Result<R> {
        let size = std::mem::size_of::<T>() as u64;
        let total: usize = parts.iter().map(|&(_, len)| len).sum();
        let bytes = (total as u64 * size).max(size);
        let mut offset = 0;
        for &(buf, len) in &parts {
            enc.copy_buffer_to_buffer(buf, 0, staging, offset, len as u64 * size);
            offset += len as u64 * size;
        }
        self.submit(enc.finish())?;
        let (tx, rx) = std::sync::mpsc::channel();
        staging
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        self.wait().inspect_err(|_| staging.unmap())?;
        rx.recv()
            .map_err(|e| Error::Gpu(e.to_string()))
            .and_then(|r| r.map_err(|e| Error::Gpu(e.to_string())))
            .inspect_err(|_| staging.unmap())?;
        let mapped = staging
            .slice(..bytes)
            .get_mapped_range()
            .map_err(|e| Error::Gpu(e.to_string()))
            .inspect_err(|_| staging.unmap())?;
        let values: &[T] = bytemuck::cast_slice(&mapped);
        let mut start = 0;
        let out = take(parts.map(|(_, len)| {
            let part = &values[start..start + len];
            start += len;
            part
        }));
        drop(mapped);
        staging.unmap();
        Ok(out)
    }

    fn read<T: Pod>(&self, buf: &wgpu::Buffer, len: usize) -> Result<Vec<T>> {
        let enc = self.device.create_command_encoder(&Default::default());
        let [out] = self.read_after(enc, [(buf, len)])?;
        Ok(out)
    }

    /// Runs the `kernel` of the collision kernels once per configuration, which writes `stride`
    /// floats each.
    fn per_configuration(
        &self,
        kernel: fn(&CollisionKernels) -> &wgpu::ComputePipeline,
        stride: usize,
        worlds: &GpuWorlds,
        item_world: &[WorldId],
        q: &[f32],
        w: &CollisionWeights,
    ) -> Result<Vec<f32>> {
        let items = item_world.len();
        let storage_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let mut lent = Vec::new();
        let mut lend = |usage: wgpu::BufferUsages, bytes: &[u8], room: usize| {
            let buffer = self.lend(usage, room as u64);
            if !bytes.is_empty() {
                self.queue.write_buffer(&buffer, 0, bytes);
            }
            lent.push(buffer.clone());
            buffer
        };
        let params_val = self.params(items, w);
        let params_bytes = bytemuck::bytes_of(&params_val);
        let params = lend(uniform_usage, params_bytes, params_bytes.len());
        let item_world: Vec<u32> = item_world.iter().map(|w| w.0 as u32).collect();
        let small = std::mem::size_of_val(q) as u64 <= SMALL_UPLOAD_BYTES;
        let world_buf = if small {
            lend(storage_usage, bytemuck::cast_slice(&item_world), 4 * items)
        } else {
            storage(&self.device, "item world", &item_world)
        };
        let no_targets = lend(storage_usage, &[], 16);
        // Frames, where they live in `aux`, are written before they are read.
        let aux = if self.uses_frames() {
            lend(FRAMES_USAGE, &[], self.frame_floats(items) * 4)
        } else {
            lend(storage_usage, &[], 16)
        };
        let q_buf = if small {
            let qb: &[u8] = bytemuck::cast_slice(q);
            lend(storage_usage, qb, qb.len())
        } else {
            storage(&self.device, "q", q)
        };
        // Every output float that is read back is written by `kernel`.
        let out = lend(storage_usage, &[], items * stride * 4);
        let checks = self.checks_in(worlds);
        let bg = self.bind_main(&CallBuffers {
            params: &params,
            worlds,
            item_world: &world_buf,
            targets: &no_targets,
            q: &q_buf,
            aux: &aux,
            out: &out,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let lanes = lanes_for(items);
            pass.set_pipeline(kernel(checks.collision(lanes)));
            pass.set_bind_group(0, &bg, &[]);
            dispatch(&mut pass, items * lanes as usize);
        }
        let [res] = self.read_after(enc, [(&out, items * stride)])?;
        self.give_back(lent);
        Ok(res)
    }
}

impl Backend for GpuBackend {
    fn name(&self) -> String {
        format!(
            "gpu ({}, {:?}, {})",
            self.info.name, self.info.backend, self.info.driver_info
        )
    }

    fn pool(&self) -> &ThreadPool {
        &self.pool
    }

    fn robot(&self) -> &Robot {
        &self.robot
    }

    fn upload(&self, worlds: &[World]) -> Result<Box<dyn Any + Send + Sync>> {
        Ok(Box::new(self.upload_worlds(worlds)?))
    }

    fn with_robot(&self, robot: &Robot) -> Result<Box<dyn Backend>> {
        let kernels = kernels_for(
            &self.device,
            &self.info,
            &self.built,
            robot,
            self.kernels.subgroups,
        )?;
        let buffers = RobotBuffers::new(&self.device, robot)?;
        let lanes = Arc::new(Lanes::new(robot));
        Ok(Box::new(Self {
            robot: robot.clone(),
            kernels,
            buffers,
            lanes,
            ..self.clone()
        }))
    }

    fn evaluate(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        q: &[f32],
        w: &CollisionWeights,
    ) -> Result<Evaluation> {
        let worlds: &GpuWorlds = worlds.prepared();
        let n = self.robot.dof();
        let stride = 3 + n;
        let chunk = self.eval_chunk();
        let mut out = Evaluation::default();
        for (chunk_world, chunk_q) in item_world.chunks(chunk).zip(q.chunks(chunk * n)) {
            let raw =
                self.per_configuration(|k| &k.evaluate, stride, worlds, chunk_world, chunk_q, w)?;
            for row in raw.chunks(stride) {
                out.world_clearance.push(row[0]);
                out.self_clearance.push(row[1]);
                out.cost.push(row[2]);
                out.gradient.extend_from_slice(&row[3..]);
            }
        }
        Ok(out)
    }

    fn clearance(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        q: &[f32],
    ) -> Result<Vec<[f32; 2]>> {
        let worlds: &GpuWorlds = worlds.prepared();
        let n = self.robot.dof();
        let chunk = self.eval_chunk();
        let mut out = Vec::with_capacity(item_world.len());
        for (chunk_world, chunk_q) in item_world.chunks(chunk).zip(q.chunks(chunk * n)) {
            let raw = self.per_configuration(
                |k| &k.clearance,
                2,
                worlds,
                chunk_world,
                chunk_q,
                &CollisionWeights::NONE,
            )?;
            out.extend(raw.chunks(2).map(|c| [c[0], c[1]]));
        }
        Ok(out)
    }

    fn ik(
        &self,
        worlds_in: &Worlds,
        batch: IkBatch<'_>,
        q: &mut [f32],
        o: &IkSettings,
    ) -> Result<Vec<[f32; 4]>> {
        let worlds: &GpuWorlds = worlds_in.prepared();
        let (n, hands) = (self.robot.dof(), self.robot.hands());
        // Items to a problem, whose targets they share.
        let seeds = (batch.item_world.len() * hands)
            .checked_div(batch.targets.len())
            .unwrap_or(1);
        let limit = if self.uses_frames() {
            let per_frame = self.frame_floats_per_cfg();
            let per_item = n + per_frame;
            let pad = WORKGROUP as usize * per_frame;
            let fits = (self.max_aux_floats().saturating_sub(pad) / per_item).max(1);
            IK_CHUNK.min(fits)
        } else {
            IK_CHUNK
        };
        if o.screens() && seeds > limit {
            // One problem's seeds do not fit a single binding: screen across chunks, pick each
            // problem's `kept` seeds on the host as `ik_select` does, and finish only those.
            let screen = IkSettings {
                iterations: o.screening,
                screening: 0,
                ..*o
            };
            let mut errors = self.ik(worlds_in, batch, q, &screen)?;
            let keep = o.kept.min(seeds);
            if keep == 0 {
                return Ok(errors);
            }
            let pushes = o.pushes() && !self.robot.spheres.is_empty();
            let standing = |e: &[f32; 4]| {
                if pushes {
                    o.standing(e)
                } else {
                    o.standing(&[e[0], e[1], 0.0, 0.0])
                }
            };
            let n_problems = batch.item_world.len() / seeds;
            let mut chosen = Vec::with_capacity(n_problems * keep);
            let mut order: Vec<usize> = (0..seeds).collect();
            for p in 0..n_problems {
                let base = p * seeds;
                order.iter_mut().enumerate().for_each(|(i, slot)| *slot = i);
                order.sort_by(|&a, &b| {
                    let sa = standing(&errors[base + a]);
                    let sb = standing(&errors[base + b]);
                    sa.0.cmp(&sb.0)
                        .then_with(|| sa.1.total_cmp(&sb.1))
                        .then_with(|| a.cmp(&b))
                });
                chosen.extend(order[..keep].iter().map(|&i| base + i));
            }
            let mut kept_world = Vec::with_capacity(chosen.len());
            let mut kept_q = Vec::with_capacity(chosen.len() * n);
            let mut kept_held = if batch.held.is_empty() {
                Vec::new()
            } else {
                Vec::with_capacity(chosen.len() * n)
            };
            for &idx in &chosen {
                kept_world.push(batch.item_world[idx]);
                kept_q.extend_from_slice(&q[idx * n..(idx + 1) * n]);
                if !batch.held.is_empty() {
                    kept_held.extend_from_slice(&batch.held[idx * n..(idx + 1) * n]);
                }
            }
            let finish = IkSettings {
                iterations: o.iterations - o.screening,
                screening: 0,
                ..*o
            };
            let kept = IkBatch {
                item_world: &kept_world,
                targets: batch.targets,
                held: &kept_held,
                frozen: batch.frozen,
            };
            let kept_errors = self.ik(worlds_in, kept, &mut kept_q, &finish)?;
            for (slot, &idx) in chosen.iter().enumerate() {
                q[idx * n..(idx + 1) * n].copy_from_slice(&kept_q[slot * n..(slot + 1) * n]);
                errors[idx] = kept_errors[slot];
            }
            return Ok(errors);
        }
        let mut errors = Vec::with_capacity(batch.item_world.len());
        // Seeds are chosen among a problem's (`IkSettings::screens`), so a chunk then holds whole
        // problems unless every problem is frozen and takes no steps.
        let all_frozen = !batch.frozen.is_empty() && batch.frozen.iter().all(|&f| f);
        let chunk = if o.screens() && !all_frozen {
            limit / seeds * seeds
        } else {
            limit
        };
        let chunks = batch
            .item_world
            .chunks(chunk)
            .zip(q.chunks_mut(chunk * n))
            .enumerate();
        for (c, (chunk_world, chunk_q)) in chunks {
            // The targets of the problems the chunk's items belong to, the first of which it may
            // enter partway through its seeds.
            let (start, end) = (c * chunk, c * chunk + chunk_world.len());
            let problems = start / seeds..(end - 1) / seeds + 1;
            let chunk_targets = &batch.targets[problems.start * hands..problems.end * hands];
            let chunk_held = batch
                .held
                .get(start * n..start * n + chunk_q.len())
                .unwrap_or_default();
            let chunk_frozen = batch.frozen.get(problems).unwrap_or_default();
            let call = IkBatch {
                item_world: chunk_world,
                targets: chunk_targets,
                held: chunk_held,
                frozen: chunk_frozen,
            };
            let group = (seeds, start % seeds);
            self.ik_chunk(worlds, call, group, chunk_q, o, &mut errors)?;
        }
        Ok(errors)
    }

    fn trajopt(
        &self,
        worlds: &Worlds,
        item_world: &[WorldId],
        item_region: &[Option<Arc<Region>>],
        paths: &mut JointPaths,
        o: &PlanSettings,
        deadline: Option<Instant>,
    ) -> Result<()> {
        let worlds: &GpuWorlds = worlds.prepared();
        let (points, n) = (paths.points, paths.dof);
        if item_world.is_empty() || o.iterations == 0 {
            return Ok(());
        }
        // Paths are optimized in chunks whose L-BFGS state (and frame scratch when frames live in
        // `aux`) fits one binding and whose work per submission stays well under driver watchdogs.
        let lbfgs = lbfgs_stride(points, n, o);
        let (frame_per_item, pad) = if self.uses_frames() {
            let per_frame = self.frame_floats_per_cfg();
            (
                (points - 3) * o.samples_per_span * per_frame,
                WORKGROUP as usize * per_frame,
            )
        } else {
            (0, 0)
        };
        let fits = (self.max_aux_floats().saturating_sub(pad) / (lbfgs + frame_per_item)).max(1);
        let chunk = fits.min(TRAJ_CHUNK);
        for ((chunk_world, chunk_region), chunk_paths) in item_world
            .chunks(chunk)
            .zip(item_region.chunks(chunk))
            .zip(paths.positions.chunks_mut(chunk * points * n))
        {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            self.trajopt_chunk(worlds, chunk_world, chunk_region, chunk_paths, o, deadline)?;
        }
        Ok(())
    }

    fn grid_values(&self, grid: &Layout, occupancy: Occupancy) -> Result<Vec<u16>> {
        let kernels = self.grid_kernels()?;
        let mut buffers = self
            .grid_buffers
            .lock()
            .expect("no thread panics while holding the grid buffers");
        let points = grid.points();
        let (pixels, robot) = match occupancy {
            Occupancy::Seen { image, robot, .. } => {
                (image.depth.len(), robot.map_or(0, |r| mask_words(r, grid)))
            }
            Occupancy::Given(_) => (0, 0),
        };
        let (bindings, _) = buffers.bindings(
            &self.device,
            GridSizes {
                points,
                edt: points,
                pixels,
                robot,
                table: grid.diagonal() as usize + 1,
                readback: 0,
            },
        );
        let (params, mut steps) = match occupancy {
            Occupancy::Given(occupied) => {
                let occupied: Vec<u32> = self
                    .pool
                    .install(|| occupied.par_chunks(32).map(bits).collect());
                self.queue
                    .write_buffer(bindings[2], 0, bytemuck::cast_slice(&occupied));
                (grid_params(grid, None, None, Occlusion::Free), vec![])
            }
            Occupancy::Seen {
                image,
                robot,
                behind,
            } => {
                self.upload_image(&bindings, grid, image, robot);
                let params = grid_params(grid, Some(image), robot, behind);
                (
                    params,
                    vec![
                        (&kernels.depth_occupancy, params, points.div_ceil(32)),
                        (&kernels.depth_hits, params, pixels),
                    ],
                )
            }
        };
        steps.extend(transform_steps(kernels, grid, &params));
        self.run_grid(kernels, &bindings, &steps)?;
        // The table is built while the transform runs.
        let table = sdf::finishing_table(grid.voxel, grid.diagonal());
        self.queue
            .write_buffer(bindings[9], 0, bytemuck::cast_slice(&table));
        self.run_grid(
            kernels,
            &bindings,
            &[(&kernels.finish, params, points.div_ceil(2))],
        )?;
        let words: Vec<u32> = self.read(bindings[4], points.div_ceil(2))?;
        let values = &bytemuck::cast_slice::<u32, u16>(&words)[..points];
        // A grid of one kind: `finish` says so, and which, in every value.
        match values.first() {
            Some(&sdf::ALL_OCCUPIED) => Err(sdf::one_kind(/* first_occupied */ true)),
            Some(&sdf::ALL_FREE) => Err(sdf::one_kind(/* first_occupied */ false)),
            _ => Ok(values.to_vec()),
        }
    }

    fn checked<'w>(&self, worlds: &'w Worlds) -> &'w CpuWorlds {
        &worlds.prepared::<GpuWorlds>().cpu
    }

    fn build_all(&self) -> Result<()> {
        // The constrained kernels, the pipelines for distance grids (which the first upload that
        // holds one would build), the kernels that build grids and the tool-offset IK readout,
        // side by side.
        let jobs: [&(dyn Fn() -> Result<()> + Sync); 4] = [
            &|| self.kernels.constrain(&self.device, &self.info),
            &|| self.build_for_grids(),
            &|| self.grid_kernels().map(|_| ()),
            &|| {
                self.kernels
                    .ik_offset_readout(&self.device, &self.info)
                    .map(|_| ())
            },
        ];
        together(jobs.into_iter().map(|job| move || job()))
            .into_iter()
            .collect()
    }

    fn search(&self, worlds: &Worlds, searches: &mut [&mut dyn Search], deadline: Option<Instant>) {
        let cpu = self.checked(worlds);
        crate::cpu::run_searches(
            &self.pool,
            searches,
            &self.robot,
            &self.lanes,
            cpu,
            deadline,
        );
    }

    fn integrate(
        &self,
        grid: &Layout,
        log_odds: &mut [i8],
        image: &DepthImage,
        robot: Option<&RobotMask>,
        weighing: Weighing,
    ) -> Result<()> {
        let kernels = self.grid_kernels()?;
        let update = match weighing {
            Weighing::Evidence => &kernels.map_update,
            Weighing::Latest => &kernels.map_update_latest,
        };
        let mut buffers = self
            .grid_buffers
            .lock()
            .expect("no thread panics while holding the grid buffers");
        let readback = grid.points().div_ceil(4);
        let (bindings, staging) = buffers.bindings(
            &self.device,
            GridSizes {
                points: grid.points(),
                edt: 0,
                pixels: image.depth.len(),
                robot: robot.map_or(0, |r| mask_words(r, grid)),
                table: 0,
                readback,
            },
        );
        self.upload_image(&bindings, grid, image, robot);
        if log_odds.len().is_multiple_of(4) {
            self.queue
                .write_buffer(bindings[8], 0, bytemuck::cast_slice::<i8, u8>(log_odds));
        } else {
            let mut words = bytemuck::cast_slice::<i8, u8>(log_odds).to_vec();
            words.resize(log_odds.len().next_multiple_of(4), 0);
            self.queue.write_buffer(bindings[8], 0, &words);
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.clear_buffer(bindings[2], 0, None);
        let params = GpuGridParams {
            map: 1,
            ..grid_params(grid, Some(image), robot, Occlusion::Free)
        };
        let steps = [
            (&kernels.depth_hits, params, image.depth.len()),
            (update, params, readback),
        ];
        self.encode_grid(&mut enc, kernels, &bindings, &steps);
        self.read_with_staging(
            enc,
            staging,
            [(bindings[8], readback)],
            |[words]: [&[u32]; 1]| {
                log_odds.copy_from_slice(&bytemuck::cast_slice::<u32, i8>(words)[..log_odds.len()]);
            },
        )?;
        Ok(())
    }
}

impl GpuBackend {
    fn grid_kernels(&self) -> Result<&GridKernels> {
        if let Some(kernels) = self.grids.get() {
            return Ok(kernels);
        }
        let kernels = GridKernels::new(&self.device, &self.info)?;
        Ok(self.grids.get_or_init(|| kernels))
    }

    /// Uploads an image's readings (0 for pixels without one) and its robot mask: which readings
    /// are the robot's, then which of `grid`'s points are inside the robot, a bit each.
    fn upload_image(
        &self,
        bindings: &[&wgpu::Buffer; 10],
        grid: &Layout,
        image: &DepthImage,
        robot: Option<&RobotMask>,
    ) {
        let readings: Vec<f32> = self.pool.install(|| {
            image
                .depth
                .par_iter()
                .map(|&z| if z.is_finite() && z > 0.0 { z } else { 0.0 })
                .collect()
        });
        self.queue
            .write_buffer(bindings[0], 0, bytemuck::cast_slice(&readings));
        if let Some(robot) = robot {
            // The pixels' flags are packed where they are: a few thousand words take less than
            // handing them to the pool.
            let mut words: Vec<u32> = robot.on_robot.chunks(32).map(bits).collect();
            words.extend(self.pool.install(|| robot.inside(grid)));
            self.queue
                .write_buffer(bindings[1], 0, bytemuck::cast_slice(&words));
        }
    }

    /// Runs each `(kernel, params, invocations)` step in order.
    fn run_grid(
        &self,
        kernels: &GridKernels,
        bindings: &[&wgpu::Buffer; 10],
        steps: &[(&wgpu::ComputePipeline, GpuGridParams, usize)],
    ) -> Result<()> {
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode_grid(&mut enc, kernels, bindings, steps);
        self.submit(enc.finish())
    }

    /// Encodes each `(kernel, params, invocations)` step into one compute pass on `enc`.
    fn encode_grid(
        &self,
        enc: &mut wgpu::CommandEncoder,
        kernels: &GridKernels,
        bindings: &[&wgpu::Buffer; 10],
        steps: &[(&wgpu::ComputePipeline, GpuGridParams, usize)],
    ) {
        let groups: Vec<_> = steps
            .iter()
            .map(|(_, params, _)| {
                let params = self.uniform_of(params);
                let entries: Vec<_> = std::iter::once(&params)
                    .chain(bindings.iter().copied())
                    .enumerate()
                    .map(|(i, buf)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: buf.as_entire_binding(),
                    })
                    .collect();
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &kernels.layout,
                    entries: &entries,
                })
            })
            .collect();
        let mut pass = enc.begin_compute_pass(&Default::default());
        for ((kernel, _, invocations), group) in steps.iter().zip(&groups) {
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, group, &[]);
            dispatch(&mut pass, *invocations);
        }
    }

    fn uniform_of<T: Pod>(&self, value: &T) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grid params"),
                contents: bytemuck::bytes_of(value),
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }
}

/// The words of a robot mask in binding 2 of grids.wgsl, for `grid`.
fn mask_words(robot: &RobotMask, grid: &Layout) -> usize {
    robot.on_robot.len().div_ceil(32) + grid.points().div_ceil(32)
}

/// Up to 32 flags as a word's bits, the first lowest.
fn bits(flags: &[bool]) -> u32 {
    flags
        .iter()
        .enumerate()
        .fold(0, |word, (b, &flag)| word | u32::from(flag) << b)
}

/// The grid kernels' parameters for `grid`, and for an image seen with `robot`'s mask.
fn grid_params(
    grid: &Layout,
    image: Option<&DepthImage>,
    robot: Option<&RobotMask>,
    behind: Occlusion,
) -> GpuGridParams {
    let [nx, ny, nz] = grid.dims.to_array();
    let mut params = GpuGridParams {
        origin: v4(grid.origin, grid.voxel),
        nx,
        ny,
        nz,
        points: grid.points() as u32,
        has_robot: u32::from(robot.is_some()),
        behind: match behind {
            Occlusion::Free => 0,
            Occlusion::Occupied => 1,
            Occlusion::OccupiedExceptRobotShadow => 2,
            Occlusion::Band(_) => 3,
        },
        band: behind.band(),
        ..Default::default()
    };
    if let Some(image) = image {
        let from_camera = Mat3::from_quat(image.camera.rotation);
        let to_camera = from_camera.transpose();
        let k = image.intrinsics;
        params.camera = v4(image.camera.position, 0.0);
        params.intrinsics = [k.fx, k.fy, k.cx, k.cy];
        [params.to_camera0, params.to_camera1, params.to_camera2] =
            [0, 1, 2].map(|i| v4(to_camera.row(i), 0.0));
        [
            params.from_camera0,
            params.from_camera1,
            params.from_camera2,
        ] = [0, 1, 2].map(|i| v4(from_camera.col(i), 0.0));
        params.width = image.width as u32;
        params.height = (image.depth.len() / image.width) as u32;
    }
    params
}

/// The three passes of the distance transform, one per axis.
fn transform_steps<'a>(
    kernels: &'a GridKernels,
    grid: &Layout,
    params: &GpuGridParams,
) -> [(&'a wgpu::ComputePipeline, GpuGridParams, usize); 3] {
    let dims = grid.dims.to_array();
    [0, 1, 2].map(|axis| {
        let lines = grid.points() / dims[axis] as usize;
        (
            &kernels.edt_pass,
            GpuGridParams {
                axis: axis as u32,
                lines: lines as u32,
                ..*params
            },
            lines,
        )
    })
}

/// Floats of L-BFGS state per path; must match `lbfgs_stride` in kernels.wgsl.
fn lbfgs_stride(points: usize, n: usize, o: &PlanSettings) -> usize {
    trajopt::path_state(points, n, o).expect("`Device::trajopt` checked that a path's state fits")
}

impl GpuBackend {
    /// IK on one chunk: its items' worlds, targets, held joints and frozen problems (`batch`), in
    /// place on `q`.
    fn ik_chunk(
        &self,
        worlds: &GpuWorlds,
        batch: IkBatch<'_>,
        (seeds, first): (usize, usize),
        q: &mut [f32],
        o: &IkSettings,
        results: &mut Vec<[f32; 4]>,
    ) -> Result<()> {
        let items = batch.item_world.len();
        if items == 0 {
            return Ok(());
        }
        let checks = self.checks_in(worlds);
        let any_frozen = o.iterations > 0 && batch.frozen.contains(&true);
        let all_frozen = any_frozen && batch.frozen.iter().all(|&f| f);
        let mixed = any_frozen && !all_frozen;
        let held = if all_frozen { &[] } else { batch.held };
        let has_spheres = !self.robot.spheres.is_empty();
        let pushes = o.pushes() && has_spheres && o.iterations > 0 && !all_frozen;
        // Lanes split the collision checks, which IK makes only to push away from obstacles. A
        // mixed chunk takes its lane count from all its items, frozen ones included, as a chunk of
        // its size with none frozen does: a GPU rounds by its lane count, so its stepping problems
        // return the bits they would with none frozen beside them.
        let lanes = if pushes {
            ik_lanes(items, &self.robot, self.kernels.subgroups)
        } else {
            1
        };
        // Mixed chunks pack the stepping items' indices then the frozen ones' past `out`'s outputs
        // and selection slots, so both share one upload, submission and readback.
        let (active, still, indices) = if mixed {
            let span = |p: usize| {
                let lo = (p * seeds).saturating_sub(first);
                lo..((p + 1) * seeds - first).min(items)
            };
            let mut indices = Vec::with_capacity(items);
            for (p, &f) in batch.frozen.iter().enumerate() {
                if !f {
                    indices.extend(span(p).map(|i| i as f32));
                }
            }
            let active = indices.len();
            for (p, &f) in batch.frozen.iter().enumerate() {
                if f {
                    indices.extend(span(p).map(|i| i as f32));
                }
            }
            (active, items - active, indices)
        } else {
            (items, 0, Vec::new())
        };
        let mut params = self.params(active, &o.collision);
        params.damping = o.damping;
        params.rotation_weight = o.rotation_weight;
        params.max_step = o.max_step;
        params.collision_step = if pushes { o.collision_step } else { 0.0 };
        params.held = u32::from(!held.is_empty());
        params.per_target = seeds as u32;
        params.first_seed = first as u32;
        // A small call's buffers are ones kept from earlier calls, filled through the queue;
        // a large one's are made around their data, which saves a copy.
        let storage_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let small = std::mem::size_of_val(q) as u64 <= SMALL_UPLOAD_BYTES;
        let lent = RefCell::new(Vec::new());
        let lend = |usage: wgpu::BufferUsages, bytes: &[u8], room: usize| {
            let buffer = self.lend(usage, room as u64);
            if !bytes.is_empty() {
                self.queue.write_buffer(&buffer, 0, bytes);
            }
            lent.borrow_mut().push(buffer.clone());
            buffer
        };
        let item_world: Vec<u32> = batch.item_world.iter().map(|w| w.0 as u32).collect();
        let world_buf = if small {
            lend(storage_usage, bytemuck::cast_slice(&item_world), 4 * items)
        } else {
            storage(&self.device, "item world", &item_world)
        };
        // Per problem (`P.per_target` items, the first entered at its seed `P.first_seed`) and
        // hand: the IK-frame position with w = 1 when the hand has a target, then the IK-frame
        // rotation's columns with the tool offset position packed in their w lanes (0 when
        // targeting the IK frame), read after each stage's last step by `ik_offset_readout`.
        // On a mixed chunk that screens (`ik_select`), per-problem metadata follows at
        // `P.frozen_offset`, packed four problems per vec4 (`-1` for a frozen problem, 1-based
        // stepping rank otherwise), leaving every hand's target lanes untouched.
        let mut has_offset = false;
        let mut target_data: Vec<[f32; 4]> = batch
            .targets
            .iter()
            .flat_map(|t| match t {
                Some(t) => {
                    has_offset |= t.tool_position != Vec3::ZERO;
                    let r = Mat3::from_quat(t.pose.rotation);
                    [
                        v4(t.pose.position, 1.0),
                        v4(r.x_axis, t.tool_position.x),
                        v4(r.y_axis, t.tool_position.y),
                        v4(r.z_axis, t.tool_position.z),
                    ]
                }
                None => [[0.0; 4]; 4],
            })
            .collect();
        let readout = if has_offset {
            Some(self.kernels.ik_offset_readout(&self.device, &self.info)?)
        } else {
            None
        };
        let mut active_problems = 0usize;
        let frozen_offset = if mixed && o.screens() {
            let base = target_data.len() as u32;
            for chunk in batch.frozen.chunks(4) {
                let mut slot = [0.0f32; 4];
                for (lane, &frozen) in chunk.iter().enumerate() {
                    slot[lane] = if frozen {
                        -1.0
                    } else {
                        active_problems += 1;
                        active_problems as f32
                    };
                }
                target_data.push(slot);
            }
            base
        } else {
            0
        };
        let target_buf = if small {
            let bytes: &[u8] = bytemuck::cast_slice(&target_data);
            lend(storage_usage, bytes, bytes.len())
        } else {
            storage(&self.device, "targets", &target_data)
        };
        // Per item and joint, 1 where it is held (`P.held`); when frames live in `aux`, they
        // follow at `P.frames_offset`.
        let flags: Vec<f32> = held.iter().map(|&h| f32::from(u8::from(h))).collect();
        let held_floats = flags.len();
        let uses_frames = self.uses_frames();
        if uses_frames {
            params.frames_offset = held_floats as u32;
        }
        let held_buf = if uses_frames {
            let flags: &[u8] = bytemuck::cast_slice(&flags);
            lend(
                FRAMES_USAGE,
                flags,
                flags.len() + 4 * self.frame_floats(items),
            )
        } else if small {
            let flags: &[u8] = bytemuck::cast_slice(&flags);
            lend(storage_usage, flags, flags.len())
        } else {
            storage(&self.device, "held", &flags)
        };
        let q_buf = if small {
            let seeded: &[u8] = bytemuck::cast_slice(q);
            lend(storage_usage, seeded, seeded.len())
        } else {
            storage(&self.device, "q", q)
        };
        // Past the items' results in both outputs, the seeds chosen to go on (`P.chosen`), and in
        // `out` on a mixed chunk, the stepping items' indices then the frozen ones'.
        let full_slots = if o.screens() && !all_frozen {
            items / seeds * o.kept
        } else {
            0
        };
        let slots = if full_slots == 0 {
            0
        } else if mixed {
            active_problems * o.kept
        } else {
            full_slots
        };
        // Every float of both that is read is written first. A robot without spheres runs neither
        // clearance pass and needs `clear_out` only as `ik_select`'s `aux` buffer when screening.
        let floats = items * 2 + slots;
        let out_floats = floats + indices.len();
        let clear_floats = if has_spheres || slots > 0 { floats } else { 0 };
        let out = lend(storage_usage, &[], 4 * out_floats);
        let clear_out = lend(storage_usage, &[], 4 * clear_floats);
        let active_off = if mixed { floats as u32 } else { 0 };
        if mixed {
            let bytes: &[u8] = bytemuck::cast_slice(&indices);
            self.queue
                .write_buffer(&out, u64::from(active_off) * 4, bytes);
            params.chosen = active_off;
        }
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let bind =
            |params: &GpuParams, q: &wgpu::Buffer, aux: &wgpu::Buffer, out: &wgpu::Buffer| {
                let bytes = bytemuck::bytes_of(params);
                self.bind_main(&CallBuffers {
                    params: &lend(uniform_usage, bytes, bytes.len()),
                    worlds,
                    item_world: &world_buf,
                    targets: &target_buf,
                    q,
                    aux,
                    out,
                })
            };
        // A mixed chunk's frozen items measure their starting errors in one zero-step dispatch
        // inside the first stepping compute pass.
        let frozen_bg = mixed.then(|| {
            let mut still_params = params;
            still_params.n_items = still as u32;
            still_params.iterations = 0;
            still_params.collision_step = 0.0;
            still_params.held = 0;
            still_params.chosen = active_off + active as u32;
            bind(&still_params, &q_buf, &held_buf, &out)
        });
        // Passes share a submission up to the work of `IK_ITERS_PER_SUBMIT` steps of a full chunk
        // and `IK_MOST_STEPS` steps, so a small call is one submission; everything is read back
        // through one buffer after one wait.
        let budget = IK_ITERS_PER_SUBMIT as usize * IK_CHUNK;
        let mut enc = self.device.create_command_encoder(&Default::default());
        // The open submission's work (steps times configurations) and steps.
        let mut open = (0usize, 0u32);
        // `steps` IK steps of the call's `configurations` as `params` has them (`chosen`: where
        // their indices are, or 0). No steps still write the errors. When `after` is given, the
        // zero-step pass for a mixed chunk's frozen items runs in the final compute pass.
        let mut stage = |enc: &mut wgpu::CommandEncoder,
                         params: &mut GpuParams,
                         lanes: u32,
                         configurations: usize,
                         steps: u32,
                         after: Option<&wgpu::BindGroup>|
         -> Result<()> {
            let most = (budget / configurations) as u32;
            let most = most.clamp(IK_ITERS_PER_SUBMIT, IK_MOST_STEPS);
            let mut left = steps;
            loop {
                params.iterations = most.min(left);
                let work = params.iterations as usize * configurations;
                if open.1 > 0
                    && (open.0 + work > budget || open.1 + params.iterations > IK_MOST_STEPS)
                {
                    let next = self.device.create_command_encoder(&Default::default());
                    self.submit(std::mem::replace(enc, next).finish())?;
                    open = (0, 0);
                }
                let bg = bind(params, &q_buf, &held_buf, &out);
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&checks.collision(lanes).ik);
                pass.set_bind_group(0, &bg, &[]);
                dispatch(&mut pass, configurations * lanes as usize);
                open = (open.0 + work, open.1 + params.iterations);
                left -= params.iterations;
                if left == 0 {
                    if let Some(readout) = readout {
                        pass.set_pipeline(readout);
                        dispatch(&mut pass, configurations);
                    }
                    if let Some(still_bg) = after {
                        // Frozen items take zero steps and only measure starting pose errors on
                        // lane 0: stored-frame robots take one lane (matching `all_frozen` without
                        // idling lanes), while small calls on unstored-frame robots stay on the
                        // steps' pipeline to skip a pipeline switch. On an M4 Pro the pass cost
                        // 16 / 14 us (best / median) with a switch to one lane, on the Panda's
                        // mixed call of 10, and 7 / 3 us on the Panda without spheres, which takes
                        // one lane throughout.
                        let still_lanes = if small && !uses_frames { lanes } else { 1 };
                        if still_lanes != lanes || readout.is_some() {
                            pass.set_pipeline(&checks.collision(still_lanes).ik);
                        }
                        pass.set_bind_group(0, still_bg, &[]);
                        dispatch(&mut pass, still * still_lanes as usize);
                        // A frozen item with a tool reads its error there too, as with no steps.
                        if let Some(readout) = readout {
                            pass.set_pipeline(readout);
                            dispatch(&mut pass, still);
                        }
                    }
                    break;
                }
            }
            Ok(())
        };
        // The clearances of the call's `configurations` (`chosen`, as above), from the
        // configurations already on the GPU, at `lanes` lanes each.
        let clearances =
            |enc: &mut wgpu::CommandEncoder, configurations: usize, chosen: u32, lanes: u32| {
                let mut clear = self.params(configurations, &CollisionWeights::NONE);
                clear.chosen = chosen;
                if uses_frames {
                    clear.frames_offset = held_floats as u32;
                }
                let bg = bind(&clear, &q_buf, &held_buf, &clear_out);
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&checks.collision(lanes).clearance);
                pass.set_bind_group(0, &bg, &[]);
                dispatch(&mut pass, configurations * lanes as usize);
            };
        if all_frozen {
            stage(&mut enc, &mut params, 1, items, 0, None)?;
            if has_spheres {
                clearances(&mut enc, items, 0, lanes_for(items));
            }
        } else if slots == 0 {
            stage(
                &mut enc,
                &mut params,
                lanes,
                active,
                o.iterations,
                frozen_bg.as_ref(),
            )?;
            if has_spheres {
                clearances(&mut enc, items, 0, lanes_for(items));
            }
        } else {
            // Every stepping seed's screening (with the companion zero-step pass for frozen items
            // on a mixed chunk); then each stepping seed finds its place among its problem's, from
            // the errors and clearances; then those chosen take the other steps. The choice counts
            // collisions where the steps push away from them (`IkSettings::pushes` on a robot with
            // spheres): elsewhere the kernel leaves the clearances unread, which a small call's
            // buffer still has from the call before, and all are found at the end when the robot
            // has spheres.
            stage(
                &mut enc,
                &mut params,
                lanes,
                active,
                o.screening,
                frozen_bg.as_ref(),
            )?;
            if pushes {
                clearances(&mut enc, items, 0, lanes);
            }
            let chosen = (items * 2) as u32;
            let mut choice = self.params(items, &CollisionWeights::NONE);
            choice.per_target = seeds as u32;
            choice.kept = o.kept as u32;
            choice.chosen = chosen;
            choice.frozen_offset = frozen_offset;
            choice.rotation_weight = o.rotation_weight;
            choice.position_tolerance = o.position_tolerance;
            choice.rotation_tolerance = o.rotation_tolerance;
            choice.collision_step = f32::from(u8::from(pushes));
            // The errors and the clearances where the kernel reads and writes, and the
            // configurations where it writes nothing.
            let choice_bg = bind(&choice, &out, &clear_out, &q_buf);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.kernels.ik_select);
                pass.set_bind_group(0, &choice_bg, &[]);
                if seeds <= WORKGROUP as usize {
                    dispatch_groups(&mut pass, items / seeds);
                } else {
                    dispatch(&mut pass, items);
                }
            }
            // The chosen seeds' steps and clearances take the lanes every problem's chosen seeds
            // would, frozen problems' included, as the screening's do (see `lanes`).
            let lanes = if pushes {
                ik_lanes(full_slots, &self.robot, self.kernels.subgroups)
            } else {
                1
            };
            params.n_items = slots as u32;
            params.chosen = chosen;
            stage(
                &mut enc,
                &mut params,
                lanes,
                slots,
                o.iterations - o.screening,
                None,
            )?;
            if has_spheres {
                if pushes {
                    clearances(&mut enc, slots, chosen, lanes_for(full_slots));
                } else {
                    clearances(&mut enc, items, 0, lanes_for(items));
                }
            }
        }
        if all_frozen {
            if has_spheres {
                let parts = [(&out, items * 2), (&clear_out, items * 2)];
                self.read_into(enc, parts, |[errors, clear]: [&[f32]; 2]| {
                    let items = errors.chunks(2).zip(clear.chunks(2));
                    results.extend(items.map(|(e, c)| [e[0], e[1], c[0], c[1]]));
                })?;
            } else {
                let parts = [(&out, items * 2)];
                self.read_into(enc, parts, |[errors]: [&[f32]; 1]| {
                    results.extend(
                        errors
                            .chunks(2)
                            .map(|e| [e[0], e[1], world::FAR, world::FAR]),
                    );
                })?;
            }
        } else if has_spheres {
            let parts = [
                (&q_buf, q.len()),
                (&out, items * 2),
                (&clear_out, items * 2),
            ];
            self.read_into(enc, parts, |[solved, errors, clear]: [&[f32]; 3]| {
                q.copy_from_slice(solved);
                let items = errors.chunks(2).zip(clear.chunks(2));
                results.extend(items.map(|(e, c)| [e[0], e[1], c[0], c[1]]));
            })?;
        } else {
            let parts = [(&q_buf, q.len()), (&out, items * 2)];
            self.read_into(enc, parts, |[solved, errors]: [&[f32]; 2]| {
                q.copy_from_slice(solved);
                results.extend(
                    errors
                        .chunks(2)
                        .map(|e| [e[0], e[1], world::FAR, world::FAR]),
                );
            })?;
        }
        self.give_back(lent.take());
        Ok(())
    }

    /// Optimizes the paths `traj` holds, one per item of `item_world`, each keeping its constraints
    /// (`item_region`) if it has any.
    fn trajopt_chunk(
        &self,
        worlds: &GpuWorlds,
        item_world: &[WorldId],
        item_region: &[Option<Arc<Region>>],
        traj: &mut [f32],
        o: &PlanSettings,
        deadline: Option<Instant>,
    ) -> Result<()> {
        let items = item_world.len();
        let points = traj.len() / (items * self.robot.dof());
        let samples = items * (points - 3) * o.samples_per_span;
        let mut params = self.params(items, &o.collision);
        params.points = points as u32;
        params.samples = o.samples_per_span as u32;
        params.acceleration_weight = o.acceleration_weight;
        params.velocity_weight = o.velocity_weight;
        params.initial_step = o.initial_step;
        params.history = o.history as u32;
        let slots = item_region.iter().flatten().map(|r| r.limits.len()).max();
        let slots = slots.unwrap_or(0);
        params.constraints = slots as u32;
        params.constraint_weight = CONSTRAINT_WEIGHT;
        // The constraints' gradients read the hands' Jacobians unscaled.
        params.rotation_weight = 1.0;
        let lanes = lanes_for(samples);
        if slots > 0 {
            self.kernels.constrain(&self.device, &self.info)?;
        }
        let checks = self.checks_in(worlds);
        let [traj_costs, traj_samples] = checks.traj(lanes, slots > 0);
        let lbfgs_floats = items * lbfgs_stride(points, self.robot.dof(), o);
        let uses_frames = self.uses_frames();
        if uses_frames {
            params.frames_offset = lbfgs_floats as u32;
        }
        let storage_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let mut lent = Vec::new();
        let mut lend = |usage: wgpu::BufferUsages, bytes: &[u8], room: usize| {
            let buffer = self.lend(usage, room as u64);
            if !bytes.is_empty() {
                self.queue.write_buffer(&buffer, 0, bytes);
            }
            lent.push(buffer.clone());
            buffer
        };
        let params_bytes = bytemuck::bytes_of(&params);
        let params_buf = lend(uniform_usage, params_bytes, params_bytes.len());
        let item_world: Vec<u32> = item_world.iter().map(|w| w.0 as u32).collect();
        let small = std::mem::size_of_val(traj) as u64 <= SMALL_UPLOAD_BYTES;
        let world_buf = if small {
            lend(storage_usage, bytemuck::cast_slice(&item_world), 4 * items)
        } else {
            storage(&self.device, "item world", &item_world)
        };
        let constraint_data = constraint_slots(item_region, slots);
        let constraints =
            if std::mem::size_of_val(constraint_data.as_slice()) as u64 <= SMALL_UPLOAD_BYTES {
                let bytes: &[u8] = bytemuck::cast_slice(&constraint_data);
                lend(storage_usage, bytes, bytes.len())
            } else {
                storage(&self.device, "constraints", &constraint_data)
            };
        let q_buf = if small {
            let bytes: &[u8] = bytemuck::cast_slice(traj);
            lend(storage_usage, bytes, bytes.len())
        } else {
            storage(&self.device, "trajectories", traj)
        };
        // Reuse a kept buffer (cleared in the first command encoder) whenever the state fits
        // `KEPT_FRAMES_BYTES`, avoiding per-call allocation and destruction of multi-MiB scratch.
        let aux_floats = lbfgs_floats
            + if uses_frames {
                self.frame_floats(samples)
            } else {
                0
            };
        let aux_bytes = (aux_floats * 4) as u64;
        let reuse_aux = uses_frames || aux_bytes <= KEPT_FRAMES_BYTES;
        let aux = if reuse_aux {
            lend(FRAMES_USAGE, &[], aux_floats * 4)
        } else {
            storage_zeroed(&self.device, "L-BFGS state", lbfgs_floats)
        };
        let out = lend(storage_usage, &[], 16);
        let bg = self.bind_main(&CallBuffers {
            params: &params_buf,
            worlds,
            item_world: &world_buf,
            targets: &constraints,
            q: &q_buf,
            aux: &aux,
            out: &out,
        });
        // The first round only prices the seeds: their directions are still zero.
        let rounds = o.iterations + 1;
        let per_submit =
            traj_iters_per_submit(samples, self.robot.spheres.len(), deadline.is_some());
        let mut k = 0;
        let mut final_enc = None;
        while k < rounds {
            let end = (k + per_submit).min(rounds);
            let mut enc = self.device.create_command_encoder(&Default::default());
            if reuse_aux && k == 0 {
                enc.clear_buffer(&aux, 0, Some((lbfgs_floats * 4) as u64));
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &bg, &[]);
                for round in k..end {
                    pass.set_pipeline(traj_costs);
                    let cost_threads = if uses_frames {
                        samples * lanes as usize
                    } else {
                        samples * LINE_SEARCH.len() * lanes as usize
                    };
                    dispatch(&mut pass, cost_threads);
                    pass.set_pipeline(&self.kernels.traj_search);
                    dispatch_groups(&mut pass, items);
                    if round + 1 == rounds {
                        break;
                    }
                    pass.set_pipeline(traj_samples);
                    dispatch(&mut pass, samples * lanes as usize);
                    pass.set_pipeline(&self.kernels.lbfgs_direction);
                    dispatch_groups(&mut pass, items);
                }
            }
            k = end;
            // Fuse the final readback into the last encoder once all rounds are encoded.
            if k == rounds {
                final_enc = Some(enc);
                break;
            }
            self.submit(enc.finish())?;
            // Waiting for the GPU is only needed to keep a deadline.
            if let Some(d) = deadline {
                self.wait()?;
                if Instant::now() >= d {
                    break;
                }
            }
        }
        let enc =
            final_enc.unwrap_or_else(|| self.device.create_command_encoder(&Default::default()));
        self.read_into(enc, [(&q_buf, traj.len())], |[solved]: [&[f32]; 1]| {
            traj.copy_from_slice(solved);
        })?;
        self.give_back(lent);
        Ok(())
    }
}

/// Each item's constraints as `constraint_cost` in kernels.wgsl reads them, `slots` per item of
/// `CONSTRAINT_VEC4S` (5): the centre and the hand, the half extents and the hand it is relative to
/// (-1 for none), and the reference rotation's columns with the tilt bound, the twist bound and 1.
/// Free bounds are `world::FAR`, which every state keeps; empty slots are zero.
fn constraint_slots(item_region: &[Option<Arc<Region>>], slots: usize) -> Vec<Vec4> {
    let mut out = vec![[0.0; 4]; item_region.len() * slots * 5];
    let finite = |v: f32| v.min(world::FAR);
    for (item, region) in item_region.iter().enumerate() {
        for (k, l) in region.iter().flat_map(|r| &r.limits).enumerate() {
            let at = (item * slots + k) * 5;
            let frame = l.frame.map_or(-1.0, |f| f.hand as f32);
            let h = l.half.to_array().map(finite);
            let r = l.reference;
            out[at..at + 5].copy_from_slice(&[
                v4(l.center, l.hand as f32),
                [h[0], h[1], h[2], frame],
                v4(r.x_axis, finite(l.tilt)),
                v4(r.y_axis, finite(l.twist)),
                v4(r.z_axis, 1.0),
            ]);
        }
    }
    out
}

/// The joints the lanes of a configuration pass each other a round (`grads` in
/// `lanes_workgroup.wgsl`), for a robot of `dof` joints on an adapter with `room` bytes of
/// workgroup memory: all of them where a float per thread and joint fits beside the reductions'
/// `partial`, as many as fit otherwise, in more rounds. A pipeline is charged for the variables its
/// entry point uses, and those that use `reduced` use no `grads`.
fn staged_joints(dof: usize, room: u32) -> usize {
    let (float, vector) = (4, 16);
    let fit = (room / WORKGROUP).saturating_sub(vector) / float;
    dof.min(fit as usize)
}

/// Whether `size` is a power-of-two subgroup width that holds whole `SHARED_LANES` lane groups
/// and evenly divides `WORKGROUP`.
fn valid_subgroup_size(size: u32) -> bool {
    (SHARED_LANES..=WORKGROUP).contains(&size) && size.is_power_of_two()
}

/// Verifies lazily built subgroup pipelines on Metal or adapters whose reported
/// `subgroup_min_size` is below `SHARED_LANES`.
fn verify_subgroup_pipelines<'a>(
    info: &wgpu::AdapterInfo,
    subgroups: bool,
    pipelines: impl IntoIterator<Item = &'a wgpu::ComputePipeline>,
    what: &str,
) -> Result<()> {
    if !subgroups
        || (info.backend != wgpu::Backend::Metal && info.subgroup_min_size >= SHARED_LANES)
    {
        return Ok(());
    }
    for p in pipelines {
        let size = p.get_subgroup_size();
        if !size.is_some_and(valid_subgroup_size) {
            return Err(Error::Gpu(format!(
                "{} ({:?}) chose unsupported subgroup size {size:?} for {what}",
                info.name, info.backend
            )));
        }
    }
    Ok(())
}

/// Verifies `checks`'s multi-lane pipelines when `subgroups` is active on Metal.
fn verify_checks_subgroups(
    info: &wgpu::AdapterInfo,
    subgroups: bool,
    checks: &Checks,
    what: &str,
) -> Result<()> {
    verify_subgroup_pipelines(
        info,
        subgroups,
        [
            &checks.shared.evaluate,
            &checks.shared.clearance,
            &checks.shared.ik,
            &checks.shared.traj_costs,
            &checks.shared.traj_samples,
        ],
        what,
    )?;
    if let Some(constrained) = checks.constrained.get() {
        verify_subgroup_pipelines(
            info,
            subgroups,
            [&constrained[1].traj_costs, &constrained[1].traj_samples],
            what,
        )?;
    }
    Ok(())
}

/// Whether an adapter can run `lanes_subgroup.wgsl`.
/// - Metal hardcodes `subgroup_min_size = 4, subgroup_max_size = 64` in wgpu-hal, so
///   `build_kernels` checks each subgroup-using pipeline's `get_subgroup_size()` directly; MSL
///   guarantees full SIMD-groups for 1D `WORKGROUP` threadgroups when that width divides it.
/// - Vulkan sets `ALLOW_VARYING_SUBGROUP_SIZE` without `REQUIRE_FULL_SUBGROUPS` in wgpu-hal 31,
///   so every width in `[min, max]` must be valid and `vulkan_subgroups_are_full` checks at device
///   open that a `WORKGROUP` dispatch launches full subgroups bijecting onto `0..WORKGROUP`.
/// - DX12 is refused because naga lowers `subgroup_id` to `SV_GroupIndex / WaveGetLaneCount()`,
///   which DirectX does not guarantee to match `WaveGetLaneIndex()`.
fn can_use_subgroups(features: wgpu::Features, info: &wgpu::AdapterInfo) -> bool {
    if !features.contains(wgpu::Features::SUBGROUP) {
        return false;
    }
    match info.backend {
        wgpu::Backend::Metal => {
            features.contains(wgpu::Features::COMPUTE_PIPELINE_SUBGROUP_SIZE)
                && valid_subgroup_size(info.subgroup_max_size)
                && info.subgroup_min_size <= info.subgroup_max_size
        }
        wgpu::Backend::Vulkan => {
            valid_subgroup_size(info.subgroup_min_size)
                && valid_subgroup_size(info.subgroup_max_size)
                && info.subgroup_min_size <= info.subgroup_max_size
        }
        wgpu::Backend::Dx12
        | wgpu::Backend::Gl
        | wgpu::Backend::BrowserWebGpu
        | wgpu::Backend::Noop => false,
    }
}

/// Runs one `WORKGROUP`-wide Vulkan compute dispatch to confirm every subgroup is full and
/// `sg_id * sg_size + sg_lane` covers `0..WORKGROUP` bijectively.
fn vulkan_subgroups_are_full(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    info: &wgpu::AdapterInfo,
) -> bool {
    let source = format!(
        "@group(0) @binding(0) var<storage, read_write> seen: array<u32>;\n\
         @compute @workgroup_size({WORKGROUP})\n\
         fn probe(\n\
             @builtin(subgroup_id) sg_id: u32,\n\
             @builtin(subgroup_size) sg_size: u32,\n\
             @builtin(num_subgroups) n_sg: u32,\n\
             @builtin(subgroup_invocation_id) sg_lane: u32,\n\
         ) {{\n\
             let count = subgroupAdd(1u);\n\
             let ok = sg_size >= {SHARED_LANES}u && sg_size <= {WORKGROUP}u\n\
                 && (sg_size & (sg_size - 1u)) == 0u\n\
                 && n_sg * sg_size == {WORKGROUP}u\n\
                 && count == sg_size;\n\
             let idx = sg_id * sg_size + sg_lane;\n\
             if (ok && idx < {WORKGROUP}u) {{\n\
                 seen[idx] = 1u;\n\
             }}\n\
         }}\n"
    );
    let Ok(module) = scoped_module(device, info, "subgroup probe", || {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subgroup probe"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    }) else {
        return false;
    };
    let Ok(pipe) = scoped(device, || {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("subgroup probe"),
            layout: None,
            module: &module,
            entry_point: Some("probe"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    }) else {
        return false;
    };
    let bytes = u64::from(WORKGROUP) * 4;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subgroup probe out"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subgroup probe read"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &staging, 0, bytes);
    queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
        return false;
    }
    if rx.recv().ok().and_then(std::result::Result::ok).is_none() {
        return false;
    }
    let ok = {
        let Ok(mapped) = staging.slice(..).get_mapped_range() else {
            return false;
        };
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        words.iter().all(|&w| w == 1)
    };
    staging.unmap();
    ok
}

/// Adapter limits the kernels need beyond what wgpu guarantees; empty when the adapter suffices.
fn unmet_limits(l: &wgpu::Limits) -> Vec<String> {
    let storage = READ_ONLY_STORAGE + READ_WRITE_STORAGE;
    let mut unmet = vec![];
    if l.max_storage_buffers_per_shader_stage < storage {
        unmet.push(format!(
            "{storage} storage buffers per shader stage (has {})",
            l.max_storage_buffers_per_shader_stage
        ));
    }
    if l.max_compute_workgroup_size_x < WORKGROUP
        || l.max_compute_invocations_per_workgroup < WORKGROUP
    {
        unmet.push(format!("{WORKGROUP}-wide compute workgroups"));
    }
    if staged_joints(1, l.max_compute_workgroup_storage_size) == 0 {
        unmet.push(format!(
            "workgroup memory for a joint a thread (has {} bytes)",
            l.max_compute_workgroup_storage_size
        ));
    }
    unmet
}

fn dispatch(pass: &mut wgpu::ComputePass, threads: usize) {
    dispatch_groups(pass, threads.div_ceil(WORKGROUP as usize));
}

/// Dispatches `groups` workgroups, folded into two dimensions past the per-dimension limit.
fn dispatch_groups(pass: &mut wgpu::ComputePass, groups: usize) {
    let groups = groups as u32;
    if groups == 0 {
        return;
    }
    let x = groups.min(65535);
    pass.dispatch_workgroups(x, groups.div_ceil(x), 1);
}

/// A storage buffer holding `data`, padded to at least one element: WGSL requires a binding to
/// hold one element of its array type even when the batch has none (e.g. a world with no
/// obstacles).
fn storage<T: Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    // Padded only where there is too little to bind: large batches are not copied for it.
    let least = std::mem::size_of::<T>().max(16);
    let mut bytes = Cow::Borrowed(bytemuck::cast_slice::<T, u8>(data));
    if bytes.len() < least {
        bytes.to_mut().resize(least, 0);
    }
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    })
}

fn storage_zeroed(device: &wgpu::Device, label: &str, floats: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (floats.max(4) * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// What `build` makes on `device`, or what wgpu or the driver refuses in it, as an error rather
/// than a panic: wgpu keeps error scopes by thread, so each thread that builds pushes its own.
fn scoped<T>(
    device: &wgpu::Device,
    build: impl FnOnce() -> T,
) -> std::result::Result<T, wgpu::Error> {
    let refused = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let built = build();
    let invalid = pollster::block_on(scope.pop());
    let refused = pollster::block_on(refused.pop());
    match invalid.or(refused) {
        Some(error) => Err(error),
        None => Ok(built),
    }
}

/// Builds a shader module with `build`, turning validation and internal wgpu errors into
/// `Error::Gpu` with the module's compilation messages included (wgpu leaves source diagnostics
/// out of `create_shader_module`'s validation error).
fn scoped_module(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    what: &str,
    build: impl FnOnce() -> wgpu::ShaderModule,
) -> Result<wgpu::ShaderModule> {
    let mut module = None;
    let error = scoped(device, || module = Some(build())).err();
    let module = module.expect("scoped runs `build` once");
    let Some(error) = error else {
        return Ok(module);
    };
    let details = pollster::block_on(module.get_compilation_info());
    let messages: Vec<&str> = details
        .messages
        .iter()
        .map(|m| m.message.as_str())
        .collect();
    let detail = if messages.is_empty() {
        String::new()
    } else {
        format!("\n{}", messages.join("\n"))
    };
    Err(Error::Gpu(format!(
        "{} ({:?}) cannot build {what}: {error}{detail}",
        info.name, info.backend
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Hand, WorldId};
    use crate::world::Obstacle;

    #[test]
    fn building_everything_builds_the_kernels_first_use_would() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        let robot = Robot::load(path, &crate::RobotOptions::default()).expect("the UR5e loads");
        let gpu = match hardware_or_llvmpipe(&robot) {
            Ok(gpu) => gpu,
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                eprintln!("skipping GPU: {e}");
                return;
            }
            Err(e) => panic!("no GPU: {e}"),
        };
        let (plain, gridded) = (&gpu.kernels.plain, &gpu.kernels.gridded);
        // A device that has seen no distance grid has built no pipelines for one.
        assert!(plain.constrained.get().is_none() && gpu.grids.get().is_none());
        assert!(gridded.get().is_none());
        assert!(gpu.kernels.ik_offset_readout.get().is_none());
        gpu.build_all().expect("the kernels build");
        assert!(plain.constrained.get().is_some() && gpu.grids.get().is_some());
        assert!(gridded.get().is_some());
        assert!(gpu.kernels.ik_offset_readout.get().is_some());
    }

    /// A pipeline that cannot be built is an error where it is asked for, on whatever thread, as
    /// a kernel wgpu refuses on some adapter would be.
    #[test]
    fn a_pipeline_that_cannot_be_built_is_an_error() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        let robot = Robot::load(path, &crate::RobotOptions::default()).expect("the UR5e loads");
        let gpu = match hardware_or_llvmpipe(&robot) {
            Ok(gpu) => gpu,
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                eprintln!("skipping GPU: {e}");
                return;
            }
            Err(e) => panic!("no GPU: {e}"),
        };
        let (device, kernels) = (&gpu.device, &gpu.kernels);
        let one = Constants {
            lanes: 1,
            constrained: false,
            grids: false,
        };
        let built = together(
            ["evaluate_main", "no_such_kernel"]
                .into_iter()
                .map(|entry| {
                    move || pipeline(device, &kernels.layout, &kernels.module, entry, one)
                }),
        );
        assert!(built[0].is_ok() && built[1].is_err());

        // What the driver refuses is an error too, where wgpu itself finds nothing wrong: Metal
        // builds no function with 256 KB of its own variables.
        let source = "override LANES: u32 = 1u;
            @group(0) @binding(0) var<storage, read_write> sums: array<f32>;
            @compute @workgroup_size(1)
            fn wide(@builtin(global_invocation_id) id: vec3<u32>) {
                var held: array<f32, 65536>;
                for (var i = 0u; i < 65536u; i++) {
                    held[i] = f32(i + id.x + LANES);
                }
                var sum = 0.0;
                for (var i = 0u; i < 65536u; i++) {
                    sum += held[(i * 7u) % 65536u];
                }
                sums[id.x] = sum;
            }";
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wide"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let entries = [wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
        let wide = together(
            [(); 1]
                .into_iter()
                .map(|()| || pipeline(device, &layout, &module, "wide", one)),
        );
        assert!(
            wide[0].is_err() || gpu.info.backend != wgpu::Backend::Metal,
            "Metal refuses the function, which is an error and no panic"
        );

        // A shader module that fails WGSL compilation carries the compiler's own diagnostic
        // (from `ShaderModule::get_compilation_info`), not only wgpu's bare stub.
        let bad = scoped_module(device, &gpu.info, "a test shader", || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bad"),
                source: wgpu::ShaderSource::Wgsl("const bad_value: u32 = 1.5;".into()),
            })
        });
        let message = bad
            .expect_err("type mismatch fails shader compilation")
            .to_string();
        assert!(
            message.contains("bad_value"),
            "shader error must include compilation diagnostics: {message}"
        );
    }

    /// The pipelines for distance grids are built by the first upload that holds one, for every
    /// robot's kernels on the device and for those built after it; calls in worlds without a grid
    /// run the others.
    #[test]
    fn the_first_upload_of_a_grid_builds_its_pipelines() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        let robot = Robot::load(path, &crate::RobotOptions::default()).expect("the UR5e loads");
        let holding = |link: &str| {
            robot
                .attach(&crate::AttachedObject {
                    name: "box".into(),
                    link: link.into(),
                    shapes: vec![crate::Obstacle::cuboid(Vec3::ZERO, Vec3::splat(0.05))],
                    touch_links: vec![],
                    spheres: crate::SphereOptions::default(),
                    inertial: None,
                })
                .expect("the box attaches")
        };
        let gpu = match hardware_or_llvmpipe(&robot) {
            Ok(gpu) => gpu,
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                eprintln!("skipping GPU: {e}");
                return;
            }
            Err(e) => panic!("no GPU: {e}"),
        };
        let kernels = |robot: &Robot| {
            kernels_for(
                &gpu.device,
                &gpu.info,
                &gpu.built,
                robot,
                gpu.kernels.subgroups,
            )
            .expect("the kernels build")
        };
        let before = kernels(&holding("tool0"));
        assert!(
            !Arc::ptr_eq(&before, &gpu.kernels),
            "holding builds kernels of its own"
        );
        let boxes = World::new(vec![Obstacle::cuboid(
            Vec3::new(0.5, 0.0, 0.2),
            Vec3::splat(0.1),
        )]);
        let without = gpu
            .upload_worlds(std::slice::from_ref(&boxes))
            .expect("the world uploads");
        assert!(!without.grids && std::ptr::eq(gpu.checks_in(&without), &gpu.kernels.plain));
        assert!(gpu.kernels.gridded.get().is_none() && before.gridded.get().is_none());
        let grid = SdfGrid::try_new([2, 2, 2], 0.1, Vec3::ZERO, &[0.5; 8]).expect("a grid");
        let mut with_a_grid = boxes;
        with_a_grid.add(Obstacle::from(grid));
        let with = gpu
            .upload_worlds(&[with_a_grid])
            .expect("the world uploads");
        let gridded = gpu.kernels.gridded.get().expect("built by the upload");
        assert!(with.grids && std::ptr::eq(gpu.checks_in(&with), gridded));
        assert!(before.gridded.get().is_some());
        let after = kernels(&holding("wrist_1_link"));
        assert!(!Arc::ptr_eq(&after, &before) && after.gridded.get().is_some());
    }

    /// What a robot holds changes none of its kernels' code, however many spheres or spatial
    /// clusters cover it: a device warmed up holding one object builds nothing when it holds
    /// another, including when the second spans multiple clusters (> CLUSTER_MIN spheres).
    #[test]
    fn a_held_object_of_any_size_shares_the_kernels() {
        // One bare arm (frames in registers), one clustered arm (`<= 64` pairs, `has_robot_clusters`),
        // and two arms (`> 64` pairs, frames stored).
        let ur5e_dense = Robot::load(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ur5e/ur_description/urdf/ur5e.urdf"
            ),
            &crate::RobotOptions {
                spheres: crate::SphereOptions {
                    budget: Some(512),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .expect("dense UR5e loads");
        assert!(
            ur5e_dense.self_link_pairs.len() <= UNROLLED_LINK_PAIRS
                && ur5e_dense.has_robot_clusters()
        );
        for (robot, link) in [
            (ur5e(), "tool0"),
            (ur5e_dense, "tool0"),
            (two_ur5es(), "left_tool0"),
        ] {
            let holding = |shape: crate::Obstacle, tolerance: f32| {
                let held = robot
                    .attach(&crate::AttachedObject {
                        name: "box".into(),
                        link: link.into(),
                        shapes: vec![shape],
                        touch_links: vec![],
                        spheres: crate::SphereOptions {
                            tolerance,
                            ..crate::SphereOptions::default()
                        },
                        inertial: None,
                    })
                    .expect("the box attaches");
                let spheres = held.sphere_ranges.last().expect("the box's link")[1];
                let clusters = held.cluster_ranges.last().expect("the box's link")[1];
                let sources = [
                    robot_wgsl_inner(&held, false, false),
                    robot_wgsl_inner(&held, true, false),
                    robot_wgsl_inner(&held, false, true),
                    robot_wgsl_inner(&held, true, true),
                ];
                (spheres, clusters, sources)
            };
            let ball = crate::Obstacle::sphere(Vec3::ZERO, 0.02);
            let cube = crate::Obstacle::cuboid(Vec3::ZERO, Vec3::splat(0.1));
            let dense = crate::Obstacle::cuboid(Vec3::Z * 0.08, Vec3::new(0.03, 0.03, 0.08));
            let (few, few_c, small) = holding(ball, 0.005);
            let (mid, _, medium) = holding(cube, 0.005);
            let (many, many_c, clustered) = holding(dense, 0.005);
            assert!(
                few < mid
                    && few <= crate::robot::CLUSTER_MIN as u32
                    && many > crate::robot::CLUSTER_MIN as u32,
                "{link}: expected small ({few}) <= CLUSTER_MIN < dense ({many})"
            );
            assert!(
                few_c == 1 && many_c > 1,
                "{link}: expected small ({few_c} cluster) vs dense ({many_c} clusters)"
            );
            assert!(
                small == medium && small == clustered,
                "{link}: a larger or multi-cluster object changes the kernels' code"
            );
        }
    }

    fn ur5e() -> Robot {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        Robot::load(path, &crate::RobotOptions::default()).expect("the UR5e loads")
    }

    /// Two UR5e arms 80 cm apart: more link pairs than are written out one by one, so their
    /// kernels loop over the pairs and read stored frames.
    fn two_ur5es() -> Robot {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        let arm = |prefix: &str, y: f32| crate::Part {
            path: path.into(),
            prefix: prefix.into(),
            base: crate::Pose::new(Vec3::new(0.0, y, 0.0), Quat::IDENTITY),
        };
        let options = crate::RobotOptions::default();
        let two = Robot::assemble(&[arm("left_", 0.4), arm("right_", -0.4)], &options)
            .expect("two UR5e arms assemble");
        assert!(two.self_link_pairs.len() > UNROLLED_LINK_PAIRS);
        two
    }

    /// Loops of a known count are written out, their variable numbered where it stands alone;
    /// loops that leave early, and loops of other counts, stay.
    #[test]
    fn loops_of_a_known_count_are_written_out() {
        let source = "\
fn f() {
    for (var j = 0u; j < n; j++) {
        jac[j] = cross(sj.c, obj) * 2.0;
    }
    for (var h = 0u; h < HANDS; h++) {
        for (var j = 0u; j < P.n_dof; j++) {
            x[h * 3u + j] = 0.0;
        }
    }
    for (var c = 0u; c < LINE_STEPS; c++) {
        if (skip) {
            continue;
        }
        for (var j = 0u; j < MAX_DOF; j++) {
            y[j] = f32(c);
        }
    }
    for (var c = 0u; c < 2u; c++) {
        part[c] += sp.c.w * f32(c);
    }
    for (var k = 0u; k < range.y; k++) {
        z[k] = 1.0;
    }
}
";
        let written = loops_written_out(source, 2, 2, 2);
        // The joints' loop: `j` alone is numbered, not in `jac`, `sj`, `obj` or the member `.c`.
        assert!(
            written.contains("jac[0u] = cross(sj.c, obj) * 2.0;"),
            "{written}"
        );
        assert!(
            written.contains("jac[1u] = cross(sj.c, obj) * 2.0;"),
            "{written}"
        );
        // A loop in a loop, both written out.
        for (h, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let line = format!("x[{h}u * 3u + {j}u] = 0.0;");
            assert!(written.contains(&line), "{line} is missing from {written}");
        }
        // A loop that continues stays, and the loop inside it is written out with its variable.
        assert!(
            written.contains("for (var c = 0u; c < LINE_STEPS; c++) {"),
            "{written}"
        );
        assert!(written.contains("y[0u] = f32(c);") && written.contains("y[1u] = f32(c);"));
        // A variable named as a member is: the member keeps its name.
        assert!(
            written.contains("part[1u] += sp.c.w * f32(1u);"),
            "{written}"
        );
        // A count only known at run time stays a loop.
        assert!(
            written.contains("for (var k = 0u; k < range.y; k++) {"),
            "{written}"
        );
        let loops = |text: &str| text.matches("for (").count();
        assert_eq!((loops(source), loops(&written)), (7, 2), "{written}");
        // The kernels have such loops, and none over the joints is left in what is built.
        let kernels = include_str!("kernels.wgsl");
        let over_joints = "for (var j = 0u; j < n; j++) {";
        assert!(kernels.matches(over_joints).count() > 10);
        let built = loops_written_out(kernels, 7, 1, 7);
        assert!(!built.contains(over_joints) && !built.contains("j < MAX_DOF; j++"));
        // `n` is the joints wherever the kernels name it: loops to `n` are written out as such.
        let named = kernels.matches("let n = ").count();
        let joints = ["let n = MAX_DOF;", "let n = P.n_dof;"].map(|n| kernels.matches(n).count());
        assert_eq!(named, joints[0] + joints[1]);
        assert!(named > 5);
        // Braces still pair up.
        let braces = |text: &str, brace: char| text.matches(brace).count();
        assert_eq!(braces(&built, '{'), braces(&built, '}'));
    }

    /// The kernels are built without naga's loop counters, which is sound only while none of their
    /// loops can run forever. Each must be a `for` whose body assigns neither its counter nor a
    /// name in its bound, of one of three kinds: a step of one up to a bound, which ends within
    /// 2^32 rounds whatever the bound (or up to and including an enclosing loop's counter, itself
    /// below its own bound); a halving down to zero; or a stride of `LANES` or `WORKGROUP` up to
    /// one of the bounds listed here, each a count `build_kernels`' `SAFETY` comment says stays
    /// far below where the counter would wrap.
    #[test]
    fn kernel_loops_are_counted() {
        let one = ur5e();
        let two = two_ur5es();
        let two_held = two
            .attach(&crate::AttachedObject {
                name: "ball".into(),
                link: "left_tool0".into(),
                shapes: vec![crate::Obstacle::sphere(Vec3::ZERO, 0.02)],
                touch_links: vec![],
                spheres: crate::SphereOptions::default(),
                inertial: None,
            })
            .expect("the ball attaches");
        let dense = Robot::load(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ur5e/ur_description/urdf/ur5e.urdf"
            ),
            &crate::RobotOptions {
                spheres: crate::SphereOptions {
                    budget: Some(512),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .expect("dense UR5e loads");
        let primal = Robot::load(
            crate::fixtures::PANDA,
            &crate::RobotOptions {
                ee_links: vec!["panda_hand".into(), "panda_link4".into()],
                ..crate::fixtures::panda_options()
            },
        )
        .expect("two-hand Panda loads");
        let with_wg = format!(
            "{}\n{}",
            include_str!("kernels.wgsl"),
            include_str!("lanes_workgroup.wgsl")
        );
        let with_sg = format!(
            "{}\n{}",
            include_str!("kernels.wgsl"),
            include_str!("lanes_subgroup.wgsl")
        );
        let sources = [
            robot_wgsl(&one),
            robot_wgsl_inner(&one, /* wg_frames */ false, /* guarded */ true),
            robot_wgsl(&primal),
            robot_wgsl(&two),
            robot_wgsl_inner(&two, /* wg_frames */ false, /* guarded */ true),
            robot_wgsl_with(&two, /* wg_frames */ true),
            robot_wgsl(&two_held),
            robot_wgsl(&dense),
            include_str!("kernels.wgsl").to_owned(),
            include_str!("lanes_workgroup.wgsl").to_owned(),
            include_str!("lanes_subgroup.wgsl").to_owned(),
            specialize_kernels(
                &with_wg, /* frames_in_aux */ false, /* use_move_mask */ false,
                /* primal_stack */ false,
            )
            .into_owned(),
            specialize_kernels(
                &with_wg, /* frames_in_aux */ false, /* use_move_mask */ false,
                /* primal_stack */ true,
            )
            .into_owned(),
            specialize_kernels(
                &with_wg, /* frames_in_aux */ true, /* use_move_mask */ true,
                /* primal_stack */ false,
            )
            .into_owned(),
            specialize_kernels(
                &with_wg, /* frames_in_aux */ true, /* use_move_mask */ true,
                /* primal_stack */ true,
            )
            .into_owned(),
            specialize_kernels(
                &with_sg, /* frames_in_aux */ false, /* use_move_mask */ false,
                /* primal_stack */ false,
            )
            .into_owned(),
            specialize_kernels(
                &with_sg, /* frames_in_aux */ false, /* use_move_mask */ false,
                /* primal_stack */ true,
            )
            .into_owned(),
            specialize_kernels(
                &with_sg, /* frames_in_aux */ true, /* use_move_mask */ true,
                /* primal_stack */ false,
            )
            .into_owned(),
            specialize_kernels(
                &with_sg, /* frames_in_aux */ true, /* use_move_mask */ true,
                /* primal_stack */ true,
            )
            .into_owned(),
            include_str!("grid.wgsl").to_owned(),
        ];
        // A strided loop's bound, and what the function it is in may set each name in it to. An
        // index in brackets is written `#`.
        type Names = [(&'static str, &'static [&'static str])];
        let joints: &[&str] = &["MAX_DOF", "P.n_dof"];
        let points: &Names = &[("tn", &["P.points"]), ("n", joints)];
        let strided: [(&str, &Names); 9] = [
            ("per_item", &[("per_item", &["path_samples()"])]),
            ("tn * n", points),
            ("(tn - 3u) * n", points),
            ("(P.points - 3u) * MAX_DOF", &[]),
            ("end", &[("end", &["(P.points - 3u) * MAX_DOF"])]),
            (
                "first + links[#].n_spheres",
                &[("first", &["links[#].first_sphere"])],
            ),
            ("span.x + span.y", &[("span", &["pairs[#]"])]),
            (
                "a_end",
                &[("a_end", &["min(a_start + a_step, first_a + na)"])],
            ),
            (
                "b_end",
                &[("b_end", &["min(b_start + b_step, first_b + nb)"])],
            ),
        ];
        let is_name = |c: char| c.is_alphanumeric() || c == '_';
        // Whether `line` assigns `name`, or takes a pointer to it.
        let assigns = |line: &str, name: &str| {
            line.match_indices(name).any(|(at, _)| {
                let before = line[..at].chars().next_back();
                let after = line[at + name.len()..].trim_start();
                let whole =
                    before.is_none_or(|c| !is_name(c) && c != '.') && !after.starts_with(is_name);
                let pointer = before == Some('&') && !line[..at].ends_with("&&");
                let compares = ["==", "<", ">", "!="];
                let sets = [
                    "=", "+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "++", "--",
                ];
                whole
                    && (pointer
                        || !compares.iter().any(|c| after.starts_with(c))
                            && sets.iter().any(|s| after.starts_with(s))
                        || after.starts_with(">>=")
                        || after.starts_with("<<="))
            })
        };
        // An index in brackets as `#`.
        let indexed = |text: &str| {
            let mut out = String::new();
            let mut depth = 0;
            for c in text.chars() {
                match c {
                    '[' => {
                        depth += 1;
                        if depth == 1 {
                            out.push_str("[#");
                        }
                    }
                    ']' => {
                        depth -= 1;
                        if depth == 0 {
                            out.push(']');
                        }
                    }
                    _ if depth == 0 => out.push(c),
                    _ => {}
                }
            }
            out
        };
        let mut loops = [0; 3];
        for source in &sources {
            // The loops a line is inside: the names their bodies must leave alone, and the depth
            // of braces each was opened at.
            let mut open: Vec<(Vec<String>, i32)> = vec![];
            let mut depth = 0;
            // What the function a line is in has set each name to, with `let`.
            let mut set: HashMap<String, Vec<String>> = HashMap::new();
            for line in source.lines() {
                let line = line.split("//").next().unwrap_or("").trim();
                let words: Vec<&str> = line.split(|c: char| !is_name(c)).collect();
                assert!(
                    !words.contains(&"while") && !words.contains(&"loop"),
                    "a loop that is not a counted `for`: {line}"
                );
                if line.starts_with("fn ") {
                    set.clear();
                }
                if let Some((name, value)) = line
                    .strip_prefix("let ")
                    .and_then(|rest| rest.strip_suffix(';'))
                    .and_then(|rest| rest.split_once(" = "))
                {
                    set.entry(name.to_owned()).or_default().push(indexed(value));
                }
                let header = line
                    .strip_prefix("for (")
                    .and_then(|rest| rest.split_once(") {"));
                if let Some((header, _)) = header {
                    let parts: Vec<&str> = header.split(';').map(str::trim).collect();
                    assert_eq!(parts.len(), 3, "a `for` not of three parts: {line}");
                    let counter = parts[0]
                        .strip_prefix("var ")
                        .and_then(|rest| rest.split_once(" = "))
                        .map(|(name, _)| name)
                        .unwrap_or_else(|| panic!("a `for` without a counter of its own: {line}"));
                    let step = parts[2].strip_prefix(counter).map(str::trim);
                    let bound = |than: &str| {
                        parts[1]
                            .strip_prefix(counter)
                            .and_then(|rest| rest.trim_start().strip_prefix(than))
                            .filter(|rest| !rest.starts_with('='))
                            .map(str::trim)
                    };
                    let encloses = |name: &str| open.iter().any(|(names, _)| names[0] == name);
                    let mut names = vec![counter.to_owned()];
                    match step {
                        Some("++") => {
                            let upto = parts[1]
                                .strip_prefix(counter)
                                .and_then(|rest| rest.trim_start().strip_prefix("<="))
                                .map(str::trim);
                            match (bound("<"), upto) {
                                (Some(bound), _) => {
                                    let named = bound
                                        .split(|c: char| !is_name(c) && c != '.')
                                        .filter(|w| w.starts_with(|c: char| c.is_alphabetic()))
                                        .filter(|w| !w.contains('.'))
                                        .map(str::to_owned);
                                    names.extend(named);
                                }
                                (None, Some(outer)) => assert!(
                                    encloses(outer),
                                    "a `for` up to and including what is no enclosing counter: \
                                     {line}"
                                ),
                                (None, None) => panic!("a `for` by one without a bound: {line}"),
                            }
                            loops[0] += 1;
                        }
                        Some(">>= 1u") => {
                            assert_eq!(
                                bound(">"),
                                Some("0u"),
                                "a halving not down to zero: {line}"
                            );
                            loops[1] += 1;
                        }
                        Some("+= LANES" | "+= WORKGROUP") => {
                            let bound = bound("<").unwrap_or_else(|| {
                                panic!("a strided `for` without a bound: {line}")
                            });
                            let known = strided
                                .iter()
                                .find(|(known, _)| *known == indexed(bound))
                                .unwrap_or_else(|| panic!("a strided `for` to {bound}: {line}"));
                            for &(name, values) in known.1 {
                                let given = set.get(name).map_or(&[][..], Vec::as_slice);
                                assert!(
                                    !given.is_empty()
                                        && given.iter().all(|v| values.contains(&v.as_str())),
                                    "a strided `for` to {bound}, where {name} is {given:?}: {line}"
                                );
                                names.push(name.to_owned());
                            }
                            loops[2] += 1;
                        }
                        _ => panic!("a `for` without a known step: {line}"),
                    }
                    assert!(
                        !encloses(counter),
                        "a counter named as one around it: {line}"
                    );
                    open.push((names, depth));
                } else {
                    assert!(!words.contains(&"for"), "a `for` not on one line: {line}");
                    for (names, _) in &open {
                        let assigned = names.iter().find(|name| assigns(line, name));
                        assert!(
                            assigned.is_none(),
                            "a loop's body assigns {assigned:?}, its counter or its bound: {line}"
                        );
                    }
                }
                depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
                open.retain(|&(_, opened)| depth > opened);
            }
            assert!(open.is_empty() && depth == 0, "braces that do not pair up");
        }
        let [by_one, halving, by_stride] = loops;
        assert!(
            by_one > 50 && halving >= 4 && by_stride >= 14,
            "{by_one} loops by one, {halving} halving and {by_stride} strided: the scan misses them"
        );
    }

    /// A robot relocked (`Robot::relock`) differs only in the link origins the kernels read from
    /// buffers, so a device for it reuses the kernels built.
    #[test]
    fn a_relocked_robot_shares_the_kernels_built() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        let free = Robot::load(path, &crate::RobotOptions::default()).expect("the UR5e loads");
        let o = crate::RobotOptions {
            lock_joints: HashMap::from([("shoulder_pan_joint".into(), 0.0)]),
            collision_model: Some(free.collision_model().clone()),
            ..Default::default()
        };
        let robot = Robot::load(path, &o).expect("the UR5e loads");
        let gpu = match hardware_or_llvmpipe(&robot) {
            Ok(gpu) => gpu,
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                eprintln!("skipping GPU: {e}");
                return;
            }
            Err(e) => panic!("no GPU: {e}"),
        };
        let relocked = robot
            .relock(&HashMap::from([("shoulder_pan_joint".into(), 1.2)]))
            .expect("the joint was locked");
        let shared = kernels_for(
            &gpu.device,
            &gpu.info,
            &gpu.built,
            &relocked,
            gpu.kernels.subgroups,
        )
        .expect("the kernels build");
        assert!(Arc::ptr_eq(&shared, &gpu.kernels));
    }

    /// A device on `gpu` compiled with `lanes_workgroup.wgsl` and `staged` joints per round.
    fn workgroup_device(gpu: &GpuBackend, robot: &Robot, staged: usize) -> crate::Device {
        let built = Arc::default();
        let kernels = kernels_staged(
            &gpu.device,
            &gpu.info,
            &built,
            robot,
            staged,
            /* subgroups */ false,
        )
        .expect("workgroup kernels build");
        assert!(
            !kernels.subgroups,
            "workgroup kernels must not use subgroups"
        );
        crate::Device::new(Box::new(GpuBackend {
            robot: robot.clone(),
            kernels,
            built,
            buffers: RobotBuffers::new(&gpu.device, robot).expect("buffers build"),
            lanes: Arc::new(Lanes::new(robot)),
            ..gpu.clone()
        }))
    }

    /// `can_use_subgroups` only admits Metal (with `COMPUTE_PIPELINE_SUBGROUP_SIZE`) and Vulkan
    /// adapters whose subgroup widths are powers of two in `SHARED_LANES..=WORKGROUP`, refusing
    /// DX12, GL, WebGPU, narrow widths and non-powers-of-two.
    #[test]
    fn subgroup_eligibility_checks_backend_and_widths() {
        use wgpu::{Backend, DeviceType, Features};

        let info_of = |backend: Backend, min: u32, max: u32| wgpu::AdapterInfo {
            subgroup_min_size: min,
            subgroup_max_size: max,
            ..wgpu::AdapterInfo::new(DeviceType::DiscreteGpu, backend)
        };
        let sg = Features::SUBGROUP;
        let metal_sg = Features::SUBGROUP | Features::COMPUTE_PIPELINE_SUBGROUP_SIZE;

        assert!(
            !can_use_subgroups(Features::empty(), &info_of(Backend::Vulkan, 32, 32)),
            "adapter without Features::SUBGROUP must be refused"
        );
        assert!(
            can_use_subgroups(sg, &info_of(Backend::Vulkan, 32, 32)),
            "Vulkan Wave32 must be accepted"
        );
        assert!(
            can_use_subgroups(sg, &info_of(Backend::Vulkan, 8, 64)),
            "Vulkan 8..=64 must be accepted"
        );
        assert!(
            !can_use_subgroups(sg, &info_of(Backend::Vulkan, 4, 64)),
            "Vulkan subgroup_min_size < SHARED_LANES must be refused"
        );
        assert!(
            !can_use_subgroups(sg, &info_of(Backend::Vulkan, 32, 128)),
            "Vulkan subgroup_max_size > WORKGROUP must be refused"
        );
        assert!(
            !can_use_subgroups(sg, &info_of(Backend::Vulkan, 24, 32)),
            "non-power-of-two subgroup size must be refused"
        );
        assert!(
            !can_use_subgroups(sg, &info_of(Backend::Vulkan, 64, 32)),
            "inverted Vulkan min/max range must be refused"
        );
        assert!(
            !can_use_subgroups(sg, &info_of(Backend::Metal, 4, 64)),
            "Metal without COMPUTE_PIPELINE_SUBGROUP_SIZE must be refused"
        );
        assert!(
            can_use_subgroups(metal_sg, &info_of(Backend::Metal, 4, 64)),
            "Metal with COMPUTE_PIPELINE_SUBGROUP_SIZE and max 64 must be accepted"
        );
        assert!(
            !can_use_subgroups(metal_sg, &info_of(Backend::Metal, 4, 128)),
            "Metal with max > WORKGROUP must be refused"
        );
        for backend in [
            Backend::Dx12,
            Backend::Gl,
            Backend::BrowserWebGpu,
            Backend::Noop,
        ] {
            assert!(
                !can_use_subgroups(metal_sg, &info_of(backend, 32, 32)),
                "{backend:?} must be refused for subgroup lanes"
            );
        }
    }

    /// `lanes_subgroup.wgsl` and `lanes_workgroup.wgsl` agree on every multi-lane and
    /// workgroup-reduction kernel (`evaluate`, `clearance`, `solve_ik` across both `ik_select`
    /// paths, `traj_costs`, `traj_samples`, `traj_search`, `lbfgs_direction`), on register-frame
    /// (Panda) and stored-frame (two UR5es) robots.
    #[test]
    fn subgroup_lanes_match_workgroup_lanes() {
        let panda = crate::fixtures::panda();
        let two = two_ur5es();
        let gpu = match hardware_or_llvmpipe(&panda) {
            Ok(gpu) => gpu,
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                eprintln!("skipping GPU: {e}");
                return;
            }
            Err(e) => panic!("no GPU: {e}"),
        };
        if !gpu.kernels.subgroups {
            eprintln!(
                "skipping subgroup parity: {} does not use subgroups",
                gpu.info.name
            );
            return;
        }
        let room = gpu.device.limits().max_compute_workgroup_storage_size;
        let world = World::new(vec![Obstacle::cuboid(
            Vec3::new(0.45, 0.1, 0.25),
            Vec3::splat(0.15),
        )]);
        let weights = crate::CollisionWeights {
            world: 1.0,
            self_collision: 1.0,
            margin: 0.05,
            self_margin: 0.02,
        };
        let mut rng = crate::rng::Rng::new(19);
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let sg_panda = crate::Device::new(Box::new(gpu.clone()));
        let sg_two = sg_panda.with_robot(&two).expect("two_ur5es");
        for (name, robot, sg_dev) in [("panda", &panda, &sg_panda), ("two_ur5es", &two, &sg_two)] {
            let wg_dev = workgroup_device(&gpu, robot, staged_joints(robot.dof(), room));
            let n = robot.dof();
            let q: Vec<f32> = (0..128)
                .flat_map(|_| {
                    let joints = robot.lower().iter().zip(robot.upper());
                    joints
                        .map(|(&lo, &hi)| rng.range(lo, hi))
                        .collect::<Vec<_>>()
                })
                .collect();
            let iw = vec![WorldId(0); 128];
            let (w_sg, w_wg) = (
                sg_dev.upload(std::slice::from_ref(&world)).expect("upload"),
                wg_dev.upload(std::slice::from_ref(&world)).expect("upload"),
            );
            let e_sg = sg_dev.evaluate(&w_sg, &iw, &q, &weights).expect("eval sg");
            let e_wg = wg_dev.evaluate(&w_wg, &iw, &q, &weights).expect("eval wg");
            assert!(
                e_sg.cost.iter().any(|&c| c > 0.0),
                "{name}: need collisions"
            );
            assert_eq!(e_sg.world_clearance, e_wg.world_clearance, "{name}: world");
            assert_eq!(e_sg.self_clearance, e_wg.self_clearance, "{name}: self");
            assert!(max_diff(&e_sg.cost, &e_wg.cost) < 1e-4, "{name}: cost");
            assert!(
                max_diff(&e_sg.gradient, &e_wg.gradient) < 1e-4,
                "{name}: grad"
            );
            assert_eq!(
                sg_dev.clearance(&w_sg, &iw, &q, &[]).expect("clr sg"),
                wg_dev.clearance(&w_wg, &iw, &q, &[]).expect("clr wg"),
                "{name}: clearance"
            );
            let problems: Vec<crate::IkProblem> = (0..128)
                .filter(|&i| e_sg.collision_free(i))
                .take(8)
                .map(|i| {
                    let at = &q[i * n..(i + 1) * n];
                    crate::IkProblem {
                        targets: (0..robot.hands())
                            .map(|h| Some(robot.ee_pose(at, Hand(h))))
                            .collect(),
                        ..crate::IkProblem::new(robot.ee_pose(at, Hand(0)))
                    }
                })
                .collect();
            // Cover all three `ik_select` shapes: partial workgroup (`seeds < WORKGROUP`,
            // `kept = 1` against CPU so any ranking/tie-break bug fails), full shared-memory
            // workgroup (`seeds == WORKGROUP`), and per-seed fallback (`seeds > WORKGROUP`).
            let cpu_dev = crate::Device::cpu(robot).expect("cpu");
            let w_cpu = cpu_dev
                .upload(std::slice::from_ref(&world))
                .expect("upload cpu");
            for (seeds, kept) in [(16usize, 1usize), (64, 4), (96, 4)] {
                let io = crate::IkOptions {
                    seeds,
                    kept,
                    ..crate::IkOptions::default()
                };
                let ik_sg = crate::solve_ik(sg_dev, &w_sg, &problems, &io).expect("ik sg");
                let ik_wg = crate::solve_ik(&wg_dev, &w_wg, &problems, &io).expect("ik wg");
                assert!(
                    ik_sg.success.iter().any(|&s| s),
                    "{name} (seeds={seeds}): need solved IK"
                );
                assert_eq!(
                    ik_sg.success, ik_wg.success,
                    "{name} (seeds={seeds}): IK success"
                );
                assert!(
                    max_diff(&ik_sg.q, &ik_wg.q) < 1e-4,
                    "{name} (seeds={seeds}): IK q"
                );
                if seeds == 16 && name == "panda" {
                    let ik_cpu = crate::solve_ik(&cpu_dev, &w_cpu, &problems, &io).expect("ik cpu");
                    let cpu_ok = ik_cpu.success.iter().filter(|&&s| s).count();
                    let gpu_ok = ik_sg.success.iter().filter(|&&s| s).count();
                    assert!(
                        gpu_ok + 1 >= cpu_ok && cpu_ok >= 4,
                        "{name} (seeds=16, kept=1): shared-memory ik_select solved {gpu_ok} vs cpu {cpu_ok}"
                    );
                }
            }
        }
        // Trajectory optimization (4 paths x 63 samples -> SHARED_LANES) with a ball blocking each
        // straight line, calling `trajopt` directly for 4 L-BFGS iterations to cover `traj_costs`,
        // `traj_samples`, `traj_search` and `lbfgs_direction` (including `workgroup_sum` and
        // `workgroup_max`) on both register-frame (Panda) and stored-frame (two UR5es) robots.
        for (name, robot, sg_dev) in [("panda", &panda, &sg_panda), ("two_ur5es", &two, &sg_two)] {
            let wg_dev = workgroup_device(&gpu, robot, staged_joints(robot.dof(), room));
            let n = robot.dof();
            let start = robot.default_q();
            let settings = crate::trajopt::PlanSettings {
                iterations: 4,
                ..crate::trajopt::PlanSettings::default()
            };
            let points = settings.control_points;
            let mut plan_worlds = Vec::new();
            let mut positions = Vec::new();
            let mut attempts = 0usize;
            while plan_worlds.len() < 4 && attempts < 128 {
                attempts += 1;
                let joints = robot.lower().iter().zip(robot.upper());
                let goal: Vec<f32> = joints.map(|(&lo, &hi)| rng.range(lo, hi)).collect();
                let mid: Vec<f32> = start
                    .iter()
                    .zip(&goal)
                    .map(|(a, b)| 0.5 * (a + b))
                    .collect();
                let ball = Obstacle::sphere(robot.ee_pose(&mid, Hand(0)).position, 0.08);
                let scene = World::new(vec![ball]);
                let uploaded = sg_dev.upload(std::slice::from_ref(&scene)).expect("upload");
                let clr = sg_dev
                    .clearance(
                        &uploaded,
                        &[WorldId(0); 3],
                        &[start, goal.as_slice(), mid.as_slice()].concat(),
                        &[],
                    )
                    .expect("clearance");
                let free = |c: crate::Clearance| c.world > 0.0 && c.self_collision > 0.0;
                if free(clr[0]) && free(clr[1]) && clr[2].world < -0.01 {
                    plan_worlds.push(scene);
                    // Clamped cubic B-spline: 3 start points, linear interior, 3 goal points.
                    let interior = points - 6;
                    for p in 0..points {
                        let t = if p < 3 {
                            0.0
                        } else if p >= points - 3 {
                            1.0
                        } else {
                            (p - 2) as f32 / (interior + 1) as f32
                        };
                        for j in 0..n {
                            positions.push(start[j] + t * (goal[j] - start[j]));
                        }
                    }
                }
            }
            assert_eq!(
                plan_worlds.len(),
                4,
                "{name}: found {}/4 straight-line-blocked trajopt problems",
                plan_worlds.len()
            );
            let world_ids: Vec<WorldId> = (0..plan_worlds.len()).map(WorldId).collect();
            let regions = vec![None; plan_worlds.len()];
            let (w_sg, w_wg) = (
                sg_dev.upload(&plan_worlds).expect("upload sg"),
                wg_dev.upload(&plan_worlds).expect("upload wg"),
            );
            let initial = positions.clone();
            let mut paths_sg = crate::types::JointPaths {
                dof: n,
                points,
                positions: positions.clone(),
            };
            let mut paths_wg = crate::types::JointPaths {
                dof: n,
                points,
                positions,
            };
            sg_dev
                .trajopt(&w_sg, &world_ids, &regions, &mut paths_sg, &settings, None)
                .expect("trajopt sg");
            wg_dev
                .trajopt(&w_wg, &world_ids, &regions, &mut paths_wg, &settings, None)
                .expect("trajopt wg");
            let moved = max_diff(&paths_sg.positions, &initial);
            assert!(
                moved > 1e-2,
                "{name}: trajopt barely moved the paths ({moved:.2e}); traj_* kernels not exercised"
            );
            let diff = max_diff(&paths_sg.positions, &paths_wg.positions);
            assert!(
                diff < 1e-4,
                "{name}: subgroup vs workgroup trajopt control points differ by {diff:.2e}"
            );
        }
    }

    /// No adapter the suite runs on is small enough to need rounds for a robot it holds, so they
    /// are forced here: four joints a round for the UR5e's six.
    #[test]
    fn joints_passed_in_rounds_give_what_one_round_gives() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        let robot = Robot::load(path, &crate::RobotOptions::default()).expect("the UR5e loads");
        let gpu = match hardware_or_llvmpipe(&robot) {
            Ok(gpu) => gpu,
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                eprintln!("skipping GPU: {e}");
                return;
            }
            Err(e) => panic!("no GPU: {e}"),
        };
        let in_one = workgroup_device(&gpu, &robot, robot.dof());
        let in_rounds = workgroup_device(&gpu, &robot, 4);
        let world = World::new(vec![Obstacle::cuboid(
            Vec3::new(0.4, 0.0, 0.3),
            Vec3::splat(0.15),
        )]);
        let mut rng = crate::rng::Rng::new(5);
        let mut random = || -> Vec<f32> {
            let joints = robot.lower().iter().zip(robot.upper());
            joints.map(|(&lo, &hi)| rng.range(lo, hi)).collect()
        };
        // Few enough configurations that each takes eight lanes (`lanes_for`).
        let q: Vec<f32> = (0..64).flat_map(|_| random()).collect();
        let problems: Vec<crate::IkProblem> = (0..8)
            .map(|_| crate::IkProblem::new(robot.ee_pose(&random(), Hand(0))))
            .collect();
        let run = |device: &crate::Device| {
            let worlds = device
                .upload(std::slice::from_ref(&world))
                .expect("it uploads");
            let weights = crate::CollisionWeights {
                world: 1.0,
                self_collision: 1.0,
                margin: 0.05,
                self_margin: 0.02,
            };
            let gradient = device
                .evaluate(&worlds, &[WorldId(0); 64], &q, &weights)
                .expect("it evaluates")
                .gradient;
            let ik = crate::solve_ik(device, &worlds, &problems, &crate::IkOptions::default())
                .expect("it solves")
                .q;
            (gradient, ik)
        };
        let (gradient, ik) = run(&in_one);
        assert!(
            gradient.chunks(6).any(|g| g[4] != 0.0),
            "the fifth joint, which the second round carries, has a gradient to carry"
        );
        assert_eq!(run(&in_rounds), (gradient, ik));
    }

    /// The adapter `Device::gpu` chooses, or Mesa's llvmpipe by name where it left that out as a
    /// software renderer, as on CI. Any other error stays.
    fn hardware_or_llvmpipe(robot: &Robot) -> Result<GpuBackend> {
        GpuBackend::new(robot, None).or_else(|e| {
            match e.to_string().contains("software renderer") {
                true => GpuBackend::new(robot, Some("llvmpipe")),
                false => Err(e),
            }
        })
    }

    /// When screening is on and a single problem's seeds do not fit one storage-buffer binding,
    /// `GpuBackend::ik` screens across chunks on the host and finishes only the kept seeds,
    /// matching an unconstrained GPU device without exceeding `max_storage_buffer_binding_size`.
    #[test]
    fn ik_screening_handles_seeds_above_binding_limit() {
        let robot = two_ur5es();
        let mut all = adapters();
        let described: Vec<_> = all.iter().map(|a| (a.get_info(), a.limits())).collect();
        let picked = choose(&described, None).or_else(|e| {
            if e.to_string().contains("software renderer") {
                choose(&described, Some("llvmpipe"))
            } else {
                Err(e)
            }
        });
        let adapter = match picked {
            Ok(i) => all.swap_remove(i),
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                eprintln!("skipping GPU: {e}");
                return;
            }
            Err(e) => panic!("no GPU: {e}"),
        };
        let info = adapter.get_info();
        let mut limits = adapter.limits();
        limits.max_storage_buffer_binding_size =
            limits.max_storage_buffer_binding_size.min(262_144);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("batchplan-tight-binding"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor { label: None },
        }))
        .expect("tight-limit GPU device");
        let built = Arc::default();
        let kernels = kernels_for(&device, &info, &built, &robot, /* subgroups */ false)
            .expect("kernels build");
        let buffers = RobotBuffers::new(&device, &robot).expect("buffers build");
        let lanes = Arc::new(Lanes::new(&robot));
        let pool = Arc::new(ThreadPoolBuilder::new().build().expect("pool builds"));
        let tight = GpuBackend {
            robot: robot.clone(),
            info,
            device,
            queue,
            kernels,
            built,
            buffers,
            grids: Arc::default(),
            grid_buffers: Arc::default(),
            spare: Arc::default(),
            lanes,
            pool,
        };
        let n = robot.dof();
        let seeds = 512usize;
        let per_frame = tight.frame_floats_per_cfg();
        let pad = WORKGROUP as usize * per_frame;
        let fits = (tight.max_aux_floats().saturating_sub(pad) / (n + per_frame)).max(1);
        assert!(
            fits < seeds,
            "tight binding must hold fewer than one problem's seeds: fits={fits}, seeds={seeds}"
        );

        let full = hardware_or_llvmpipe(&robot).expect("full GPU device");
        let tight_dev = crate::Device::new(Box::new(tight));
        let full_dev = crate::Device::new(Box::new(full));
        let world = World::new(vec![Obstacle::cuboid(
            Vec3::new(0.6, 0.0, 0.2),
            Vec3::splat(0.1),
        )]);
        let w_tight = tight_dev
            .upload(std::slice::from_ref(&world))
            .expect("upload tight");
        let w_full = full_dev
            .upload(std::slice::from_ref(&world))
            .expect("upload full");
        let q0 = vec![0.3f32; n];
        let mut q1 = vec![-0.25f32; n];
        q1[1] = -0.6;
        q1[2] = 0.5;
        let problems = [
            crate::IkProblem::new(robot.ee_pose(&q0, Hand(0))),
            crate::IkProblem::new(robot.ee_pose(&q1, Hand(0))),
        ];
        let o = crate::IkOptions {
            seeds,
            ..crate::IkOptions::default()
        };
        assert!(o.settings().screens());
        let expected =
            crate::solve_ik(&full_dev, &w_full, &problems, &o).expect("full GPU solve_ik");
        let got = crate::solve_ik(&tight_dev, &w_tight, &problems, &o).expect("tight GPU solve_ik");
        for p in 0..problems.len() {
            let a = expected
                .at(p)
                .unwrap_or_else(|| panic!("full GPU solved problem {p}"))
                .best();
            let b = got
                .at(p)
                .unwrap_or_else(|| panic!("tight GPU solved problem {p}"))
                .best();
            let max_dq = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_dq < 1e-4,
                "problem {p}: tight vs full best q diff {max_dq:.2e}"
            );
        }
        let max_all_dq = expected
            .q
            .iter()
            .zip(&got.q)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_all_dq < 1e-4,
            "tight vs full all-seed q diff {max_all_dq:.2e}"
        );
        assert_eq!(expected.success, got.success);

        // With a tool, both passes read each seed's error at the tool, as one pass does.
        let tip = crate::Pose::new(Vec3::new(0.0, 0.0, 0.1), Quat::from_rotation_x(0.5));
        let tooled: Vec<crate::IkProblem> = (problems.iter())
            .map(|p| crate::IkProblem {
                targets: vec![p.targets[0].map(|t| t.mul_pose(tip))],
                tool_offsets: vec![Some(tip)],
                ..p.clone()
            })
            .collect();
        let expected = crate::solve_ik(&full_dev, &w_full, &tooled, &o).expect("full, with a tool");
        let got = crate::solve_ik(&tight_dev, &w_tight, &tooled, &o).expect("tight, with a tool");
        let k = (0..got.q.len() / n).max_by(|&a, &b| {
            let (ea, eb) = (got.position_error[a], got.position_error[b]);
            ea.total_cmp(&eb)
        });
        let k = k.expect("the problems have seeds");
        let hand = robot.ee_pose(&got.q[k * n..(k + 1) * n], Hand(0));
        let target = tooled[k / seeds].targets[0].expect("hand 0 has a target");
        let at_tool = hand.mul_pose(tip).position.distance(target.position);
        let at_frame = hand
            .position
            .distance(target.mul_pose(tip.inverse()).position);
        assert!(
            (got.position_error[k] - at_tool).abs() < 1e-4 && (at_frame - at_tool).abs() > 1e-2,
            "seed {k}: reads {} m, its tool {at_tool} m off, its IK frame {at_frame} m",
            got.position_error[k]
        );
        let apart = (expected.position_error.iter().zip(&got.position_error))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            apart < 1e-3,
            "with a tool, tight vs full position error diff {apart:.2e}"
        );
        assert_eq!(expected.success, got.success);
    }

    /// An adapter as wgpu describes it, with limits that suffice or WebGPU's defaults.
    fn adapter(
        name: &str,
        backend: wgpu::Backend,
        device_type: wgpu::DeviceType,
        suffices: bool,
    ) -> (wgpu::AdapterInfo, wgpu::Limits) {
        let info = wgpu::AdapterInfo {
            name: name.into(),
            ..wgpu::AdapterInfo::new(device_type, backend)
        };
        let limits = wgpu::Limits {
            max_storage_buffers_per_shader_stage: if suffices { 16 } else { 8 },
            ..wgpu::Limits::defaults()
        };
        (info, limits)
    }

    /// Software renderers (DX12's WARP, which every Windows machine has, and Mesa's llvmpipe on
    /// Vulkan) are chosen only by name: a machine with nothing else gets an error that says so,
    /// and the CPU device. A real adapter goes before them, and discrete GPUs come first.
    #[test]
    fn software_renderers_are_chosen_only_by_name() {
        use wgpu::{Backend, DeviceType};

        let warp = adapter(
            "Microsoft Basic Render Driver",
            Backend::Dx12,
            DeviceType::Cpu,
            true,
        );
        let radeon = adapter("AMD Radeon", Backend::Dx12, DeviceType::IntegratedGpu, true);
        let geforce = adapter(
            "NVIDIA GeForce",
            Backend::Vulkan,
            DeviceType::DiscreteGpu,
            true,
        );
        let weak = adapter(
            "Old Intel",
            Backend::Vulkan,
            DeviceType::IntegratedGpu,
            false,
        );
        let llvmpipe = adapter("llvmpipe (LLVM 20)", Backend::Vulkan, DeviceType::Cpu, true);
        let message =
            |adapters: &[(wgpu::AdapterInfo, wgpu::Limits)], name: Option<&str>| match choose(
                adapters, name,
            ) {
                Err(Error::Gpu(message)) => message,
                other => panic!("an adapter was chosen, or another error: {other:?}"),
            };
        let alone = [warp.clone()];
        let said = message(&alone, None);
        assert!(
            said.contains("Basic Render Driver") && said.contains("only when named"),
            "{said}"
        );
        assert_eq!(choose(&alone, Some("basic render")).unwrap(), 0);
        let said = message(&[warp.clone(), weak.clone()], None);
        assert!(
            said.contains("only when named") && said.contains("Old Intel"),
            "{said}"
        );
        assert!(said.contains("storage buffers"), "{said}");
        assert_eq!(message(&[], None), "no Vulkan, Metal or DX12 adapter found");
        let said = message(&alone, Some("radeon"));
        assert_eq!(said, "no Vulkan, Metal or DX12 adapter named like 'radeon'");
        assert_eq!(choose(&[warp.clone(), radeon.clone()], None).unwrap(), 1);
        assert_eq!(choose(&[warp, radeon.clone(), geforce], None).unwrap(), 2);
        let said = message(&[weak.clone(), llvmpipe.clone()], None);
        assert!(
            said.contains("llvmpipe") && said.contains("only when named"),
            "{said}"
        );
        assert_eq!(
            choose(&[weak, llvmpipe.clone()], Some("llvmpipe")).unwrap(),
            1
        );
        assert_eq!(choose(&[llvmpipe, radeon], None).unwrap(), 1);
    }

    /// The workgroup memory a robot's kernels are held to is all the kernels declare: a
    /// declaration added to kernels.wgsl without its bytes here would pass the check and fail
    /// where the pipelines are built.
    #[test]
    fn workgroup_storage_counts_every_declaration() {
        let declared: Vec<&str> = include_str!("kernels.wgsl")
            .lines()
            .filter(|l| l.starts_with("var<workgroup>"))
            .collect();
        assert_eq!(
            declared,
            [
                "var<workgroup> partial: array<vec4<f32>, WORKGROUP>;",
                "var<workgroup> reduced: vec4<f32>;",
            ]
        );
        let wg_lanes: Vec<&str> = include_str!("lanes_workgroup.wgsl")
            .lines()
            .filter(|l| l.starts_with("var<workgroup>"))
            .collect();
        assert_eq!(
            wg_lanes,
            ["var<workgroup> grads: array<f32, WORKGROUP * STAGED>;"]
        );
        let two = two_ur5es();
        let generated = [robot_wgsl(&ur5e()), robot_wgsl(&two)];
        let elsewhere = [
            &generated[0],
            &generated[1],
            include_str!("lanes_subgroup.wgsl"),
            include_str!("grid.wgsl"),
        ];
        assert!(elsewhere.iter().all(|w| !w.contains("var<workgroup>")));
        // WebGPU's baseline of 16 KiB holds 60 joints a round: a robot of 61 takes two.
        let baseline = wgpu::Limits::defaults().max_compute_workgroup_storage_size;
        assert_eq!(
            (staged_joints(60, baseline), staged_joints(61, baseline)),
            (60, 60)
        );
        // Stored frames add one declaration, which `use_wg_frames` counts with `grads` (a float a
        // thread and joint) and `partial` (a vector a thread): the frames are kept there exactly
        // when all three fit in half the room.
        let stored = robot_wgsl_with(&two, /* wg_frames */ true);
        let declared: Vec<&str> = stored
            .lines()
            .filter(|l| l.starts_with("var<workgroup>"))
            .collect();
        let floats: Option<usize> = match declared[..] {
            [one] => one
                .strip_prefix("var<workgroup> wg_frames: array<f32, ")
                .and_then(|rest| rest.strip_suffix("u>;"))
                .and_then(|count| count.parse().ok()),
            _ => None,
        };
        let floats = floats.unwrap_or_else(|| panic!("declared: {declared:?}"));
        let staged = two.dof();
        let room = 2 * (floats * 4 + WORKGROUP as usize * (staged * 4 + 16)) as u32;
        assert!(use_wg_frames(&two, staged, room) && !use_wg_frames(&two, staged, room - 1));
    }

    /// `ik_lanes` extends `SHARED_LANES` past `lanes_for` to `64 * spheres` on one-arm subgroup
    /// devices (`25 * spheres` without subgroups), `25 * hands / 2 * spheres` on two-arm robots,
    /// and falls straight to `lanes_for` for three or more arms.
    #[test]
    fn ik_lanes_scales_with_arms_hands_and_subgroups() {
        let one = Robot::load(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ur5e/ur_description/urdf/ur5e.urdf"
            ),
            &crate::RobotOptions {
                spheres: crate::SphereOptions {
                    budget: Some(400),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .expect("dense UR5e loads");
        let s1 = one.spheres.len();
        assert!(s1 >= 300, "dense UR5e needs >= 300 spheres, got {s1}");
        assert_eq!(
            ik_lanes(48 * s1, &one, /* subgroups */ true),
            SHARED_LANES,
            "1-arm subgroup keeps SHARED_LANES at 48 cfg/sphere"
        );
        assert_eq!(
            ik_lanes(48 * s1, &one, /* subgroups */ false),
            1,
            "1-arm workgroup drops to 1 lane past 25 cfg/sphere"
        );
        assert_eq!(
            ik_lanes(65 * s1, &one, /* subgroups */ true),
            1,
            "1-arm subgroup drops to 1 lane past 64 cfg/sphere"
        );

        let ur = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/ur5e/ur_description/urdf/ur5e.urdf"
        );
        let one_model = one.collision_model().clone();
        let make_arms = |n: usize, hands: usize| {
            let parts: Vec<crate::Part> = (0..n)
                .map(|i| crate::Part {
                    path: ur.into(),
                    prefix: format!("a{i}_"),
                    base: crate::Pose::new(Vec3::new(0.0, i as f32, 0.0), Quat::IDENTITY),
                })
                .collect();
            let models: Vec<_> = parts
                .iter()
                .map(|p| (p.prefix.as_str(), &one_model))
                .collect();
            Robot::assemble(
                &parts,
                &crate::RobotOptions {
                    ee_links: parts
                        .iter()
                        .take(hands)
                        .map(|p| format!("{}tool0", p.prefix))
                        .collect(),
                    collision_model: Some(crate::CollisionModel::assemble(&models)),
                    ..Default::default()
                },
            )
            .expect("multi-arm UR5e assembles")
        };
        let two = make_arms(2, 2);
        let s2 = two.spheres.len();
        assert!(
            25 * s2 > LANE_TARGET / SHARED_LANES as usize,
            "two-arm cutoff must exceed lanes_for (spheres={s2})"
        );
        assert_eq!(
            ik_lanes(20 * s2, &two, /* subgroups */ true),
            SHARED_LANES,
            "2-arm 2-hand keeps SHARED_LANES at 20 cfg/sphere"
        );
        assert_eq!(
            ik_lanes(26 * s2, &two, /* subgroups */ true),
            1,
            "2-arm 2-hand drops to 1 lane past 25 cfg/sphere"
        );
        let two_one = make_arms(2, 1);
        let s21 = two_one.spheres.len();
        assert_eq!(
            ik_lanes(12 * s21, &two_one, /* subgroups */ true),
            SHARED_LANES,
            "2-arm 1-hand keeps SHARED_LANES up to 12 cfg/sphere"
        );
        assert_eq!(
            ik_lanes(13 * s21, &two_one, /* subgroups */ true),
            1,
            "2-arm 1-hand drops to 1 lane past 12 cfg/sphere"
        );
        let three = make_arms(3, 3);
        let over_lanes_for = LANE_TARGET / SHARED_LANES as usize + 64;
        assert_eq!(
            ik_lanes(
                LANE_TARGET / SHARED_LANES as usize,
                &three,
                /* subgroups */ true
            ),
            SHARED_LANES,
            "3-arm keeps SHARED_LANES within lanes_for"
        );
        assert_eq!(
            ik_lanes(over_lanes_for, &three, /* subgroups */ true),
            1,
            "3-arm drops to 1 lane immediately past lanes_for"
        );
    }

    #[test]
    fn traj_iters_per_submit_bounds_work_by_samples_and_spheres() {
        // Medium Panda batch (256 problems x 4 seeds x 63 samples, 61 spheres): coalesces up to
        // TRAJ_MOST_ITERS without a deadline and TRAJ_ITERS_PER_SUBMIT with one.
        let panda_med = 1024 * 63;
        assert_eq!(
            traj_iters_per_submit(panda_med, 61, /* has_deadline */ false),
            TRAJ_MOST_ITERS,
            "medium Panda batch should coalesce to TRAJ_MOST_ITERS"
        );
        assert_eq!(
            traj_iters_per_submit(panda_med, 61, /* has_deadline */ true),
            TRAJ_ITERS_PER_SUBMIT,
            "medium Panda batch with deadline should keep TRAJ_ITERS_PER_SUBMIT"
        );
        // Full TRAJ_CHUNK of high-sphere robots (399-sphere Panda, 1,020-sphere two_ur5e) scales
        // down to 1 round per submission so one submission cannot trip driver watchdogs.
        assert_eq!(
            traj_iters_per_submit(TRAJ_CHUNK * 63, 399, /* has_deadline */ false),
            1,
            "full 399-sphere chunk must submit 1 round at a time"
        );
        assert_eq!(
            traj_iters_per_submit(2048 * 63, 1020, /* has_deadline */ false),
            1,
            "large 1,020-sphere chunk must submit 1 round at a time"
        );
        assert_eq!(
            traj_iters_per_submit(2048 * 63, 1020, /* has_deadline */ true),
            1,
            "deadline path must also obey the work bound on huge high-sphere chunks"
        );
        // Edge cases: zero samples or zero spheres never divide by zero or return zero.
        assert_eq!(
            traj_iters_per_submit(0, 0, /* has_deadline */ false),
            TRAJ_MOST_ITERS,
            "zero-work edge case must clamp cleanly"
        );
    }

    #[test]
    fn spare_buffer_pool_enforces_byte_cap_and_evicts_stale_entries() {
        let robot = ur5e();
        let gpu = match hardware_or_llvmpipe(&robot) {
            Ok(gpu) => gpu,
            Err(e) if std::env::var("BATCHPLAN_REQUIRE_GPU").is_err() => {
                eprintln!("skipping GPU: {e}");
                return;
            }
            Err(e) => panic!("no GPU: {e}"),
        };
        let storage_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        // Return more than SPARE_TOTAL_BYTES of SPARE_BYTES-sized general buffers, plus a valid
        // frames buffer and an oversized frames buffer.
        let big: Vec<wgpu::Buffer> = (0..6)
            .map(|_| gpu.lend(storage_usage, SPARE_BYTES))
            .collect();
        gpu.give_back(big);
        let frames_ok = gpu.lend(FRAMES_USAGE, KEPT_FRAMES_BYTES);
        let frames_over = gpu.lend(FRAMES_USAGE, KEPT_FRAMES_BYTES + 4096);
        gpu.give_back([frames_ok, frames_over]);
        {
            let spare = gpu.spare.lock().expect("no panic holds spare");
            let general: u64 = spare
                .iter()
                .filter(|b| b.size() <= SPARE_BYTES)
                .map(|b| b.size())
                .sum();
            let frames: Vec<u64> = spare
                .iter()
                .filter(|b| b.size() > SPARE_BYTES)
                .map(|b| b.size())
                .collect();
            assert!(
                general <= SPARE_TOTAL_BYTES,
                "general spares held {general} bytes > SPARE_TOTAL_BYTES ({SPARE_TOTAL_BYTES})"
            );
            assert_eq!(
                frames,
                vec![KEPT_FRAMES_BYTES],
                "frames slot must keep only the largest buffer <= KEPT_FRAMES_BYTES"
            );
            assert!(
                general + frames.iter().sum::<u64>() <= SPARE_TOTAL_BYTES + KEPT_FRAMES_BYTES,
                "total kept memory must stay within SPARE_TOTAL_BYTES + KEPT_FRAMES_BYTES"
            );
        }
        // Returning a smaller buffer when the general pool is full must evict an older entry so
        // steady-state small calls are never wedged by an earlier large spike.
        let extra = gpu.lend(storage_usage, SPARE_BYTES);
        let small = gpu.lend(storage_usage, 4096);
        gpu.give_back([small]);
        // Pool now holds three 1 MiB buffers plus the newer 4 KiB buffer (3 MiB + 4 KiB). Lending
        // one 1 MiB buffer and returning two triggers eviction; FIFO order must evict an older
        // 1 MiB entry rather than reordering the newer 4 KiB buffer to the front and evicting it.
        let b1 = gpu.lend(storage_usage, SPARE_BYTES);
        gpu.give_back([b1, extra]);
        let before = gpu.spare.lock().expect("no panic holds spare").len();
        let reused = gpu.lend(storage_usage, 4096);
        let after = gpu.spare.lock().expect("no panic holds spare").len();
        assert_eq!(
            after + 1,
            before,
            "FIFO eviction must keep the newer 4 KiB buffer when older 1 MiB entries are lent and returned"
        );
        gpu.give_back([reused]);
    }

    #[test]
    fn baseline_webgpu_limits_are_rejected_with_the_reason() {
        let unmet = unmet_limits(&wgpu::Limits::defaults());
        assert_eq!(unmet, ["12 storage buffers per shader stage (has 8)"]);
    }
}
