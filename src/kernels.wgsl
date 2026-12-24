// Batched kinematics, collision cost/gradient, IK and trajectory optimization.
// Mirrors src/cpu.rs function for function. gpu.rs prepends the constants (obstacle kinds,
// MAX_HISTORY, LINE_STEPS and line_search) and the shared structs (Params, Link, Sphere, Obstacle),
// generated from their Rust definitions so the two sides cannot drift apart, and the code written
// for the robot (`robot_wgsl`): MAX_DOF, FRAMES_IN_AUX, HANDS, fk(cfg), fk_barrier(),
// ee_pos(cfg, h), ee_rot(cfg, h), ee_jacobian(cfg, h), mark_moving(h), collision(cfg, ...), and
// STACKED with the sizes of the system IK solves for hands that share joints (STACK, STACK_JAC4,
// STACK_CHOL), plus PRIMAL_STACK and `primal_*` when `cpu::use_primal_stack` holds; for a robot
// whose frames are stored also CLUSTER_SIZE, N_LINK_PAIRS, HAS_CLUSTERS and HAS_NONLINEAR_MIMICS,
// and set_move_mask() for a clustered one of several hands. Such robots compile this text as
// `specialize_kernels` (gpu.rs) rewrites it: a change to a collision() call, to `ik_step`'s
// `STACKED` or `if (pushes)` blocks, or one that has lanes other than 0 read `q`, must be made
// there too.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> links: array<Link>;
@group(0) @binding(2) var<storage, read> spheres: array<Sphere>;
@group(0) @binding(3) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> limits: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> obstacles: array<Obstacle>;
@group(0) @binding(6) var<storage, read> world_ranges: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> item_world: array<u32>;
// IK targets: 4 vec4 per problem and hand (position with w = 1 when the hand has a target, rotation
// columns with the tool offset's position in their w lanes, 0 without one); a problem's
// P.per_target items share them. On a mixed chunk, a value per problem follows at
// P.frozen_offset, four to a vec4 (`problem_meta`).
@group(0) @binding(8) var<storage, read> targets: array<vec4<f32>>;
// Touch sets (see Obstacle.r0.w), then distance grids, two half floats per word (Obstacle.grid).
@group(0) @binding(9) var<storage, read> world_data: array<u32>;
@group(0) @binding(10) var<storage, read_write> qbuf: array<f32>;
// trajopt: the L-BFGS state of each path (see lbfgs_stride); IK: 1 per item and joint held, when
// P.held.
@group(0) @binding(11) var<storage, read_write> aux: array<f32>;
@group(0) @binding(12) var<storage, read_write> outbuf: array<f32>;

const FAR: f32 = 1e30;
// Pipelines for worlds that hold a distance grid are built with HAS_GRIDS true, when the device
// first uploads one; without, the grid code folds away.
override HAS_GRIDS: bool = false;

var<private> q: array<f32, MAX_DOF>;
var<private> grad: array<f32, MAX_DOF>;
// A hand's Jacobian, a column per joint: its position rows and its rotation rows (scaled by
// P.rotation_weight).
var<private> jac_p: array<vec3<f32>, MAX_DOF>;
var<private> jac_o: array<vec3<f32>, MAX_DOF>;
// The stacked hands' damped normal matrix, factored (STACKED only; 1 float otherwise).
var<private> chol: array<f32, STACK_CHOL>;
// IK: the single hand's target when HANDS == 1 (loaded once per seed so single-hand IK never
// reloads `targets` inside the iteration loop; multi-hand robots read `targets` where needed so
// they do not keep 13 * HANDS floats live across `collision()`), and the joints the targeted
// hands move (less those held).
var<private> goal_pos: vec4<f32>;
var<private> goal_rot: mat3x3<f32>;
var<private> moving: array<bool, MAX_DOF>;
const DOF4: u32 = (MAX_DOF + 3u) / 4u;
// IK when the hands share joints (STACKED): the targeted hands' Jacobians stacked, 6 rows each in
// hand order (STACK x DOF4, row-major in vec4 chunks).
var<private> stack_jac: array<vec4<f32>, STACK_JAC4>;

// Where item `item`'s target for hand `h` starts in `targets` (four vec4s: position, rotation
// columns with the tool offset's position in their w lanes).
fn target_offset(item: u32, h: u32) -> u32 {
    return ((item + P.first_seed) / P.per_target * HANDS + h) * 4u;
}

// Per-problem mixed-chunk metadata packed past the targets at P.frozen_offset (four problems per
// vec4): negative for a frozen problem, 1-based stepping rank otherwise.
fn problem_meta(problem: u32) -> f32 {
    let v = targets[P.frozen_offset + (problem >> 2u)];
    let lane = problem & 3u;
    return select(select(v.x, v.y, lane == 1u), select(v.z, v.w, lane == 3u), lane >= 2u);
}

fn item_index(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * WORKGROUP;
}

fn rodrigues(a: vec3<f32>, angle: f32) -> mat3x3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    let t = 1.0 - c;
    return mat3x3<f32>(
        vec3<f32>(t * a.x * a.x + c, t * a.x * a.y + s * a.z, t * a.x * a.z - s * a.y),
        vec3<f32>(t * a.x * a.y - s * a.z, t * a.y * a.y + c, t * a.y * a.z + s * a.x),
        vec3<f32>(t * a.x * a.z + s * a.y, t * a.y * a.z - s * a.x, t * a.z * a.z + c));
}

// Primitive (non-SDF) obstacle signed distance only (no gradient or world-frame back-transform).
// Held to `obstacle_distance` / CPU by `evaluate_matches_cpu_for_every_obstacle_kind` in
// tests/gpu.rs; paired with `grid_distance_scalar` it cuts cluttered gridded trajopt by 9.7-15.8%
// on an M4 Pro (Metal) and 9.2-13.0% on a Radeon 8060S (RADV) (3 rounds alternated).
fn obstacle_distance_prim_scalar(o: Obstacle, p: vec3<f32>) -> f32 {
    let v = p - o.center.xyz;
    let kind = u32(o.center.w);
    if (kind == SPHERE) {
        return length(v) - o.half.x;
    }
    let lp = vec3<f32>(dot(o.r0.xyz, v), dot(o.r1.xyz, v), dot(o.r2.xyz, v));
    if (kind == CUBOID) {
        let qd = abs(lp) - o.half.xyz;
        return length(max(qd, vec3<f32>(0.0))) + min(max(qd.x, max(qd.y, qd.z)), 0.0);
    }
    if (kind == CYLINDER) {
        let dr = length(lp.xy) - o.half.x;
        let dz = abs(lp.z) - o.half.y;
        return length(max(vec2<f32>(dr, dz), vec2<f32>(0.0))) + min(max(dr, dz), 0.0);
    }
    let w = lp - vec3<f32>(0.0, 0.0, clamp(lp.z, -o.half.y, o.half.y));
    return length(w) - o.half.x;
}

// Signed distance only for any obstacle (used when gradient is not needed).
fn obstacle_distance_scalar(o: Obstacle, p: vec3<f32>) -> f32 {
    if (HAS_GRIDS && u32(o.center.w) == SDF) {
        let v = p - o.center.xyz;
        let lp = vec3<f32>(dot(o.r0.xyz, v), dot(o.r1.xyz, v), dot(o.r2.xyz, v));
        return grid_distance_scalar(o, lp);
    }
    return obstacle_distance_prim_scalar(o, p);
}

// Returns (gradient direction, signed distance). Mirrors the distance functions in world.rs.
fn obstacle_distance(o: Obstacle, p: vec3<f32>) -> vec4<f32> {
    let v = p - o.center.xyz;
    let kind = u32(o.center.w);
    if (kind == SPHERE) {
        let len = length(v);
        var g = vec3<f32>(0.0, 0.0, 1.0);
        if (len > 1e-9) {
            g = v / len;
        }
        return vec4<f32>(g, len - o.half.x);
    }
    let lp = vec3<f32>(dot(o.r0.xyz, v), dot(o.r1.xyz, v), dot(o.r2.xyz, v));
    var gl: vec3<f32>;
    var d: f32;
    if (kind == CUBOID) {
        let sgn = select(vec3<f32>(-1.0), vec3<f32>(1.0), lp >= vec3<f32>(0.0));
        let qd = abs(lp) - o.half.xyz;
        let outside = max(qd, vec3<f32>(0.0));
        let olen = length(outside);
        if (olen > 0.0) {
            d = olen;
            gl = sgn * outside / olen;
        } else if (qd.x >= qd.y && qd.x >= qd.z) {
            d = qd.x;
            gl = vec3<f32>(sgn.x, 0.0, 0.0);
        } else if (qd.y >= qd.z) {
            d = qd.y;
            gl = vec3<f32>(0.0, sgn.y, 0.0);
        } else {
            d = qd.z;
            gl = vec3<f32>(0.0, 0.0, sgn.z);
        }
    } else if (kind == CYLINDER) {
        let rho = sqrt(lp.x * lp.x + lp.y * lp.y);
        var radial = vec3<f32>(1.0, 0.0, 0.0);
        if (rho > 1e-9) {
            radial = vec3<f32>(lp.x / rho, lp.y / rho, 0.0);
        }
        let axial = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, lp.z >= 0.0));
        let dr = rho - o.half.x;
        let dz = abs(lp.z) - o.half.y;
        if (dr > 0.0 && dz > 0.0) {
            d = sqrt(dr * dr + dz * dz);
            gl = (radial * dr + axial * dz) / d;
        } else if (dr >= dz) {
            d = dr;
            gl = radial;
        } else {
            d = dz;
            gl = axial;
        }
    } else if (HAS_GRIDS && kind == SDF) {
        let gd = grid_distance(o, lp);
        d = gd.w;
        gl = gd.xyz;
    } else {
        let w = lp - vec3<f32>(0.0, 0.0, clamp(lp.z, -o.half.y, o.half.y));
        let len = length(w);
        d = len - o.half.x;
        gl = vec3<f32>(1.0, 0.0, 0.0);
        if (len > 1e-9) {
            gl = w / len;
        }
    }
    return vec4<f32>(o.r0.xyz * gl.x + o.r1.xyz * gl.y + o.r2.xyz * gl.z, d);
}

// Rotation vector and angle of r (column-major: r[col][row]).
fn rot_log(r: mat3x3<f32>) -> vec4<f32> {
    let cos_t = clamp((r[0][0] + r[1][1] + r[2][2] - 1.0) * 0.5, -1.0, 1.0);
    let v = 0.5 * vec3<f32>(r[1][2] - r[2][1], r[2][0] - r[0][2], r[0][1] - r[1][0]);
    let sv = length(v);
    let theta = atan2(sv, cos_t);
    if (sv > 1e-6) {
        return vec4<f32>(v * (theta / sv), theta);
    }
    if (cos_t > 0.0) {
        return vec4<f32>(v, theta);
    }
    var axis: vec3<f32>;
    if (r[1][1] > r[0][0]) {
        if (r[2][2] > r[1][1]) { axis = r[2] + vec3<f32>(0.0, 0.0, 1.0); } else { axis = r[1] + vec3<f32>(0.0, 1.0, 0.0); }
    } else if (r[2][2] > r[0][0]) {
        axis = r[2] + vec3<f32>(0.0, 0.0, 1.0);
    } else {
        axis = r[0] + vec3<f32>(1.0, 0.0, 0.0);
    }
    return vec4<f32>(normalize(axis) * theta, theta);
}

// One hand's damped least squares, as cpu.rs's `hand_system`, `chol6`, `chol6_solve` and `add_jt`
// compute it: the 6 x 6 system held as values (3 x 3 blocks), which stay in registers where an
// array indexed in loops is kept in memory (see `loops_written_out` in gpu.rs).
//
// The lower Cholesky factor of a symmetric positive definite 3 x 3 block: the reciprocals of its
// diagonal, so that solves multiply, and what is below it (l10, l20, l21).
struct Chol3 {
    inv: vec3<f32>,
    off: vec3<f32>,
}

// Lower-triangular Cholesky factor of a 6x6 SPD matrix as 3x3 blocks (l10_t holds L10^T, i.e. its
// columns are the three rows of L10). Keeps one hand's linear algebra in registers (21 floats).
struct Chol6 {
    l00: Chol3,
    l10_t: mat3x3<f32>,
    l11: Chol3,
}

fn chol3(a0: vec3<f32>, a1: vec3<f32>, a2: vec3<f32>) -> Chol3 {
    let inv0 = 1.0 / sqrt(max(a0.x, 1e-12));
    let l10 = a0.y * inv0;
    let l20 = a0.z * inv0;
    let inv1 = 1.0 / sqrt(max(a1.y - l10 * l10, 1e-12));
    let l21 = (a1.z - l20 * l10) * inv1;
    let inv2 = 1.0 / sqrt(max(a2.z - l20 * l20 - l21 * l21, 1e-12));
    return Chol3(vec3<f32>(inv0, inv1, inv2), vec3<f32>(l10, l20, l21));
}

fn fwd3(l: Chol3, b: vec3<f32>) -> vec3<f32> {
    let y0 = b.x * l.inv.x;
    let y1 = (b.y - l.off.x * y0) * l.inv.y;
    let y2 = (b.z - l.off.y * y0 - l.off.z * y1) * l.inv.z;
    return vec3<f32>(y0, y1, y2);
}

fn bwd3(l: Chol3, y: vec3<f32>) -> vec3<f32> {
    let x2 = y.z * l.inv.z;
    let x1 = (y.y - l.off.z * x2) * l.inv.y;
    let x0 = (y.x - l.off.x * x1 - l.off.y * x2) * l.inv.x;
    return vec3<f32>(x0, x1, x2);
}

fn factor6(
    a00_0: vec3<f32>, a00_1: vec3<f32>, a00_2: vec3<f32>,
    a10_r0: vec3<f32>, a10_r1: vec3<f32>, a10_r2: vec3<f32>,
    a11_0: vec3<f32>, a11_1: vec3<f32>, a11_2: vec3<f32>,
) -> Chol6 {
    let l00 = chol3(a00_0, a00_1, a00_2);
    let u0 = fwd3(l00, a10_r0);
    let u1 = fwd3(l00, a10_r1);
    let u2 = fwd3(l00, a10_r2);
    let s0 = a11_0 - vec3<f32>(dot(u0, u0), dot(u1, u0), dot(u2, u0));
    let s1 = a11_1 - vec3<f32>(0.0, dot(u1, u1), dot(u2, u1));
    let s2 = a11_2 - vec3<f32>(0.0, 0.0, dot(u2, u2));
    return Chol6(l00, mat3x3<f32>(u0, u1, u2), chol3(s0, s1, s2));
}

fn chol6_solve(l: Chol6, bp: vec3<f32>, bo: vec3<f32>) -> mat2x3<f32> {
    let yp = fwd3(l.l00, bp);
    let yo = fwd3(l.l11, bo - yp * l.l10_t);
    let xo = bwd3(l.l11, yo);
    let xp = bwd3(l.l00, yp - l.l10_t * xo);
    return mat2x3<f32>(xp, xo);
}

// Symmetric 6x6 Gram matrix accumulator J J^T + damping^2 I (lower triangle of 3x3 blocks).
struct Gram {
    a00_0: vec3<f32>,
    a00_1: vec2<f32>,
    a00_2: f32,
    a10_0: vec3<f32>,
    a10_1: vec3<f32>,
    a10_2: vec3<f32>,
    a11_0: vec3<f32>,
    a11_1: vec2<f32>,
    a11_2: f32,
}

fn gram_add(g: Gram, p: vec3<f32>, o: vec3<f32>) -> Gram {
    return Gram(
        g.a00_0 + p * p.x, g.a00_1 + p.yz * p.y, g.a00_2 + p.z * p.z,
        g.a10_0 + p * o.x, g.a10_1 + p * o.y, g.a10_2 + p * o.z,
        g.a11_0 + o * o.x, g.a11_1 + o.yz * o.y, g.a11_2 + o.z * o.z,
    );
}

// With joints held (P.held), zeroes the columns of `jac_p`/`jac_o` `moving` leaves out: theirs.
fn hold_columns() {
    if (P.held == 1u) {
        for (var j = 0u; j < MAX_DOF; j++) {
            if (!moving[j]) {
                jac_p[j] = vec3<f32>(0.0);
                jac_o[j] = vec3<f32>(0.0);
            }
        }
    }
}

// Hand h's Jacobian into `jac_p`/`jac_o`, and its damped normal matrix, factored, as a `Chol6`.
fn hand_system(cfg: u32, h: u32) -> Chol6 {
    ee_jacobian(cfg, h);
    hold_columns();
    let d2 = P.damping * P.damping;
    var g = Gram(
        vec3<f32>(d2, 0.0, 0.0), vec2<f32>(d2, 0.0), d2,
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
        vec3<f32>(d2, 0.0, 0.0), vec2<f32>(d2, 0.0), d2,
    );
    for (var j = 0u; j < MAX_DOF; j++) {
        g = gram_add(g, jac_p[j], jac_o[j]);
    }
    return factor6(
        g.a00_0, vec3<f32>(0.0, g.a00_1.x, g.a00_1.y), vec3<f32>(0.0, 0.0, g.a00_2),
        g.a10_0, g.a10_1, g.a10_2,
        g.a11_0, vec3<f32>(0.0, g.a11_1.x, g.a11_1.y), vec3<f32>(0.0, 0.0, g.a11_2),
    );
}

// J^T [xp; xo] for the hand Jacobian in `jac_p`/`jac_o`.
fn jac_t(xp: vec3<f32>, xo: vec3<f32>) -> array<f32, MAX_DOF> {
    var out: array<f32, MAX_DOF>;
    for (var j = 0u; j < MAX_DOF; j++) {
        out[j] = dot(jac_p[j], xp) + dot(jac_o[j], xo);
    }
    return out;
}

// J^T (J J^T + damping^2 I)^-1 J grad for the hand system in `jac_p`/`jac_o` and `l`.
fn null_part(l: Chol6) -> array<f32, MAX_DOF> {
    var jgp = vec3<f32>(0.0);
    var jgo = vec3<f32>(0.0);
    for (var j = 0u; j < MAX_DOF; j++) {
        let gj = grad[j];
        jgp += jac_p[j] * gj;
        jgo += jac_o[j] * gj;
    }
    let z = chol6_solve(l, jgp, jgo);
    return jac_t(z[0], z[1]);
}

fn add_dof(a: array<f32, MAX_DOF>, b: array<f32, MAX_DOF>) -> array<f32, MAX_DOF> {
    var out = a;
    for (var j = 0u; j < MAX_DOF; j++) {
        out[j] += b[j];
    }
    return out;
}

// Factors the stacked hands' m x m damped normal matrix in `chol` in place (Cholesky, lower).
// Mirrors `chol_rows` in cpu.rs.
fn factor(m: u32) {
    for (var i = 0u; i < m; i++) {
        for (var j = 0u; j <= i; j++) {
            var s = chol[i * m + j];
            for (var k = 0u; k < j; k++) {
                s -= chol[i * m + k] * chol[j * m + k];
            }
            if (i == j) {
                chol[i * m + j] = sqrt(max(s, 1e-12));
            } else {
                chol[i * m + j] = s / chol[j * m + j];
            }
        }
    }
}

// (J J^T + damping^2 I)^-1 b for the m rows factored in `chol`.
// Mirrors `chol_solve_rows` in cpu.rs.
fn solve(b: array<f32, STACK>, m: u32) -> array<f32, STACK> {
    var x = b;
    for (var i = 0u; i < m; i++) {
        var s = x[i];
        for (var k = 0u; k < i; k++) {
            s -= chol[i * m + k] * x[k];
        }
        x[i] = s / chol[i * m + i];
    }
    for (var ii = 0u; ii < m; ii++) {
        let i = m - 1u - ii;
        var s = x[i];
        for (var k = i + 1u; k < m; k++) {
            s -= chol[k * m + i] * x[k];
        }
        x[i] = s / chol[i * m + i];
    }
    return x;
}

fn pack_stack_rows(
    m: u32, k: u32,
    p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>,
    o0: vec3<f32>, o1: vec3<f32>, o2: vec3<f32>, o3: vec3<f32>,
) {
    stack_jac[m * DOF4 + k] = vec4<f32>(p0.x, p1.x, p2.x, p3.x);
    stack_jac[(m + 1u) * DOF4 + k] = vec4<f32>(p0.y, p1.y, p2.y, p3.y);
    stack_jac[(m + 2u) * DOF4 + k] = vec4<f32>(p0.z, p1.z, p2.z, p3.z);
    stack_jac[(m + 3u) * DOF4 + k] = vec4<f32>(o0.x, o1.x, o2.x, o3.x);
    stack_jac[(m + 4u) * DOF4 + k] = vec4<f32>(o0.y, o1.y, o2.y, o3.y);
    stack_jac[(m + 5u) * DOF4 + k] = vec4<f32>(o0.z, o1.z, o2.z, o3.z);
}

// The targeted hands' Jacobians into stack_jac and their damped normal matrix, factored, into
// chol; returns the rows. Mirrors `stack_system` in cpu.rs.
fn stack_system(cfg: u32, target_base: u32) -> u32 {
    var m = 0u;
    for (var h = 0u; h < HANDS; h++) {
        if (targets[target_base + h * 4u].w > 0.5) {
            ee_jacobian(cfg, h);
            hold_columns();
            for (var k = 0u; k < DOF4; k++) {
                let i = k * 4u;
                var p0 = vec3<f32>(0.0);
                var o0 = vec3<f32>(0.0);
                var p1 = vec3<f32>(0.0);
                var o1 = vec3<f32>(0.0);
                var p2 = vec3<f32>(0.0);
                var o2 = vec3<f32>(0.0);
                var p3 = vec3<f32>(0.0);
                var o3 = vec3<f32>(0.0);
                if (i < MAX_DOF) {
                    p0 = jac_p[min(i, MAX_DOF - 1u)];
                    o0 = jac_o[min(i, MAX_DOF - 1u)];
                }
                if (i + 1u < MAX_DOF) {
                    p1 = jac_p[min(i + 1u, MAX_DOF - 1u)];
                    o1 = jac_o[min(i + 1u, MAX_DOF - 1u)];
                }
                if (i + 2u < MAX_DOF) {
                    p2 = jac_p[min(i + 2u, MAX_DOF - 1u)];
                    o2 = jac_o[min(i + 2u, MAX_DOF - 1u)];
                }
                if (i + 3u < MAX_DOF) {
                    p3 = jac_p[min(i + 3u, MAX_DOF - 1u)];
                    o3 = jac_o[min(i + 3u, MAX_DOF - 1u)];
                }
                pack_stack_rows(m, k, p0, p1, p2, p3, o0, o1, o2, o3);
            }
            m += 6u;
        }
    }
    for (var r = 0u; r < m; r++) {
        for (var c = 0u; c <= r; c++) {
            var s = 0.0;
            for (var k = 0u; k < DOF4; k++) {
                let a = stack_jac[r * DOF4 + k];
                let b = stack_jac[c * DOF4 + k];
                s += a.x * b.x;
                s += a.y * b.y;
                s += a.z * b.z;
                s += a.w * b.w;
            }
            if (r == c) {
                s += P.damping * P.damping;
            }
            chol[r * m + c] = s;
        }
    }
    factor(m);
    return m;
}

// (J J^T + damping^2 I)^-1 b for the m stacked rows factored in chol, then J^T of that.
// Mirrors cpu.rs's `chol_solve_rows` and `add_jt`.
fn stack_solve(b: array<f32, STACK>, m: u32) -> array<f32, MAX_DOF> {
    let x = solve(b, m);
    var out4: array<vec4<f32>, DOF4>;
    for (var r = 0u; r < m; r++) {
        let xr = x[r];
        for (var k = 0u; k < DOF4; k++) {
            out4[k] += stack_jac[r * DOF4 + k] * xr;
        }
    }
    var out: array<f32, MAX_DOF>;
    for (var k = 0u; k < DOF4; k++) {
        let i = k * 4u;
        let v = out4[k];
        if (i < MAX_DOF) { out[min(i, MAX_DOF - 1u)] = v.x; }
        if (i + 1u < MAX_DOF) { out[min(i + 1u, MAX_DOF - 1u)] = v.y; }
        if (i + 2u < MAX_DOF) { out[min(i + 2u, MAX_DOF - 1u)] = v.z; }
        if (i + 3u < MAX_DOF) { out[min(i + 3u, MAX_DOF - 1u)] = v.w; }
    }
    return out;
}

// Loads the single hand's target (HANDS == 1) and marks the joints item `item`'s targeted hands
// move, less those it holds (P.held), into `moving`.
fn load_goals(item: u32, target_base: u32) {
    for (var j = 0u; j < MAX_DOF; j++) {
        moving[j] = false;
    }
    if (HANDS == 1u) {
        let gp = targets[target_base];
        goal_pos = gp;
        goal_rot = mat3x3<f32>(targets[target_base + 1u].xyz, targets[target_base + 2u].xyz, targets[target_base + 3u].xyz);
        if (gp.w > 0.5) {
            mark_moving(0u);
        }
    } else {
        for (var h = 0u; h < HANDS; h++) {
            let gp = targets[target_base + h * 4u];
            if (gp.w > 0.5) {
                mark_moving(h);
            }
        }
    }
    if (P.held == 1u) {
        for (var j = 0u; j < MAX_DOF; j++) {
            if (aux[item * MAX_DOF + j] > 0.5) {
                moving[j] = false;
            }
        }
    }
}

// One damped-least-squares step toward the targeted hands' poses, then a collision push in the
// null space of their stacked Jacobian J: `moving` joints take
// -collision_step (grad - J^T (J J^T + damping^2 I)^-1 J grad). Hands on separate arms solve each
// alone, the stacked system being block-diagonal; hands that share joints (STACKED) solve it
// whole. Mirrors `ik_step` in cpu.rs.
fn ik_step(cfg: u32, valid: bool, target_base: u32, world: u32, lid: u32, lane: u32) {
    let n = MAX_DOF;
    if (!FRAMES_IN_AUX || (valid && lane == 0u)) {
        fk(cfg);
    }
    fk_barrier();
    let pushes = P.collision_step > 0.0;
    if (pushes) {
        for (var j = 0u; j < n; j++) {
            grad[j] = 0.0;
        }
        if (!FRAMES_IN_AUX || valid) {
            collision(cfg, world, P.w_world, P.w_self, P.margin, P.self_margin, true, lane);
        }
        group_grad(lid);
    }
    // The lanes of a configuration split its collision gradient; the step from it is one piece of
    // work, which the first lane does and the others take the configuration from.
    if (lane == 0u && (!FRAMES_IN_AUX || valid)) {
        var dq: array<f32, MAX_DOF>;
        // One hand, the usual case, keeps its system in jac_p, jac_o and last_chol for the push: a
        // loop over hands around this code costs 4-10% of IK throughput on an M4 Pro's GPU. HANDS
        // is a constant, so only one branch is compiled.
        var last = 0u;
        var last_chol = Chol6();
        var rows = 0u;
        if (HANDS == 1u) {
            let ep = goal_pos.xyz - ee_pos(cfg, 0u);
            let eo = rot_log(goal_rot * transpose(ee_rot(cfg, 0u))).xyz * P.rotation_weight;
            last_chol = hand_system(cfg, 0u);
            let y = chol6_solve(last_chol, ep, eo);
            dq = jac_t(y[0], y[1]);
        } else if (STACKED) {
            rows = stack_system(cfg, target_base);
            var e: array<f32, STACK>;
            var r = 0u;
            for (var h = 0u; h < HANDS; h++) {
                let t = target_base + h * 4u;
                let gp = targets[t];
                if (gp.w > 0.5) {
                    let gr = mat3x3<f32>(targets[t + 1u].xyz, targets[t + 2u].xyz, targets[t + 3u].xyz);
                    let ep = gp.xyz - ee_pos(cfg, h);
                    let eo = rot_log(gr * transpose(ee_rot(cfg, h))).xyz * P.rotation_weight;
                    e[r] = ep.x;
                    e[r + 1u] = ep.y;
                    e[r + 2u] = ep.z;
                    e[r + 3u] = eo.x;
                    e[r + 4u] = eo.y;
                    e[r + 5u] = eo.z;
                    r += 6u;
                }
            }
            dq = stack_solve(e, rows);
        } else {
            for (var h = 0u; h < HANDS; h++) {
                let t = target_base + h * 4u;
                let gp = targets[t];
                if (gp.w > 0.5) {
                    let gr = mat3x3<f32>(targets[t + 1u].xyz, targets[t + 2u].xyz, targets[t + 3u].xyz);
                    let ep = gp.xyz - ee_pos(cfg, h);
                    let eo = rot_log(gr * transpose(ee_rot(cfg, h))).xyz * P.rotation_weight;
                    last_chol = hand_system(cfg, h);
                    let y = chol6_solve(last_chol, ep, eo);
                    dq = add_dof(dq, jac_t(y[0], y[1]));
                    last = h;
                }
            }
        }
        if (pushes) {
            var push: array<f32, MAX_DOF>;
            if (HANDS == 1u) {
                push = null_part(last_chol);
            } else if (STACKED) {
                var g4: array<vec4<f32>, DOF4>;
                for (var k = 0u; k < DOF4; k++) {
                    let i = k * 4u;
                    var v = vec4<f32>(0.0);
                    if (i < MAX_DOF) { v.x = grad[min(i, MAX_DOF - 1u)]; }
                    if (i + 1u < MAX_DOF) { v.y = grad[min(i + 1u, MAX_DOF - 1u)]; }
                    if (i + 2u < MAX_DOF) { v.z = grad[min(i + 2u, MAX_DOF - 1u)]; }
                    if (i + 3u < MAX_DOF) { v.w = grad[min(i + 3u, MAX_DOF - 1u)]; }
                    g4[k] = v;
                }
                var jg: array<f32, STACK>;
                for (var r = 0u; r < rows; r++) {
                    var s = 0.0;
                    for (var k = 0u; k < DOF4; k++) {
                        s += dot(stack_jac[r * DOF4 + k], g4[k]);
                    }
                    jg[r] = s;
                }
                push = stack_solve(jg, rows);
            } else {
                // The last hand's system is still in jac_p, jac_o and last_chol: its part first,
                // then the others'.
                push = null_part(last_chol);
                for (var h = 0u; h < HANDS; h++) {
                    if (targets[target_base + h * 4u].w > 0.5 && h != last) {
                        push = add_dof(push, null_part(hand_system(cfg, h)));
                    }
                }
            }
            for (var j = 0u; j < n; j++) {
                if (moving[j]) {
                    dq[j] -= P.collision_step * (grad[j] - push[j]);
                }
            }
        }
        var largest = 0.0;
        for (var j = 0u; j < n; j++) {
            largest = max(largest, abs(dq[j]));
        }
        var scale = 1.0;
        if (largest > P.max_step) {
            scale = P.max_step / largest;
        }
        // A step that would move no joint by more than IK_REST is not taken: the configuration is at
        // rest, where every later step finds it again.
        var moved = 0.0;
        for (var j = 0u; j < n; j++) {
            let lim = limits[j];
            let next = clamp(q[j] + dq[j] * scale, lim.x, lim.y);
            moved = max(moved, abs(next - q[j]));
            dq[j] = next;
        }
        if (moved > IK_REST) {
            for (var j = 0u; j < n; j++) {
                q[j] = dq[j];
            }
        }
    }
    lead(lid);
}

// Collision kernels give each configuration LANES consecutive invocations, which split its
// collision work (see collision()). gpu.rs builds them twice: with one lane, where the lane code
// folds away, for large batches, and with several for batches too small to fill the GPU and for
// IK of robots with many spheres (`ik_lanes`). They have no early returns, because the lanes meet
// at barriers: invocations past the end work on the last configuration and write nothing.
override LANES: u32 = 1u;

// The configuration and lane of invocation `thread` among `configurations`, and whether it has
// work of its own. `Invocation`, `WorkgroupInvocation`, `invocation_index`, `invocation_lane`,
// `group_collision`, `group_grad`, `lead`, `workgroup_sum` and `workgroup_max` come from
// `lanes_subgroup.wgsl` or `lanes_workgroup.wgsl`.
fn lane_of(thread: u32, configurations: u32) -> vec3<u32> {
    let config = thread >> countTrailingZeros(LANES);
    return vec3<u32>(min(config, configurations - 1u), thread & (LANES - 1u), u32(config < configurations));
}

// One configuration per lane group: out = [world clearance, self clearance, cost, grad...].
@compute @workgroup_size(WORKGROUP)
fn evaluate_main(inv: Invocation) {
    let lid = invocation_lane(inv);
    let at = lane_of(invocation_index(inv), P.n_items);
    let item = at.x;
    let valid = at.z == 1u;
    let n = MAX_DOF;
    for (var j = 0u; j < n; j++) {
        q[j] = qbuf[item * n + j];
        grad[j] = 0.0;
    }
    if (!FRAMES_IN_AUX || (valid && at.y == 0u)) {
        fk(at.x);
    }
    fk_barrier();
    var part = vec3<f32>(0.0, FAR, FAR);
    if (!FRAMES_IN_AUX || valid) {
        part = collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, true, at.y);
    }
    let c = group_collision(lid, part);
    group_grad(lid);
    if (valid && at.y == 0u) {
        let base = item * (3u + n);
        outbuf[base] = c.y;
        outbuf[base + 1u] = c.z;
        outbuf[base + 2u] = c.x;
        for (var j = 0u; j < n; j++) {
            outbuf[base + 3u + j] = grad[j];
        }
    }
}

// The item a call's configuration `config` is: itself, or the one P.chosen indexes in outbuf, past
// the items' results: of an IK problem's seeds, one ik_select chose to go on, or on a mixed chunk
// an item of the index table, stepping items first, then the frozen ones.
fn item_of(config: u32) -> u32 {
    var item = config;
    if (P.chosen > 0u) {
        item = u32(outbuf[P.chosen + config]);
    }
    return item;
}

// One configuration per lane group: out = [world clearance, self clearance], without cost or
// gradient.
@compute @workgroup_size(WORKGROUP)
fn clearance_main(inv: Invocation) {
    let lid = invocation_lane(inv);
    let at = lane_of(invocation_index(inv), P.n_items);
    let item = item_of(at.x);
    let valid = at.z == 1u;
    let n = MAX_DOF;
    for (var j = 0u; j < n; j++) {
        q[j] = qbuf[item * n + j];
    }
    if (!FRAMES_IN_AUX || (valid && at.y == 0u)) {
        fk(at.x);
    }
    fk_barrier();
    var part = vec3<f32>(0.0, FAR, FAR);
    if (!FRAMES_IN_AUX || valid) {
        part = collision(at.x, item_world[item], 0.0, 0.0, 0.0, 0.0, false, at.y);
    }
    let c = group_collision(lid, part);
    if (valid && at.y == 0u) {
        outbuf[item * 2u] = c.y;
        outbuf[item * 2u + 1u] = c.z;
    }
}

// One IK seed per lane group; runs P.iterations steps, writes q back and [pos err, rot err]. The
// lanes split each step's collision gradient; the first takes the step and gives the others the
// configuration (lead).
@compute @workgroup_size(WORKGROUP)
fn ik_main(inv: Invocation) {
    let lid = invocation_lane(inv);
    let at = lane_of(invocation_index(inv), P.n_items);
    let item = item_of(at.x);
    let valid = at.z == 1u;
    let n = MAX_DOF;
    for (var j = 0u; j < n; j++) {
        q[j] = qbuf[item * n + j];
    }
    let world = item_world[item];
    let target_base = target_offset(item, 0u);
    load_goals(item, target_base);
    for (var it = 0u; it < P.iterations; it++) {
        ik_step(at.x, valid, target_base, world, lid, at.y);
    }
    if (valid && at.y == 0u) {
        for (var j = 0u; j < n; j++) {
            qbuf[item * n + j] = q[j];
        }
        fk(at.x);
        var errors = vec2<f32>(0.0);
        if (HANDS == 1u) {
            if (goal_pos.w > 0.5) {
                let pos_err = length(goal_pos.xyz - ee_pos(at.x, 0u));
                let rot_err = rot_log(goal_rot * transpose(ee_rot(at.x, 0u))).w;
                errors = vec2<f32>(pos_err, rot_err);
            }
        } else {
            for (var h = 0u; h < HANDS; h++) {
                let t = target_base + h * 4u;
                let gp = targets[t];
                if (gp.w > 0.5) {
                    let gr = mat3x3<f32>(targets[t + 1u].xyz, targets[t + 2u].xyz, targets[t + 3u].xyz);
                    let pos_err = length(gp.xyz - ee_pos(at.x, h));
                    let rot_err = rot_log(gr * transpose(ee_rot(at.x, h))).w;
                    errors = max(errors, vec2<f32>(pos_err, rot_err));
                }
            }
        }
        outbuf[item * 2u] = errors.x;
        outbuf[item * 2u + 1u] = errors.y;
    }
}

// Companion single-lane (LANES = 1) readout dispatched in the same pass after `ik_main` when a
// batch carries any non-zero tool offset: recomputes `outbuf[item * 2u]` (`position_error`) at the
// tool frame for items with a non-zero offset and returns without touching `outbuf` for zero-offset
// items, so they keep `ik_main`'s exact bits. Runs at LANES = 1 with no `collision()` call, so
// `specialize_kernels` leaves it untouched.
@compute @workgroup_size(WORKGROUP)
fn ik_offset_readout(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let config = item_index(gid, nwg);
    if (config >= P.n_items) {
        return;
    }
    let item = item_of(config);
    let target_base = target_offset(item, 0u);
    var has_offset = false;
    for (var h = 0u; h < HANDS; h++) {
        let t = target_base + h * 4u;
        if (targets[t].w > 0.5) {
            let off = vec3<f32>(targets[t + 1u].w, targets[t + 2u].w, targets[t + 3u].w);
            if (any(off != vec3<f32>(0.0))) {
                has_offset = true;
            }
        }
    }
    if (!has_offset) {
        return;
    }
    let n = MAX_DOF;
    for (var j = 0u; j < n; j++) {
        q[j] = qbuf[item * n + j];
    }
    fk(config);
    var pos_err = 0.0;
    for (var h = 0u; h < HANDS; h++) {
        let t = target_base + h * 4u;
        let gp = targets[t];
        if (gp.w > 0.5) {
            let gr = mat3x3<f32>(targets[t + 1u].xyz, targets[t + 2u].xyz, targets[t + 3u].xyz);
            let off = vec3<f32>(targets[t + 1u].w, targets[t + 2u].w, targets[t + 3u].w);
            var ep = gp.xyz - ee_pos(config, h);
            if (any(off != vec3<f32>(0.0))) {
                ep += gr * off - ee_rot(config, h) * off;
            }
            pos_err = max(pos_err, length(ep));
        }
    }
    outbuf[item * 2u] = pos_err;
}

// Where seed `item` stands after the screening (the smaller goes on first), from its errors in
// qbuf and, where the steps push away from collisions (P.collision_step above 0), its clearances
// in aux: seeds on their way before those in collision, those that have
// arrived last, and its error, FAR when it is not a number.
fn standing(item: u32) -> vec2<f32> {
    let position = qbuf[item * 2u];
    let rotation = qbuf[item * 2u + 1u];
    let clear = P.collision_step <= 0.0 || (aux[item * 2u] >= 0.0 && aux[item * 2u + 1u] >= 0.0);
    let arrived = clear && position < P.position_tolerance && rotation < P.rotation_tolerance;
    let error = position + P.rotation_weight * rotation;
    return vec2<f32>(select(select(0.0, 1.0, !clear), 2.0, arrived), select(FAR, error, error < FAR));
}

// One workgroup per problem when `P.per_target <= WORKGROUP` (each seed loads its standing once
// into `partial` before the workgroup ranks them in shared memory), or one invocation per seed
// otherwise: with the items' [pos err, rot err] bound as qbuf and their clearances as aux, counts
// the seeds of its problem (P.per_target consecutive items) that stand before it, one that ties it
// going first if it is earlier, and, among the first P.kept, writes its index at that place among
// its problem's, at P.chosen in both. On a mixed chunk (P.frozen_offset > 0),
// `problem_meta(problem)` at the tail of `targets` is negative for a frozen problem (skipped) and
// `rank + 1` for the `rank`-th stepping problem.
@compute @workgroup_size(WORKGROUP)
fn ik_select(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (P.per_target <= WORKGROUP) {
        let problem = wid.x + wid.y * nwg.x;
        let n_problems = P.n_items / P.per_target;
        if (problem >= n_problems) {
            return;
        }
        let base = problem * P.per_target;
        let in_range = lid < P.per_target;
        var mine = vec2<f32>(0.0);
        if (in_range) {
            mine = standing(base + lid);
            partial[lid] = vec4<f32>(mine, 0.0, 0.0);
        }
        workgroupBarrier();
        if (!in_range) {
            return;
        }
        var slot_problem = problem;
        if (P.frozen_offset > 0u) {
            let rank = problem_meta(problem);
            if (rank < 0.0) {
                return;
            }
            slot_problem = u32(rank) - 1u;
        }
        var place = 0u;
        for (var s = 0u; s < P.per_target; s++) {
            let theirs = partial[s].xy;
            let before = theirs.x < mine.x || (theirs.x == mine.x && (theirs.y < mine.y || (theirs.y == mine.y && s < lid)));
            place += u32(before);
        }
        if (place < P.kept) {
            let at = P.chosen + slot_problem * P.kept + place;
            qbuf[at] = f32(base + lid);
            aux[at] = f32(base + lid);
        }
        return;
    }
    let item = item_index(gid, nwg);
    if (item >= P.n_items) {
        return;
    }
    let problem = item / P.per_target;
    var slot_problem = problem;
    if (P.frozen_offset > 0u) {
        let rank = problem_meta(problem);
        if (rank < 0.0) {
            return;
        }
        slot_problem = u32(rank) - 1u;
    }
    let mine = standing(item);
    var place = 0u;
    for (var s = 0u; s < P.per_target; s++) {
        let other = problem * P.per_target + s;
        let theirs = standing(other);
        let before = theirs.x < mine.x || (theirs.x == mine.x && (theirs.y < mine.y || (theirs.y == mine.y && other < item)));
        place += u32(before);
    }
    if (place < P.kept) {
        let at = P.chosen + slot_problem * P.kept + place;
        qbuf[at] = f32(item);
        aux[at] = f32(item);
    }
}

// Uniform cubic B-spline weights of a span's four control points at u in [0, 1]. Mirrors spline.rs.
fn basis(u: f32) -> vec4<f32> {
    let v = 1.0 - u;
    let u2 = u * u;
    let u3 = u2 * u;
    return vec4<f32>(v * v * v, 3.0 * u3 - 6.0 * u2 + 4.0, -3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0, u3) / 6.0;
}

// Collision sample s of a span sits at u = (s + 0.5) / P.samples.
fn sample_u(s: u32) -> f32 {
    return (f32(s) + 0.5) / f32(P.samples);
}

// Collision samples along one path.
fn path_samples() -> u32 {
    return (P.points - 3u) * P.samples;
}

// Each path's L-BFGS state in aux, in this order: the collision gradient per sample, the
// collision cost per line-search step and sample, then per control point the gradient, the
// previous gradient, the direction, the pending step, the step history and the gradient-change
// history, then six scalars: cost, history count, newest slot, started, pending, over. Mirrors
// lbfgs_stride in gpu.rs and the Lbfgs struct in cpu.rs.
fn lbfgs_stride() -> u32 {
    let tn = P.points * MAX_DOF;
    return path_samples() * MAX_DOF + LINE_STEPS * path_samples() + (4u + 2u * P.history) * tn + 6u;
}

fn costs_at(item: u32) -> u32 {
    return item * lbfgs_stride() + path_samples() * MAX_DOF;
}

fn grad_at(item: u32) -> u32 {
    return costs_at(item) + LINE_STEPS * path_samples();
}

fn prev_grad_at(item: u32) -> u32 {
    return grad_at(item) + P.points * MAX_DOF;
}

fn dir_at(item: u32) -> u32 {
    return prev_grad_at(item) + P.points * MAX_DOF;
}

fn pending_step_at(item: u32) -> u32 {
    return dir_at(item) + P.points * MAX_DOF;
}

fn steps_at(item: u32, slot: u32) -> u32 {
    return pending_step_at(item) + (1u + slot) * P.points * MAX_DOF;
}

fn changes_at(item: u32, slot: u32) -> u32 {
    return steps_at(item, P.history + slot);
}

fn scalars_at(item: u32) -> u32 {
    return steps_at(item, 2u * P.history);
}

// Where path `item`'s state says whether its optimization is over: a steepest-descent search
// that found nothing better leaves later rounds nothing to change, so they skip the path, as
// cpu.rs ends its rounds.
fn over_at(item: u32) -> u32 {
    return scalars_at(item) + 5u;
}

// The trajectory kernels built to keep constraints (gpu.rs builds them when a constrained path is
// first optimized); without, their constraint code folds away.
override CONSTRAINED: bool = false;
// Each item's constraints in `targets`: P.constraints slots of CONSTRAINT_VEC4S (see
// constraint_slots in gpu.rs): the centre and the hand, the box's half extents and the hand it is
// relative to (-1 for none), then the reference rotation's columns with the tilt bound, the twist
// bound and whether the slot holds a constraint.
const CONSTRAINT_VEC4S: u32 = 5u;

// Adds hand h's Jacobian, transposed, times the rate (linear, angular) into `grad`.
fn add_hand_rate(cfg: u32, h: u32, linear: vec3<f32>, angular: vec3<f32>) {
    if (all(linear == vec3<f32>(0.0)) && all(angular == vec3<f32>(0.0))) {
        return;
    }
    ee_jacobian(cfg, h);
    for (var j = 0u; j < MAX_DOF; j++) {
        grad[j] += dot(linear, jac_p[j]) + dot(angular, jac_o[j]);
    }
}

// How far the offset `d` along a box's axis is past its half extent `half`: 0 within it.
fn box_past(d: f32, half: f32) -> f32 {
    return d - clamp(d, -half, half);
}

// How far the angle of (x, y) is past `bound`, negative within it or when the bound is free (FAR):
// one small angle rather than the difference of two near ones, which drivers' acos and atan2 (good
// to 1e-4 rad and 2e-5 of the angle on RADV) swamp. As past() in constraint.rs.
fn angle_past(y: f32, x: f32, bound: f32) -> f32 {
    if (bound >= FAR) {
        return -1.0;
    }
    let c = cos(bound);
    let s = sin(bound);
    return atan2(y * c - x * s, x * c + y * s);
}

// The cost past item `item`'s constraints of the configuration last passed to fk(), as
// Region::cost in constraint.rs; with `gradient`, adds its d(cost)/dq into `grad`. ee_jacobian()
// reads P.rotation_weight, which constrained optimizations set to 1.
fn constraint_cost(cfg: u32, item: u32, gradient: bool) -> f32 {
    var cost = 0.0;
    let w = P.constraint_weight;
    for (var k = 0u; k < P.constraints; k++) {
        let t = (item * P.constraints + k) * CONSTRAINT_VEC4S;
        let zc = targets[t + 4u];
        if (zc.w < 0.5) {
            continue;
        }
        let c = targets[t];
        let half = targets[t + 1u];
        let xc = targets[t + 2u];
        let yc = targets[t + 3u];
        let hand = u32(c.w);
        let relative = half.w >= 0.0;
        let p = ee_pos(cfg, hand);
        let r = ee_rot(cfg, hand);
        let reference = mat3x3<f32>(xc.xyz, yc.xyz, zc.xyz);
        // The frame where this configuration has it: the world's, or the other hand's.
        var s = reference;
        var center = c.xyz;
        var axes = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
        var origin = vec3<f32>(0.0);
        if (relative) {
            let rf = ee_rot(cfg, u32(half.w));
            origin = ee_pos(cfg, u32(half.w));
            s = rf * reference;
            center = origin + rf * c.xyz;
            axes = rf;
        }
        let lever = p - origin;
        let offset = p - center;
        var d = offset;
        if (relative) {
            d = vec3<f32>(dot(axes[0], offset), dot(axes[1], offset), dot(axes[2], offset));
        }
        // Each hand's rate of the cost: 2 w times each broken bound's distance past it and rate.
        var hand_linear = vec3<f32>(0.0);
        var hand_angular = vec3<f32>(0.0);
        var frame_linear = vec3<f32>(0.0);
        var frame_angular = vec3<f32>(0.0);
        let past = vec3<f32>(box_past(d.x, half.x), box_past(d.y, half.y), box_past(d.z, half.z));
        for (var axis = 0u; axis < 3u; axis++) {
            if (past[axis] != 0.0) {
                cost += w * past[axis] * past[axis];
                let a = axes[axis];
                let g = 2.0 * w * past[axis];
                hand_linear += g * a;
                frame_linear -= g * a;
                frame_angular += g * cross(a, lever);
            }
        }
        let u = s[2];
        let away = cross(u, r[2]);
        let size = length(away);
        let residual = angle_past(size, dot(r[2], u), xc.w);
        if (residual > 0.0) {
            cost += w * residual * residual;
            var axis = away / max(size, 1e-30);
            if (size <= 1e-6) {
                // glam's any_orthonormal_vector.
                let sign = select(-1.0, 1.0, u.z >= 0.0);
                let a = -1.0 / (sign + u.z);
                axis = vec3<f32>(u.x * u.y * a, sign + u.y * u.y * a, -u.y);
            }
            let g = 2.0 * w * residual;
            hand_angular += g * axis;
            frame_angular -= g * axis;
        }
        let sn = dot(r[0], s[1]) - dot(r[1], s[0]);
        let dn = dot(r[0], s[0]) + dot(r[1], s[1]);
        let h2 = sn * sn + dn * dn;
        let over = angle_past(abs(sn), dn, yc.w);
        if (h2 > 1e-12 && over > 0.0) {
            let residual = select(-over, over, sn >= 0.0);
            cost += w * residual * residual;
            let m20 = dot(r[0], s[2]);
            let m21 = dot(r[1], s[2]);
            let rate = vec3<f32>((sn * m21 - dn * m20) / h2, -(dn * m21 + sn * m20) / h2, 1.0);
            let g = 2.0 * w * residual;
            hand_angular += g * (s * rate);
            frame_angular -= g * (s * rate);
        }
        if (gradient) {
            add_hand_rate(cfg, hand, hand_linear, hand_angular);
            if (relative) {
                add_hand_rate(cfg, u32(half.w), frame_linear, frame_angular);
            }
        }
    }
    return cost;
}

// Control point t, joint j of the candidate path x + alpha d: free points move and are clamped
// to the joint range, the three pinned at each end stay.
fn candidate(item: u32, t: u32, j: u32, alpha: f32) -> f32 {
    let i = t * MAX_DOF + j;
    let x = qbuf[item * P.points * MAX_DOF + i];
    if (t < 3u || t >= P.points - 3u) {
        return x;
    }
    let lim = limits[j];
    return clamp(x + alpha * aux[dir_at(item) + i], lim.x, lim.y);
}

// Loads the B-spline sample at `span` with basis `w` of candidate path `x + alpha d` into `q`,
// hoisting path offsets, free-point checks and joint limits outside the four-point sum.
fn load_candidate_q(item: u32, span: u32, w: vec4<f32>, alpha: f32) {
    let q_base = (item * P.points + span) * MAX_DOF;
    let d_base = dir_at(item) + span * MAX_DOF;
    let last_free = P.points - 3u;
    let f0 = span >= 3u && span < last_free;
    let f1 = span + 1u >= 3u && span + 1u < last_free;
    let f2 = span + 2u >= 3u && span + 2u < last_free;
    let f3 = span + 3u >= 3u && span + 3u < last_free;
    for (var j = 0u; j < MAX_DOF; j++) {
        let lim = limits[j];
        let x0 = qbuf[q_base + j];
        let x1 = qbuf[q_base + MAX_DOF + j];
        let x2 = qbuf[q_base + 2u * MAX_DOF + j];
        let x3 = qbuf[q_base + 3u * MAX_DOF + j];
        let c0 = select(x0, clamp(x0 + alpha * aux[d_base + j], lim.x, lim.y), f0);
        let c1 = select(x1, clamp(x1 + alpha * aux[d_base + MAX_DOF + j], lim.x, lim.y), f1);
        let c2 = select(x2, clamp(x2 + alpha * aux[d_base + 2u * MAX_DOF + j], lim.x, lim.y), f2);
        let c3 = select(x3, clamp(x3 + alpha * aux[d_base + 3u * MAX_DOF + j], lim.x, lim.y), f3);
        q[j] = w.x * c0 + w.y * c1 + w.z * c2 + w.w * c3;
    }
}

// One lane group per line-search step and collision sample: the collision cost at that point of
// the candidate path, and the constraints' if CONSTRAINED.
@compute @workgroup_size(WORKGROUP)
fn traj_costs(inv: Invocation) {
    let lid = invocation_lane(inv);
    let thread = invocation_index(inv);
    let per_item = path_samples();
    if (FRAMES_IN_AUX) {
        // One lane group per sample, taking the line-search steps in turn, so `aux` holds a
        // quarter of the frames one per step would.
        let at = lane_of(thread, P.n_items * per_item);
        let idx = at.x;
        let item = idx / per_item;
        let sample = idx % per_item;
        let span = sample / P.samples;
        let w = basis(sample_u(sample % P.samples));
        let sc = scalars_at(item);
        let going = at.z == 1u && aux[over_at(item)] < 0.5;
        let started = aux[sc + 3u] > 0.5;
        // Bound by a name `loops_written_out` does not know, so the loop stays one: written out,
        // it would be four copies of fk() and collision() in this kernel.
        let line_steps = LINE_STEPS;
        for (var c = 0u; c < line_steps; c++) {
            let step_going = going && (c == 0u || started);
            let alpha = line_search(c);
            var part = vec3<f32>(0.0);
            if (step_going) {
                load_candidate_q(item, span, w, alpha);
                if (at.y == 0u) {
                    fk(at.x);
                }
            }
            fk_barrier();
            if (step_going) {
                part = collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, false, at.y);
                if (CONSTRAINED && at.y == 0u) {
                    part.x += constraint_cost(at.x, item, false);
                }
            }
            let c3 = group_collision(lid, part);
            if (step_going && at.y == 0u) {
                aux[costs_at(item) + c * per_item + sample] = c3.x;
            }
        }
    } else {
        let at = lane_of(thread, P.n_items * LINE_STEPS * per_item);
        let idx = at.x;
        let item = idx / (LINE_STEPS * per_item);
        let c = idx / per_item % LINE_STEPS;
        let sc = scalars_at(item);
        // A path whose optimization is over is left out, and round 0 only prices c == 0 (dir == 0);
        // its lanes still meet at the barriers.
        let going = aux[over_at(item)] < 0.5 && (c == 0u || aux[sc + 3u] > 0.5);
        var part = vec3<f32>(0.0);
        if (going) {
            let sample = idx % per_item;
            let span = sample / P.samples;
            let w = basis(sample_u(sample % P.samples));
            let alpha = line_search(c);
            load_candidate_q(item, span, w, alpha);
            fk(at.x);
            part = collision(at.x, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, false, at.y);
            if (CONSTRAINED && at.y == 0u) {
                part.x += constraint_cost(at.x, item, false);
            }
        }
        let c3 = group_collision(lid, part);
        if (going && at.z == 1u && at.y == 0u) {
            aux[costs_at(item) + c * per_item + idx % per_item] = c3.x;
        }
    }
}

// Per-path kernels run one workgroup per path, each invocation owning every WORKGROUP-th element,
// so their loads coalesce; reductions (`workgroup_sum` / `workgroup_max`) come from
// `lanes_subgroup.wgsl` or `lanes_workgroup.wgsl`.
var<workgroup> partial: array<vec4<f32>, WORKGROUP>;
var<workgroup> reduced: vec4<f32>;

// `aux[at]`, uniform in every invocation.
fn uniform_aux(lid: u32, at: u32) -> f32 {
    // No invocation may still be reading the previous value.
    workgroupBarrier();
    if (lid == 0u) {
        reduced = vec4<f32>(aux[at]);
    }
    return workgroupUniformLoad(&reduced).x;
}

// One workgroup per path: the trajectory cost of each line-search step (up to four, one per
// component); the cheapest moves the path if it lowers the cost, otherwise the history resets.
@compute @workgroup_size(WORKGROUP)
fn traj_search(inv: WorkgroupInvocation) {
    let lid = inv.lid;
    let item = inv.wid.x + inv.wid.y * inv.nwg.x;
    if (item >= P.n_items) {
        return;
    }
    let n = MAX_DOF;
    let tn = P.points;
    let per_item = path_samples();
    let sc = scalars_at(item);
    if (uniform_aux(lid, over_at(item)) > 0.5) {
        return;
    }
    let started = uniform_aux(lid, sc + 3u) > 0.5;
    let steps = select(1u, LINE_STEPS, started);
    var part = vec4<f32>(0.0);
    for (var s = lid; s < per_item; s += WORKGROUP) {
        for (var c = 0u; c < steps; c++) {
            part[c] += aux[costs_at(item) + c * per_item + s];
        }
    }
    // Velocity and acceleration ending at each control point.
    let q_item = item * tn * n;
    let d_item = dir_at(item);
    let last_free = tn - 3u;
    for (var k = n + lid; k < tn * n; k += WORKGROUP) {
        let t = k / n;
        let j = k % n;
        let lim = limits[j];
        let x0 = qbuf[q_item + k];
        let x1 = qbuf[q_item + k - n];
        let f0 = t >= 3u && t < last_free;
        let f1 = t >= 4u && t - 1u < last_free;
        let d0 = select(0.0, aux[d_item + k], f0);
        let d1 = select(0.0, aux[d_item + k - n], f1);
        let has_acc = t >= 2u;
        let k2 = max(k, 2u * n) - 2u * n;
        let f2 = has_acc && t >= 5u && t - 2u < last_free;
        let x2 = select(0.0, qbuf[q_item + k2], has_acc);
        let d2 = select(0.0, aux[d_item + k2], f2);
        for (var c = 0u; c < steps; c++) {
            let alpha = line_search(c);
            let current = select(x0, clamp(x0 + alpha * d0, lim.x, lim.y), f0);
            let previous = select(x1, clamp(x1 + alpha * d1, lim.x, lim.y), f1);
            let v = current - previous;
            part[c] += P.velocity_weight * v * v;
            if (has_acc) {
                let prev2 = select(x2, clamp(x2 + alpha * d2, lim.x, lim.y), f2);
                let a = current - 2.0 * previous + prev2;
                part[c] += P.acceleration_weight * a * a;
            }
        }
    }
    let totals = workgroup_sum(inv, part);
    let steepest = uniform_aux(lid, sc + 1u) < 0.5;
    var cost = uniform_aux(lid, sc);
    var best = -1;
    for (var c = 0u; c < steps; c++) {
        if ((best < 0 && !started) || totals[c] < cost) {
            cost = totals[c];
            best = i32(c);
        }
    }
    if (best < 0) {
        if (lid == 0u) {
            // A non-steepest reset leaves qbuf untouched, so mark pending = -1 to reuse the
            // already-computed gradient in aux[grad_at(item)] without rerunning traj_samples.
            aux[sc + 4u] = select(-1.0, 0.0, steepest);
            aux[sc + 1u] = 0.0;
            if (steepest) {
                aux[over_at(item)] = 1.0;
            }
        }
        return;
    }
    let alpha = line_search(u32(best));
    for (var i = 3u * n + lid; i < (tn - 3u) * n; i += WORKGROUP) {
        let moved = candidate(item, i / n, i % n, alpha);
        let x = item * tn * n + i;
        aux[pending_step_at(item) + i] = moved - qbuf[x];
        qbuf[x] = moved;
    }
    if (lid == 0u) {
        aux[sc] = cost;
        aux[sc + 3u] = 1.0;
        aux[sc + 4u] = 1.0;
    }
}

// The dot products a.b and c.e over a path's free control points, uniform in every invocation.
fn lbfgs_dots(inv: WorkgroupInvocation, a: u32, b: u32, c: u32, e: u32) -> vec2<f32> {
    var part = vec4<f32>(0.0);
    for (var i = 3u * MAX_DOF + inv.lid; i < (P.points - 3u) * MAX_DOF; i += WORKGROUP) {
        part.x += aux[a + i] * aux[b + i];
        part.y += aux[c + i] * aux[e + i];
    }
    return workgroup_sum(inv, part).xy;
}

// One workgroup per path: accumulates the path gradient from `traj_samples` and smoothness (unless
// a history reset left `qbuf` and `aux[g]` unchanged), records the last step and gradient change,
// then runs the L-BFGS two-loop recursion for the next direction; steepest descent scaled to
// `initial_step` without history or when the recursion fails to descend.
@compute @workgroup_size(WORKGROUP)
fn lbfgs_direction(inv: WorkgroupInvocation) {
    let lid = inv.lid;
    let item = inv.wid.x + inv.wid.y * inv.nwg.x;
    if (item >= P.n_items) {
        return;
    }
    let first = 3u * MAX_DOF + lid;
    let end = (P.points - 3u) * MAX_DOF;
    let m = P.history;
    let sc = scalars_at(item);
    if (uniform_aux(lid, over_at(item)) > 0.5) {
        return;
    }
    let g = grad_at(item);
    let gp = prev_grad_at(item);
    let d = dir_at(item);
    var count = u32(uniform_aux(lid, sc + 1u));
    var newest = u32(uniform_aux(lid, sc + 2u));
    let pending = uniform_aux(lid, sc + 4u);
    // Accumulate the path's gradient from `traj_samples` and smoothness (matching `traj_grad` in
    // cpu.rs) using the same per-thread `i` ownership as the L-BFGS loops below, skipping when a
    // history reset (`pending < -0.5`) left `qbuf` and `aux[g]` unchanged.
    if (pending >= -0.5) {
        let item_base = item * lbfgs_stride();
        let q_item = item * P.points * MAX_DOF;
        for (var i = first; i < end; i += WORKGROUP) {
            let t = i / MAX_DOF;
            let j = i % MAX_DOF;
            var acc = 0.0;
            for (var k = 0u; k < 4u; k++) {
                for (var s = 0u; s < P.samples; s++) {
                    let w = basis(sample_u(s))[k];
                    acc += w * aux[item_base + ((t - k) * P.samples + s) * MAX_DOF + j];
                }
            }
            let base = q_item + i;
            let qm = qbuf[base - MAX_DOF];
            let q0 = qbuf[base];
            let qp = qbuf[base + MAX_DOF];
            var sm = 2.0 * P.velocity_weight * (2.0 * q0 - qm - qp);
            sm += 2.0 * P.acceleration_weight * -2.0 * (qp - 2.0 * q0 + qm);
            sm += 2.0 * P.acceleration_weight * (q0 - 2.0 * qm + qbuf[base - 2u * MAX_DOF]);
            sm += 2.0 * P.acceleration_weight * (qbuf[base + 2u * MAX_DOF] - 2.0 * qp + q0);
            aux[g + i] = acc + sm;
        }
    }
    if (pending > 0.5) {
        let s = pending_step_at(item);
        var part = 0.0;
        for (var i = first; i < end; i += WORKGROUP) {
            part += aux[s + i] * (aux[g + i] - aux[gp + i]);
        }
        let sy = workgroup_sum(inv, vec4<f32>(part, 0.0, 0.0, 0.0)).x;
        if (sy > 1e-10) {
            var slot = 0u;
            if (count > 0u) {
                slot = (newest + 1u) % m;
            }
            for (var i = first; i < end; i += WORKGROUP) {
                aux[steps_at(item, slot) + i] = aux[s + i];
                aux[changes_at(item, slot) + i] = aux[g + i] - aux[gp + i];
            }
            newest = slot;
            count = min(count + 1u, m);
        }
        if (lid == 0u) {
            aux[sc + 4u] = 0.0;
        }
    } else if (pending < -0.5) {
        if (lid == 0u) {
            aux[sc + 4u] = 0.0;
        }
    }
    var big = 0.0;
    for (var i = first; i < end; i += WORKGROUP) {
        aux[gp + i] = aux[g + i];
        aux[d + i] = -aux[g + i];
        big = max(big, abs(aux[g + i]));
    }
    let largest = workgroup_max(inv, vec4<f32>(big)).x;
    var alpha: array<f32, MAX_HISTORY>;
    for (var a = 0u; a < count; a++) {
        let slot = (newest + m - a) % m;
        let s = steps_at(item, slot);
        let y = changes_at(item, slot);
        let dots = lbfgs_dots(inv, s, d, y, s);
        alpha[a] = dots.x / dots.y;
        for (var i = first; i < end; i += WORKGROUP) {
            aux[d + i] -= alpha[a] * aux[y + i];
        }
    }
    var gamma = 0.0;
    if (count > 0u) {
        let s = steps_at(item, newest);
        let y = changes_at(item, newest);
        let dots = lbfgs_dots(inv, s, y, y, y);
        gamma = dots.x / dots.y;
    } else if (largest > 0.0) {
        gamma = P.initial_step / largest;
    }
    for (var i = first; i < end; i += WORKGROUP) {
        aux[d + i] *= gamma;
    }
    for (var k = 0u; k < count; k++) {
        let a = count - 1u - k;
        let slot = (newest + m - a) % m;
        let s = steps_at(item, slot);
        let y = changes_at(item, slot);
        let dots = lbfgs_dots(inv, y, d, y, s);
        let beta = dots.x / dots.y;
        for (var i = first; i < end; i += WORKGROUP) {
            aux[d + i] += (alpha[a] - beta) * aux[s + i];
        }
    }
    if (largest > 0.0) {
        if (lbfgs_dots(inv, d, g, d, g).x >= 0.0) {
            count = 0u;
            for (var i = first; i < end; i += WORKGROUP) {
                aux[d + i] = -aux[g + i] * (P.initial_step / largest);
            }
        }
    }
    if (lid == 0u) {
        aux[sc + 1u] = f32(count);
        aux[sc + 2u] = f32(newest);
    }
}

// Configuration `cfg`'s collision gradient, and its constraints' if CONSTRAINED, into `grad`.
fn sample_gradient(cfg: u32, item: u32, lane: u32) {
    collision(cfg, item_world[item], P.w_world, P.w_self, P.margin, P.self_margin, true, lane);
    if (CONSTRAINED && lane == 0u) {
        _ = constraint_cost(cfg, item, true);
    }
}

// One lane group per collision sample: writes d(collision cost)/dq at that point of the curve, and
// the constraints' if CONSTRAINED.
@compute @workgroup_size(WORKGROUP)
fn traj_samples(inv: Invocation) {
    let lid = invocation_lane(inv);
    let per_item = (P.points - 3u) * P.samples;
    let at = lane_of(invocation_index(inv), P.n_items * per_item);
    let idx = at.x;
    let item = idx / per_item;
    let n = MAX_DOF;
    let sc = scalars_at(item);
    // A path whose optimization is over, or whose history reset left qbuf unchanged
    // (`pending < 0`), is left out; its lanes still meet at the barriers.
    let going = (!FRAMES_IN_AUX || at.z == 1u) && aux[over_at(item)] < 0.5 && aux[sc + 4u] >= -0.5;
    for (var j = 0u; j < n; j++) {
        grad[j] = 0.0;
    }
    if (going) {
        let span = (idx % per_item) / P.samples;
        let w = basis(sample_u(idx % P.samples));
        let base = (item * P.points + span) * n;
        for (var j = 0u; j < n; j++) {
            q[j] = w.x * qbuf[base + j] + w.y * qbuf[base + n + j] + w.z * qbuf[base + 2u * n + j] + w.w * qbuf[base + 3u * n + j];
        }
        if (!FRAMES_IN_AUX || at.y == 0u) {
            fk(at.x);
        }
        if (!FRAMES_IN_AUX) {
            sample_gradient(at.x, item, at.y);
        }
    }
    // Stored frames are read past the barrier by every lane of the configuration; a robot's
    // frames in registers keep the checks in the block above, where they compile as one.
    if (FRAMES_IN_AUX) {
        fk_barrier();
        if (going) {
            sample_gradient(at.x, item, at.y);
        }
    }
    group_grad(lid);
    if (going && at.z == 1u && at.y == 0u) {
        let sample = idx % per_item;
        for (var j = 0u; j < n; j++) {
            aux[item * lbfgs_stride() + sample * n + j] = grad[j];
        }
    }
}
