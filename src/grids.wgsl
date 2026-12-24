// Distance grids on the GPU: what a depth image says about each point of a grid, fusing images
// into an occupancy map's log-odds, and the exact squared distance transform. Mirrors sdf.rs:
// `DepthImage::classify`, `depth_occupancy`, `integrate`, `squared_edt`, `Line`, `meet` and
// `finish`. The transform is integer arithmetic and matches the CPU exactly, and the CPU computes
// the table that finishes each value (`finishing_table`). Projections are floating
// point, so a point that projects within rounding of a pixel's edge or of a reading's depth may be
// classified differently.
//
// Generated before this file: `GridParams`, `WORKGROUP`, and sdf.rs's `HIT`, `MISS`, `CLAMP_LO`,
// `CLAMP_HI`, `UNOBSERVED`, `SHADOWED` and `OCCLUDED`. `HIT` and `MISS` are overrides, which the
// pipeline of `map_update` for one image's say (`Weighing::Latest`) sets to sdf.rs's
// `LATEST_HIT` and `LATEST_MISS`.

@group(0) @binding(0) var<uniform> G: GridParams;
// Per pixel, row by row: the depth reading (0 without one). The robot mask: one bit per pixel,
// whether its reading is the robot's (`RobotMask::on_robot`), then from the next word on one bit
// per grid point, x fastest: whether the point is inside the robot (`RobotMask::inside`).
@group(0) @binding(1) var<storage, read> depth: array<f32>;
@group(0) @binding(2) var<storage, read> robot: array<u32>;
// One bit per grid point, x fastest: the occupancy the transform reads, or the points a map's
// readings hit.
@group(0) @binding(3) var<storage, read_write> bits: array<atomic<u32>>;
// Squared distances, in voxels, to the nearest occupied and the nearest free point: the x pass
// writes `to_*`, the y pass `next_*`, and the z pass each point's distance to the other kind into
// `to_solid`.
@group(0) @binding(4) var<storage, read_write> to_solid: array<u32>;
@group(0) @binding(5) var<storage, read_write> to_free: array<u32>;
@group(0) @binding(6) var<storage, read_write> next_solid: array<u32>;
@group(0) @binding(7) var<storage, read_write> next_free: array<u32>;
// Each line's envelope (`Line` in sdf.rs), entry `k` of line `l` at `k * G.lines + l`: the root
// in the low half, where it starts in the high half.
@group(0) @binding(8) var<storage, read_write> envelope: array<u32>;
// A map's log-odds (`OccupancyMap`), four points per word, little end first.
@group(0) @binding(9) var<storage, read_write> log_odds: array<u32>;
// `finishing_table` in sdf.rs: per squared distance, a free point's value in the low half and an
// occupied point's in the high half.
@group(0) @binding(10) var<storage, read> table: array<u32>;

const FAR: u32 = 0xffffffffu;
// What `finish` stores for every point of a grid of one kind, which has no distances: half-float
// NaNs, which no distance is (`sdf::ALL_FREE`, `sdf::ALL_OCCUPIED`).
const ALL_FREE: u32 = 0xfffeu;
const ALL_OCCUPIED: u32 = 0xffffu;

const UNSEEN: u32 = 0u;
const FREE: u32 = 1u;
const SURFACE: u32 = 2u;
const HIDDEN: u32 = 3u;
const SHADOW: u32 = 4u;
const NEAR: u32 = 5u;

// `G.behind`, as `Occlusion` in sdf.rs.
const BEHIND_FREE: u32 = 0u;
const BEHIND_OCCUPIED: u32 = 1u;
const BEHIND_OCCUPIED_EXCEPT_SHADOW: u32 = 2u;
const BEHIND_BAND: u32 = 3u;

fn invocation(gid: vec3<u32>, groups: vec3<u32>) -> u32 {
    return gid.x + gid.y * groups.x * WORKGROUP;
}

fn grid_point(n: u32) -> vec3<f32> {
    let i = vec3<u32>(n % G.nx, n / G.nx % G.ny, n / (G.nx * G.ny));
    return G.origin.xyz + vec3<f32>(i) * G.origin.w;
}

fn nearest(p: vec3<f32>) -> u32 {
    let top = vec3<f32>(f32(G.nx - 1u), f32(G.ny - 1u), f32(G.nz - 1u));
    let i = vec3<u32>(clamp(floor((p - G.origin.xyz) / G.origin.w + 0.5), vec3<f32>(0.0), top));
    return i.x + G.nx * (i.y + G.ny * i.z);
}

fn is_set(n: u32) -> bool {
    return ((atomicLoad(&bits[n >> 5u]) >> (n & 31u)) & 1u) == 1u;
}

// Whether pixel `i`'s reading is the robot's, for an image with a mask.
fn on_robot(i: u32) -> bool {
    return ((robot[i >> 5u] >> (i & 31u)) & 1u) == 1u;
}

// Camera-space position of grid point `(0, iy, iz)`.
fn row_in_camera(iy: u32, iz: u32) -> vec3<f32> {
    let p = G.origin.xyz + vec3<f32>(0.0, f32(iy), f32(iz)) * G.origin.w;
    let d = p - G.camera.xyz;
    return vec3<f32>(dot(G.to_camera0.xyz, d), dot(G.to_camera1.xyz, d), dot(G.to_camera2.xyz, d));
}

// What the image shows of a point at camera-space coordinates `c` (`DepthImage::sees`).
fn sees_cam(c: vec3<f32>) -> u32 {
    let half = 0.5 * G.origin.w;
    if c.z <= 0.0 {
        return UNSEEN;
    }
    let u = floor(G.intrinsics.x * c.x / c.z + G.intrinsics.z + 0.5);
    let v = floor(G.intrinsics.y * c.y / c.z + G.intrinsics.w + 0.5);
    if u < 0.0 || v < 0.0 || u >= f32(G.width) || v >= f32(G.height) {
        return UNSEEN;
    }
    let i = u32(v) * G.width + u32(u);
    let z = depth[i];
    if z <= 0.0 {
        return UNSEEN;
    }
    if G.has_robot == 1u {
        if on_robot(i) {
            return select(SHADOW, FREE, c.z < z - half);
        }
    }
    if c.z < z - half {
        return FREE;
    }
    if c.z <= z + half {
        return SURFACE;
    }
    if c.z <= z + half + G.band {
        return NEAR;
    }
    return HIDDEN;
}

// One word of occupancy bits for `SdfGrid::from_depth`; `depth_hits` adds the readings' points.
@compute @workgroup_size(WORKGROUP)
fn depth_occupancy(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let w = invocation(gid, groups);
    if w >= (G.points + 31u) / 32u {
        return;
    }
    var robot_word = 0u;
    if G.has_robot == 1u {
        let first = (G.width * G.height + 31u) / 32u;
        robot_word = robot[first + w];
    }
    var word = 0u;
    for (var b = 0u; b < 32u; b++) {
        let n = w * 32u + b;
        if n >= G.points {
            break;
        }
        let d = grid_point(n) - G.camera.xyz;
        let c = vec3<f32>(dot(G.to_camera0.xyz, d), dot(G.to_camera1.xyz, d), dot(G.to_camera2.xyz, d));
        var seen = sees_cam(c);
        if (seen == NEAR || seen == HIDDEN || seen == SHADOW || seen == UNSEEN)
            && ((robot_word >> b) & 1u) == 1u {
            seen = FREE;
        }
        let hidden_solid = seen == HIDDEN && G.behind != BEHIND_FREE && G.behind != BEHIND_BAND;
        let shadow_solid = seen == SHADOW && G.behind == BEHIND_OCCUPIED;
        if seen == SURFACE || seen == NEAR || hidden_solid || shadow_solid {
            word |= 1u << b;
        }
    }
    atomicStore(&bits[w], word);
}

// Sets the bit of the grid point holding each reading off the robot. Maps take no readings
// beyond their edge.
@compute @workgroup_size(WORKGROUP)
fn depth_hits(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = invocation(gid, groups);
    if i >= G.width * G.height {
        return;
    }
    let z = depth[i];
    if z <= 0.0 || (G.has_robot == 1u && on_robot(i)) {
        return;
    }
    let uv = vec2<f32>(f32(i % G.width), f32(i / G.width));
    let x = (uv.x - G.intrinsics.z) / G.intrinsics.x * z;
    let y = (uv.y - G.intrinsics.w) / G.intrinsics.y * z;
    let p = G.from_camera0.xyz * x + G.from_camera1.xyz * y + G.from_camera2.xyz * z + G.camera.xyz;
    if G.map == 1u {
        let half = 0.5 * G.origin.w;
        let hi = G.origin.xyz + vec3<f32>(f32(G.nx - 1u), f32(G.ny - 1u), f32(G.nz - 1u)) * G.origin.w + half;
        if any(p < G.origin.xyz - half) || any(p >= hi) {
            return;
        }
    }
    let n = nearest(p);
    atomicOr(&bits[n >> 5u], 1u << (n & 31u));
}

// Updates four points of a map: hits (classified at a reading or holding a reading's point) and
// misses (classified free), clamped.
@compute @workgroup_size(WORKGROUP)
fn map_update(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let w = invocation(gid, groups);
    if w >= (G.points + 3u) / 4u {
        return;
    }
    let n0 = w * 4u;
    let nxy = G.nx * G.ny;
    var ix = n0 % G.nx;
    var iy = (n0 / G.nx) % G.ny;
    var iz = n0 / nxy;
    let dc_dx = vec3<f32>(G.to_camera0.x, G.to_camera1.x, G.to_camera2.x) * G.origin.w;
    var c_row = row_in_camera(iy, iz);
    // Four divides 32, so all four voxels in this word share one bitset word in `robot` and `bits`.
    var robot_word = 0u;
    if G.has_robot == 1u {
        let first = (G.width * G.height + 31u) / 32u;
        robot_word = robot[first + (n0 >> 5u)];
    }
    let hit_word = atomicLoad(&bits[n0 >> 5u]);
    var word = log_odds[w];
    for (var b = 0u; b < 4u; b++) {
        let n = n0 + b;
        if n >= G.points {
            break;
        }
        var seen = sees_cam(c_row + f32(ix) * dc_dx);
        let bit = n & 31u;
        if (seen == NEAR || seen == HIDDEN || seen == SHADOW || seen == UNSEEN)
            && ((robot_word >> bit) & 1u) == 1u {
            seen = FREE;
        }
        let shift = 8u * b;
        var l = i32(word << (24u - shift)) >> 24u;
        let hit = ((hit_word >> bit) & 1u) == 1u || seen == SURFACE;
        if hit || seen == FREE {
            let step = select(MISS, HIT, hit);
            if l == UNOBSERVED || l == SHADOWED || l == OCCLUDED {
                l = 0;
            }
            l = clamp(l + step, CLAMP_LO, CLAMP_HI);
            word = (word & ~(0xffu << shift)) | ((u32(l) & 0xffu) << shift);
        } else if seen == SHADOW && l == UNOBSERVED {
            // Only the robot hides it: noted, until an image observes it or another surface hides
            // it.
            word = (word & ~(0xffu << shift)) | ((u32(SHADOWED) & 0xffu) << shift);
        } else if seen == HIDDEN && (l == UNOBSERVED || l == SHADOWED) {
            word = (word & ~(0xffu << shift)) | ((u32(OCCLUDED) & 0xffu) << shift);
        }
        ix += 1u;
        if ix == G.nx {
            ix = 0u;
            iy += 1u;
            if iy == G.ny {
                iy = 0u;
                iz += 1u;
            }
            c_row = row_in_camera(iy, iz);
        }
    }
    log_odds[w] = word;
}

// The first position at which the parabola rooted at `q` is at most the one rooted at `p < q`.
fn meet(p: u32, fp: u32, q: u32, fq: u32) -> i32 {
    let num = i32(fq + q * q) - i32(fp + p * p);
    let den = i32(2u * (q - p));
    return num / den + select(0, 1, num % den > 0);
}

// Point `i` of the pass's input for sites `site` (0 occupied, 1 free).
fn height(site: u32, i: u32) -> u32 {
    switch G.axis {
        case 0u: {
            return select(FAR, 0u, is_set(i) == (site == 0u));
        }
        case 1u: {
            return select(to_free[i], to_solid[i], site == 0u);
        }
        default: {
            return select(next_free[i], next_solid[i], site == 0u);
        }
    }
}

// One axis of the distance transform: each invocation runs Felzenszwalb and Huttenlocher's lower
// envelope of parabolas along one line of points, for both kinds of site.
@compute @workgroup_size(WORKGROUP)
fn edt_pass(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let line = invocation(gid, groups);
    if line >= G.lines {
        return;
    }
    var n: u32;
    var stride: u32;
    var base: u32;
    switch G.axis {
        case 0u: {
            n = G.nx;
            stride = 1u;
            base = line * G.nx;
        }
        case 1u: {
            n = G.ny;
            stride = G.nx;
            base = line % G.nx + line / G.nx * G.nx * G.ny;
        }
        default: {
            n = G.nz;
            stride = G.nx * G.ny;
            base = line;
        }
    }
    for (var site = 0u; site < 2u; site++) {
        var top = 0u;
        for (var q = 0u; q < n; q++) {
            let fq = height(site, base + q * stride);
            if fq == FAR {
                continue;
            }
            var s = 0u;
            while top > 0u {
                let entry = envelope[(top - 1u) * G.lines + line];
                let p = entry & 0xffffu;
                s = u32(clamp(meet(p, height(site, base + p * stride), q, fq), 0, i32(n)));
                if s > entry >> 16u {
                    break;
                }
                top--;
                s = 0u;
            }
            envelope[top * G.lines + line] = q | s << 16u;
            top++;
        }
        var k = 0u;
        var root = envelope[line] & 0xffffu;
        for (var x = 0u; x < n; x++) {
            let i = base + x * stride;
            var d = FAR;
            if top > 0u {
                while k + 1u < top {
                    let next = envelope[(k + 1u) * G.lines + line];
                    if next >> 16u > x {
                        break;
                    }
                    k++;
                    root = next & 0xffffu;
                }
                let dx = select(root - x, x - root, x > root);
                d = dx * dx + height(site, base + root * stride);
            }
            switch G.axis {
                case 0u: {
                    if site == 0u {
                        to_solid[i] = d;
                    } else {
                        to_free[i] = d;
                    }
                }
                case 1u: {
                    if site == 0u {
                        next_solid[i] = d;
                    } else {
                        next_free[i] = d;
                    }
                }
                default: {
                    if is_set(i) != (site == 0u) {
                        to_solid[i] = d;
                    }
                }
            }
        }
    }
}

// The stored values of two points, as half floats, into `to_free`.
@compute @workgroup_size(WORKGROUP)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let w = invocation(gid, groups);
    if w >= (G.points + 1u) / 2u {
        return;
    }
    var word = 0u;
    for (var b = 0u; b < 2u; b++) {
        let n = w * 2u + b;
        if n >= G.points {
            break;
        }
        // With no point of the other kind anywhere there is no distance to look up, and `FAR` is
        // no index into the table: the value says which kind, and the host refuses the grid.
        let squared = to_solid[n];
        var value = select(ALL_FREE, ALL_OCCUPIED, is_set(n));
        if squared != FAR {
            let entry = table[squared];
            value = select(entry & 0xffffu, entry >> 16u, is_set(n));
        }
        word |= value << (16u * b);
    }
    to_free[w] = word;
}
