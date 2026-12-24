// Subgroup lane and workgroup reductions (`LANES` invocations per configuration, or one workgroup
// per trajectory). Included by gpu.rs in place of lanes_workgroup.wgsl where full power-of-two
// subgroups in SHARED_LANES..=WORKGROUP are verified.

struct Invocation {
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
}

struct WorkgroupInvocation {
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) sg_count: u32,
}

// Linear index from subgroup coordinates for LANES > 1 so each configuration's lanes occupy an
// aligned slice of one subgroup regardless of how local_invocation_index maps to subgroup lanes.
// Single-lane pipelines take the early return so subgroup builtins fold away completely (using
// `select` kept them live and cost ~1.8% on two-hand and 399-sphere 1,000-target IK on RADV).
fn invocation_index(inv: Invocation) -> u32 {
    if (LANES == 1u) {
        return item_index(inv.gid, inv.nwg);
    }
    return (inv.wid.x + inv.wid.y * inv.nwg.x) * WORKGROUP + inv.sg_id * inv.sg_size + inv.sg_lane;
}

fn invocation_lane(inv: Invocation) -> u32 {
    if (LANES == 1u) {
        return 0u;
    }
    return inv.sg_lane;
}

// subgroupShuffleXor with masks 4, 2 and 1 stays inside each aligned 8-lane slice without crossing
// RDNA's 16-lane DPP row boundary (subgroupShuffleDown regressed small-batch Panda IK 2-4% on
// RADV) and gives every lane the reduced value.
fn group_collision(lid: u32, c: vec3<f32>) -> vec3<f32> {
    let lanes = LANES;
    if (lanes == 1u) {
        return c;
    }
    _ = lid;
    var r = c;
    if (lanes >= 8u) {
        let o = subgroupShuffleXor(r, 4u);
        r = vec3<f32>(r.x + o.x, min(r.y, o.y), min(r.z, o.z));
    }
    if (lanes >= 4u) {
        let o = subgroupShuffleXor(r, 2u);
        r = vec3<f32>(r.x + o.x, min(r.y, o.y), min(r.z, o.z));
    }
    if (lanes >= 2u) {
        let o = subgroupShuffleXor(r, 1u);
        r = vec3<f32>(r.x + o.x, min(r.y, o.y), min(r.z, o.z));
    }
    return r;
}

fn group_grad(lid: u32) {
    let lanes = LANES;
    if (lanes == 1u) {
        return;
    }
    _ = lid;
    for (var j = 0u; j < MAX_DOF; j++) {
        var v = grad[j];
        if (lanes >= 8u) { v += subgroupShuffleXor(v, 4u); }
        if (lanes >= 4u) { v += subgroupShuffleXor(v, 2u); }
        if (lanes >= 2u) { v += subgroupShuffleXor(v, 1u); }
        grad[j] = v;
    }
}

fn lead(lid: u32) {
    let lanes = LANES;
    if (lanes == 1u) {
        return;
    }
    let leader = lid & ~(lanes - 1u);
    for (var j = 0u; j < MAX_DOF; j++) {
        q[j] = subgroupShuffle(q[j], leader);
    }
}

// The component-wise sum of `v` over the workgroup, uniform in every invocation. Every invocation
// must call it.
fn workgroup_sum(inv: WorkgroupInvocation, v: vec4<f32>) -> vec4<f32> {
    let s = subgroupAdd(v);
    if (inv.sg_count == 1u) {
        return s;
    }
    workgroupBarrier();
    if (inv.sg_lane == 0u) {
        partial[inv.sg_id] = s;
    }
    workgroupBarrier();
    if (inv.lid == 0u) {
        var total = vec4<f32>(0.0);
        for (var i = 0u; i < inv.sg_count; i++) {
            total += partial[i];
        }
        reduced = total;
    }
    return workgroupUniformLoad(&reduced);
}

// The component-wise maximum of `v` over the workgroup, like workgroup_sum.
fn workgroup_max(inv: WorkgroupInvocation, v: vec4<f32>) -> vec4<f32> {
    let s = subgroupMax(v);
    if (inv.sg_count == 1u) {
        return s;
    }
    workgroupBarrier();
    if (inv.sg_lane == 0u) {
        partial[inv.sg_id] = s;
    }
    workgroupBarrier();
    if (inv.lid == 0u) {
        var hi = partial[0];
        for (var i = 1u; i < inv.sg_count; i++) {
            hi = max(hi, partial[i]);
        }
        reduced = hi;
    }
    return workgroupUniformLoad(&reduced);
}
