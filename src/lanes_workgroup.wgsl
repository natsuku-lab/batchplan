// Workgroup-memory lane and workgroup reductions (`LANES` invocations per configuration, or one
// workgroup per trajectory). Included by gpu.rs when subgroup lanes are unavailable or unverified.

struct Invocation {
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
}

struct WorkgroupInvocation {
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
}

fn invocation_index(inv: Invocation) -> u32 {
    return item_index(inv.gid, inv.nwg);
}

fn invocation_lane(inv: Invocation) -> u32 {
    return inv.lid;
}

// What the lanes of a configuration pass each other, STAGED joints a round in STAGES rounds: a
// robot's joints in one round where the adapter's workgroup memory holds a float per thread and
// joint (`staged_joints` in gpu.rs), as it does for most.
var<workgroup> grads: array<f32, WORKGROUP * STAGED>;

// Combines the lanes' collision() results: costs add, clearances take the minimum. Every lane gets
// the total.
fn group_collision(lid: u32, c: vec3<f32>) -> vec3<f32> {
    let lanes = LANES;
    if (lanes == 1u) {
        return c;
    }
    workgroupBarrier();
    partial[lid] = vec4<f32>(c, 0.0);
    workgroupBarrier();
    for (var stride = lanes / 2u; stride > 0u; stride >>= 1u) {
        if ((lid & (lanes - 1u)) < stride) {
            let o = partial[lid + stride];
            let m = partial[lid];
            partial[lid] = vec4<f32>(m.x + o.x, min(m.y, o.y), min(m.z, o.z), 0.0);
        }
        workgroupBarrier();
    }
    return partial[lid & ~(lanes - 1u)].xyz;
}

// Sums the lanes' partial gradients in `grad`; every lane gets the total. A round past the joints'
// end reads the last joint again and writes nothing; its indices are clamped as well as guarded,
// because a constant index past an array's end does not validate even where it is never reached.
fn group_grad(lid: u32) {
    let lanes = LANES;
    if (lanes == 1u) {
        return;
    }
    for (var c = 0u; c < STAGES; c++) {
        let base = c * STAGED;
        workgroupBarrier();
        for (var j = 0u; j < STAGED; j++) {
            grads[lid * STAGED + j] = grad[min(base + j, MAX_DOF - 1u)];
        }
        workgroupBarrier();
        for (var stride = lanes / 2u; stride > 0u; stride >>= 1u) {
            if ((lid & (lanes - 1u)) < stride) {
                for (var j = 0u; j < STAGED; j++) {
                    grads[lid * STAGED + j] += grads[(lid + stride) * STAGED + j];
                }
            }
            workgroupBarrier();
        }
        let first = (lid & ~(lanes - 1u)) * STAGED;
        for (var j = 0u; j < STAGED; j++) {
            if (base + j < MAX_DOF) {
                grad[min(base + j, MAX_DOF - 1u)] = grads[first + j];
            }
        }
    }
}

// Gives every lane of a configuration the configuration its first lane has in `q`.
fn lead(lid: u32) {
    let lanes = LANES;
    if (lanes == 1u) {
        return;
    }
    for (var c = 0u; c < STAGES; c++) {
        let base = c * STAGED;
        workgroupBarrier();
        if ((lid & (lanes - 1u)) == 0u) {
            for (var j = 0u; j < STAGED; j++) {
                grads[lid * STAGED + j] = q[min(base + j, MAX_DOF - 1u)];
            }
        }
        workgroupBarrier();
        let first = (lid & ~(lanes - 1u)) * STAGED;
        for (var j = 0u; j < STAGED; j++) {
            if (base + j < MAX_DOF) {
                q[min(base + j, MAX_DOF - 1u)] = grads[first + j];
            }
        }
    }
}

// The component-wise sum of `v` over the workgroup, uniform in every invocation. Every invocation
// must call it.
fn workgroup_sum(inv: WorkgroupInvocation, v: vec4<f32>) -> vec4<f32> {
    let lid = inv.lid;
    partial[lid] = v;
    workgroupBarrier();
    for (var stride = WORKGROUP / 2u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            partial[lid] += partial[lid + stride];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        reduced = partial[0];
    }
    return workgroupUniformLoad(&reduced);
}

// The component-wise maximum of `v` over the workgroup, like workgroup_sum.
fn workgroup_max(inv: WorkgroupInvocation, v: vec4<f32>) -> vec4<f32> {
    let lid = inv.lid;
    partial[lid] = v;
    workgroupBarrier();
    for (var stride = WORKGROUP / 2u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            partial[lid] = max(partial[lid], partial[lid + stride]);
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        reduced = partial[0];
    }
    return workgroupUniformLoad(&reduced);
}
