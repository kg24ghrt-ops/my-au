struct SsboA {
    data: array<f32>,
};
struct SsboB {
    data: array<f32>,
};
struct SsboC {
    data: array<f32>,
};
struct SsboOut {
    data: array<f32>,
};

@group(0) @binding(0) var<storage, read> a: SsboA;
@group(0) @binding(1) var<storage, read> b: SsboB;
@group(0) @binding(2) var<storage, read_write> out: SsboOut;
@group(0) @binding(3) var<storage, read> c: SsboC;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    out.data[idx] = a.data[idx] * b.data[idx] + c.data[0];
}
