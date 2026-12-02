//! The patches of a 3×3 convolution with stride 2 and padding 1 over
//! channel-last activations: `input` is `[n, h, w, c]` and each output row,
//! one per output position, holds the patch as `[ky, kx, c]`, zero outside.

struct Info {
    n: u32,
    h: u32,
    w: u32,
    c: u32,
    oh: u32,
    ow: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> patches: array<f32>; // [n * oh * ow, 9 * c]

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let idx = (wg.y * grid.x + wg.x) * 256u + lid.x;
    let per_image = info.oh * info.ow;
    if (idx >= info.n * per_image * 9u * info.c) { return; }
    let ch = idx % info.c;
    let k = (idx / info.c) % 9u;
    let p = (idx / (9u * info.c)) % per_image;
    let n = idx / (9u * info.c * per_image);
    let iy = i32(2u * (p / info.ow) + k / 3u) - 1;
    let ix = i32(2u * (p % info.ow) + k % 3u) - 1;
    var value = 0.0;
    if (iy >= 0 && iy < i32(info.h) && ix >= 0 && ix < i32(info.w)) {
        value = input[((n * info.h + u32(iy)) * info.w + u32(ix)) * info.c + ch];
    }
    patches[idx] = value;
}
