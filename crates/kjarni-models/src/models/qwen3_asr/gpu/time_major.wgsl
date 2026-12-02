//! `[n, freq, time, c]` to `[n, time, freq, c]`: one row of features per time
//! step, frequency-major, as conv_out's reordered columns read them.

struct Info {
    n: u32,
    freq: u32,
    time: u32,
    c: u32,
}

@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let idx = (wg.y * grid.x + wg.x) * 256u + lid.x;
    if (idx >= info.n * info.freq * info.time * info.c) { return; }
    let ch = idx % info.c;
    let f = (idx / info.c) % info.freq;
    let t = (idx / (info.c * info.freq)) % info.time;
    let n = idx / (info.c * info.freq * info.time);
    output[idx] = input[((n * info.freq + f) * info.time + t) * info.c + ch];
}
