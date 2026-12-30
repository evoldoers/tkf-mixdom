// Batched pair-HMM forward-backward, one dispatch per anti-diagonal.
//
// Every weight in the lattice is a mantissa in [1, 2) and an i32 power of two
// of its own. Moving a weight to another exponent multiplies by a power of
// two, which is exact, so scaling adds no rounding. A term is dropped only
// from a sum in which another term is 2^126 times larger. There is no log, no
// exp and no reduction over the diagonal.
//
// The exponent belongs to the state and not to the cell because the states of
// one cell need not stay comparable: in a mixture of machines that cannot
// reach each other, the one that wins in the end may be thousands of nats
// behind on the way.
//
// N, A1 and POST are substituted by the host: the state count, the alphabet
// size plus one for the wildcard, and the words stored per cell of the output.

const N: u32 = $N;
const A1: u32 = $A1;
const POST: u32 = $POST;
const CELL: u32 = 2u * N;     // N mantissas, then N exponents
const DEAD: i32 = -0x40000000; // the exponent of zero
const START: u32 = 0u;
const MATCH: u32 = 1u;
const INSERT: u32 = 2u;
const DELETE: u32 = 3u;
const END: u32 = 4u;

struct Batch {
    rows: u32,      // rows per pair in the backward and count buffers
    pad: u32,
    ring: u32,      // 1: keep three diagonals of the forward table, not all
    n_pairs: u32,
}

struct Step {
    k: u32,         // the anti-diagonal
    first_row: u32, // the first row any pair has on it
    n_rows: u32,
    pad: u32,
}

struct Pair {
    lx: u32,
    ly: u32,
    x: u32,         // offsets into `ints`
    y: u32,
    model: u32,     // offset into `weights`
    fwd: u32,       // offset into `fwd`, in words
    post: u32,      // offset into `post`, in words
    pad: u32,
}

@group(0) @binding(0) var<uniform> batch: Batch;
@group(0) @binding(1) var<uniform> sweep: Step;
@group(0) @binding(2) var<storage, read> pairs: array<Pair>;
@group(0) @binding(3) var<storage, read> ints: array<u32>;          // N state types, N classes, residues
@group(0) @binding(4) var<storage, read> weights: array<vec2<f32>>; // per model: transitions, then emissions
@group(0) @binding(5) var<storage, read_write> fwd: array<u32>;
@group(0) @binding(6) var<storage, read_write> bwd: array<u32>;     // three diagonals
@group(0) @binding(7) var<storage, read_write> post: array<u32>;    // per pair: P(x, y) as mantissa and exponent, then the posteriors
@group(0) @binding(8) var<storage, read_write> counts: array<f32>;  // per pair and row, N x N

// The number m * 2^e. Zero is (0, DEAD).
struct Num {
    m: f32,
    e: i32,
}

// 2^e, and 0 below the normal range.
fn pow2(e: i32) -> f32 {
    return bitcast<f32>(u32(clamp(e, -127, 127) + 127) << 23u);
}

// sum + m * 2^e, for a nonzero m
fn plus(sum: Num, m: f32, e: i32) -> Num {
    if e > sum.e { return Num(sum.m * pow2(sum.e - e) + m, e); }
    return Num(sum.m + m * pow2(e - sum.e), sum.e);
}

// The same number with its mantissa in [1, 2)
fn normal(v: Num) -> Num {
    if v.m == 0.0 { return Num(0.0, DEAD); }
    let shift = i32((bitcast<u32>(v.m) >> 23u) & 255u) - 127;
    return Num(v.m * pow2(-shift), v.e + shift);
}

fn state_type(v: u32) -> u32 { return ints[v]; }

// A mantissa in [1, 2] and an exponent, or (0, 0)
fn transition(model: u32, u: u32, v: u32) -> vec2<f32> { return weights[model + u * N + v]; }

// Emission of state v at (i, j), as a transition is given. Residues are read
// only for the sequences the state advances in.
fn emission(p: Pair, i: u32, j: u32, v: u32) -> vec2<f32> {
    var at = p.model + N * N + ints[N + v] * A1 * (A1 + 2u);
    let t = state_type(v);
    if t == MATCH {
        at += ints[p.x + i - 1u] * A1 + ints[p.y + j - 1u];
    } else if t == INSERT {
        at += A1 * A1 + ints[p.y + j - 1u];
    } else {
        at += A1 * (A1 + 1u) + ints[p.x + i - 1u];
    }
    return weights[at];
}

fn fwd_cell(p: Pair, i: u32, j: u32) -> u32 {
    if batch.ring == 1u {
        return p.fwd + (((i + j) % 3u) * (p.lx + 1u) + i) * CELL;
    }
    return p.fwd + (i * (p.ly + 1u) + j) * CELL;
}

fn bwd_cell(pair: u32, i: u32, k: u32) -> u32 {
    return ((pair * 3u + k % 3u) * batch.rows + i) * CELL;
}

fn load_fwd(cell: u32, u: u32) -> Num {
    return Num(bitcast<f32>(fwd[cell + u]), bitcast<i32>(fwd[cell + N + u]));
}

@compute @workgroup_size(64)
fn forward(@builtin(global_invocation_id) id: vec3<u32>) {
    let pair = id.x / sweep.n_rows;
    if pair >= batch.n_pairs { return; }
    let p = pairs[pair];
    let i = sweep.first_row + id.x % sweep.n_rows;
    let k = sweep.k;
    if i > p.lx || i > k || k - i > p.ly { return; }
    let j = k - i;
    let here = fwd_cell(p, i, j);

    for (var v = 0u; v < N; v++) {
        let t = state_type(v);
        var w = Num(0.0, DEAD);
        if k == 0u {
            if t == START { w = Num(1.0, 0); }
        } else if (t == MATCH && i > 0u && j > 0u) || (t == INSERT && j > 0u)
                || (t == DELETE && i > 0u) {
            let from_cell = fwd_cell(p, i - u32(t != INSERT), j - u32(t != DELETE));
            for (var u = 0u; u < N; u++) {
                let f = load_fwd(from_cell, u);
                let a = transition(p.model, u, v);
                if f.m > 0.0 && a.x > 0.0 { w = plus(w, f.m * a.x, f.e + i32(a.y)); }
            }
            let e = emission(p, i, j, v);
            w = normal(Num(w.m * e.x, w.e + i32(e.y)));
        }
        fwd[here + v] = bitcast<u32>(w.m);
        fwd[here + N + v] = bitcast<u32>(w.e);
    }

    if i == p.lx && j == p.ly {
        // P(x, y): the silent step into End.
        var z = Num(0.0, DEAD);
        for (var u = 0u; u < N; u++) {
            let f = load_fwd(here, u);
            for (var v = 0u; v < N; v++) {
                let a = transition(p.model, u, v);
                if state_type(v) == END && f.m > 0.0 && a.x > 0.0 {
                    z = plus(z, f.m * a.x, f.e + i32(a.y));
                }
            }
        }
        z = normal(z);
        post[p.post] = bitcast<u32>(z.m);
        post[p.post + 1u] = bitcast<u32>(z.e);
    }
}

@compute @workgroup_size(64)
fn backward(@builtin(global_invocation_id) id: vec3<u32>) {
    let pair = id.x / sweep.n_rows;
    if pair >= batch.n_pairs { return; }
    let p = pairs[pair];
    let i = sweep.first_row + id.x % sweep.n_rows;
    let k = sweep.k;
    if i > p.lx || i > k || k - i > p.ly { return; }
    let j = k - i;
    let z = Num(bitcast<f32>(post[p.post]), bitcast<i32>(post[p.post + 1u]));
    if z.m == 0.0 { return; }

    let here = fwd_cell(p, i, j);
    let row_counts = (pair * batch.rows + i) * N * N;

    // next[v]: emission times backward weight where entering v leads.
    var next: array<Num, N>;
    for (var v = 0u; v < N; v++) {
        let t = state_type(v);
        next[v] = Num(0.0, DEAD);
        if i == p.lx && j == p.ly {
            if t == END { next[v] = Num(1.0, 0); }
        } else if (t == MATCH && i < p.lx && j < p.ly) || (t == INSERT && j < p.ly)
                || (t == DELETE && i < p.lx) {
            let di = u32(t != INSERT);
            let dj = u32(t != DELETE);
            let to_cell = bwd_cell(pair, i + di, k + di + dj);
            let e = emission(p, i + di, j + dj, v);
            next[v] = Num(bitcast<f32>(bwd[to_cell + v]) * e.x,
                          bitcast<i32>(bwd[to_cell + N + v]) + i32(e.y));
        }
    }

    // Transition counts, the backward weights of this cell, and posteriors. A
    // row of a pair has one cell on each diagonal, so its counts have one
    // writer at a time. What a count or a posterior scales by is applied last
    // and once: the product is a probability, so it cannot overflow.
    let slot = bwd_cell(pair, i, k);
    let out = p.post + 2u + (i * (p.ly + 1u) + j) * POST;
    var matched = 0.0;
    for (var u = 0u; u < N; u++) {
        let f = load_fwd(here, u);
        var b = Num(0.0, DEAD);
        for (var v = 0u; v < N; v++) {
            let a = transition(p.model, u, v);
            if next[v].m > 0.0 && a.x > 0.0 {
                let m = a.x * next[v].m;
                let e = i32(a.y) + next[v].e;
                b = plus(b, m, e);
                if f.m > 0.0 {
                    counts[row_counts + u * N + v] += f.m * m / z.m * pow2(f.e + e - z.e);
                }
            }
        }
        b = normal(b);
        bwd[slot + u] = bitcast<u32>(b.m);
        bwd[slot + N + u] = bitcast<u32>(b.e);

        var prob = 0.0;
        if f.m > 0.0 && b.m > 0.0 { prob = f.m * b.m / z.m * pow2(f.e + b.e - z.e); }
        if POST == 1u {
            if state_type(u) == MATCH { matched += prob; }
        } else {
            post[out + u] = bitcast<u32>(prob);
        }
    }
    if POST == 1u { post[out] = bitcast<u32>(matched); }
}
