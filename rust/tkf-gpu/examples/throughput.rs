//! Time the GPU against `tkf-align` on random pairs:
//! `cargo run --release -p tkf-gpu --example throughput -- [pairs] [length]`.

use std::time::Instant;
use tkf_align::Machine;
use tkf_core::subst::{lg08, GtrFactor};
use tkf_gpu::{Gpu, Model, Output, Pair};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1).map(|a| a.parse::<usize>());
    let n_pairs = args.next().transpose()?.unwrap_or(64);
    let length = args.next().transpose()?.unwrap_or(300);

    let (s, pi) = lg08();
    let sub = GtrFactor::new(&s, &pi)?.transition(1.0);
    let trans = tkf_core::tkf92_trans(0.0311, 0.0317, 1.0, 0.674);
    let machine = Machine::new(
        trans.iter().flatten().map(|p| p.ln()).collect(),
        &[0, 1, 2, 3, 4],
    )?;
    let model = [Model::new(&machine, &sub, &pi)?];
    let mut state = 1_u64;
    let mut sequence = || -> Vec<usize> {
        (0..length)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                (state >> 33) as usize % 20
            })
            .collect()
    };
    let sequences: Vec<_> = (0..n_pairs).map(|_| (sequence(), sequence())).collect();
    let pairs: Vec<Pair> = sequences
        .iter()
        .map(|(x, y)| Pair { x, y, model: 0 })
        .collect();

    let gpu = pollster::block_on(Gpu::new())?;
    println!("{} ({:?})", gpu.info().name, gpu.info().backend);
    println!("{n_pairs} pairs of {length} by {length}, TKF92");
    let cells = (n_pairs * (length + 1) * (length + 1)) as f64;
    let report = |what: &str, seconds: f64| {
        println!(
            "{what:34} {:9.1} ms  {:7.1} Mcell/s",
            1e3 * seconds,
            cells / seconds / 1e6
        );
    };
    // The first call compiles the shader.
    for round in ["first", "again"] {
        let start = Instant::now();
        pollster::block_on(gpu.log_probs(&model, &pairs))?;
        report(
            &format!("log-likelihood, {round}"),
            start.elapsed().as_secs_f64(),
        );
        let start = Instant::now();
        pollster::block_on(gpu.forward_backward(&model, &pairs, Output::Matches))?;
        report(
            &format!("forward-backward, {round}"),
            start.elapsed().as_secs_f64(),
        );
    }
    let timed = n_pairs.min(8);
    let start = Instant::now();
    for (x, y) in &sequences[..timed] {
        tkf_align::align(&machine, x, y, &sub, &pi)?;
    }
    let all = start.elapsed().as_secs_f64() * n_pairs as f64 / timed as f64;
    report("tkf-align, one CPU core, f64", all);
    Ok(())
}
