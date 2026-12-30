//! Run the shader on whatever GPU there is, and hold it to the reference
//! vectors and to `tkf-align`'s `f64` sweep.
//!
//! With no adapter these tests say so and pass, so that `cargo test` works on
//! any machine. Set `TKF_GPU_REQUIRED=1` where one must exist, as CI does with
//! a software Vulkan driver, and its absence is a failure.

use serde_json::Value;
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};
use tkf_align::{Machine, Posteriors};
use tkf_core::subst::{lg08, GtrFactor};
use tkf_gpu::{wgpu, Error, Gpu, Model, Output, Pair, PairResult};

/// Tolerances for `f32`, two to seven times the worst values measured on an
/// NVIDIA card, 1.5e-5, 5.6e-6 and 8.5e-4, all on the 300 and 400 residue
/// pairs. The counts there run to hundreds.
const LOG_PROB_TOL: f64 = 1e-4;
const POSTERIOR_TOL: f64 = 2e-5;
const COUNT_TOL: f64 = 2e-3;

/// Run a test with the GPU to itself, on a thread that ends before the next
/// test starts.
///
/// The harness runs tests side by side, and NVIDIA's driver can hang when one
/// thread destroys a device while another uses a second one. Nor does the
/// harness wait for a test's own thread to finish, so without the inner thread
/// the process could exit while the driver was still cleaning up after it.
fn on_gpu(test: impl FnOnce(Gpu) + Send) {
    static TURN: Mutex<()> = Mutex::new(());
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let run = || match pollster::block_on(Gpu::new()) {
        Ok(gpu) => {
            eprintln!("running on {} ({:?})", gpu.info().name, gpu.info().backend);
            test(gpu);
        }
        Err(e) if std::env::var_os("TKF_GPU_REQUIRED").is_some() => panic!("{e}"),
        Err(e) => eprintln!("SKIPPED: {e}"),
    };
    let ended = std::thread::scope(|scope| scope.spawn(run).join());
    drop(turn);
    if let Err(panic) = ended {
        std::panic::resume_unwind(panic);
    }
}

/// The same card with no more than WebGPU promises, or less than that.
fn limited(limits: wgpu::Limits) -> Gpu {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    pollster::block_on(async {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .unwrap();
        Gpu::with_adapter(&adapter, limits).await.unwrap()
    })
}

/// A small generator, so that the sequences are the same everywhere.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn pick(&mut self, p: &[f64]) -> usize {
        let mut u = self.uniform() * p.iter().sum::<f64>();
        p.iter()
            .position(|&q| {
                u -= q;
                u < 0.0
            })
            .unwrap_or(p.len() - 1)
    }

    fn sequence(&mut self, n: usize, pi: &[f64]) -> Vec<usize> {
        (0..n).map(|_| self.pick(pi)).collect()
    }

    fn descendant(&mut self, x: &[usize], sub: &[f64]) -> Vec<usize> {
        let a = sub.len().isqrt();
        x.iter().map(|&r| self.pick(&sub[r * a..][..a])).collect()
    }
}

fn tkf92(t: f64) -> Machine {
    let log = |p: f64| if p > 0.0 { p.ln() } else { f64::NEG_INFINITY };
    let trans = tkf_core::tkf92_trans(0.0311, 0.0317, t, 0.674);
    let flat = trans.iter().flatten().map(|&p| log(p)).collect();
    Machine::new(flat, &[0, 1, 2, 3, 4]).unwrap()
}

/// The worst disagreement in the log-likelihood, the posteriors and the counts.
#[derive(Debug, Clone, Copy, Default)]
struct Gap {
    log_prob: f64,
    posterior: f64,
    count: f64,
}

impl Gap {
    fn between(got: &PairResult, want: &Posteriors) -> Self {
        let worst = |a: &mut dyn Iterator<Item = (f64, f64)>| {
            a.map(|(g, w)| (g - w).abs()).fold(0.0, f64::max)
        };
        assert_eq!(got.posteriors.len(), want.as_slice().len());
        assert_eq!(got.expected_trans.len(), want.expected_trans().len());
        let posteriors = got.posteriors.iter().map(|&p| f64::from(p));
        let counts = got.expected_trans.iter().copied();
        Self {
            log_prob: (got.log_prob - want.log_prob()).abs(),
            posterior: worst(&mut posteriors.zip(want.as_slice().iter().copied())),
            count: worst(&mut counts.zip(want.expected_trans().iter().copied())),
        }
    }

    fn widen(&mut self, other: Self) {
        self.log_prob = self.log_prob.max(other.log_prob);
        self.posterior = self.posterior.max(other.posterior);
        self.count = self.count.max(other.count);
    }

    fn check(self, what: &str) {
        eprintln!("{what}: {self:?}");
        assert!(
            self.log_prob <= LOG_PROB_TOL
                && self.posterior <= POSTERIOR_TOL
                && self.count <= COUNT_TOL,
            "{what}: {self:?}"
        );
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        other => vec![other.as_f64().expect("not a number")],
    }
}

fn indices(v: &Value) -> Vec<usize> {
    flat(v).into_iter().map(|r| r as usize).collect()
}

#[test]
fn the_reference_vectors_match() {
    on_gpu(|gpu| {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../python/tkfmixdom/conformance/vectors/pair_hmm_dp.json");
        let suite: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let cases = suite["cases"].as_array().unwrap();
        assert!(cases.len() >= 40);

        // Every case in one batch, each with its own model.
        let mut models = Vec::new();
        let mut sequences = Vec::new();
        for case in cases {
            let inp = &case["inputs"];
            let types: Vec<i64> = indices(&inp["state_types"])
                .iter()
                .map(|&c| c as i64)
                .collect();
            let machine = Machine::new(flat(&inp["log_trans"]), &types).unwrap();
            models
                .push(Model::new(&machine, &flat(&inp["sub_matrix"]), &flat(&inp["pi"])).unwrap());
            sequences.push((indices(&inp["x"]), indices(&inp["y"])));
        }
        let pairs: Vec<Pair> = sequences
            .iter()
            .enumerate()
            .map(|(model, (x, y))| Pair { x, y, model })
            .collect();
        let got =
            pollster::block_on(gpu.forward_backward(&models, &pairs, Output::States)).unwrap();

        let mut gap = Gap::default();
        for (case, got) in cases.iter().zip(&got) {
            let want = &case["expected"];
            let worst = |got: Vec<f64>, want: Vec<f64>| {
                assert_eq!(got.len(), want.len());
                got.iter()
                    .zip(&want)
                    .map(|(g, w)| (g - w).abs())
                    .fold(0.0, f64::max)
            };
            gap.widen(Gap {
                log_prob: (got.log_prob - want["log_prob"].as_f64().unwrap()).abs(),
                posterior: worst(
                    got.posteriors.iter().map(|&p| f64::from(p)).collect(),
                    flat(&want["posteriors"]),
                ),
                count: worst(got.expected_trans.clone(), flat(&want["expected_trans"])),
            });
        }
        gap.check("reference vectors");
    });
}

/// Pairs whose true alignment leaves the diagonal's best cells far behind, and
/// ordinary ones, at three distances.
#[test]
fn long_pairs_match_the_f64_sweep() {
    on_gpu(|gpu| {
        let (s, pi) = lg08();
        let factor = GtrFactor::new(&s, &pi).unwrap();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let (mut models, mut sequences) = (Vec::new(), Vec::new());
        for t in [0.2, 1.0, 2.5] {
            let sub = factor.transition(t);
            let machine = tkf92(t);
            let x = rng.sequence(300, &pi);
            let y = rng.descendant(&x, &sub);
            let domain = rng.sequence(100, &pi);
            let late = [rng.sequence(400, &pi), rng.descendant(&domain, &sub)].concat();
            let apart = (
                [domain.clone(), rng.sequence(300, &pi)].concat(),
                [rng.sequence(300, &pi), rng.descendant(&domain, &sub)].concat(),
            );
            let unrelated = (rng.sequence(250, &pi), rng.sequence(350, &pi));
            for pair in [(x, y), (domain, late), apart, unrelated] {
                sequences.push((models.len(), pair, machine.clone(), sub.clone()));
            }
            models.push(Model::new(&machine, &sub, &pi).unwrap());
        }
        let pairs: Vec<Pair> = sequences
            .iter()
            .map(|(model, (x, y), ..)| Pair {
                x,
                y,
                model: *model,
            })
            .collect();
        let got =
            pollster::block_on(gpu.forward_backward(&models, &pairs, Output::States)).unwrap();
        let totals = pollster::block_on(gpu.log_probs(&models, &pairs)).unwrap();
        let mut gap = Gap::default();
        for ((got, total), (_, (x, y), machine, sub)) in got.iter().zip(totals).zip(&sequences) {
            let want = tkf_align::align(machine, x, y, sub, &pi).unwrap();
            gap.widen(Gap::between(got, &want));
            assert_eq!(
                got.log_prob, total,
                "the linear-memory sweep is the same sweep"
            );
        }
        gap.check("long pairs");
    });
}

/// A machine shaped like MixDom's: per domain one Match, Insert and Delete
/// state, each domain with its own substitution model, and random transitions.
fn domains(rng: &mut Rng, n_domains: usize) -> (Machine, Vec<usize>) {
    let n = 2 + 3 * n_domains;
    let mut types = vec![0, 4];
    let mut classes = vec![0, 0];
    for d in 0..n_domains {
        types.extend([1, 2, 3]);
        classes.extend([d; 3]);
    }
    let mut trans = vec![f64::NEG_INFINITY; n * n];
    for u in (0..n).filter(|&u| u != 1) {
        let row: Vec<f64> = (0..n)
            .map(|v| if v == 0 { 0.0 } else { rng.uniform() })
            .collect();
        let total: f64 = row.iter().sum();
        for v in 1..n {
            trans[u * n + v] = (row[v] / total).ln();
        }
    }
    (Machine::new(trans, &types).unwrap(), classes)
}

/// `ln P(x, y)` and the match posteriors by a plain log-space sweep that shares
/// no code with the shader or with `tkf-align`, which has no per-class tables.
fn by_hand(
    machine: &Machine,
    x: &[usize],
    y: &[usize],
    emit: impl Fn(usize, Option<usize>, Option<usize>) -> f64,
) -> (f64, Vec<f64>) {
    let n = machine.len();
    let (lx, ly) = (x.len(), y.len());
    let add = |a: f64, b: f64| {
        let (hi, lo) = (a.max(b), a.min(b));
        if lo == f64::NEG_INFINITY {
            hi
        } else {
            hi + (lo - hi).exp().ln_1p()
        }
    };
    let at = |i: usize, j: usize, v: usize| (i * (ly + 1) + j) * n + v;
    let score = |i: usize, j: usize, v: usize| {
        let (di, dj) = machine.state_type(v).advance();
        emit(v, (di == 1).then(|| x[i - 1]), (dj == 1).then(|| y[j - 1])).ln()
    };
    let mut f = vec![f64::NEG_INFINITY; (lx + 1) * (ly + 1) * n];
    let mut b = f.clone();
    f[at(0, 0, machine.start())] = 0.0;
    for i in 0..=lx {
        for j in 0..=ly {
            for v in (0..n).filter(|&v| machine.state_type(v).emits()) {
                let (di, dj) = machine.state_type(v).advance();
                if di <= i && dj <= j {
                    let from = (0..n).fold(f64::NEG_INFINITY, |s, u| {
                        add(s, f[at(i - di, j - dj, u)] + machine.log_trans(u, v))
                    });
                    f[at(i, j, v)] = from + score(i, j, v);
                }
            }
        }
    }
    for u in 0..n {
        b[at(lx, ly, u)] = machine.log_trans(u, machine.end());
    }
    for i in (0..=lx).rev() {
        for j in (0..=ly).rev() {
            for v in (0..n).filter(|&v| machine.state_type(v).emits()) {
                let (di, dj) = machine.state_type(v).advance();
                if i + di <= lx && j + dj <= ly {
                    let to = score(i + di, j + dj, v) + b[at(i + di, j + dj, v)];
                    for u in 0..n {
                        b[at(i, j, u)] = add(b[at(i, j, u)], machine.log_trans(u, v) + to);
                    }
                }
            }
        }
    }
    let total = b[at(0, 0, machine.start())];
    let matches = machine.by_type().matches;
    let post = (0..(lx + 1) * (ly + 1))
        .map(|c| {
            matches
                .iter()
                .map(|&v| (f[c * n + v] + b[c * n + v] - total).exp())
                .sum()
        })
        .collect();
    (total, post)
}

#[test]
fn every_class_uses_its_own_tables() {
    on_gpu(|gpu| {
        let (s, pi) = lg08();
        let factor = GtrFactor::new(&s, &pi).unwrap();
        let mut rng = Rng(42);
        for n_domains in [1, 2, 5] {
            let (machine, classes) = domains(&mut rng, n_domains);
            let subs: Vec<Vec<f64>> = (0..n_domains)
                .map(|d| factor.transition(0.2 + 0.7 * d as f64))
                .collect();
            let pis: Vec<Vec<f64>> = (0..n_domains)
                .map(|_| {
                    let p: Vec<f64> = pi.iter().map(|p| p * (0.2 + rng.uniform())).collect();
                    p.iter().map(|q| q / p.iter().sum::<f64>()).collect()
                })
                .collect();
            let model =
                Model::with_classes(&machine, &classes, &subs.concat(), &pis.concat()).unwrap();
            // A wildcard in each sequence: 20 is one past the amino acids.
            let mut x = rng.sequence(37, &pi);
            let mut y = rng.sequence(52, &pi);
            (x[5], y[30], y[51]) = (20, 20, 20);
            let (want, want_post) = by_hand(&machine, &x, &y, |v, a, b| {
                let d = classes[v];
                match (a, b) {
                    (Some(20), _) | (None, Some(20)) => 1.0,
                    (Some(a), Some(20) | None) => pis[d][a],
                    (Some(a), Some(b)) => pis[d][a] * subs[d][a * 20 + b],
                    (None, Some(b)) => pis[d][b],
                    (None, None) => unreachable!("a state that emits nothing"),
                }
            });
            let pair = [Pair {
                x: &x,
                y: &y,
                model: 0,
            }];
            let got =
                pollster::block_on(gpu.forward_backward(&[model], &pair, Output::Matches)).unwrap();
            let worst = got[0]
                .posteriors
                .iter()
                .zip(&want_post)
                .map(|(&g, w)| (f64::from(g) - w).abs())
                .fold(0.0, f64::max);
            eprintln!(
                "{n_domains} domains: log_prob off by {:e}, posteriors by {worst:e}",
                (got[0].log_prob - want).abs()
            );
            assert!((got[0].log_prob - want).abs() < LOG_PROB_TOL && worst < POSTERIOR_TOL);
        }
    });
}

/// Lengths that share a submission but not a size, down to empty sequences.
#[test]
fn a_pair_does_not_depend_on_its_batch() {
    on_gpu(|gpu| {
        let (s, pi) = lg08();
        let factor = GtrFactor::new(&s, &pi).unwrap();
        let mut rng = Rng(7);
        let models: Vec<Model> = [0.3, 1.1]
            .iter()
            .map(|&t| Model::new(&tkf92(t), &factor.transition(t), &pi).unwrap())
            .collect();
        let lengths = [
            (0, 0),
            (0, 7),
            (9, 0),
            (1, 1),
            (64, 63),
            (3, 120),
            (121, 2),
            (65, 65),
        ];
        let sequences: Vec<_> = lengths
            .iter()
            .map(|&(lx, ly)| (rng.sequence(lx, &pi), rng.sequence(ly, &pi)))
            .collect();
        let pairs: Vec<Pair> = sequences
            .iter()
            .enumerate()
            .map(|(i, (x, y))| Pair { x, y, model: i % 2 })
            .collect();
        let run = |pairs: &[Pair]| {
            pollster::block_on(gpu.forward_backward(&models, pairs, Output::States)).unwrap()
        };
        let together = run(&pairs);
        for (pair, in_batch) in pairs.iter().zip(&together) {
            let alone = &run(&[*pair])[0];
            assert_eq!(alone.log_prob, in_batch.log_prob);
            assert_eq!(alone.posteriors, in_batch.posteriors);
            assert_eq!(alone.expected_trans, in_batch.expected_trans);
            // One transition per residue column, and one into End.
            let steps: f64 = alone.expected_trans.iter().sum();
            let (lx, ly) = (pair.x.len() as f64, pair.y.len() as f64);
            assert!(
                steps > lx.max(ly) + 0.999 && steps < lx + ly + 1.001,
                "{steps} steps"
            );
        }
    });
}

#[test]
fn bad_input_is_refused() {
    on_gpu(|gpu| {
        let (s, pi) = lg08();
        let sub = GtrFactor::new(&s, &pi).unwrap().transition(1.0);
        let good = Model::new(&tkf92(1.0), &sub, &pi).unwrap();
        let run = |models: &[Model], pairs: &[Pair]| {
            pollster::block_on(gpu.forward_backward(models, pairs, Output::Matches))
        };
        let pair = |model| Pair {
            x: &[1, 2],
            y: &[3],
            model,
        };
        assert!(run(std::slice::from_ref(&good), &[]).unwrap().is_empty());
        assert_eq!(run(&[], &[pair(0)]).unwrap_err(), Error::Model(0));
        assert_eq!(
            run(std::slice::from_ref(&good), &[pair(1)]).unwrap_err(),
            Error::Model(1)
        );
        let (other, classes) = domains(&mut Rng(1), 2);
        let other = Model::with_classes(&other, &classes, &sub.repeat(2), &pi.repeat(2)).unwrap();
        assert_eq!(
            run(&[good.clone(), other], &[pair(0)]).unwrap_err(),
            Error::Model(1)
        );
        let past = Pair {
            x: &[21],
            y: &[3],
            model: 0,
        };
        assert_eq!(
            run(std::slice::from_ref(&good), &[past]).unwrap_err(),
            Error::Residue {
                index: 21,
                symbols: 21
            }
        );
        // At lambda == mu nothing reaches End, so every pair is impossible.
        let trans = tkf_core::tkf91_trans(0.03, 0.03, 1.0);
        let log = trans.iter().flatten().map(|p| p.ln()).collect();
        let endless = Machine::new(log, &[0, 1, 2, 3, 4]).unwrap();
        let endless = Model::new(&endless, &sub, &pi).unwrap();
        assert_eq!(
            run(&[good, endless], &[pair(0), pair(1)]).unwrap_err(),
            Error::Impossible { pair: 1 }
        );
    });
}

/// More pairs than one dispatch or one submission can hold.
#[test]
fn a_batch_that_does_not_fit_is_split() {
    on_gpu(|whole| {
        let (s, pi) = lg08();
        let sub = GtrFactor::new(&s, &pi).unwrap().transition(0.7);
        let model = [Model::new(&tkf92(0.7), &sub, &pi).unwrap()];
        let mut rng = Rng(3);
        let sequences: Vec<_> = (0..40)
            .map(|i| {
                (
                    rng.sequence(5 + 7 * (i % 6), &pi),
                    rng.sequence(30 - i % 9, &pi),
                )
            })
            .collect();
        let pairs: Vec<Pair> = sequences
            .iter()
            .map(|(x, y)| Pair { x, y, model: 0 })
            .collect();
        // Less than the largest pair needs, so that some run alone.
        let split = pollster::block_on(Gpu::new())
            .unwrap()
            .with_submission_bytes(20_000);
        let run = |gpu: &Gpu| {
            pollster::block_on(gpu.forward_backward(&model, &pairs, Output::Matches)).unwrap()
        };
        for (a, b) in run(&whole).iter().zip(run(&split)) {
            assert_eq!((a.log_prob, &a.posteriors), (b.log_prob, &b.posteriors));
            assert_eq!(a.expected_trans, b.expected_trans);
        }

        // Two rows each, and past the 65535 workgroups of 64 that WebGPU allows.
        let many = vec![
            Pair {
                x: &[3],
                y: &[3],
                model: 0
            };
            2_200_000
        ];
        let got = pollster::block_on(whole.log_probs(&model, &many)).unwrap();
        assert_eq!(got.len(), many.len());
        assert!(got.iter().all(|&p| p == got[0] && p.is_finite()));
    });
}

/// Two machines side by side, chosen once at Start: a mixture over whole
/// pairs. Neither can reach the other, so nothing ties their weights together.
fn either(a: &Machine, b: &Machine) -> (Machine, Vec<usize>) {
    let n = 8;
    let mut trans = vec![f64::NEG_INFINITY; n * n];
    // States: Start, End, then Match, Insert and Delete of each.
    for (class, m) in [a, b].into_iter().enumerate() {
        let place = |v: usize| [0, 2 + 3 * class, 3 + 3 * class, 4 + 3 * class, 1][v];
        for u in 0..4 {
            for v in 1..5 {
                let half = if u == 0 { 0.5_f64.ln() } else { 0.0 };
                if place(u) != 0 || place(v) != 1 {
                    trans[place(u) * n + place(v)] = m.log_trans(u, v) + half;
                }
            }
        }
    }
    let types = [0, 4, 1, 2, 3, 1, 2, 3];
    (
        Machine::new(trans, &types).unwrap(),
        vec![0, 0, 0, 0, 0, 1, 1, 1],
    )
}

/// The slow machine leads by far more than an `f32` spans over the conserved
/// residues, and loses in the end.
#[test]
fn a_state_may_fall_far_behind_and_win() {
    on_gpu(|gpu| {
        let (s, pi) = lg08();
        let factor = GtrFactor::new(&s, &pi).unwrap();
        let (slow, fast) = (factor.transition(0.02), factor.transition(3.0));
        let (machine, classes) = either(&tkf92(0.02), &tkf92(3.0));
        let subs = [slow, fast.clone()];
        let model =
            [Model::with_classes(&machine, &classes, &subs.concat(), &pi.repeat(2)).unwrap()];
        let mut rng = Rng(11);
        for (same, diverged) in [(60, 60), (120, 120), (100, 400)] {
            let x = rng.sequence(same + diverged, &pi);
            let y = [x[..same].to_vec(), rng.descendant(&x[same..], &fast)].concat();
            let (want, want_post) = by_hand(&machine, &x, &y, |v, a, b| match (a, b) {
                (Some(a), Some(b)) => pi[a] * subs[classes[v]][a * 20 + b],
                (Some(r), None) | (None, Some(r)) => pi[r],
                (None, None) => unreachable!("a state that emits nothing"),
            });
            let pair = [Pair {
                x: &x,
                y: &y,
                model: 0,
            }];
            let got = &pollster::block_on(gpu.forward_backward(&model, &pair, Output::Matches))
                .unwrap()[0];
            let worst = got
                .posteriors
                .iter()
                .zip(&want_post)
                .map(|(&g, w)| (f64::from(g) - w).abs())
                .fold(0.0, f64::max);
            eprintln!(
                "{same} + {diverged}: log_prob off by {:e}, posteriors by {worst:e}",
                (got.log_prob - want).abs()
            );
            assert!((got.log_prob - want).abs() < LOG_PROB_TOL && worst < POSTERIOR_TOL);
            assert!(got.posteriors.iter().all(|p| p.is_finite()));
            // Every ancestor residue is matched or deleted, once.
            let uses = |v: usize| (0..8).map(|u| got.expected_trans[u * 8 + v]).sum::<f64>();
            let consumed = uses(2) + uses(4) + uses(5) + uses(7);
            assert!((consumed - x.len() as f64).abs() < COUNT_TOL, "{consumed}");
        }
    });
}

/// Batches whose models or residues outgrow a buffer before their cells do.
#[test]
fn a_batch_fits_the_limits_of_a_browser() {
    on_gpu(|whole| {
        let gpu = limited(wgpu::Limits::default());
        let (s, pi) = lg08();
        let sub = GtrFactor::new(&s, &pi).unwrap().transition(0.7);
        let model = Model::new(&tkf92(0.7), &sub, &pi).unwrap();
        let mut rng = Rng(5);
        let (x, y) = (rng.sequence(12, &pi), rng.sequence(12, &pi));
        let one = Pair {
            x: &x,
            y: &y,
            model: 0,
        };
        let want =
            pollster::block_on(whole.log_probs(std::slice::from_ref(&model), &[one])).unwrap()[0];
        // One model a pair: 3.9 kB of it against 1 kB of cells.
        let models = vec![model.clone(); 40_000];
        let pairs: Vec<Pair> = (0..40_000).map(|model| Pair { model, ..one }).collect();
        let got = pollster::block_on(gpu.log_probs(&models, &pairs)).unwrap();
        assert!(got.len() == pairs.len() && got.iter().all(|&p| p == want));

        // 3 residues of ancestor, 3000 of descendant.
        let long = rng.sequence(3000, &pi);
        let pair = Pair {
            x: &x[..3],
            y: &long,
            model: 0,
        };
        let got =
            pollster::block_on(gpu.log_probs(std::slice::from_ref(&model), &vec![pair; 12_000]))
                .unwrap();
        assert!(got.len() == 12_000 && got.iter().all(|&p| p == got[0] && p.is_finite()));

        // A pair that cannot fit alone says so.
        let long = rng.sequence(4000, &pi);
        let pair = Pair {
            x: &long,
            y: &long,
            model: 0,
        };
        let refused =
            pollster::block_on(gpu.forward_backward(&[model], &[one, pair], Output::States));
        assert!(
            matches!(refused, Err(Error::TooLarge { pair: 1, .. })),
            "{refused:?}"
        );
    });
}

/// An error from the device is an `Err`, not a panic, and is not left behind.
#[test]
fn a_device_error_is_returned() {
    on_gpu(|_| {
        let gpu = limited(wgpu::Limits {
            max_compute_workgroups_per_dimension: 1,
            ..Default::default()
        });
        let (s, pi) = lg08();
        let sub = GtrFactor::new(&s, &pi).unwrap().transition(0.7);
        let model = [Model::new(&tkf92(0.7), &sub, &pi).unwrap()];
        let x = Rng(9).sequence(200, &pi);
        let run = |n: usize| {
            let pair = [Pair {
                x: &x[..n],
                y: &x[..n],
                model: 0,
            }];
            pollster::block_on(gpu.log_probs(&model, &pair))
        };
        assert!(matches!(run(200), Err(Error::Device(_))));
        assert!(run(20).is_ok());
    });
}
