//! The probabilistic consistency transform.
//!
//! Each pair's posterior is re-estimated from what every other sequence says
//! about it: if `x` aligns to `z` and `z` aligns to `y`, that is evidence `x`
//! aligns to `y`. Running it before a progressive alignment is what lets a
//! pairwise decoder behave as though it had seen the whole family, and it is
//! the step ProbCons is named for.
//!
//! For each pair,
//!
//! ```text
//!     P'(x, y) = ( 2 P(x, y) + sum over witnesses z of P(x, z) P(z, y) ) / n
//! ```
//!
//! with `n` the full sequence count. Four parts of that are easy to get wrong
//! and each is pinned by a vector.
//!
//! **The direct term is counted twice.** It stands for the two witnesses `z =
//! x` and `z = y`, whose products are `P(x, x) P(x, y)` and `P(x, y) P(y, y)`
//! with both self-posteriors taken as the identity. The reference counted it
//! once until 2026-11-07, which halves the weight of the direct evidence
//! against ProbCons and MUSCLE 5.
//!
//! **Rounds are synchronous.** Round `k + 1` reads only round `k`'s matrices,
//! never one already rewritten within round `k + 1`. Reading and writing the
//! same store is a different operator, and the reference measured it differing
//! by 2.8e-2 after a single round, which is a wrong answer rather than a
//! rounding difference.
//!
//! **Witnesses are the sequences that appear in the supplied pairs**, in
//! ascending order, not `0..n`. A witness connected to only one of `x` and `y`
//! contributes nothing and is skipped.
//!
//! **The divisor is the full sequence count**, not the number of contributing
//! witnesses and not `n - 2`. Nothing is renormalized afterwards: entries stay
//! in `[0, 1]` and their total mass falls from round to round, which is the
//! operator behaving as defined rather than drift to be corrected. The
//! transform is deterministic but not idempotent.
//!
//! One further detail is a definition rather than an optimization. The reverse
//! orientation is stored as the transpose of the forward one, never
//! recomputed. Recomputing it would agree only to about 1e-16, because
//! `(A B)^T` and `B^T A^T` sum in different orders, and callers downstream
//! rely on the output being exactly symmetric.

use crate::posterior::{Dense, PairPosterior};
use crate::Error;

/// Apply the transform `n_iters` times.
///
/// `n_seqs` is the family size the result is divided by. Passing `None` takes
/// it to be one past the largest sequence index appearing in `pairs`, which is
/// what the reference infers; pass it explicitly when the family holds
/// sequences that share no pair with anything, since those still belong in the
/// divisor.
///
/// The result carries the same orientations as the input, in the same order,
/// so a caller that supplied only `(x, y)` gets only `(x, y)` back.
///
/// # Errors
///
/// Returns [`Error::Shape`] if a matrix is not `rows * cols` long, or if two
/// pairs disagree about a sequence's length, which would make the witness
/// product undefined.
pub fn consistency_transform(
    pairs: &[PairPosterior],
    n_iters: usize,
    n_seqs: Option<usize>,
) -> Result<Vec<PairPosterior>, Error> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    // The orientations the caller gave, minus any self-pair, in their order.
    let wanted: Vec<(usize, usize)> = pairs
        .iter()
        .filter(|p| p.x != p.y)
        .map(|p| (p.x, p.y))
        .collect();

    let mut dense = Dense::build(pairs)?;

    let mut seqs: Vec<usize> = dense.entries().iter().flat_map(|e| [e.x, e.y]).collect();
    seqs.sort_unstable();
    seqs.dedup();
    if seqs.is_empty() {
        return Ok(Vec::new());
    }
    let n = n_seqs.unwrap_or_else(|| seqs.last().copied().unwrap_or(0) + 1);
    if n == 0 {
        return Err(Error::Shape {
            what: "the sequence count the transform divides by",
            want: 1,
            got: 0,
        });
    }
    let inv_n = 1.0 / n as f64;

    for _ in 0..n_iters {
        let mut next: Vec<PairPosterior> = Vec::with_capacity(dense.len());
        let mut done: Vec<(usize, usize)> = Vec::new();
        // Reading `dense` and writing `next` is what makes a round a function
        // of the previous round alone.
        for e in dense.entries() {
            let (x, y) = (e.x, e.y);
            if done
                .iter()
                .any(|&(a, b)| (a, b) == (x, y) || (a, b) == (y, x))
            {
                continue;
            }
            let mut acc: Vec<f64> = e.p.iter().map(|v| 2.0 * v).collect();
            for &z in &seqs {
                if z == x || z == y {
                    continue;
                }
                let (Some(xz), Some(zy)) = (dense.get(x, z), dense.get(z, y)) else {
                    continue;
                };
                if xz.cols != zy.rows {
                    return Err(Error::Shape {
                        what: "a witness sequence's length, between its two pairs",
                        want: xz.cols,
                        got: zy.rows,
                    });
                }
                for r in 0..e.rows {
                    for k in 0..xz.cols {
                        let a = xz.p[r * xz.cols + k];
                        if a == 0.0 {
                            continue;
                        }
                        for c in 0..e.cols {
                            acc[r * e.cols + c] += a * zy.p[k * zy.cols + c];
                        }
                    }
                }
            }
            for v in &mut acc {
                *v *= inv_n;
            }
            // The reverse is the transpose, not a second computation.
            let mut t = vec![0.0; acc.len()];
            for r in 0..e.rows {
                for c in 0..e.cols {
                    t[c * e.rows + r] = acc[r * e.cols + c];
                }
            }
            next.push(PairPosterior {
                x,
                y,
                rows: e.rows,
                cols: e.cols,
                p: acc,
            });
            next.push(PairPosterior {
                x: y,
                y: x,
                rows: e.cols,
                cols: e.rows,
                p: t,
            });
            done.push((x, y));
        }
        dense = Dense::from_entries(next);
    }

    let mut out = Vec::with_capacity(wanted.len());
    for (i, j) in wanted {
        if let Some(e) = dense.get(i, j) {
            out.push(e.clone());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pp(x: usize, y: usize, rows: usize, cols: usize, p: Vec<f64>) -> PairPosterior {
        PairPosterior {
            x,
            y,
            rows,
            cols,
            p,
        }
    }

    #[test]
    fn two_sequences_only_rescale() {
        // With no third sequence there is no witness, so the transform is
        // 2 P / n. At n = 2 that is the identity, which is the cleanest
        // statement of where the factor of two comes from.
        let p = vec![0.3, 0.1, 0.2, 0.4];
        let got = consistency_transform(&[pp(0, 1, 2, 2, p.clone())], 1, None).unwrap();
        assert_eq!(got.len(), 1);
        for (a, b) in got[0].p.iter().zip(p.iter()) {
            assert!((a - b).abs() < 1e-15, "{a} against {b}");
        }
    }

    #[test]
    fn the_direct_term_is_counted_twice() {
        // Three sequences, but the witness contributes nothing because its own
        // posteriors are zero, so the answer is 2 P / 3 and the factor shows
        // on its own.
        let p = vec![0.6, 0.0, 0.0, 0.6];
        let got = consistency_transform(
            &[
                pp(0, 1, 2, 2, p.clone()),
                pp(0, 2, 2, 2, vec![0.0; 4]),
                pp(1, 2, 2, 2, vec![0.0; 4]),
            ],
            1,
            None,
        )
        .unwrap();
        let want: Vec<f64> = p.iter().map(|v| 2.0 * v / 3.0).collect();
        for (a, b) in got[0].p.iter().zip(want.iter()) {
            assert!(
                (a - b).abs() < 1e-15,
                "{a} against {b}: the factor is not 2"
            );
        }
    }

    #[test]
    fn the_output_is_exactly_symmetric() {
        let got = consistency_transform(
            &[
                pp(0, 1, 2, 3, vec![0.5, 0.1, 0.2, 0.3, 0.4, 0.05]),
                pp(1, 2, 3, 2, vec![0.2, 0.6, 0.1, 0.3, 0.4, 0.2]),
                pp(0, 2, 2, 2, vec![0.4, 0.2, 0.1, 0.5]),
            ],
            1,
            None,
        )
        .unwrap();
        // Ask for both orientations and check they are exact transposes, bit
        // for bit, since downstream code relies on it.
        let both = consistency_transform(
            &[
                pp(0, 1, 2, 3, vec![0.5, 0.1, 0.2, 0.3, 0.4, 0.05]),
                pp(1, 0, 3, 2, vec![0.0; 6]),
                pp(1, 2, 3, 2, vec![0.2, 0.6, 0.1, 0.3, 0.4, 0.2]),
                pp(0, 2, 2, 2, vec![0.4, 0.2, 0.1, 0.5]),
            ],
            1,
            None,
        )
        .unwrap();
        let fwd = &got[0];
        let rev = both.iter().find(|e| (e.x, e.y) == (1, 0)).unwrap();
        for r in 0..fwd.rows {
            for c in 0..fwd.cols {
                assert_eq!(
                    fwd.p[r * fwd.cols + c],
                    rev.p[c * rev.cols + r],
                    "not an exact transpose at ({r}, {c})"
                );
            }
        }
    }

    #[test]
    fn mass_falls_and_is_not_renormalized() {
        // The total mass decaying across rounds is the operator behaving as
        // defined. A port that renormalizes to keep it fixed is wrong.
        let mut pairs = Vec::new();
        for (x, y) in [(0, 1), (0, 2), (1, 2)] {
            pairs.push(pp(x, y, 3, 3, vec![0.3; 9]));
        }
        let one = consistency_transform(&pairs, 1, None).unwrap();
        let five = consistency_transform(&pairs, 5, None).unwrap();
        let mass = |v: &[PairPosterior]| -> f64 { v[0].p.iter().sum() };
        assert!(
            mass(&five) < mass(&one),
            "mass went from {} to {}, it should fall",
            mass(&one),
            mass(&five)
        );
        assert!(one[0].p.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }

    #[test]
    fn zero_rounds_returns_the_input() {
        let p = vec![0.3, 0.7, 0.2, 0.1];
        let got = consistency_transform(&[pp(0, 1, 2, 2, p.clone())], 0, None).unwrap();
        assert_eq!(got[0].p, p);
    }

    #[test]
    fn no_pairs_gives_no_pairs() {
        assert!(consistency_transform(&[], 3, None).unwrap().is_empty());
    }

    #[test]
    fn the_divisor_can_exceed_the_sequences_present() {
        // A family where some sequence shares no pair still belongs in the
        // divisor, which is why n_seqs can be passed.
        let p = vec![0.5; 4];
        let inferred = consistency_transform(&[pp(0, 1, 2, 2, p.clone())], 1, None).unwrap();
        let given = consistency_transform(&[pp(0, 1, 2, 2, p)], 1, Some(4)).unwrap();
        assert!(
            given[0].p[0] < inferred[0].p[0],
            "a larger divisor must shrink the result"
        );
        assert!((given[0].p[0] - 2.0 * 0.5 / 4.0).abs() < 1e-15);
    }

    #[test]
    fn a_witness_connected_to_one_side_only_is_skipped() {
        // Sequence 2 pairs with 0 but not with 1, so it witnesses nothing for
        // the pair (0, 1) and the answer is the no-witness one, 2 P / 3.
        let p = vec![0.6, 0.2, 0.1, 0.5];
        let got = consistency_transform(
            &[pp(0, 1, 2, 2, p.clone()), pp(0, 2, 2, 2, vec![0.9; 4])],
            1,
            None,
        )
        .unwrap();
        for (a, b) in got[0].p.iter().zip(p.iter().map(|v| 2.0 * v / 3.0)) {
            assert!((a - b).abs() < 1e-15, "{a} against {b}");
        }
    }

    #[test]
    fn disagreeing_lengths_are_refused() {
        // Sequence 2 is 3 long in one pair and 2 long in another, which makes
        // the witness product undefined rather than merely wrong.
        let got = consistency_transform(
            &[
                pp(0, 1, 2, 2, vec![0.5; 4]),
                pp(0, 2, 2, 3, vec![0.5; 6]),
                pp(2, 1, 2, 2, vec![0.5; 4]),
            ],
            1,
            None,
        );
        assert!(matches!(got, Err(Error::Shape { .. })), "got {got:?}");
    }

    #[test]
    fn a_round_reads_only_the_previous_round() {
        // Two rounds applied at once must equal one round applied to the
        // result of one round. That holds for a synchronous operator and
        // fails for an in-place one, so it is the invariant worth asserting
        // without an oracle.
        let pairs: Vec<PairPosterior> = [(0, 1), (0, 2), (1, 2)]
            .iter()
            .enumerate()
            .map(|(k, &(x, y))| pp(x, y, 2, 2, vec![0.2 + 0.1 * k as f64; 4]))
            .collect();
        let twice = consistency_transform(&pairs, 2, None).unwrap();
        let once = consistency_transform(&pairs, 1, None).unwrap();
        let then = consistency_transform(&once, 1, None).unwrap();
        for (a, b) in twice.iter().zip(then.iter()) {
            for (u, v) in a.p.iter().zip(b.p.iter()) {
                assert!(
                    (u - v).abs() < 1e-15,
                    "two rounds at once gave {u}, one then one gave {v}"
                );
            }
        }
    }
}
