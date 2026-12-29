//! Viterbi decoding: the single most probable state path.
//!
//! This is max-plus, so it works in logs directly and shares none of the
//! per-diagonal scaling that [`crate::dp`] uses. Scaling exists to keep a sum
//! of many terms in range; a maximum of terms needs no such help, and the logs
//! simply add. Mixing the two would cost accuracy for nothing.
//!
//! The recursion is the forward recursion with the sum replaced by a maximum
//! and the winning predecessor recorded. Emissions, state typing, the band and
//! the rule that the End state is found by scanning are all shared with the
//! forward-backward, so a port already conformant there has every piece but the
//! three conventions below.
//!
//! # Conventions that a plausible implementation gets wrong
//!
//! **Ties go to the lowest state index.** The reference takes its winner with
//! `jnp.argmax`, which returns the first maximal entry; Rust's
//! `Iterator::max_by` returns the *last*. The loops here compare with a strict
//! `>` so the first winner holds, which is the same rule. Verified against the
//! reference, where `argmax([1, 3, 3, 2])` is 1.
//!
//! **The maximum runs over every predecessor state**, Start and End included,
//! not only over the emitting ones. At a cell next to the origin the Start row
//! legitimately wins, because it holds 0 while everything else holds the
//! sentinel.
//!
//! **The returned path begins at `(0, 0, start)` and ends at `(Lx, Ly, v)`**,
//! where `v` is the last emitting state. The End state is not in the path, and
//! neither is the transition into it, although its log probability is in the
//! score.

use crate::band::Band;
use crate::emit::Emissions;
use crate::machine::{Machine, StateType};
use crate::Error;

/// The floor standing in for log 0, matching the reference's finite sentinel.
///
/// A finite sentinel rather than negative infinity, for the reason the
/// reference gives: under `-inf` a fully blocked cell set differentiates to
/// NaN. Nothing here differentiates, but the two implementations agree on the
/// value so that a blocked path scores the same in both.
const NEG_INF: f64 = -1e30;

/// One step of a decoded path: the lattice cell and the state occupied there.
///
/// `i` counts residues of `x` consumed and `j` residues of `y`, so a Match at
/// `(i, j)` has just read `x[i - 1]` against `y[j - 1]`.
pub type Step = (usize, usize, usize);

/// A decoded path and its score.
#[derive(Debug, Clone)]
pub struct Decoded {
    log_prob: f64,
    path: Vec<Step>,
}

impl Decoded {
    /// The log probability of this path alone, not of the pair.
    ///
    /// This is the Viterbi score, so it is at most the log partition function
    /// that [`crate::dp::forward`] returns, and usually below it.
    pub fn log_prob(&self) -> f64 {
        self.log_prob
    }

    /// The path, from `(0, 0, start)` to the last emitting state at `(Lx, Ly)`.
    pub fn path(&self) -> &[Step] {
        &self.path
    }

    /// The path's states alone, in order.
    pub fn states(&self) -> Vec<usize> {
        self.path.iter().map(|&(_, _, v)| v).collect()
    }
}

/// Which cell a state of this type was entered from.
///
/// Built on [`StateType::advance`], so the step a state takes is defined once
/// for the whole crate. `None` means the step would leave the lattice, which is
/// what makes the boundary cells need no special case: a Match at `i == 0` has
/// no predecessor and is simply never written. Start and End do not move, so
/// they get `None` too and never enter a path.
fn predecessor(t: StateType, i: usize, j: usize) -> Option<(usize, usize)> {
    if !t.emits() {
        return None;
    }
    let (di, dj) = t.advance();
    match (i.checked_sub(di), j.checked_sub(dj)) {
        (Some(pi), Some(pj)) => Some((pi, pj)),
        _ => None,
    }
}

/// Decode the most probable path through `machine` for the pair behind `emit`.
///
/// # Errors
///
/// Returns [`Error::BandMismatch`] if the band does not match the emission
/// table's extent, and [`Error::DeadDiagonal`] if no path reaches the end,
/// which happens when the band excludes every path or when the machine cannot
/// terminate. A zero-probability pair yields an error rather than a path, for
/// the same reason the forward-backward refuses to report counts for one.
pub fn viterbi(machine: &Machine, emit: &Emissions, band: &Band) -> Result<Decoded, Error> {
    let (lx, ly) = (emit.lx(), emit.ly());
    if band.n_rows() != lx || band.n_cols() != ly {
        return Err(Error::BandMismatch {
            band: (band.n_rows(), band.n_cols()),
            seqs: (lx, ly),
        });
    }
    let ns = machine.len();
    if emit.n_states() != ns {
        return Err(Error::Shape {
            what: "emission table state count",
            got: emit.n_states(),
            want: ns,
        });
    }

    let k_max = band.k_max();
    let types = machine.types();
    let lt = machine.log_trans_all();

    // One flat allocation per quantity, with the same offset table the forward
    // slab uses, so a banded decode costs only the cells inside the band.
    let mut offset = Vec::with_capacity(k_max + 2);
    let mut total = 0usize;
    for k in 0..=k_max {
        offset.push(total);
        total += ns * band.width(k);
    }
    offset.push(total);

    let mut v = vec![NEG_INF; total];
    // The winning predecessor STATE. Its cell is implied by the destination
    // state's type, so one number per cell suffices where the reference stores
    // three.
    let mut bp = vec![usize::MAX; total];

    let at = |k: usize, i: usize, s: usize| -> Option<usize> {
        band.slab_index(k, i)
            .map(|c| offset[k] + s * band.width(k) + c)
    };

    let start = machine.start();
    let origin = at(0, 0, start).ok_or(Error::DeadDiagonal { k: 0 })?;
    v[origin] = 0.0;

    for k in 1..=k_max {
        for i in band.rows(k) {
            let j = k - i;
            for s in 0..ns {
                let Some((pi, pj)) = predecessor(types[s], i, j) else {
                    continue;
                };
                let pk = pi + pj;
                // Match reads diagonal k - 2 while Insert and Delete read
                // k - 1, which is why the sweep needs no ordering within a
                // diagonal: no cell of k depends on another cell of k.
                let mut best = NEG_INF;
                let mut best_u = usize::MAX;
                for u in 0..ns {
                    let Some(pidx) = at(pk, pi, u) else { continue };
                    let cand = v[pidx] + lt[u * ns + s];
                    // Strictly greater, so the lowest index wins a tie, which
                    // is what the reference's argmax does.
                    if cand > best {
                        best = cand;
                        best_u = u;
                    }
                }
                if best_u == usize::MAX {
                    continue;
                }
                let Some(here) = at(k, i, s) else { continue };
                v[here] = best + emit.get(i, j, s);
                bp[here] = best_u;
            }
        }
    }

    // Terminate through the transition into End, which is found by scanning
    // rather than taken to be the last state.
    let end = machine.end();
    let mut best = NEG_INF;
    let mut best_final = usize::MAX;
    for s in 0..ns {
        let Some(idx) = at(k_max, lx, s) else {
            continue;
        };
        let cand = v[idx] + lt[s * ns + end];
        if cand > best {
            best = cand;
            best_final = s;
        }
    }
    if best_final == usize::MAX || best <= 0.5 * NEG_INF {
        return Err(Error::DeadDiagonal { k: k_max });
    }

    // Walk the backpointers to the origin, then reverse. The origin is
    // appended rather than stepped onto, since the loop stops as soon as both
    // indices reach zero.
    let mut path = Vec::new();
    let (mut ci, mut cj, mut cs) = (lx, ly, best_final);
    while ci > 0 || cj > 0 {
        path.push((ci, cj, cs));
        let idx = at(ci + cj, ci, cs).ok_or(Error::DeadDiagonal { k: ci + cj })?;
        let prev = bp[idx];
        if prev == usize::MAX {
            return Err(Error::DeadDiagonal { k: ci + cj });
        }
        let (pi, pj) = predecessor(types[cs], ci, cj).ok_or(Error::DeadDiagonal { k: ci + cj })?;
        ci = pi;
        cj = pj;
        cs = prev;
    }
    path.push((0, 0, start));
    path.reverse();

    Ok(Decoded {
        log_prob: best,
        path,
    })
}

/// Decode a pair end to end, building the emission table over the full lattice.
///
/// # Errors
///
/// Propagates from [`Emissions::build`] and [`viterbi`].
pub fn decode(
    machine: &Machine,
    x: &[usize],
    y: &[usize],
    sub_matrix: &[f64],
    pi: &[f64],
) -> Result<Decoded, Error> {
    let emit = Emissions::build(machine, x, y, sub_matrix, pi)?;
    viterbi(machine, &emit, &Band::full(x.len(), y.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dp::align;

    fn jc69(a: usize, p_same: f64) -> (Vec<f64>, Vec<f64>) {
        let p_diff = (1.0 - p_same) / (a - 1) as f64;
        let mut m = vec![p_diff; a * a];
        for u in 0..a {
            m[u * a + u] = p_same;
        }
        (m, vec![1.0 / a as f64; a])
    }

    fn tkf91(lam: f64, mu: f64, t: f64) -> Machine {
        let tr = tkf_core::tkf91_trans(lam, mu, t);
        let mut lt = vec![0.0; 25];
        for u in 0..5 {
            for w in 0..5 {
                lt[u * 5 + w] = if tr[u][w] > 0.0 {
                    tr[u][w].ln()
                } else {
                    f64::NEG_INFINITY
                };
            }
        }
        Machine::new(lt, &[0, 1, 2, 3, 4]).unwrap()
    }

    #[test]
    fn the_path_starts_at_the_origin_and_ends_at_the_corner() {
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let d = decode(&m, &[0, 1, 2], &[0, 2, 1, 3], &sm, &pi).unwrap();
        let p = d.path();
        assert_eq!(p[0], (0, 0, m.start()), "the path must open at the origin");
        assert_eq!(
            (p[p.len() - 1].0, p[p.len() - 1].1),
            (3, 4),
            "the path must close at the full lattice corner"
        );
        assert_ne!(
            p[p.len() - 1].2,
            m.end(),
            "the End state belongs to the score, not to the path"
        );
    }

    #[test]
    fn every_step_advances_by_its_state_type() {
        let (sm, pi) = jc69(4, 0.8);
        let m = tkf91(0.05, 0.06, 0.8);
        let d = decode(&m, &[0, 1, 2, 3], &[1, 2, 3], &sm, &pi).unwrap();
        let t = m.types();
        for w in d.path().windows(2) {
            let (a, b) = (w[0], w[1]);
            let want = match t[b.2] {
                StateType::Match => (a.0 + 1, a.1 + 1),
                StateType::Insert => (a.0, a.1 + 1),
                StateType::Delete => (a.0 + 1, a.1),
                other => panic!("a path should not pass through {other:?}"),
            };
            assert_eq!((b.0, b.1), want, "step into {:?} moved wrongly", t[b.2]);
        }
    }

    #[test]
    fn the_path_consumes_both_sequences_exactly_once() {
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        for (lx, ly) in [(1, 1), (3, 1), (1, 4), (5, 5), (2, 7)] {
            let x: Vec<usize> = (0..lx).map(|u| u % 4).collect();
            let y: Vec<usize> = (0..ly).map(|u| (u + 1) % 4).collect();
            let d = decode(&m, &x, &y, &sm, &pi).unwrap();
            let t = m.types();
            let consumed_x = d.path()[1..]
                .iter()
                .filter(|&&(_, _, v)| matches!(t[v], StateType::Match | StateType::Delete))
                .count();
            let consumed_y = d.path()[1..]
                .iter()
                .filter(|&&(_, _, v)| matches!(t[v], StateType::Match | StateType::Insert))
                .count();
            assert_eq!((consumed_x, consumed_y), (lx, ly), "at {lx}x{ly}");
        }
    }

    #[test]
    fn the_best_path_never_outscores_every_path() {
        // The Viterbi score is one term of the sum the forward computes, so it
        // cannot exceed it. This needs no oracle and catches a sign error, a
        // double-counted emission or a missing transition in one line.
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        for (lx, ly) in [(1, 1), (2, 3), (4, 4), (5, 2)] {
            let x: Vec<usize> = (0..lx).map(|u| u % 4).collect();
            let y: Vec<usize> = (0..ly).map(|u| (u + 2) % 4).collect();
            let vit = decode(&m, &x, &y, &sm, &pi).unwrap();
            let fwd = align(&m, &x, &y, &sm, &pi).unwrap();
            assert!(
                vit.log_prob() <= fwd.log_prob() + 1e-12,
                "at {lx}x{ly} the best path scored {} against a total of {}",
                vit.log_prob(),
                fwd.log_prob()
            );
        }
    }

    #[test]
    fn the_score_is_the_path_rescored_by_hand() {
        // Walk the returned path and add up its transitions and emissions
        // independently. This is the check that the chart and the traceback
        // agree, which is where a backpointer bug hides: a wrong predecessor
        // still yields a plausible score from the chart alone.
        let (sm, pi) = jc69(4, 0.75);
        let m = tkf91(0.04, 0.05, 0.6);
        let (x, y) = (vec![0, 1, 2, 3], vec![0, 2, 3]);
        let d = decode(&m, &x, &y, &sm, &pi).unwrap();
        let emit = Emissions::build(&m, &x, &y, &sm, &pi).unwrap();
        let ns = m.len();
        let lt = m.log_trans_all();

        let mut total = 0.0;
        for w in d.path().windows(2) {
            let (a, b) = (w[0], w[1]);
            total += lt[a.2 * ns + b.2] + emit.get(b.0, b.1, b.2);
        }
        total += lt[d.path()[d.path().len() - 1].2 * ns + m.end()];
        assert!(
            (total - d.log_prob()).abs() < 1e-12,
            "rescoring the path gave {total}, the chart said {}",
            d.log_prob()
        );
    }

    #[test]
    fn an_impossible_machine_is_refused() {
        let (sm, pi) = jc69(4, 0.7);
        let mut lt = vec![f64::NEG_INFINITY; 25];
        lt[1] = (0.5_f64).ln();
        lt[6] = (0.5_f64).ln();
        let m = Machine::new(lt, &[0, 1, 2, 3, 4]).unwrap();
        assert!(
            decode(&m, &[0, 1], &[0, 1], &sm, &pi).is_err(),
            "a machine that cannot terminate must not yield a path"
        );
    }

    #[test]
    fn two_empty_sequences_give_the_bare_origin() {
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let d = decode(&m, &[], &[], &sm, &pi).unwrap();
        assert_eq!(d.path(), &[(0, 0, m.start())]);
        let expect = m.log_trans(m.start(), m.end());
        assert!((d.log_prob() - expect).abs() < 1e-15);
    }
}
