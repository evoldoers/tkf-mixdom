//! Forward-backward over the pair-HMM lattice, as an anti-diagonal sweep with
//! one scale factor per diagonal.
//!
//! # Why the scaling is per diagonal and not per cell
//!
//! The weights on a path decay geometrically, so a lattice of any size
//! underflows in plain probability. The two usual answers are to work in logs,
//! paying a `ln` and an `exp` per cell, or to divide each wavefront by its own
//! largest entry and accumulate the logs of those divisors. This takes the
//! second.
//!
//! Per **cell** scaling does not work here, and the reason is the three
//! advance classes. A Match at `(i, j)` reads diagonal `k-2`, while an Insert
//! and a Delete read `k-1`, so predecessors of one cell carry different
//! accumulated factors. Per-diagonal scaling keeps that difference to one
//! known ratio: the Match class is behind by exactly `c_{k-1}`, so it is
//! corrected once per diagonal rather than per cell.
//!
//! Writing `C_k` for the product of the scale factors to diagonal `k`, the
//! stored forward weight is `f_k = F_k / C_k` and the stored backward weight is
//! `b_k = B_k * C_k / C_K`, so `f_k * b_k = F_k * B_k / C_K` and a posterior is
//! that product over the likewise-scaled partition function, with every factor
//! cancelling. The reported `log_prob` is `ln(z) + sum_k ln(c_k)`.
//!
//! # What the forward weight includes
//!
//! `F[i][j][v]` is the weight of every path reaching cell `(i, j)` in state
//! `v`, **including** the emission at `(i, j)`; `B[i][j][v]` is the weight of
//! every continuation from there, **excluding** it. That asymmetry is the
//! reference's and it is what makes `F * B / Z` a posterior rather than
//! double-counting or dropping a cell's emission.

use crate::{Band, Emissions, Error, Machine};

/// What a sweep produces.
#[derive(Debug, Clone)]
pub struct Forward {
    log_prob: f64,
    log_scale: Vec<f64>,
}

impl Forward {
    /// The log partition function, `ln P(x, y)`.
    #[must_use]
    pub fn log_prob(&self) -> f64 {
        self.log_prob
    }

    /// The log of each diagonal's scale factor, for a caller that wants to
    /// replay the sweep.
    #[must_use]
    pub fn log_scale(&self) -> &[f64] {
        &self.log_scale
    }
}

/// A full forward-backward: the partition function, the posteriors and the
/// expected transition counts.
#[derive(Debug, Clone)]
pub struct Posteriors {
    log_prob: f64,
    post: Vec<f64>,
    expected_trans: Vec<f64>,
    lx: usize,
    ly: usize,
    n: usize,
}

impl Posteriors {
    /// The log partition function, `ln P(x, y)`.
    #[must_use]
    pub fn log_prob(&self) -> f64 {
        self.log_prob
    }

    /// The posterior probability of being in `state` at cell `(i, j)`.
    #[must_use]
    pub fn at(&self, i: usize, j: usize, state: usize) -> f64 {
        self.post[(i * (self.ly + 1) + j) * self.n + state]
    }

    /// The posterior tensor, `(lx+1, ly+1, n_states)` row-major, as the
    /// vectors carry it.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.post
    }

    /// The expected number of times the chain took each transition,
    /// `n_states` by `n_states` row-major, indexed from-then-to.
    #[must_use]
    pub fn expected_trans(&self) -> &[f64] {
        &self.expected_trans
    }

    /// The posterior that `x[i-1]` is aligned to `y[j-1]`, summed over every
    /// Match state.
    ///
    /// This is what a decoder wants, and for MixDom it is a sum over `N*K`
    /// Match states rather than a single one, which is why it is a method
    /// here rather than a column of the tensor.
    #[must_use]
    pub fn match_posterior(&self, machine: &Machine, i: usize, j: usize) -> f64 {
        machine
            .by_type()
            .matches
            .iter()
            .map(|&v| self.at(i, j, v))
            .sum()
    }

    /// Every match posterior above `floor`, as `(i, j, p)` with `i` and `j`
    /// one-based into the sequences.
    ///
    /// Sparse because a decoder reads only the mass that is actually there,
    /// and because this is the form a maximum-expected-accuracy traceback
    /// takes.
    #[must_use]
    pub fn sparse_match_posteriors(&self, machine: &Machine, floor: f64) -> Vec<(u32, u32, f32)> {
        let matches = machine.by_type().matches;
        let mut out = Vec::new();
        for i in 1..=self.lx {
            for j in 1..=self.ly {
                let p: f64 = matches.iter().map(|&v| self.at(i, j, v)).sum();
                if p > floor {
                    out.push((i as u32, j as u32, p as f32));
                }
            }
        }
        out
    }

    /// The ancestor length.
    #[must_use]
    pub fn lx(&self) -> usize {
        self.lx
    }

    /// The descendant length.
    #[must_use]
    pub fn ly(&self) -> usize {
        self.ly
    }
}

/// The flat slab holding one wavefront per diagonal.
///
/// One allocation rather than one per diagonal, with an offset table, so that
/// a checkpointed mode later becomes a change of offset policy and nothing
/// else.
struct Slab {
    data: Vec<f64>,
    offset: Vec<usize>,
}

impl Slab {
    fn new(band: &Band, n: usize) -> Self {
        let k_max = band.k_max();
        let mut offset = Vec::with_capacity(k_max + 2);
        let mut total = 0;
        for k in 0..=k_max {
            offset.push(total);
            total += n * band.width(k);
        }
        offset.push(total);
        Self {
            data: vec![0.0; total],
            offset,
        }
    }

    /// The weights of diagonal `k`, laid out state-major.
    fn diag(&self, k: usize) -> &[f64] {
        &self.data[self.offset[k]..self.offset[k + 1]]
    }

    fn diag_mut(&mut self, k: usize) -> &mut [f64] {
        let (a, b) = (self.offset[k], self.offset[k + 1]);
        &mut self.data[a..b]
    }

    /// The index of state `v` at row `i` within diagonal `k`'s slab.
    fn idx(band: &Band, k: usize, i: usize, v: usize) -> Option<usize> {
        band.slab_index(k, i).map(|c| v * band.width(k) + c)
    }
}

/// The forward sweep alone, when only the likelihood is wanted.
///
/// # Errors
///
/// Returns [`Error::DeadDiagonal`] if some wavefront holds no probability at
/// all, which means the band admits no path through it.
pub fn forward(machine: &Machine, emit: &Emissions, band: &Band) -> Result<Forward, Error> {
    let (f, log_scale, log_prob) = forward_slab(machine, emit, band)?;
    drop(f);
    Ok(Forward {
        log_prob,
        log_scale,
    })
}

/// The forward sweep, returning the slab so a backward pass can meet it.
fn forward_slab(
    machine: &Machine,
    emit: &Emissions,
    band: &Band,
) -> Result<(Slab, Vec<f64>, f64), Error> {
    let n = machine.len();
    let (lx, ly) = (emit.lx(), emit.ly());
    if band.n_rows() != lx || band.n_cols() != ly {
        return Err(Error::BandMismatch {
            band: (band.n_rows(), band.n_cols()),
            seqs: (lx, ly),
        });
    }
    let groups = machine.by_type();
    let k_max = lx + ly;

    let mut f = Slab::new(band, n);
    // log_c[k] is this diagonal's own scale factor; cum[k] is the product to
    // here. Both are kept, because the two passes want different ones and
    // conflating them is a silent error: the Match correction is a SINGLE
    // factor, not the accumulated one.
    let mut log_c: Vec<f64> = vec![0.0; k_max + 1];
    let mut cum: Vec<f64> = vec![0.0; k_max + 1];

    // Diagonal 0 is the single cell (0,0), where the chain starts.
    {
        let start = machine.start();
        let w = band.width(0);
        let idx = Slab::idx(band, 0, 0, start).ok_or(Error::DeadDiagonal { k: 0 })?;
        let d = f.diag_mut(0);
        debug_assert_eq!(d.len(), n * w);
        d[idx] = 1.0;
        // No scaling on a weight of exactly 1.
    }

    let mut scratch_emit = vec![0.0; n];
    for k in 1..=k_max {
        // The Match class reads diagonal k-2, which is one scale factor behind
        // the Insert and Delete classes reading k-1. This is that correction,
        // applied once per diagonal rather than per cell.
        let chi_match = if k >= 2 { (-log_c[k - 1]).exp() } else { 0.0 };

        let width = band.width(k);
        let imin = band.imin(k);
        let mut out = vec![0.0; n * width];

        for i in band.rows(k) {
            if k < i {
                continue;
            }
            let j = k - i;
            let col = i - imin;

            for (v, slot) in scratch_emit.iter_mut().enumerate() {
                *slot = emit.get(i, j, v).exp();
            }

            // Each emitting state reads the predecessor cell its own type
            // dictates, and silent states take nothing: Start is seeded and
            // End is read only at the corner.
            for (states, (di, dj), src_k, chi) in [
                (
                    &groups.matches,
                    (1_usize, 1_usize),
                    k.wrapping_sub(2),
                    chi_match,
                ),
                (&groups.inserts, (0, 1), k - 1, 1.0),
                (&groups.deletes, (1, 0), k - 1, 1.0),
            ] {
                if states.is_empty() || chi == 0.0 {
                    continue;
                }
                if di > i || dj > j {
                    continue;
                }
                let (pi, pj) = (i - di, j - dj);
                let _ = pj;
                let Some(pcol) = band.slab_index(src_k, pi) else {
                    continue;
                };
                let pwidth = band.width(src_k);
                let prev = f.diag(src_k);
                for &v in states.iter() {
                    let mut acc = 0.0;
                    for u in 0..n {
                        let w = prev[u * pwidth + pcol];
                        if w != 0.0 {
                            acc += w * machine.log_trans(u, v).exp();
                        }
                    }
                    out[v * width + col] += acc * chi * scratch_emit[v];
                }
            }
        }

        // Scale by the wavefront's largest entry, and record its log.
        let c = out.iter().copied().fold(0.0_f64, f64::max);
        if !(c > 0.0 && c.is_finite()) {
            return Err(Error::DeadDiagonal { k });
        }
        for x in out.iter_mut() {
            *x /= c;
        }
        log_c[k] = c.ln();
        cum[k] = cum[k - 1] + log_c[k];
        f.diag_mut(k).copy_from_slice(&out);
    }

    // Leaving for the End state is a silent transition out of the corner.
    let end = machine.end();
    let kc = lx + ly;
    let ccol = band
        .slab_index(kc, lx)
        .ok_or(Error::DeadDiagonal { k: kc })?;
    let cw = band.width(kc);
    let corner = f.diag(kc);
    let mut z = 0.0;
    for u in 0..n {
        let w = corner[u * cw + ccol];
        if w != 0.0 {
            z += w * machine.log_trans(u, end).exp();
        }
    }
    let log_prob = z.ln() + cum[kc];
    Ok((f, cum, log_prob))
}

/// Forward, backward, posteriors and expected transition counts.
///
/// # Errors
///
/// Returns [`Error::DeadDiagonal`] if some wavefront holds no probability, and
/// [`Error::BandMismatch`] if the band is not the one these sequences induce.
pub fn forward_backward(
    machine: &Machine,
    emit: &Emissions,
    band: &Band,
) -> Result<Posteriors, Error> {
    let n = machine.len();
    let (lx, ly) = (emit.lx(), emit.ly());
    let groups = machine.by_type();
    let k_max = lx + ly;
    let end = machine.end();

    let (f, log_scale, log_prob) = forward_slab(machine, emit, band)?;

    // b_k = B_k * C_k / C_K, so the terminal cell, where C_k == C_K, holds the
    // transition-to-End column unscaled. The reference sets the same value at
    // the same place.
    let mut b = Slab::new(band, n);
    {
        let ccol = band
            .slab_index(k_max, lx)
            .ok_or(Error::DeadDiagonal { k: k_max })?;
        let cw = band.width(k_max);
        let d = b.diag_mut(k_max);
        for u in 0..n {
            d[u * cw + ccol] = machine.log_trans(u, end).exp();
        }
    }

    // z in the scaled units the sweep works in, so that f * b / z is a
    // probability with every scale factor cancelling.
    let z_scaled = (log_prob - log_scale[k_max]).exp();

    let mut scratch_emit = vec![0.0; n];
    for k in (0..k_max).rev() {
        let width = band.width(k);
        let imin = band.imin(k);
        let mut out = vec![0.0; n * width];
        // D_{k+dk}/D_k: one scale factor for the classes a diagonal ahead, two
        // for the Match class, which is two ahead.
        let chi1 = (-(log_scale[k + 1] - log_scale[k])).exp();
        let chi2 = if k + 2 <= k_max {
            (-(log_scale[k + 2] - log_scale[k])).exp()
        } else {
            0.0
        };

        for i in band.rows(k) {
            if k < i {
                continue;
            }
            let j = k - i;
            let col = i - imin;
            if i == lx && j == ly {
                // The corner is set, not accumulated.
                for u in 0..n {
                    out[u * width + col] = b.diag(k)[u * width + col];
                }
                continue;
            }

            for (states, (di, dj), dst_k, chi) in [
                (&groups.matches, (1_usize, 1_usize), k + 2, chi2),
                (&groups.inserts, (0, 1), k + 1, chi1),
                (&groups.deletes, (1, 0), k + 1, chi1),
            ] {
                if states.is_empty() || chi == 0.0 || dst_k > k_max {
                    continue;
                }
                let (si, sj) = (i + di, j + dj);
                if si > lx || sj > ly {
                    continue;
                }
                let Some(scol) = band.slab_index(dst_k, si) else {
                    continue;
                };
                let swidth = band.width(dst_k);
                let next = b.diag(dst_k);
                for (v, slot) in scratch_emit.iter_mut().enumerate() {
                    *slot = emit.get(si, sj, v).exp();
                }
                for u in 0..n {
                    let mut acc = 0.0;
                    for &v in states.iter() {
                        let bv = next[v * swidth + scol];
                        if bv != 0.0 {
                            acc += machine.log_trans(u, v).exp() * scratch_emit[v] * bv;
                        }
                    }
                    out[u * width + col] += acc * chi;
                }
            }
        }
        b.diag_mut(k).copy_from_slice(&out);
    }

    // Posteriors: F * B / Z, with the scale factors already cancelling.
    let mut post = vec![0.0; (lx + 1) * (ly + 1) * n];
    for k in 0..=k_max {
        let width = band.width(k);
        let imin = band.imin(k);
        let (fd, bd) = (f.diag(k), b.diag(k));
        for i in band.rows(k) {
            if k < i {
                continue;
            }
            let j = k - i;
            let col = i - imin;
            let cell = (i * (ly + 1) + j) * n;
            for v in 0..n {
                let p = fd[v * width + col] * bd[v * width + col] / z_scaled;
                post[cell + v] = p;
            }
        }
    }
    // The End state is reached from the corner, not occupied at a cell, so the
    // reference leaves its column at zero everywhere. Match that.
    for cell in post.chunks_mut(n) {
        cell[end] = 0.0;
    }

    // Expected transition counts. Every use of (u, v) is a forward weight at
    // the source, the transition, the emission at the destination and the
    // backward weight there.
    let mut expected_trans = vec![0.0; n * n];
    for k in 0..k_max {
        let width = band.width(k);
        let imin = band.imin(k);
        let fd = f.diag(k);
        let chi1 = (-(log_scale[k + 1] - log_scale[k])).exp();
        let chi2 = if k + 2 <= k_max {
            (-(log_scale[k + 2] - log_scale[k])).exp()
        } else {
            0.0
        };
        for i in band.rows(k) {
            if k < i {
                continue;
            }
            let j = k - i;
            let col = i - imin;
            for (states, (di, dj), dst_k, chi) in [
                (&groups.matches, (1_usize, 1_usize), k + 2, chi2),
                (&groups.inserts, (0, 1), k + 1, chi1),
                (&groups.deletes, (1, 0), k + 1, chi1),
            ] {
                if states.is_empty() || chi == 0.0 || dst_k > k_max {
                    continue;
                }
                let (si, sj) = (i + di, j + dj);
                if si > lx || sj > ly {
                    continue;
                }
                let Some(scol) = band.slab_index(dst_k, si) else {
                    continue;
                };
                let swidth = band.width(dst_k);
                let bd = b.diag(dst_k);
                for &v in states.iter() {
                    let bv = bd[v * swidth + scol];
                    if bv == 0.0 {
                        continue;
                    }
                    let ev = emit.get(si, sj, v).exp();
                    for u in 0..n {
                        let fu = fd[u * width + col];
                        if fu == 0.0 {
                            continue;
                        }
                        expected_trans[u * n + v] +=
                            fu * machine.log_trans(u, v).exp() * ev * bv * chi / z_scaled;
                    }
                }
            }
        }
    }
    // Leaving for End, which no cell-to-cell step covers.
    {
        let ccol = band
            .slab_index(k_max, lx)
            .ok_or(Error::DeadDiagonal { k: k_max })?;
        let cw = band.width(k_max);
        let corner = f.diag(k_max);
        for u in 0..n {
            let fu = corner[u * cw + ccol];
            if fu != 0.0 {
                expected_trans[u * n + end] += fu * machine.log_trans(u, end).exp() / z_scaled;
            }
        }
    }

    Ok(Posteriors {
        log_prob,
        post,
        expected_trans,
        lx,
        ly,
        n,
    })
}

/// Build the machine, emissions and full band, then sweep.
///
/// The convenience path, for a caller with two sequences and a model and no
/// opinion about banding.
///
/// # Errors
///
/// As [`forward_backward`], plus anything [`Emissions::build`] rejects.
pub fn align(
    machine: &Machine,
    x: &[usize],
    y: &[usize],
    sub_matrix: &[f64],
    pi: &[f64],
) -> Result<Posteriors, Error> {
    let emit = Emissions::build(machine, x, y, sub_matrix, pi)?;
    let band = Band::full(x.len(), y.len());
    forward_backward(machine, &emit, &band)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jc69(a: usize, p_same: f64) -> (Vec<f64>, Vec<f64>) {
        let p_diff = (1.0 - p_same) / (a - 1) as f64;
        let mut m = vec![p_diff; a * a];
        for u in 0..a {
            m[u * a + u] = p_same;
        }
        (m, vec![1.0 / a as f64; a])
    }

    /// A TKF91 machine from `tkf-core`, in the reference's S, M, I, D, E order.
    fn tkf91(lam: f64, mu: f64, t: f64) -> Machine {
        let tr = tkf_core::tkf91_trans(lam, mu, t);
        let mut lt = vec![0.0; 25];
        for u in 0..5 {
            for v in 0..5 {
                lt[u * 5 + v] = if tr[u][v] > 0.0 {
                    tr[u][v].ln()
                } else {
                    f64::NEG_INFINITY
                };
            }
        }
        Machine::new(lt, &[0, 1, 2, 3, 4]).unwrap()
    }

    /// A chart with no probability mass must not yield counts.
    ///
    /// The reference had a defect here, found on 2026-12-28: it normalizes
    /// every output by subtracting `log_prob`, so on an empty chart it
    /// subtracted its own sentinel from itself, and the cancellation returned
    /// a posterior of exactly 1.0 and a full set of expected transition
    /// counts for a pair of zero probability. The counts were finite and in
    /// range, so nothing downstream could tell them from real sufficient
    /// statistics. This crate reaches the same state by a different route,
    /// since a wavefront whose largest entry is zero has no usable scale
    /// factor, so the test here is that it refuses rather than inventing.
    ///
    /// The machine below cannot terminate: its only transition into End has
    /// probability zero, which is exactly what TKF92 does as the fragment
    /// extension goes to one, and what the whole pair HMM does at lambda =
    /// mu. No sequence pair has any probability under it.
    #[test]
    fn an_impossible_machine_yields_no_counts() {
        let (sm, pi) = jc69(4, 0.7);
        let mut lt = vec![f64::NEG_INFINITY; 25];
        // Start -> Match, Match -> Match, and nothing reaches End.
        // Row-major over 5 states: Start -> Match is index 1, Match -> Match
        // is index 6. Nothing reaches End.
        lt[1] = (0.5_f64).ln();
        lt[6] = (0.5_f64).ln();
        let m = Machine::new(lt, &[0, 1, 2, 3, 4]).unwrap();
        let got = align(&m, &[0, 1, 2], &[0, 1, 2], &sm, &pi);
        match got {
            Err(Error::DeadDiagonal { .. }) => {}
            Err(e) => panic!("refused, but for the wrong reason: {e}"),
            Ok(r) => panic!(
                "an impossible machine returned log_prob {} and {} expected \
                 transitions; it must refuse instead",
                r.log_prob(),
                r.expected_trans().iter().sum::<f64>()
            ),
        }
    }

    /// The same, at the parameter boundary rather than by construction: a
    /// fragment extension of one leaves TKF92 unable to end a fragment.
    #[test]
    fn a_fragment_that_never_ends_yields_no_counts() {
        let (sm, pi) = jc69(4, 0.7);
        let tr = tkf_core::tkf92_trans(0.03, 0.031, 0.4, 1.0);
        let mut lt = vec![0.0; 25];
        for u in 0..5 {
            for v in 0..5 {
                lt[u * 5 + v] = if tr[u][v] > 0.0 {
                    tr[u][v].ln()
                } else {
                    f64::NEG_INFINITY
                };
            }
        }
        let m = Machine::new(lt, &[0, 1, 2, 3, 4]).unwrap();
        match align(&m, &[0, 1, 2], &[0, 1], &sm, &pi) {
            Err(_) => {}
            Ok(r) => {
                let total: f64 = r.expected_trans().iter().sum();
                assert!(
                    !total.is_finite() || total == 0.0,
                    "ext = 1 gave log_prob {} with {total} expected transitions; \
                     a chart of zero probability must report no counts",
                    r.log_prob()
                );
            }
        }
    }

    #[test]
    fn the_partition_function_is_a_log_probability() {
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let r = align(&m, &[0, 1, 2], &[0, 2, 1, 3], &sm, &pi).unwrap();
        assert!(r.log_prob() < 0.0, "got {}", r.log_prob());
        assert!(r.log_prob().is_finite());
    }

    #[test]
    fn forward_alone_agrees_with_forward_backward() {
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let (x, y) = ([0, 1, 2, 3], [3, 2, 1, 0]);
        let emit = Emissions::build(&m, &x, &y, &sm, &pi).unwrap();
        let band = Band::full(x.len(), y.len());
        let f = forward(&m, &emit, &band).unwrap();
        let fb = forward_backward(&m, &emit, &band).unwrap();
        assert!((f.log_prob() - fb.log_prob()).abs() < 1e-12);
    }

    #[test]
    fn the_backward_pass_recovers_the_partition_function() {
        // The posterior of occupying the Start state at the origin is 1: every
        // path begins there. This is the backward pass meeting the forward one.
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let r = align(&m, &[0, 1, 2], &[0, 2, 1], &sm, &pi).unwrap();
        assert!(
            (r.at(0, 0, m.start()) - 1.0).abs() < 1e-10,
            "start posterior {}",
            r.at(0, 0, m.start())
        );
    }

    #[test]
    fn the_path_leaves_the_start_once_and_reaches_the_end_once() {
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let r = align(&m, &[0, 1, 2, 3], &[0, 2, 1], &sm, &pi).unwrap();
        let n = m.len();
        let et = r.expected_trans();
        let out_of_start: f64 = (0..n).map(|v| et[m.start() * n + v]).sum();
        let into_end: f64 = (0..n).map(|u| et[u * n + m.end()]).sum();
        assert!(
            (out_of_start - 1.0).abs() < 1e-10,
            "out of start {out_of_start}"
        );
        assert!((into_end - 1.0).abs() < 1e-10, "into end {into_end}");
    }

    #[test]
    fn every_posterior_is_a_probability() {
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let r = align(&m, &[0, 1, 2, 3, 1], &[0, 2, 1, 3], &sm, &pi).unwrap();
        for &p in r.as_slice() {
            assert!((-1e-10..=1.0 + 1e-10).contains(&p), "posterior {p}");
        }
        for &c in r.expected_trans() {
            assert!(c >= -1e-10, "expected count {c}");
        }
    }

    #[test]
    fn a_longer_pair_still_sums_to_one_at_the_origin() {
        // The scaling has to hold over enough diagonals to matter.
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let x: Vec<usize> = (0..40).map(|i| i % 4).collect();
        let y: Vec<usize> = (0..37).map(|i| (i + 1) % 4).collect();
        let r = align(&m, &x, &y, &sm, &pi).unwrap();
        assert!(r.log_prob().is_finite());
        assert!((r.at(0, 0, m.start()) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn the_machine_is_a_distribution_over_pairs() {
        // Summing P(x, y) over every pair of length at most 3 must not exceed
        // 1, since the model is a distribution over pairs of sequences. The
        // single best test of the whole recursion, and it needs no oracle.
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let mut total = 0.0;
        for lx in 0..=3_usize {
            for ly in 0..=3_usize {
                for xi in 0..4_usize.pow(lx as u32) {
                    let x: Vec<usize> = (0..lx).map(|d| (xi / 4_usize.pow(d as u32)) % 4).collect();
                    for yi in 0..4_usize.pow(ly as u32) {
                        let y: Vec<usize> =
                            (0..ly).map(|d| (yi / 4_usize.pow(d as u32)) % 4).collect();
                        total += align(&m, &x, &y, &sm, &pi).unwrap().log_prob().exp();
                    }
                }
            }
        }
        assert!(total <= 1.0 + 1e-9, "total mass {total} exceeds 1");
        assert!(total > 0.0);
    }

    #[test]
    fn match_posteriors_are_summed_over_every_match_state() {
        let (sm, pi) = jc69(4, 0.9);
        let m = tkf91(0.03, 0.04, 0.5);
        let r = align(&m, &[0, 1, 2], &[0, 1, 2], &sm, &pi).unwrap();
        // Identical sequences at high identity: the diagonal should carry most
        // of the match mass.
        for d in 1..=3 {
            assert!(
                r.match_posterior(&m, d, d) > 0.5,
                "diagonal match posterior at {d} is {}",
                r.match_posterior(&m, d, d)
            );
        }
        let sparse = r.sparse_match_posteriors(&m, 0.5);
        assert_eq!(sparse.len(), 3);
        assert!(sparse.iter().all(|&(i, j, _)| i == j));
    }

    #[test]
    fn empty_sequences_give_the_empty_path() {
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let r = align(&m, &[], &[], &sm, &pi).unwrap();
        assert!(r.log_prob().is_finite(), "log_prob {}", r.log_prob());
        assert!((r.at(0, 0, m.start()) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_band_of_the_wrong_size_is_refused() {
        let (sm, pi) = jc69(4, 0.7);
        let m = tkf91(0.03, 0.04, 0.5);
        let emit = Emissions::build(&m, &[0, 1], &[0, 1], &sm, &pi).unwrap();
        assert!(forward_backward(&m, &emit, &Band::full(3, 3)).is_err());
        assert!(forward_backward(&m, &emit, &Band::full(2, 2)).is_ok());
    }
}
