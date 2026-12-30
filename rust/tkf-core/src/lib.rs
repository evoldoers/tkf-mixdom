//! The primitives the TKF models are assembled from: TKF91 and TKF92
//! transition matrices with the BDI quantities underneath them, and the GTR
//! substitution model with its transition kernel.
//!
//! The two halves are independent and meet only in the caller. An alignment
//! needs both, because a pair HMM scores an indel history with one and a
//! residue with the other, and [`tkf-align`](https://docs.rs/tkf-align) takes
//! them as separate arguments for that reason. The substitution model lives in
//! [`subst`]; everything else here is the indel process.
//!
//! The reference implementation is the JAX one in `python/tkfmixdom`. This
//! crate is checked against it through the conformance vectors in
//! `python/tkfmixdom/conformance/vectors/`, which the reference generates
//! and `tests/conformance.rs` reads: there is no JAX here and no Python at
//! test time, only JSON.
//!
//! No autodiff. Every derivative this crate will eventually need is written
//! out in closed form, which is possible because the sufficient statistics
//! come from a score identity on the finite-time transition probabilities
//! rather than from differentiating a program.
//!
//! # The equal-rate case
//!
//! At `lambda == mu` the textbook expressions for `beta` and `gamma` are
//! 0/0. Rather than branch on a threshold, this crate uses the
//! reparameterization
//!
//! ```text
//! beta = lambda t r / (mu t r + 1),   r = expm1(eps t) / (eps t),  eps = mu - lambda
//! ```
//!
//! where `r` is continuous at `eps = 0` with `r = 1`. The result is exact at
//! `lambda == mu` and accurate either side of it, with no window inside
//! which an approximation is substituted. See `docs/equal-rates.md`.

#![forbid(unsafe_code)]

pub mod subst;

pub use subst::{expm, jc69, lg08, symmetric_eigen, GtrFactor, AMINO_ACIDS};

/// Everything this crate refuses to do.
///
/// The indel half is total and reaches none of these: a transition matrix
/// exists for every pair of rates and every time, which is why the functions
/// below return their matrices rather than a result. The substitution half is
/// not, because a matrix the caller supplies can fail to be the thing it is
/// supposed to be, and because the symmetric diagonalization is defined only
/// for a reversible model.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// An array was not the length its companions imply.
    Shape {
        /// Which array.
        what: &'static str,
        /// The length implied by the rest.
        want: usize,
        /// The length given.
        got: usize,
    },
    /// Something was empty that cannot be.
    Empty(&'static str),
    /// The exchangeability matrix disagrees with its own transpose.
    ///
    /// Reported rather than averaged away: see the module documentation of
    /// [`subst`] for why symmetrizing silently is a change of model.
    NotSymmetric {
        /// The row of the first disagreeing pair, scanning the upper triangle.
        row: usize,
        /// Its column.
        col: usize,
        /// The entry above the diagonal.
        upper: f64,
        /// The entry below it.
        lower: f64,
    },
    /// A negative entry in the exchangeability matrix.
    ///
    /// A negative substitution rate makes `Q` something other than a
    /// generator, so the chain it would describe does not exist. Reported for
    /// the reason [`subst`] gives: the eigenvalue clamp would otherwise delete
    /// the positive eigenvalue that says so and return a plausible-looking
    /// kernel with a negative entry in it.
    NegativeRate {
        /// The row of the offending entry.
        row: usize,
        /// Its column.
        col: usize,
        /// Its value.
        value: f64,
    },
    /// An equilibrium frequency that is not strictly positive and finite.
    ///
    /// Reported rather than floored, for the reason [`subst`] gives: a floor
    /// applied to the similarity but not to the generator returns a finite
    /// wrong answer in place of a loud failure.
    Frequency {
        /// Which entry.
        index: usize,
        /// Its value.
        value: f64,
    },
    /// A matrix that should have been factorable was not.
    ///
    /// Reachable in principle from [`expm`], whose Pade denominator is
    /// provably well conditioned inside the scaling threshold, so in practice
    /// this reports an input that was already not finite.
    Singular,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape { what, want, got } => {
                write!(f, "{what} should hold {want} values, not {got}")
            }
            Self::Empty(what) => write!(f, "{what} is not allowed"),
            Self::NotSymmetric {
                row,
                col,
                upper,
                lower,
            } => write!(
                f,
                "the exchangeability matrix is not symmetric: entry {row},{col} is \
                 {upper} and {col},{row} is {lower}"
            ),
            Self::NegativeRate { row, col, value } => write!(
                f,
                "the exchangeability matrix has a negative rate: entry \
                 {row},{col} is {value}"
            ),
            Self::Frequency { index, value } => write!(
                f,
                "equilibrium frequency {index} is {value}, which is not a strictly \
                 positive finite number"
            ),
            Self::Singular => write!(f, "the matrix could not be factored"),
        }
    }
}

impl std::error::Error for Error {}

/// Pair HMM states, in the order the matrices use.
pub const S: usize = 0;
pub const M: usize = 1;
pub const I: usize = 2;
pub const D: usize = 3;
pub const E: usize = 4;

/// A 5x5 Pair HMM transition matrix, rows and columns ordered S, M, I, D, E.
pub type Trans = [[f64; 5]; 5];

/// `(e^x - 1) / x`, continuous at zero where it is 1.
///
/// `f64::exp_m1` is accurate for small `x`, but the quotient still loses
/// everything to cancellation once `|x|` is near the point where `x` itself
/// rounds, so below a cutoff the Taylor series is used instead. The cutoff
/// is where the two agree to better than f64's own resolution.
#[inline]
pub fn expm1_ratio(x: f64) -> f64 {
    if x.abs() < 1e-5 {
        // 1 + x/2 + x^2/6 + x^3/24, by Horner.
        1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0)))
    } else {
        x.exp_m1() / x
    }
}

/// `alpha`: the probability that a surviving link's residue is still there.
#[inline]
pub fn tkf_alpha(del_rate: f64, t: f64) -> f64 {
    (-del_rate * t).exp()
}

/// `kappa = lambda / mu`, the expected-length ratio. Finite sequences need
/// `kappa < 1`.
#[inline]
pub fn tkf_kappa(ins_rate: f64, del_rate: f64) -> f64 {
    ins_rate / del_rate
}

/// `beta`, by the branch-free reparameterization described at the crate root.
#[inline]
pub fn tkf_beta(ins_rate: f64, del_rate: f64, t: f64) -> f64 {
    let eps = del_rate - ins_rate;
    // `eps * t` is capped at 300. Above 709.78 `exp_m1` overflows, and the
    // product `t * r` overflows below that for large `t`; either sends
    // numerator and denominator both to infinity and `beta` to NaN. The cap
    // costs nothing, because `beta` is `lambda/mu` to machine precision from
    // about `eps * t = 40` upward: at 300 the omitted term is of order
    // `exp(-300)`. The `overflow-regime` conformance case pins this, and
    // caught this crate returning NaN there before the cap went in.
    let r = expm1_ratio((eps * t).min(300.0));
    ins_rate * t * r / (del_rate * t * r + 1.0)
}


/// `(e^x - 1 - x)/x^2`, continuous at zero where it is 1/2.
///
/// The series seam sits at `|x| < 0.1`, matching the reference's
/// `_expm1_ratio2`; the quotient loses digits below that, and the series
/// needs twelve terms to reach it from above.
pub fn expm1_ratio2(x: f64) -> f64 {
    const COEFFS: [f64; 12] = [
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
        1.0 / 6227020800.0,
    ];
    if x.abs() < 0.1 {
        let mut series = 0.0;
        for c in COEFFS.iter().rev() {
            series = series * x + c;
        }
        return series;
    }
    let safe = if x.abs() < 1e-30 { 1.0 } else { x };
    (x.exp_m1() - x) / (safe * safe)
}

/// `G(m) - G(u)` with `G(x) = (e^x - 1 - x)/x`, by whichever exact form does
/// not cancel.
///
/// The loss is governed by the ratio `u/m`, which is `1 - kappa`, and not by
/// the magnitudes: a smooth function's difference at two points loses digits
/// exactly as those points converge. The branch keys on that ratio first.
///
/// * `u < 0`, or `u/m <= 1/2`: the plain difference. For `u < 0` it is a sum
///   of magnitudes, since `G(m) > 0 > G(u)`; for `u <= m/2` the two values
///   differ by at least a factor.
/// * `u/m > 1/2` with `u < 2`: the divided-difference series
///   `G(m) - G(u) = d * sum_k (sum_{j<k} m^j u^{k-1-j})/(k+1)!`, exact, and
///   for `m, u >= 0` positive term by term, so it cannot cancel at any
///   magnitude. Here `m < 2u < 4` bounds the count: the term at `k` is at
///   most `k 4^{k-1}/(k+1)!`, below 1e-19 by `k = 35`.
/// * `u/m > 1/2` with `u >= 2`: factor `e^u` out of the exact rearrangement
///   `G(m) - G(u) = [u e^m - m e^u + d]/(mu)`. With `e^m = e^u e^d`,
///   `G(m) - G(u) = d [e^u (u expm1(d)/d - 1) + 1]/(mu)`, whose bracket is
///   dominated by `e^u u` for `u >= 2`.
///
/// `d` is passed in rather than formed as `m - u`: at `kappa = 1e-12` that
/// subtraction cancels twelve digits and costs the whole gain.
///
/// Unlike the reference this branches for real, there being no tracing to
/// satisfy; the decision logic is the same and the arithmetic within each
/// branch is identical.
fn g_diff(m: f64, u: f64, d: f64) -> f64 {
    const SERIES_TERMS: usize = 35;
    let close = u >= 0.0 && m > 0.0 && u / m > 0.5;
    if !close {
        return m * expm1_ratio2(m) - u * expm1_ratio2(u);
    }
    if u >= 2.0 {
        return d * (u.exp() * (u * expm1_ratio(d) - 1.0) + 1.0) / (m * u);
    }
    let mut total = 0.0;
    let mut h = 1.0; // h_1 = 1
    let mut u_pow = 1.0; // u^0
    let mut fact = 2.0; // (k+1)! at k = 1
    for k in 1..=SERIES_TERMS {
        total += h / fact;
        u_pow *= u;
        h = m * h + u_pow; // h_{k+1} = m h_k + u^k
        fact *= (k + 2) as f64;
    }
    d * total
}

/// `gamma`, the insertion probability out of a delete state.
///
/// Written over the common denominator `(1 + mu t r) Phi`, which has no
/// vanishing factor, `gamma = N/D` with
///
/// ```text
/// D = (1 + mu t r) Phi      N = Phi - mu t r alpha = alpha mu t [G(m) - G(u)]
/// ```
///
/// the second equality following from `e^m - 1 - m r = m [G(m) - G(u)]`. Both
/// forms of `N` are exact and each cancels where the other does not, so the
/// branch is on `rho = mu t r alpha / Phi`, which is what measures the loss in
/// the subtraction: `rho -> 1` is total cancellation, `rho -> 0` none.
///
/// The direct form is what a transcription writes, and it cancels as `mu t`
/// goes to zero, where the true gamma is about `mu t / 2`. Measured against
/// 200-digit arithmetic over 1721 points in `mu`, `t` and `kappa`, all with
/// `gamma > 1e-30` so that the clamp downstream cannot make two zeros look
/// alike: this form holds to 4.92e-15 and the quotient reaches 3.93e+08, the
/// one better on 1634 points, worse on 80 and tied on 7. Its worst case is at
/// `mu = 3.16e-3`, `t = 31.6`, `kappa = 0.5`, where `mu t` is 0.0999 and
/// `expm1_ratio2` is at its series/quotient seam. The reference's `tkf_gamma`
/// quotes these same figures from the same measurement; keep the two in step,
/// and do not re-measure over a grid that includes `gamma` below 1e-30.
///
/// At `t == 0` both `beta` and `Phi` vanish, the quotient is 0/0, and the
/// limit is zero. Returning 1 there instead is a sign inversion, and the
/// `zero-time` conformance case exists to catch it.
#[inline]
pub fn tkf_gamma(ins_rate: f64, del_rate: f64, t: f64) -> f64 {
    let m = del_rate * t;
    // `1 - alpha` as `-expm1(-mu t)`, not as `1.0 - exp(-mu t)`: for small
    // `mu t` the subtraction loses most of its digits and gamma divides by
    // the result.
    let phi = -(-m).exp_m1();
    if phi.abs() < 1e-30 {
        return 0.0;
    }
    // `eps t` is capped at 300 exactly as in `tkf_beta` and for the same
    // reason. The two must cap alike, gamma being defined through beta.
    let u = ((del_rate - ins_rate) * t).min(300.0);
    let alpha = (-m).exp();
    let mr = m * expm1_ratio(u);
    let mra = mr * alpha;
    let numerator = if mra > 0.5 * phi {
        alpha * m * g_diff(m, u, ins_rate * t)
    } else {
        phi - mra
    };
    numerator / ((1.0 + mr) * phi)
}

/// Refuse `lambda > mu` in a model that assumes the equilibrium length
/// distribution.
///
/// The joint Pair HMMs carry a `(1 - kappa)` factor into End, kappa =
/// lambda/mu being the success probability of the ancestor's own geometric
/// length distribution. Past kappa = 1 that factor goes negative: at
/// lambda=0.05, mu=0.03, t=1 the reference's `tkf91_trans` carries -0.6507
/// into End and `tkf92_trans` -0.6346. Every row still sums to 1, so nothing
/// downstream can tell the result from a distribution; it is a signed measure,
/// and a DP over it returns a number that looks like a probability and is not.
///
/// **`lambda == mu` is allowed.** There the factor is exactly zero rather than
/// negative, which is degenerate but representable: the End column vanishes
/// and a DP over it finds no path, which `dp.rs` already refuses outright by
/// its own zero-mass check. The conformance vectors and the equal-rate tests
/// depend on getting that rather than a panic, so the predicate is a strict
/// `lambda > mu` with no epsilon.
///
/// **The transducer is not refused.** `tkf91_trans_cond` divides the geometric
/// prior out, has no kappa in it, and stays non-negative for every kappa, so
/// what fails past kappa = 1 is the ancestor's equilibrium and not the process
/// conditioned on the ancestor. That route stays open in exactly this regime,
/// as does `m_step_indel_conditioned` in `tkf-train`.
///
/// This panics rather than returning a `Result`, which is the opposite of
/// `subst::GtrFactor::new`, and the difference is the source of the input.
/// `S` and `pi` are read from data and a caller can reasonably be handed a bad
/// pair, so those are validated. The rates come from an M-step that
/// guarantees `mu > lambda`, and `tkf-train`'s `m_step_indel` clamps kappa
/// below 1 to keep it that way, so reaching here is a programming error.
/// `tkf-wasm` is the one place rates arrive from outside; its inner layer
/// checks them and returns `Err` before calling, because a panic on the wasm32
/// target aborts the module.
///
/// # Panics
///
/// If `ins_rate > del_rate`.
fn refuse_lambda_above_mu(ins_rate: f64, del_rate: f64, who: &str) {
    assert!(
        ins_rate <= del_rate,
        "{who}: the insertion rate exceeds the deletion rate (lambda={ins_rate} \
         > mu={del_rate}). This model assumes the ancestor's equilibrium length \
         distribution, which is geometric with success probability 1 - kappa, so \
         past kappa = 1 it is a signed measure rather than a distribution and its \
         End column goes negative. lambda == mu is permitted and gives a zero End \
         column. For kappa > 1 use the ancestor-length-conditioned route instead: \
         tkf91_trans_cond for the transducer and m_step_indel_conditioned for the \
         rates."
    );
}

/// The TKF91 Pair HMM transition matrix.
///
/// Rows S, M and I share a distribution; row D differs only in using
/// `gamma` where the others use `beta`. Row E is absorbing and stays zero,
/// which is the convention the reference uses.
pub fn tkf91_trans(ins_rate: f64, del_rate: f64, t: f64) -> Trans {
    refuse_lambda_above_mu(ins_rate, del_rate, "tkf91_trans");
    let alpha = tkf_alpha(del_rate, t);
    let beta = tkf_beta(ins_rate, del_rate, t);
    let gamma = tkf_gamma(ins_rate, del_rate, t);
    let kappa = tkf_kappa(ins_rate, del_rate);

    let mut tau: Trans = [[0.0; 5]; 5];
    for &src in &[S, M, I] {
        tau[src][M] = (1.0 - beta) * kappa * alpha;
        tau[src][I] = beta;
        tau[src][D] = (1.0 - beta) * kappa * (1.0 - alpha);
        tau[src][E] = (1.0 - beta) * (1.0 - kappa);
    }
    tau[D][M] = (1.0 - gamma) * kappa * alpha;
    tau[D][I] = gamma;
    tau[D][D] = (1.0 - gamma) * kappa * (1.0 - alpha);
    tau[D][E] = (1.0 - gamma) * (1.0 - kappa);
    tau
}

/// The TKF91 matrix with the ancestor-length prior divided out.
///
/// The `kappa` factor is removed from the M and D entries and the
/// `1 - kappa` factor from the E entries, which leaves a matrix whose rows
/// do not sum to one but whose forward-backward posteriors are the same.
/// Use it when `kappa` is near one, where `log(1 - kappa)` is the problem.
pub fn tkf91_trans_cond(ins_rate: f64, del_rate: f64, t: f64) -> Trans {
    let alpha = tkf_alpha(del_rate, t);
    let beta = tkf_beta(ins_rate, del_rate, t);
    let gamma = tkf_gamma(ins_rate, del_rate, t);

    let mut tau: Trans = [[0.0; 5]; 5];
    for &src in &[S, M, I] {
        tau[src][M] = (1.0 - beta) * alpha;
        tau[src][I] = beta;
        tau[src][D] = (1.0 - beta) * (1.0 - alpha);
        tau[src][E] = 1.0 - beta;
    }
    tau[D][M] = (1.0 - gamma) * alpha;
    tau[D][I] = gamma;
    tau[D][D] = (1.0 - gamma) * (1.0 - alpha);
    tau[D][E] = 1.0 - gamma;
    tau
}

/// The TKF92 Pair HMM transition matrix.
///
/// TKF91 with a fragment-extension self-loop of probability `ext` on each
/// of M, I and D: with probability `ext` the fragment continues in the same
/// state, and with the rest it ends and a new fragment starts under the
/// TKF91 distribution. The S row starts the first fragment and so is
/// TKF91's unchanged.
pub fn tkf92_trans(ins_rate: f64, del_rate: f64, t: f64, ext: f64) -> Trans {
    refuse_lambda_above_mu(ins_rate, del_rate, "tkf92_trans");
    let tau91 = tkf91_trans(ins_rate, del_rate, t);
    let mut tau: Trans = [[0.0; 5]; 5];

    for col in 0..5 {
        tau[S][col] = tau91[S][col];
    }
    for &src in &[M, I, D] {
        for col in 0..5 {
            tau[src][col] = (1.0 - ext) * tau91[src][col];
        }
        tau[src][src] += ext;
    }
    tau
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of the joint matrix are distributions; E is absorbing.
    fn assert_stochastic(tau: &Trans, what: &str) {
        for (r, row) in tau.iter().take(4).enumerate() {
            let sum: f64 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "{what}: row {r} sums to {sum}");
            assert!(
                row.iter().all(|&v| v >= 0.0),
                "{what}: row {r} has a negative entry"
            );
        }
        assert!(
            tau[E].iter().all(|&v| v == 0.0),
            "{what}: E row is not absorbing"
        );
    }

    #[test]
    fn expm1_ratio_is_one_at_zero() {
        assert_eq!(expm1_ratio(0.0), 1.0);
    }

    #[test]
    fn the_two_branches_agree_where_they_meet() {
        // Both formulas evaluated at the same x, at the cutoff: if they
        // disagreed there, the cutoff would put a step into every beta.
        let x = 1e-5_f64;
        let taylor = 1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0)));
        let quotient = x.exp_m1() / x;
        assert!((taylor - quotient).abs() < 1e-15, "{taylor} vs {quotient}");
    }

    #[test]
    fn expm1_ratio_beats_the_naive_quotient_near_zero() {
        // The reason for the Taylor branch. At 1e-18 the naive quotient has
        // lost the answer entirely, while the series is exact to f64.
        let x = 1e-18_f64;
        let naive = (x.exp() - 1.0) / x;
        assert_eq!(naive, 0.0, "the naive quotient is expected to collapse");
        assert!((expm1_ratio(x) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn beta_at_equal_rates_is_the_closed_form_limit() {
        let (lam, t) = (0.05, 0.7);
        let expected = lam * t / (1.0 + lam * t);
        assert!((tkf_beta(lam, lam, t) - expected).abs() < 1e-15);
    }

    #[test]
    fn beta_approaches_its_equal_rate_value_linearly() {
        // The thing the reparameterization exists for. beta does vary with
        // lambda, so the test is not that it stops varying: it is that the
        // variation shrinks in proportion to the gap, with no step and no
        // window inside which the answer freezes.
        let (mu, t) = (0.05, 0.7);
        let at = tkf_beta(mu, mu, t);
        let mut previous = f64::INFINITY;
        for d in [1e-3, 1e-5, 1e-7, 1e-9, 1e-11] {
            let gap = (tkf_beta(mu - mu * d, mu, t) - at).abs();
            assert!(
                gap < 0.05 * d,
                "lambda = mu(1 - {d}): gap {gap} is not O(d)"
            );
            assert!(gap < previous, "the gap stopped shrinking at d = {d}");
            previous = gap;
        }
    }

    #[test]
    fn matrices_are_stochastic_over_a_grid() {
        for &(lam, mu) in &[(0.03, 0.04), (0.2, 0.3), (0.05, 0.05), (0.0311, 0.0317)] {
            for &t in &[1e-4, 0.1, 0.7, 10.0] {
                assert_stochastic(&tkf91_trans(lam, mu, t), "tkf91");
                for &ext in &[0.0, 0.2, 0.674, 0.95] {
                    assert_stochastic(&tkf92_trans(lam, mu, t, ext), "tkf92");
                }
            }
        }
    }

    #[test]
    fn tkf92_at_zero_extension_is_tkf91() {
        let (lam, mu, t) = (0.03, 0.04, 0.5);
        let a = tkf91_trans(lam, mu, t);
        let b = tkf92_trans(lam, mu, t, 0.0);
        for r in 0..5 {
            for c in 0..5 {
                assert!((a[r][c] - b[r][c]).abs() < 1e-15, "({r},{c})");
            }
        }
    }

    #[test]
    fn conditional_matrix_is_the_joint_with_the_prior_divided_out() {
        let (lam, mu, t) = (0.03, 0.04, 0.5);
        let kappa = tkf_kappa(lam, mu);
        let joint = tkf91_trans(lam, mu, t);
        let cond = tkf91_trans_cond(lam, mu, t);
        for src in 0..4 {
            assert!((joint[src][M] - kappa * cond[src][M]).abs() < 1e-15);
            assert!((joint[src][D] - kappa * cond[src][D]).abs() < 1e-15);
            assert!((joint[src][I] - cond[src][I]).abs() < 1e-15);
            assert!((joint[src][E] - (1.0 - kappa) * cond[src][E]).abs() < 1e-15);
        }
    }

    #[test]
    fn conditional_matrix_stays_finite_at_equal_rates() {
        let cond = tkf91_trans_cond(0.05, 0.05, 0.7);
        let joint = tkf91_trans(0.05, 0.05, 0.7);
        for src in 0..4 {
            assert_eq!(joint[src][E], 0.0, "the joint E entry should vanish");
            assert!(cond[src][E] > 0.0 && cond[src][E].is_finite());
        }
    }
    #[test]
    #[should_panic(expected = "the insertion rate exceeds the deletion rate")]
    fn tkf91_refuses_lambda_above_mu() {
        let _ = tkf91_trans(0.05, 0.03, 1.0);
    }

    #[test]
    #[should_panic(expected = "the insertion rate exceeds the deletion rate")]
    fn tkf92_refuses_lambda_above_mu() {
        let _ = tkf92_trans(0.05, 0.03, 1.0, 0.7);
    }

    /// kappa = 1 is degenerate but representable, so it is not refused.
    ///
    /// The End column is zero there rather than negative, and the conformance
    /// vectors and the equal-rate tests depend on getting that matrix rather
    /// than a panic. The predicate is a strict `lambda > mu` with no epsilon,
    /// so one ulp either side falls on its own side of the line.
    #[test]
    fn equal_rates_are_allowed_and_end_is_zero() {
        for &(lam, mu) in &[(0.05, 0.05), (0.03, 0.03), (1.0, 1.0)] {
            for tau in [tkf91_trans(lam, mu, 1.0), tkf92_trans(lam, mu, 1.0, 0.7)] {
                for (row, entries) in tau.iter().enumerate() {
                    assert_eq!(
                        entries[E], 0.0,
                        "lambda = mu = {lam}: row {row} can still reach End"
                    );
                }
                assert!(tau.iter().all(|r| r.iter().all(|v| v.is_finite())));
            }
        }
        // One ulp below is admissible and must build.
        let mu: f64 = 0.05;
        let _ = tkf91_trans(f64::from_bits(mu.to_bits() - 1), mu, 1.0);
    }

    /// The transducer stays open in exactly the regime the Pair HMM refuses.
    ///
    /// `tkf91_trans_cond` divides the geometric prior out and carries no kappa,
    /// so what fails past kappa = 1 is the ancestor's equilibrium rather than
    /// the process conditioned on the ancestor. If this ever panics or goes
    /// negative, the refusal above has become a dead end instead of a
    /// redirection.
    #[test]
    fn the_transducer_is_not_refused() {
        for &(lam, mu) in &[(0.05, 0.03), (0.05, 0.05), (0.03, 0.05), (5.0, 0.05)] {
            let tau = tkf91_trans_cond(lam, mu, 1.0);
            for (row, entries) in tau.iter().enumerate() {
                for (col, &v) in entries.iter().enumerate() {
                    assert!(
                        v >= 0.0 && v.is_finite(),
                        "lambda={lam}, mu={mu}: entry [{row}][{col}] is {v}"
                    );
                }
            }
        }
    }

}
