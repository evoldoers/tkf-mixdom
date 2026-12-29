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

/// `gamma`, the insertion probability out of a delete state.
///
/// `gamma = 1 - mu beta / (lambda (1 - alpha))`. As `t` goes to zero both
/// `beta` and `1 - alpha` vanish and the quotient tends to a finite limit;
/// the guard keeps the division defined at exactly `t == 0`, where the
/// numerator is zero too and `gamma` is zero.
#[inline]
pub fn tkf_gamma(ins_rate: f64, del_rate: f64, t: f64) -> f64 {
    let beta = tkf_beta(ins_rate, del_rate, t);
    // `1 - alpha` as `-expm1(-mu t)`, not as `1.0 - exp(-mu t)`. For small
    // `mu t` the subtraction loses most of its digits to cancellation, and
    // gamma divides by the result: at `mu t = 5e-6` the naive form costs
    // 2.2e-12 absolute. The reference formed it the naive way until
    // 2026-12-28 and now forms it this way, so the two agree.
    let phi = -(-del_rate * t).exp_m1();
    // At t = 0 both beta and phi vanish and the quotient is 0/0. The limit
    // is gamma -> 0, since beta ~ lambda t and phi ~ mu t make the quotient
    // tend to 1. Without this the clamped phi gives 0/1e-30 = 0 and so
    // gamma = 1, which is the wrong end of the interval. The reference
    // guards the same way and at the same place.
    if phi.abs() < 1e-30 {
        return 0.0;
    }
    1.0 - del_rate * beta / (ins_rate * phi)
}

/// The TKF91 Pair HMM transition matrix.
///
/// Rows S, M and I share a distribution; row D differs only in using
/// `gamma` where the others use `beta`. Row E is absorbing and stays zero,
/// which is the convention the reference uses.
pub fn tkf91_trans(ins_rate: f64, del_rate: f64, t: f64) -> Trans {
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
}
