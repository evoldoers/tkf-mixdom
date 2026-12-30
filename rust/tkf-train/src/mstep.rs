//! The closed-form M-steps.
//!
//! Every TKF model here has an exact M-step. Nothing in this module iterates,
//! searches a line, or calls an optimizer, and a failing test is never a
//! reason to introduce one: the count decompositions that make the M-steps
//! exact are solved problems, so a wrong answer means a wrong implementation.
//!
//! # The rates
//!
//! `lambda` and `mu` come out together, from the root in `(0, 1)` of a
//! quadratic in `kappa = lambda / mu`. The coefficients are built from the
//! BDI sufficient statistics and the two `kappa` count groups, and the root
//! is taken in whichever of the two algebraically equivalent forms keeps
//! `-B_k` and the square root adding rather than cancelling.
//!
//! The arrangement matters more than it looks. The textbook forms lose the
//! root as `b` approaches zero, where a `b` of one rounding unit returns
//! `lambda = 0`, and lose digits near `b = -L`, which is where fits actually
//! sit. The reference records both failures and the forms below are its
//! repair, transcribed rather than re-derived.
//!
//! # The fragment extension
//!
//! `ext` is the mean of a Beta posterior, which is one division once the two
//! counts are in hand. The work is in producing them, and
//! [`crate::tkf92_stats_from_counts`] does it.

/// Gamma priors on the two rates, sharing a rate parameter.
///
/// `Gamma(alpha_lam, beta)` on `lambda` and `Gamma(alpha_mu, beta)` on `mu`.
/// The pseudocounts enter before the quadratic is solved: `B` gains
/// `alpha_lam - 1`, `D` gains `alpha_mu - 1`, and `S` gains `beta`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndelPrior {
    /// Gamma shape on the insertion rate.
    pub alpha_lam: f64,
    /// Gamma shape on the deletion rate.
    pub alpha_mu: f64,
    /// The shared Gamma rate, which augments `S`.
    pub beta: f64,
}

impl IndelPrior {
    /// No prior: shapes of one and a rate of zero, so nothing is added.
    pub const FLAT: IndelPrior = IndelPrior {
        alpha_lam: 1.0,
        alpha_mu: 1.0,
        beta: 0.0,
    };
}

impl Default for IndelPrior {
    fn default() -> Self {
        IndelPrior::FLAT
    }
}

/// Gamma priors for the ancestor-length-conditioned rate M-step, one rate
/// parameter per indel rate.
///
/// `eq:mstep-cond` subscripts the Gamma rate as `beta_lam` and `beta_mu`,
/// where `IndelPrior` carries one shared `beta`. The shared case is
/// `beta_lam == beta_mu`, which is what `body-mixdom.tex` uses, so
/// `CondPrior::shared(alpha_lam, alpha_mu, beta)` reproduces `IndelPrior`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CondPrior {
    /// Gamma shape on the insertion rate.
    pub alpha_lam: f64,
    /// Gamma shape on the deletion rate.
    pub alpha_mu: f64,
    /// Gamma rate on the insertion rate, which augments `S + T`.
    pub beta_lam: f64,
    /// Gamma rate on the deletion rate, which augments `S`.
    pub beta_mu: f64,
}

impl CondPrior {
    /// No prior: shapes of one and rates of zero, so nothing is added.
    pub const FLAT: CondPrior = CondPrior {
        alpha_lam: 1.0,
        alpha_mu: 1.0,
        beta_lam: 0.0,
        beta_mu: 0.0,
    };

    /// The one-rate special case, matching `IndelPrior`.
    pub fn shared(alpha_lam: f64, alpha_mu: f64, beta: f64) -> CondPrior {
        CondPrior {
            alpha_lam,
            alpha_mu,
            beta_lam: beta,
            beta_mu: beta,
        }
    }
}

impl Default for CondPrior {
    fn default() -> Self {
        CondPrior::FLAT
    }
}

/// A Beta prior on the fragment-extension probability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtPrior {
    /// Beta shape on extending.
    pub alpha: f64,
    /// Beta shape on not extending.
    pub beta: f64,
}

impl ExtPrior {
    /// No prior: both shapes one, so the mean is the bare frequency.
    pub const FLAT: ExtPrior = ExtPrior {
        alpha: 1.0,
        beta: 1.0,
    };
}

impl Default for ExtPrior {
    fn default() -> Self {
        ExtPrior::FLAT
    }
}

/// The six quantities the rate M-step consumes.
///
/// `B`, `D` and `S` are the BDI statistics; `L` and `M` are the two `kappa`
/// count groups, the expected ancestor length and the expected number of
/// terminations; `T` is the total BDI observation time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IndelStats {
    /// Expected births.
    pub b: f64,
    /// Expected deaths.
    pub d: f64,
    /// Expected time-integrated length.
    pub s: f64,
    /// Expected ancestor length.
    pub l: f64,
    /// Expected terminations.
    pub m: f64,
    /// Total BDI observation time.
    pub t: f64,
}

/// The floor the reference puts under a rate and under a denominator.
const RATE_FLOOR: f64 = 1e-10;
const DENOM_FLOOR: f64 = 1e-30;

/// The joint M-step on `(lambda, mu)`, by the quadratic in `kappa`.
///
/// Returns `(ins_rate, del_rate)`. On the main branch `0 < lambda < mu`
/// always: `kappa` is clamped away from both ends, since `kappa >= 1` is not
/// a stationary length process and the pair HMM has no finite likelihood
/// there.
///
/// Statistics that cannot have come from a forward-backward pass, a negative
/// count or no data at all, fall back to the conditioned maximum-likelihood
/// estimator with no geometric prior. That branch is the reference's and is
/// pinned by two vectors, because it was reachable from admissible input
/// before the rearranged forms went in.
///
/// # The ordering guard does not hold on the fallback branch
///
/// `del.max(ins + RATE_FLOOR)` is meant to keep `mu` above `lambda`, and on
/// the fallback it can fail to. With no data at all and a flat prior every
/// augmented statistic is zero, so both rates come out as
/// `RATE_FLOOR / DENOM_FLOOR`, which is `1e20`; and `1e20 + 1e-10` is `1e20`
/// in f64, so the guard returns its argument unchanged and
/// `lambda == mu == 1e20`. That is `kappa == 1` exactly, the improper point
/// where the transition-to-End column vanishes and every finite pair has
/// probability zero.
///
/// This matches the reference, which does the same arithmetic in the same
/// order, and the `degenerate-no-data` vector pins it. It is left alone
/// rather than repaired here, because a port that quietly disagreed with the
/// reference on a boundary would be worse than one that agrees and says so.
/// Reaching it takes no data whatsoever, so no training run gets there; a
/// caller that might should check `ins < del` rather than trust it.
pub fn m_step_indel(stats: &IndelStats, prior: &IndelPrior) -> (f64, f64) {
    let b_aug = stats.b + prior.alpha_lam - 1.0;
    let d_aug = stats.d + prior.alpha_mu - 1.0;
    let s_aug = stats.s + prior.beta;
    let (l, m, t) = (stats.l, stats.m, stats.t);

    let a = b_aug + l;
    let b = d_aug - l - m;

    let a_k = (s_aug + t) * b;
    // The expanded form S(B + D + M) + T(D - L), which is the same number as
    // S(a + b + 2M) + T(b + M) and subtracts less to get there.
    let b_k = -(s_aug * (b_aug + d_aug + m) + t * (d_aug - l));
    let c_k = s_aug * a;

    // The discriminant as a completed square when `q > 0`, which adds
    // nonnegatives instead of subtracting `4 A C`. When `q <= 0` the textbook
    // form has `A <= 0 <= C` and so subtracts a nonpositive, which is equally
    // safe. Between them there is no admissible input that cancels here.
    let disc = if b > 0.0 {
        let pp = s_aug * a;
        let qq = b * (s_aug + t);
        let ss = m * (2.0 * s_aug + t);
        (pp - qq + ss) * (pp - qq + ss) + 4.0 * ss * qq
    } else {
        b_k * b_k - 4.0 * a_k * c_k
    };

    // `is_nan() || < 0.0` rather than `!(disc >= 0.0)`: the two are the same
    // test, NaN included, and the explicit form says that NaN is meant to land
    // here rather than leaving a reader to work out that NaN fails every
    // comparison.
    let degenerate =
        disc.is_nan() || disc < 0.0 || (b_k <= 0.0 && -b_k + disc.max(0.0).sqrt() == 0.0);
    if degenerate {
        let ins = b_aug.max(RATE_FLOOR) / (s_aug + t).max(DENOM_FLOOR);
        let del = d_aug.max(RATE_FLOOR) / s_aug.max(DENOM_FLOOR);
        return (ins, del.max(ins + RATE_FLOOR));
    }

    // The root in (0, 1), taken in whichever form adds `-B_k` to the square
    // root. The first is also the root at `A_k == 0`, which the textbook form
    // cannot express at all; and `B_k > 0` forces `A_k < 0` for admissible
    // statistics, so the second is only reached where it is well behaved.
    let sqrt_disc = disc.sqrt();
    let kappa = if b_k <= 0.0 {
        2.0 * c_k / (-b_k + sqrt_disc)
    } else {
        (-b_k - sqrt_disc) / (2.0 * a_k)
    };
    let kappa = kappa.clamp(1e-10, 1.0 - 1e-10);

    // mu as (B + D) / (S + kappa (S + T)): the two stationarity conditions
    // weighted by the rates and added. Equal to (b + M/(1 - kappa))/S at the
    // root, but with no `b` near `-L` left to cancel.
    let del = (b_aug + d_aug) / (s_aug + kappa * (s_aug + t)).max(DENOM_FLOOR);
    let ins = (kappa * del).max(RATE_FLOOR);
    (ins, del.max(ins + RATE_FLOOR))
}

/// The M-step on the fragment-extension probability: a Beta posterior mean.
///
/// With no counts and a flat prior the posterior is uniform and its mean is
/// one half, which is what comes back. The same answer covers counts so small
/// that the sum underflows the guard, where any other choice would be an
/// arbitrary end of the interval rather than the middle of a flat posterior.
pub fn m_step_ext(ext_count: f64, notext_count: f64, prior: &ExtPrior) -> f64 {
    let a = ext_count + prior.alpha - 1.0;
    let b = notext_count + prior.beta - 1.0;
    if a <= 0.0 && b <= 0.0 {
        return 0.5;
    }
    if a + b <= 1e-9 {
        return 0.5;
    }
    a / (a + b)
}


/// The ancestor-length-conditioned rate M-step, `eq:mstep-cond`.
///
/// ```text
/// lambda = max(0, B + alpha_lam - 1) / (S + T + beta_lam)
/// mu     = max(0, D + alpha_mu - 1) / (S + beta_mu)
/// ```
///
/// the maximizer of the conditioned Q-function, which is a pure BDI
/// exponential family. Deleting `L log kappa + M log(1-kappa)` from the joint
/// objective returns `B log lambda + D log mu`, so this is `m_step_indel` at
/// `l = m = 0` wherever that function's `mu > lambda` guard does not bind; at
/// `B < D` the two agree to 2.6e-16 over 84 settings, and past it they must
/// differ, which is the reason this exists.
///
/// **Not the production fit.** `m_step_indel` is, and it solves the
/// kappa-quadratic so a fit returns `mu > lambda`. This one is for the regime
/// the joint model cannot express: at `kappa > 1` the geometric(kappa) prior
/// on ancestor length is not normalizable, so `P(x,y)` does not exist, while
/// `P_cond(x,y | |x|)` is well-defined for every `kappa > 0`. Hence **no
/// ordering guard**: the paper has this M-step "unconstrained in lambda and
/// delrate", permitting `lambda > mu` when the data say so.
///
/// Departures from the conditioned estimator already inline in
/// `m_step_indel`'s fallback: the numerators floor at **0** as the paper
/// writes them rather than at `RATE_FLOOR`, the Gamma rate is per-rate, and
/// there is no ordering guard. The denominators keep `DENOM_FLOOR`, since with
/// flat priors and no data every term is zero and `0/0` is not an answer; the
/// numerator is zero there too, so the floor returns zero rather than NaN.
pub fn m_step_indel_conditioned(stats: &IndelStats, prior: &CondPrior) -> (f64, f64) {
    let ins = (stats.b + prior.alpha_lam - 1.0).max(0.0)
        / (stats.s + stats.t + prior.beta_lam).max(DENOM_FLOOR);
    let del = (stats.d + prior.alpha_mu - 1.0).max(0.0)
        / (stats.s + prior.beta_mu).max(DENOM_FLOOR);
    (ins, del)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Statistics from a short real alignment, so the tests below start from
    /// something a forward-backward could have produced.
    fn plausible() -> IndelStats {
        IndelStats {
            b: 2.0,
            d: 1.5,
            s: 4.0,
            l: 5.0,
            m: 1.0,
            t: 0.5,
        }
    }

    #[test]
    fn the_rates_come_out_ordered_and_positive() {
        let (ins, del) = m_step_indel(&plausible(), &IndelPrior::FLAT);
        assert!(ins > 0.0, "lambda must be positive, got {ins}");
        assert!(del > ins, "mu must exceed lambda, got {del} <= {ins}");
        assert!(ins.is_finite() && del.is_finite());
    }

    #[test]
    fn kappa_stays_below_one() {
        // kappa >= 1 is not a stationary length process, so no input may
        // produce it however lopsided the counts.
        for &(b, d) in &[(100.0, 0.1), (1e6, 1.0), (0.0, 0.0), (5.0, 5.0)] {
            let st = IndelStats {
                b,
                d,
                s: 2.0,
                l: 3.0,
                m: 1.0,
                t: 0.5,
            };
            let (ins, del) = m_step_indel(&st, &IndelPrior::FLAT);
            assert!(
                ins < del,
                "kappa reached one at B={b}, D={d}: lambda={ins}, mu={del}"
            );
        }
    }

    #[test]
    fn the_quadratic_is_actually_solved() {
        // Whatever rearrangement produced it, kappa must satisfy the equation
        // the coefficients describe. This checks the algebra rather than the
        // reference, so it fails if a rearrangement is transcribed wrongly.
        let st = plausible();
        let p = IndelPrior::FLAT;
        let (ins, del) = m_step_indel(&st, &p);
        let kappa = ins / del;

        let b_aug = st.b + p.alpha_lam - 1.0;
        let d_aug = st.d + p.alpha_mu - 1.0;
        let s_aug = st.s + p.beta;
        let a = b_aug + st.l;
        let b = d_aug - st.l - st.m;
        let a_k = (s_aug + st.t) * b;
        let b_k = -(s_aug * (b_aug + d_aug + st.m) + st.t * (d_aug - st.l));
        let c_k = s_aug * a;

        let residual = a_k * kappa * kappa + b_k * kappa + c_k;
        let scale = (a_k.abs() + b_k.abs() + c_k.abs()).max(1.0);
        assert!(
            residual.abs() / scale < 1e-12,
            "kappa = {kappa} does not solve the quadratic: residual {residual}"
        );
        assert!(
            (0.0..1.0).contains(&kappa),
            "kappa = {kappa} is outside (0, 1)"
        );
    }

    #[test]
    fn a_gamma_prior_pulls_the_rates_toward_it() {
        // The prior augments S, which lengthens the exposure and so lowers
        // both rates. The direction is what is checked; the magnitude is the
        // vectors' business.
        let st = plausible();
        let (i0, d0) = m_step_indel(&st, &IndelPrior::FLAT);
        let strong = IndelPrior {
            alpha_lam: 2.0,
            alpha_mu: 2.0,
            beta: 100.0,
        };
        let (i1, d1) = m_step_indel(&st, &strong);
        assert!(i1 < i0, "a large beta should lower lambda: {i1} vs {i0}");
        assert!(d1 < d0, "a large beta should lower mu: {d1} vs {d0}");
    }

    #[test]
    fn no_data_falls_back_without_dividing_by_zero() {
        let st = IndelStats::default();
        let (ins, del) = m_step_indel(&st, &IndelPrior::FLAT);
        assert!(ins.is_finite() && del.is_finite(), "{ins}, {del}");
        assert!(ins > 0.0);
        // And here the ordering guard does not bite: both rates are 1e20 and
        // `1e20 + 1e-10` is `1e20`, so kappa is exactly one. The reference
        // does the same and `degenerate-no-data` pins it. Asserting the
        // equality rather than the ordering keeps the fact visible instead of
        // letting a later reader assume the guard always holds.
        assert_eq!(
            ins, del,
            "the no-data fallback used to return kappa = 1 exactly; if it no              longer does, the reference has changed and the vector with it"
        );
    }

    #[test]
    fn a_negative_count_reaches_the_fallback_rather_than_a_nan() {
        // Inadmissible, but it must not produce a NaN that propagates into a
        // training run and is noticed ten iterations later.
        let st = IndelStats {
            b: -5.0,
            d: 1.0,
            s: 0.5,
            l: 2.0,
            m: 1.0,
            t: 0.5,
        };
        let (ins, del) = m_step_indel(&st, &IndelPrior::FLAT);
        assert!(ins.is_finite() && del.is_finite(), "{ins}, {del}");
        assert!(del > ins);
    }

    #[test]
    fn the_extension_is_the_beta_mean() {
        assert!((m_step_ext(10.0, 5.0, &ExtPrior::FLAT) - 10.0 / 15.0).abs() < 1e-15);
        let p = ExtPrior {
            alpha: 2.0,
            beta: 3.0,
        };
        // (10 + 1) / ((10 + 1) + (5 + 2))
        assert!((m_step_ext(10.0, 5.0, &p) - 11.0 / 18.0).abs() < 1e-15);
    }

    #[test]
    fn an_empty_posterior_is_one_half() {
        assert_eq!(m_step_ext(0.0, 0.0, &ExtPrior::FLAT), 0.5);
        assert_eq!(m_step_ext(1e-12, 1e-12, &ExtPrior::FLAT), 0.5);
    }

    #[test]
    fn the_extension_stays_inside_the_unit_interval() {
        for &(f, e) in &[(999.0, 1.0), (0.0, 12.0), (12.0, 0.0), (1e9, 1e-9)] {
            let r = m_step_ext(f, e, &ExtPrior::FLAT);
            assert!(
                (0.0..=1.0).contains(&r),
                "ext = {r} is outside [0, 1] at ({f}, {e})"
            );
        }
    }
}
