//! BDI sufficient statistics for the TKF models.
//!
//! Forward-backward over a pair HMM yields a 5x5 matrix of expected transition
//! counts. Training needs something else: the expected number of births `E[B]`,
//! deaths `E[D]` and the time-integrated length `E[S]`, which are what the
//! closed-form M-steps consume. This crate is the step between the two, ported
//! from the JAX reference and pinned against its vectors.
//!
//! # How the scores are obtained
//!
//! `E[S]` comes from the exposure identity, which is a quotient of score
//! functions:
//!
//! ```text
//! E[S] = (cons + mu dlogP/dmu - lambda dlogP/dlambda - lambda T) / (lambda - mu)
//! ```
//!
//! and both scores are derivatives of the WFST log-likelihood with respect to
//! the rates. Both implementations now evaluate closed-form derivative
//! tables: `scores::score_derivatives` for the first order and
//! `scores::score_second_derivatives` for the two the equal-rate limit needs.
//! The reference differentiated instead until 2026-12-29, which is why this
//! crate once carried its own dual numbers.
//!
//! Deriving beta and gamma by hand through the `expm1` reparameterization,
//! and again for the second order, is the kind of algebra that is wrong in
//! one term and passes most of the suite anyway, a wrong second derivative
//! moving only the 54 equal-rate cases. The mitigation is the `jet` module,
//! compiled for the tests alone, which reaches the same quantities by
//! propagating partials through the expression tree and shares no algebra
//! with the limit formulas it checks.
//!
//! # The equal-rate point
//!
//! At `lambda == mu` the quotient above is 0/0 and the limit is taken instead,
//! which is where the second derivatives are needed:
//!
//! ```text
//! E[S] = mu d2logP/dlambda dmu - dlogP/dlambda - mu d2logP/dlambda2 - T
//! ```
//!
//! This is a real limit, not an epsilon-clamp: the numerator vanishes with the
//! denominator and the ratio is finite. `lambda == mu` is an ordinary point for
//! the statistics even though it is an improper one for the pair HMM's
//! likelihood, because the statistics are conditioned on counts that the DP has
//! already produced.
//!
//! The limit presumes the numerator vanishes, and **it vanishes only when the
//! counts conserve flow** through `M`, `I` and `D`. Forward-backward always
//! produces such counts, aggregates of them included, so this is a
//! precondition rather than a limitation. It is worth stating because it fails
//! quietly: hand-made counts that are not a flow return a finite, plausible,
//! wrong `E[S]` at `lambda == mu` rather than an error, and conserve to 1.6e-2
//! where a genuine path conserves to 1e-16. Away from the equal-rate point the
//! quotient is formed directly and conservation is an identity whatever the
//! counts, so the failure is confined to the window.
//! `the_equal_rate_limit_needs_counts_that_form_a_flow` pins this.
//!
//! The threshold is `1e-10` on `|1 - kappa|`, matching the reference. The
//! window is narrow because the general branch is well conditioned right up to
//! it: the `expm1` form of beta has no cancellation to speak of.

/// Forward-mode dual numbers, compiled for the tests alone.
///
/// This was the production route to the equal-rate second derivatives until
/// 2026-12-30, when `scores::score_second_derivatives` took over. It is kept
/// as an independent check on those closed forms rather than deleted: it
/// propagates partials through the expression tree of beta and gamma, where
/// `scores` evaluates limit formulas in `s = mu t` alone, so the two share no
/// algebra. `the_second_derivatives_agree_with_finite_differences` compares
/// them at 1e-9.
#[cfg(test)]
pub mod jet;
pub mod mstep;
pub mod scores;

pub use mstep::{
    m_step_ext, m_step_indel, m_step_indel_conditioned, CondPrior, ExtPrior, IndelPrior, IndelStats,
};

#[cfg(test)]
use jet::Jet;
use tkf_core::{Trans, D, E, I, M, S};

/// The reference's `ES_LHOPITAL_THRESHOLD`: inside this `|1 - kappa|` the
/// exposure quotient is replaced by its limit.
///
/// A minimax between two routes that fail in opposite directions: the quotient
/// loses digits as eps shrinks and the limit's `O(|1 - kappa|)` error grows with
/// it. Against 120-digit arithmetic over five flow-conserving paths, six
/// `(mu, t)` and ten `|1 - kappa|`, the worst relative error is 1.67e-3 at
/// 1e-10, 2.75e-5 at 1e-8, 3.37e-6 at 1e-7, 3.32e-7 at 1e-6 and 3.76e-7 at
/// 1e-5, so 1e-6 is the optimum. This was 1e-10 until 2026-12-29, the worst of
/// the six. Keep it equal to the reference's constant.
pub const ES_LHOPITAL_THRESHOLD: f64 = 1e-6;

/// The floor under every logarithm, matching the reference's `1e-30`.
const LOG_FLOOR: f64 = 1e-30;

/// A 5x5 matrix of expected transition counts, indexed like [`Trans`].
pub type Counts = [[f64; 5]; 5];

/// What the statistics refuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A rate was negative, zero, or not finite. Zero is refused because
    /// `kappa = lambda / mu` and the scores divide by both.
    BadRate,
    /// The time was negative or not finite. Zero is allowed: a zero-length
    /// branch is a real case and the reference handles it.
    BadTime,
    /// A count was negative or not finite.
    BadCount,
    /// The fragment extension was outside `[0, 1)` or not finite.
    BadExtension,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Error::BadRate => "rates must be finite and strictly positive",
            Error::BadTime => "time must be finite and non-negative",
            Error::BadCount => "transition counts must be finite and non-negative",
            Error::BadExtension => "the fragment extension must be finite and in [0, 1)",
        };
        f.write_str(s)
    }
}

impl std::error::Error for Error {}

/// `E[B]`, `E[D]` and `E[S]` for one set of counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    /// Expected births.
    pub e_b: f64,
    /// Expected deaths.
    pub e_d: f64,
    /// Expected time-integrated length.
    pub e_s: f64,
}

/// [`Stats`] plus the fragment-extension counts TKF92's Beta M-step needs.
#[derive(Clone, Debug, PartialEq)]
pub struct Tkf92Stats {
    /// Expected births.
    pub e_b: f64,
    /// Expected deaths.
    pub e_d: f64,
    /// Expected time-integrated length.
    pub e_s: f64,
    /// `F`: expected fragment-extension events, summed over body states.
    pub ext_count: f64,
    /// `E`: expected non-extension events out of body states, which is the
    /// rest of the denominator in `ext <- F / (F + E)`.
    pub notext_count: f64,
    /// The counts with each body self-loop reduced to its TKF91 part. This is
    /// what the kappa-quadratic M-step reads, not the raw chi counts.
    pub n_trans_resolved: Counts,
}

/// The count groups, each the total count multiplying one log parameter in
/// the likelihood.
///
/// Every TKF91 transition probability is a product of `alpha`, `beta`,
/// `gamma`, `kappa` and their complements, so the log-likelihood is a sum of
/// counts times logs.
///
/// The six rate-dependent groups are what the score identity differentiates;
/// the two `kappa` groups drop out of it, carrying no `t` and so no
/// derivative in either rate. They are still collected, because the M-step
/// reads them: `log_kappa` is the expected ancestor length `L` and
/// `log_1mkappa` the expected number of terminations `M`, which are two of
/// the six quantities the kappa-quadratic needs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Groups {
    /// Count multiplying `log alpha`.
    pub log_alpha: f64,
    /// Count multiplying `log(1 - alpha)`.
    pub log_1malpha: f64,
    /// Count multiplying `log beta`.
    pub log_beta: f64,
    /// Count multiplying `log(1 - beta)`.
    pub log_1mbeta: f64,
    /// Count multiplying `log gamma`.
    pub log_gamma: f64,
    /// Count multiplying `log(1 - gamma)`.
    pub log_1mgamma: f64,
    /// Count multiplying `log kappa`: the expected ancestor length, `L`.
    pub log_kappa: f64,
    /// Count multiplying `log(1 - kappa)`: expected terminations, `M`.
    pub log_1mkappa: f64,
}

impl Groups {
    /// `sum_g n_g d log xi_g / d lambda` over the six WFST groups.
    ///
    /// `kappa` and `1-kappa` are left out on purpose: they carry the geometric
    /// prior on the ancestor length, which the exposure identity accounts for
    /// through `L` and `M` rather than through the score. Including them here
    /// would double-count that prior.
    pub fn weighted_dl(&self, d: &scores::ScoreDerivs) -> f64 {
        self.log_alpha * d.log_alpha.dl
            + self.log_1malpha * d.log_1malpha.dl
            + self.log_beta * d.log_beta.dl
            + self.log_1mbeta * d.log_1mbeta.dl
            + self.log_gamma * d.log_gamma.dl
            + self.log_1mgamma * d.log_1mgamma.dl
    }

    /// `sum_g n_g d log xi_g / d mu` over the same six groups.
    pub fn weighted_dm(&self, d: &scores::ScoreDerivs) -> f64 {
        self.log_alpha * d.log_alpha.dm
            + self.log_1malpha * d.log_1malpha.dm
            + self.log_beta * d.log_beta.dm
            + self.log_1mbeta * d.log_1mbeta.dm
            + self.log_gamma * d.log_gamma.dm
            + self.log_1mgamma * d.log_1mgamma.dm
    }
}

/// Collect a count matrix into the six groups.
///
/// Rows `S`, `M` and `I` share a distribution and row `D` differs only in
/// using `gamma` where they use `beta`, so the grouping is a fixed pattern
/// over the matrix rather than anything computed.
pub fn transition_count_groups(n: &Counts) -> Groups {
    Groups {
        log_alpha: n[S][M] + n[M][M] + n[I][M] + n[D][M],
        log_1malpha: n[S][D] + n[M][D] + n[I][D] + n[D][D],
        log_beta: n[S][I] + n[M][I] + n[I][I],
        log_1mbeta: n[S][M]
            + n[S][D]
            + n[S][E]
            + n[M][M]
            + n[M][D]
            + n[M][E]
            + n[I][M]
            + n[I][D]
            + n[I][E],
        log_gamma: n[D][I],
        log_1mgamma: n[D][M] + n[D][D] + n[D][E],
        log_kappa: n[S][M] + n[S][D] + n[M][M] + n[M][D] + n[I][M] + n[I][D] + n[D][M] + n[D][D],
        log_1mkappa: n[S][E] + n[M][E] + n[I][E] + n[D][E],
    }
}

/// `(e^x - 1) / x` over a [`Jet`], continuous at zero where it is 1.
///
/// Test-only since 2026-12-30: production reaches the statistics through
/// `scores`, and the Jet path is kept as an independent check on it.
///
/// The branch and its cutoff are the reference's. Below `1e-5` the quotient
/// has lost most of its digits to cancellation and the cubic Taylor polynomial
/// is used instead; the two agree to better than f64's resolution there. The
/// polynomial is evaluated in Jet arithmetic, so the derivative switches
/// branch with the value, exactly as `jnp.where` does under autodiff.
#[cfg(test)]
fn expm1_ratio(x: Jet) -> Jet {
    if x.v.abs() < 1e-5 {
        // `1.0 + x/2.0 + x*x/6.0 + x*x*x/24.0`, associating left to right and
        // dividing by the constants rather than multiplying by their
        // reciprocals. Both choices are the reference's, and neither is
        // cosmetic: this branch is reached exactly when the rates are close,
        // which is where the exposure numerator cancels five digits, so an
        // ulp here is a tenth digit in `E[S]`. Horner, or `* (1.0/6.0)`,
        // measured six times worse against 60-digit arithmetic.
        1.0 + x / 2.0 + (x * x) / 6.0 + (x * x * x) / 24.0
    } else {
        x.exp_m1() / x
    }
}

/// `alpha = exp(-mu t)`: the chance a surviving link still carries its residue.
#[cfg(test)]
fn alpha_jet(mu: Jet, t: f64) -> Jet {
    (mu * (-t)).exp()
}

/// `beta` by the reparameterization the reference uses.
///
/// `beta = lambda t r / (mu t r + 1)` with `r = expm1(eps t)/(eps t)` and
/// `eps = mu - lambda`. The cap on `eps t` is the reference's 300, and is
/// applied to the Jet so the derivative freezes with the value.
#[cfg(test)]
fn beta_jet(lam: Jet, mu: Jet, t: f64) -> Jet {
    let eps = mu - lam;
    let r = expm1_ratio((eps * t).min_const(300.0));
    (lam * t * r) / (mu * t * r + 1.0)
}

/// `gamma = 1 - mu beta / (lambda Phi)` with `Phi = -expm1(-mu t)`.
///
/// `Phi` is formed by `expm1` rather than as `1 - exp(-mu t)`: the subtraction
/// cancels for small `mu t` and gamma divides by the result. At `t = 0` both
/// `beta` and `Phi` vanish and the quotient is 0/0; the limit is `gamma = 0`,
/// and the guard returns it as a constant, which also stops the derivative,
/// as the reference's `jnp.where` does.
#[cfg(test)]
fn gamma_jet(lam: Jet, mu: Jet, t: f64) -> Jet {
    let beta = beta_jet(lam, mu, t);
    let phi = -((mu * (-t)).exp_m1());
    if phi.v.abs() < LOG_FLOOR {
        return Jet::constant(0.0);
    }
    // The reference clamps the denominator as well; above the guard it never
    // binds, but matching it costs nothing and keeps the two paths identical.
    let phi_c = if phi.v > LOG_FLOOR {
        phi
    } else {
        Jet::constant(LOG_FLOOR)
    };
    -((mu * beta) / (lam * phi_c)) + 1.0
}

#[cfg(test)]
impl std::ops::Add<f64> for &Jet {
    type Output = Jet;
    fn add(self, c: f64) -> Jet {
        *self + c
    }
}

/// The WFST log-likelihood: counts times logs, over the six groups.
#[cfg(test)]
fn log_p_wfst(lam: Jet, mu: Jet, t: f64, g: &Groups) -> Jet {
    let alpha = alpha_jet(mu, t);
    let beta = beta_jet(lam, mu, t);
    let gamma = gamma_jet(lam, mu, t);

    let l_a = alpha.ln_clamped(LOG_FLOOR);
    let l_1a = (-alpha + 1.0).ln_clamped(LOG_FLOOR);
    let l_b = beta.ln_clamped(LOG_FLOOR);
    let l_1b = (-beta + 1.0).ln_clamped(LOG_FLOOR);
    let l_g = gamma.ln_clamped(LOG_FLOOR);
    let l_1g = (-gamma + 1.0).ln_clamped(LOG_FLOOR);

    l_a * g.log_alpha
        + l_1a * g.log_1malpha
        + l_b * g.log_beta
        + l_1b * g.log_1mbeta
        + l_g * g.log_gamma
        + l_1g * g.log_1mgamma
}

fn check_rates(ins_rate: f64, del_rate: f64) -> Result<(), Error> {
    if !ins_rate.is_finite() || !del_rate.is_finite() || ins_rate <= 0.0 || del_rate <= 0.0 {
        return Err(Error::BadRate);
    }
    Ok(())
}

fn check_counts(n: &Counts) -> Result<(), Error> {
    for row in n.iter() {
        for c in row.iter() {
            if !c.is_finite() || *c < 0.0 {
                return Err(Error::BadCount);
            }
        }
    }
    Ok(())
}

/// `E[B]`, `E[D]` and `E[S]` from TKF91 transition counts.
///
/// `total_time` is the total BDI observation time. Pass `None` for a single
/// process, where it is `t`; pass `Some(sum of t_n M_n)` when the counts are
/// aggregated over several.
///
/// The counts must already be in TKF91 semantics. TKF92's chi self-loops mix
/// fragment extensions with new fragments and have to be split first, which is
/// what [`tkf92_stats_from_counts`] does before calling this.
pub fn tkf91_stats_from_counts(
    n_trans: &Counts,
    ins_rate: f64,
    del_rate: f64,
    t: f64,
    total_time: Option<f64>,
) -> Result<Stats, Error> {
    check_rates(ins_rate, del_rate)?;
    check_counts(n_trans)?;
    if !t.is_finite() || t < 0.0 {
        return Err(Error::BadTime);
    }
    let t_total = total_time.unwrap_or(t);
    if !t_total.is_finite() || t_total < 0.0 {
        return Err(Error::BadTime);
    }

    let groups = transition_count_groups(n_trans);

    // The scores come from the closed-form derivative table in `scores`, which
    // is the whole point of the port: the reference's claim is that these
    // statistics have closed forms as functions of the transition counts, and a
    // language without autodiff is where that claim has to pay off. The
    // equal-rate branch below takes its second derivatives from the same
    // module; no `Jet` is built here, nor anywhere outside the tests.
    let d = scores::score_derivatives(ins_rate, del_rate, t);
    let lam_score = ins_rate * groups.weighted_dl(&d);
    let mu_score = del_rate * groups.weighted_dm(&d);

    // The conservation law: E[B] - E[D] is the I column total less the D
    // column total, which is fixed by the alignment and needs no derivative.
    let cons: f64 =
        (0..5).map(|i| n_trans[i][I]).sum::<f64>() - (0..5).map(|i| n_trans[i][D]).sum::<f64>();

    let kappa = ins_rate / del_rate;
    let e_s = if (1.0 - kappa).abs() >= ES_LHOPITAL_THRESHOLD {
        (cons + mu_score - lam_score - ins_rate * t_total) / (ins_rate - del_rate)
    } else {
        // The limit of the same quotient, by differentiating its numerator,
        // from the closed-form second-derivative table. Every derivative is
        // at lambda == mu, so the first ones come from the table at that
        // point rather than at the actual lambda.
        //
        // This presumes the counts conserve flow, as the branch above does
        // not: the numerator vanishes at lambda == mu only for a flow, and
        // forward-backward always produces one. See
        // `the_equal_rate_limit_needs_counts_that_form_a_flow`.
        let d1 = scores::score_derivatives(del_rate, del_rate, t);
        let d2 = scores::score_second_derivatives(del_rate, t);
        del_rate * groups.weighted_dm(&d2)
            - groups.weighted_dl(&d1)
            - del_rate * groups.weighted_dl(&d2)
            - t_total
    };

    Ok(Stats {
        e_b: lam_score + ins_rate * e_s + ins_rate * t_total,
        e_d: mu_score + del_rate * e_s,
        e_s,
    })
}

/// `E[B]`, `E[D]`, `E[S]` and the fragment-extension counts from raw TKF92
/// chi counts.
///
/// A TKF92 body self-loop is two events at once:
///
/// ```text
/// chi[s][s] = ext + (1 - ext) tau91[s][s]
/// ```
///
/// an extension of the current fragment, or the end of it followed by a new
/// fragment that happens to start in the same state. The TKF91 statistics
/// expect only the second, so each self-loop is split in proportion to the two
/// terms, the extension part is accumulated into `ext_count`, and the
/// remainder is handed on.
///
/// `notext_count` is every body transition that is not an extension,
/// transitions into `E` included: a chain end is a non-extension event, since
/// `chi[s][E] = (1 - ext) tau91[s][E]`. Leaving those out would bias `ext`
/// upward on short sequences, where chain ends are a large share of the
/// transitions.
pub fn tkf92_stats_from_counts(
    n_trans: &Counts,
    ins_rate: f64,
    del_rate: f64,
    t: f64,
    ext: f64,
    total_time: Option<f64>,
) -> Result<Tkf92Stats, Error> {
    check_rates(ins_rate, del_rate)?;
    check_counts(n_trans)?;
    if !ext.is_finite() || !(0.0..1.0).contains(&ext) {
        return Err(Error::BadExtension);
    }

    let tau92: Trans = tkf_core::tkf92_trans(ins_rate, del_rate, t, ext);

    let mut resolved = *n_trans;
    let mut ext_count = 0.0;
    for s in [M, I, D] {
        let diag92 = tau92[s][s];
        if diag92 < LOG_FLOOR {
            continue;
        }
        // By construction this lies in [0, 1]; it is clamped because a
        // round-trip through the transition matrix can leave it a hair
        // outside, and a negative extension count is worse than a biased one.
        let frac = (ext / diag92).clamp(0.0, 1.0);
        let loop_count = resolved[s][s];
        ext_count += frac * loop_count;
        resolved[s][s] = (1.0 - frac) * loop_count;
    }

    let notext_count: f64 = [M, I, D]
        .iter()
        .map(|&s| resolved[s].iter().sum::<f64>())
        .sum();

    let st = tkf91_stats_from_counts(&resolved, ins_rate, del_rate, t, total_time)?;

    Ok(Tkf92Stats {
        e_b: st.e_b,
        e_d: st.e_d,
        e_s: st.e_s,
        ext_count,
        notext_count,
        n_trans_resolved: resolved,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts_from(pairs: &[((usize, usize), f64)]) -> Counts {
        let mut n = [[0.0; 5]; 5];
        for &((a, b), v) in pairs {
            n[a][b] = v;
        }
        n
    }

    #[test]
    fn the_jet_value_reproduces_the_scalar_beta_and_gamma() {
        // The Jet path must not drift from tkf-core's own f64 implementations,
        // which are themselves conformant. This is the check that the ported
        // expressions are the same expressions.
        for &(lam, mu, t) in &[
            (0.03_f64, 0.04_f64, 0.5_f64),
            (0.1, 0.1, 1.0),
            (1e-4, 9e-5, 10.0),
            (0.5, 0.2, 0.01),
            (0.02, 0.02, 3.0),
        ] {
            let b = beta_jet(Jet::var_lambda(lam), Jet::var_mu(mu), t);
            let g = gamma_jet(Jet::var_lambda(lam), Jet::var_mu(mu), t);
            let b_ref = tkf_core::tkf_beta(lam, mu, t);
            let g_ref = tkf_core::tkf_gamma(lam, mu, t);
            assert!(
                (b.v - b_ref).abs() <= 1e-15 * b_ref.abs().max(1e-300),
                "beta drifted at ({lam}, {mu}, {t}): {} vs {b_ref}",
                b.v
            );
            // 1e-13, not 1e-14, and the slack is the Jet's own. It builds
            // gamma from the quotient 1 - mu beta/(lambda Phi), which is what
            // `tkf_core::tkf_gamma` did until 2026-12-30 and no longer does:
            // that form cancels as mu t falls, and at (0.03, 0.04, 0.5) it is
            // off by 1.95e-14 against 60-digit arithmetic where the scalar is
            // off by 3.2e-17. Giving the Jet the scalar's algebra would close
            // the gap and destroy the independence this comparison exists for,
            // so the tolerance carries it instead. A wrong term would move
            // these by percent, not by 1e-14.
            assert!(
                (g.v - g_ref).abs() <= 1e-13 * g_ref.abs().max(1e-300),
                "gamma drifted at ({lam}, {mu}, {t}): {} vs {g_ref}",
                g.v
            );
        }
    }

    #[test]
    fn the_scores_agree_with_finite_differences() {
        let g = Groups {
            log_alpha: 3.0,
            log_1malpha: 1.0,
            log_beta: 2.0,
            log_1mbeta: 4.0,
            log_gamma: 0.5,
            log_1mgamma: 1.5,
            // The kappa groups take no part in the likelihood these tests
            // differentiate; the M-step is where they are read.
            ..Groups::default()
        };
        let (lam, mu, t) = (0.031_f64, 0.037_f64, 0.7_f64);
        let lp = log_p_wfst(Jet::var_lambda(lam), Jet::var_mu(mu), t, &g);
        let h = 1e-7;
        let at = |l: f64, m: f64| log_p_wfst(Jet::constant(l), Jet::constant(m), t, &g).v;
        let fd_l = (at(lam + h, mu) - at(lam - h, mu)) / (2.0 * h);
        let fd_m = (at(lam, mu + h) - at(lam, mu - h)) / (2.0 * h);
        assert!(
            (lp.dl - fd_l).abs() < 1e-5 * fd_l.abs().max(1.0),
            "{} vs {fd_l}",
            lp.dl
        );
        assert!(
            (lp.dm - fd_m).abs() < 1e-5 * fd_m.abs().max(1.0),
            "{} vs {fd_m}",
            lp.dm
        );
    }

    #[test]
    fn the_second_derivatives_agree_with_finite_differences() {
        let g = Groups {
            log_alpha: 2.0,
            log_1malpha: 1.0,
            log_beta: 1.0,
            log_1mbeta: 3.0,
            log_gamma: 0.25,
            log_1mgamma: 2.0,
            ..Groups::default()
        };
        let (lam, mu, t) = (0.05_f64, 0.05_f64, 1.3_f64);
        let lp = log_p_wfst(Jet::var_lambda(lam), Jet::var_mu(mu), t, &g);
        let h = 1e-5;
        // Difference the Jet's own first partial, which is itself checked
        // against value differences in the test above.
        let dl_at = |l: f64, m: f64| log_p_wfst(Jet::var_lambda(l), Jet::var_mu(m), t, &g).dl;
        let fd_ll = (dl_at(lam + h, mu) - dl_at(lam - h, mu)) / (2.0 * h);
        let fd_lm = (dl_at(lam, mu + h) - dl_at(lam, mu - h)) / (2.0 * h);
        assert!(
            (lp.dll - fd_ll).abs() < 1e-4 * fd_ll.abs().max(1.0),
            "d2/dl2 {} vs {fd_ll}",
            lp.dll
        );
        assert!(
            (lp.dlm - fd_lm).abs() < 1e-4 * fd_lm.abs().max(1.0),
            "d2/dldm {} vs {fd_lm}",
            lp.dlm
        );

        // The closed forms that replaced the Jet in production, checked
        // against the Jet itself. The two share no algebra: `Jet` propagates
        // partials through the expression tree of beta and gamma, while
        // `score_second_derivatives` evaluates the limit formulas of
        // `sec:second-derivatives` in `s = mu t` alone. Keeping that second
        // opinion is why `jet.rs` outlived its production use.
        let d2 = scores::score_second_derivatives(mu, t);
        let closed_ll = g.weighted_dl(&d2);
        let closed_lm = g.weighted_dm(&d2);
        assert!(
            (lp.dll - closed_ll).abs() < 1e-9 * lp.dll.abs().max(1.0),
            "d2/dl2: Jet {} vs closed form {closed_ll}",
            lp.dll
        );
        assert!(
            (lp.dlm - closed_lm).abs() < 1e-9 * lp.dlm.abs().max(1.0),
            "d2/dldm: Jet {} vs closed form {closed_lm}",
            lp.dlm
        );
    }

    #[test]
    fn the_equal_rate_limit_is_approached_continuously() {
        // The two branches must meet. Walk kappa in towards 1 from outside the
        // window and check the general branch converges on the limit branch.
        let n = counts_from(&[
            ((S, M), 1.0),
            ((M, M), 4.0),
            ((M, I), 1.0),
            ((I, M), 1.0),
            ((M, D), 1.0),
            ((D, M), 1.0),
            ((M, E), 1.0),
        ]);
        let mu = 0.04_f64;
        let at_limit = tkf91_stats_from_counts(&n, mu, mu, 0.6, None).unwrap();
        let gap_at = |k: f64| {
            let s = tkf91_stats_from_counts(&n, mu * (1.0 - k), mu, 0.6, None).unwrap();
            (s.e_s - at_limit.e_s).abs()
        };

        // Where the signal still dominates, the general branch closes on the
        // limit roughly in step with k.
        let mut last = f64::INFINITY;
        for k in [1e-3, 1e-4, 1e-5] {
            let gap = gap_at(k);
            assert!(
                gap < last,
                "E[S] is not converging on the limit: gap {gap} at k={k} after {last}"
            );
            last = gap;
        }
        assert!(
            last < 1e-6,
            "the general branch never reached the limit: {last}"
        );

        // Below about k = 1e-5 it stops converging, because the exposure
        // numerator has cancelled away the digits the answer needed. This is
        // the reason the limit branch exists. Measured against 60-digit
        // arithmetic by `python/checks/near_equal_es_check.py`, the
        // reference's own near-equal vectors are off by up to 3.0e-10; so,
        // for that matter, are some of its far-from-equal ones, up to
        // 2.3e-10, the identity being ill conditioned wherever deletions
        // dominate the counts. The floor is pinned rather than
        // asserted away, so that a change which genuinely improved the
        // conditioning would show up here as a failure.
        let floor = gap_at(1e-6);
        assert!(
            floor > 1e-10,
            "the general branch suddenly converged below k = 1e-5 (gap {floor}). \
             Either the conditioning improved, which is worth knowing, or the \
             threshold moved and this case is now taking the limit branch."
        );
    }

    /// Counts for the path S -> M -> M -> I -> M -> E.
    fn a_real_path() -> Counts {
        counts_from(&[
            ((S, M), 1.0),
            ((M, M), 1.0),
            ((M, I), 1.0),
            ((I, M), 1.0),
            ((M, E), 1.0),
        ])
    }

    #[test]
    fn conservation_holds() {
        // E[B] - E[D] is pinned by the counts alone, so it is a check on the
        // scores that does not need the reference.
        let n = a_real_path();
        let cons: f64 = (0..5).map(|i| n[i][I]).sum::<f64>() - (0..5).map(|i| n[i][D]).sum::<f64>();
        for &(lam, mu) in &[(0.03_f64, 0.04_f64), (0.04, 0.04), (0.01, 0.9), (0.2, 0.2)] {
            let s = tkf91_stats_from_counts(&n, lam, mu, 0.8, None).unwrap();
            let err = ((s.e_b - s.e_d) - cons).abs();
            assert!(
                err < 1e-9 * (s.e_b.abs() + s.e_d.abs() + 1.0),
                "conservation violated at ({lam}, {mu}): {err}"
            );
        }
    }

    #[test]
    fn the_equal_rate_limit_needs_counts_that_form_a_flow() {
        // The limit presumes the exposure quotient's numerator vanishes, and
        // it vanishes only when the counts conserve flow through M, I and D.
        // Forward-backward always produces such counts, so this is a
        // precondition rather than a defect, but it is a silent one: counts
        // that are not a flow give a finite, plausible, wrong E[S] rather
        // than an error. Away from the equal-rate point the quotient is taken
        // directly and conservation is identical whatever the counts.
        let not_a_flow = counts_from(&[
            ((S, I), 2.0), // S is left twice, so this is no single path
            ((I, I), 3.0),
            ((I, M), 1.0),
            ((M, D), 2.0),
            ((D, D), 1.0),
            ((D, M), 1.0),
            ((M, E), 1.0),
        ]);
        let cons: f64 = (0..5).map(|i| not_a_flow[i][I]).sum::<f64>()
            - (0..5).map(|i| not_a_flow[i][D]).sum::<f64>();

        let off = tkf91_stats_from_counts(&not_a_flow, 0.03, 0.04, 0.8, None).unwrap();
        assert!(
            ((off.e_b - off.e_d) - cons).abs() < 1e-12,
            "away from lambda == mu the quotient conserves whatever the counts"
        );

        let at = tkf91_stats_from_counts(&not_a_flow, 0.04, 0.04, 0.8, None).unwrap();
        let err = ((at.e_b - at.e_d) - cons).abs();
        assert!(
            err > 1e-4,
            "this case exists to record that the limit does NOT conserve on \
             counts that are not a flow; it conserved to {err}, so either the \
             precondition has changed or the counts above became a flow"
        );

        // The same rates on a genuine path conserve to machine precision.
        let p = a_real_path();
        let pc: f64 = (0..5).map(|i| p[i][I]).sum::<f64>() - (0..5).map(|i| p[i][D]).sum::<f64>();
        let ok = tkf91_stats_from_counts(&p, 0.04, 0.04, 0.8, None).unwrap();
        assert!(((ok.e_b - ok.e_d) - pc).abs() < 1e-12);
    }

    #[test]
    fn empty_counts_give_empty_statistics() {
        let n = [[0.0; 5]; 5];
        let s = tkf91_stats_from_counts(&n, 0.03, 0.04, 0.5, Some(0.0)).unwrap();
        assert_eq!(s.e_b, 0.0);
        assert_eq!(s.e_d, 0.0);
        assert_eq!(s.e_s, 0.0);
    }

    #[test]
    fn at_f_equals_one_tkf92_reduces_to_tkf91() {
        // ext = 0 is TKF92 with no fragment structure, so the resolved counts
        // must be the input unchanged and the statistics must match TKF91's.
        let n = counts_from(&[
            ((S, M), 1.0),
            ((M, M), 3.0),
            ((M, I), 1.0),
            ((I, I), 1.0),
            ((M, E), 1.0),
        ]);
        let a = tkf91_stats_from_counts(&n, 0.031, 0.037, 0.9, None).unwrap();
        let b = tkf92_stats_from_counts(&n, 0.031, 0.037, 0.9, 0.0, None).unwrap();
        assert_eq!(b.ext_count, 0.0);
        assert_eq!(b.n_trans_resolved, n);
        assert!((a.e_b - b.e_b).abs() < 1e-14);
        assert!((a.e_d - b.e_d).abs() < 1e-14);
        assert!((a.e_s - b.e_s).abs() < 1e-14);
    }

    #[test]
    fn the_extension_split_conserves_the_self_loops() {
        let n = counts_from(&[
            ((M, M), 10.0),
            ((I, I), 4.0),
            ((D, D), 2.0),
            ((M, E), 1.0),
            ((S, M), 1.0),
        ]);
        let r = tkf92_stats_from_counts(&n, 0.031, 0.037, 0.5, 0.674, None).unwrap();
        // Every self-loop count is either an extension or a new fragment.
        let split: f64 = [M, I, D].iter().map(|&s| r.n_trans_resolved[s][s]).sum();
        let original: f64 = [M, I, D].iter().map(|&s| n[s][s]).sum();
        assert!(
            (split + r.ext_count - original).abs() < 1e-12,
            "the split lost mass: {split} + {} != {original}",
            r.ext_count
        );
        assert!(r.ext_count > 0.0, "a positive ext must yield extensions");
    }

    #[test]
    fn bad_input_is_refused() {
        let n = [[0.0; 5]; 5];
        assert_eq!(
            tkf91_stats_from_counts(&n, 0.0, 0.04, 0.5, None),
            Err(Error::BadRate)
        );
        assert_eq!(
            tkf91_stats_from_counts(&n, 0.03, f64::NAN, 0.5, None),
            Err(Error::BadRate)
        );
        assert_eq!(
            tkf91_stats_from_counts(&n, 0.03, 0.04, -1.0, None),
            Err(Error::BadTime)
        );
        let mut bad = n;
        bad[M][M] = -1.0;
        assert_eq!(
            tkf91_stats_from_counts(&bad, 0.03, 0.04, 0.5, None),
            Err(Error::BadCount)
        );
        assert_eq!(
            tkf92_stats_from_counts(&n, 0.03, 0.04, 0.5, 1.0, None),
            Err(Error::BadExtension)
        );
    }
}
