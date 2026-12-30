//! Closed-form score derivatives for the TKF91 parameter groups.
//!
//! This is the module the paper's claim rests on in a language without
//! autodiff. Each TKF91 transition probability is a product of the BDI
//! parameters, so `log P` is a weighted sum of the logs of eight quantities
//! (alpha, 1-alpha, beta, 1-beta, gamma, 1-gamma, kappa, 1-kappa), and the
//! scores `lambda d log P / d lambda` and `mu d log P / d mu` are the same
//! weighted sums of the derivative table below. The reference obtains these by
//! evaluating the identical expressions; see `_score_derivatives_general` in
//! `python/tkfmixdom/jax/core/bdi.py`, which this transcribes line for line.
//!
//! No branch on `lambda == mu` appears here, and none is needed. Writing
//! `eps = mu - lambda`, `u = eps t`, `r = expm1(u)/u` and
//! `h = (e^u - 1 - u)/u^2`, the two singular terms of `d log beta` share a
//! denominator under which their `1/eps` poles cancel symbolically, leaving
//! expressions regular at `eps = 0` where `r = 1` and `h = 1/2` return the
//! published equal-rate limits. The reference carried a gated limit here until
//! 2026-12-29 and removed it for the same reason.
//!
//! What this module does NOT cover is the second derivatives that the
//! equal-rate `E[S]` limit needs. Those are still reached by `Jet`, which is
//! why that file survives; see its header.

use tkf_core::expm1_ratio;

/// `1/(k+2)!` for `k = 0..11`, the series coefficients of [`expm1_ratio2`].
///
/// Written as divisions of the factorials rather than as decimal literals, to
/// match the reference, which builds them the same way. The difference is real:
/// `1.0 / 6227020800.0` is the correctly rounded quotient, and a transcribed
/// decimal need not be.
const RATIO2_COEFFS: [f64; 12] = [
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

/// `(e^x - 1 - x) / x^2`, continuous at zero where it is `1/2`.
///
/// The second-order analogue of [`expm1_ratio`], and the quantity that lets the
/// score derivatives drop their equal-rate branch. The quotient cancels for
/// small `x`: the numerator is about `x^2/2` formed from an `expm1` of about
/// `x`, so it loses two digits for every digit `x` falls below 1. The series is
/// used out to `|x| < 0.1`, where twelve terms hold it to 1e-23.
///
/// The seam is the worst case, on its quotient side: the reference measures
/// 4.5e-16 at `x = 0.1` and 1.1e-15 at `x = -0.1001`, against 8.0e-17 just
/// inside the series. Do not quote a figure measured only inside the series.
#[inline]
pub fn expm1_ratio2(x: f64) -> f64 {
    let mut series = RATIO2_COEFFS[11];
    for &c in RATIO2_COEFFS[..11].iter().rev() {
        series = series * x + c;
    }
    if x.abs() < 0.1 {
        series
    } else {
        let safe = if x.abs() < 1e-30 { 1.0 } else { x };
        (x.exp_m1() - x) / (safe * safe)
    }
}

/// `d log xi / d lambda` and `d log xi / d mu` for one parameter group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Deriv {
    /// With respect to the insertion rate.
    pub dl: f64,
    /// With respect to the deletion rate.
    pub dm: f64,
}

/// The derivative table for all eight groups.
#[derive(Clone, Copy, Debug)]
pub struct ScoreDerivs {
    pub log_alpha: Deriv,
    pub log_1malpha: Deriv,
    pub log_beta: Deriv,
    pub log_1mbeta: Deriv,
    pub log_gamma: Deriv,
    pub log_1mgamma: Deriv,
    pub log_kappa: Deriv,
    pub log_1mkappa: Deriv,
}

/// The closed-form derivative of each group's log with respect to each rate.
///
/// Accurate to 1.8e-15 relative over twelve decades of `mu` and `t` and sixteen
/// of `|1 - kappa|`, measured by the reference against 150-digit arithmetic.
/// Two groups lose precision for reasons that have nothing to do with
/// `lambda == mu`, both pre-existing and both documented in the reference: at
/// very small `mu t` the gamma pair cancels `1/mu` against `t alpha / Phi` to
/// reach an answer of order `t^2`, and at large `(mu - lambda) t` gamma itself
/// underflows so `ratio_gam` saturates its guard.
pub fn score_derivatives(ins_rate: f64, del_rate: f64, t: f64) -> ScoreDerivs {
    let alpha = (-del_rate * t).exp();
    let gamma = tkf_core::tkf_gamma(ins_rate, del_rate, t);
    let kappa = ins_rate / del_rate;

    // Phi = 1 - alpha, by `-expm1` rather than by subtraction. The subtraction
    // is itself exact by Sterbenz; what it exposes is the rounding of
    // `exp(-mu t)`, whose absolute error of up to ulp(1)/2 becomes Phi's whole
    // error, relative size 1.11e-16/(mu t). The gamma derivative divides by it.
    let phi = -(-del_rate * t).exp_m1();
    let phi_safe = phi.max(1e-30);

    let dlog_alpha = Deriv { dl: 0.0, dm: -t };
    let dlog_1malpha = Deriv {
        dl: 0.0,
        dm: t * alpha / phi_safe,
    };

    // log beta = log lambda + log(eta - alpha) - log delta. Transcribed that
    // way the two singular terms each carry a 1/eps pole that cancels only in
    // their sum, which is what used to force an equal-rate branch. Over a
    // common denominator the poles cancel symbolically: with
    // eta - alpha = alpha u r and mu eta - lambda alpha = alpha eps (1 + mu t r),
    // the numerators are exactly alpha^2 u^2 (h - r) and -alpha^2 e^u u^2 h, so
    //
    //     d log beta / d lambda = 1/lambda + t (h - r) / (r (1 + mu t r))
    //     d log beta / d mu     = -t e^u h / (r (1 + mu t r))
    //
    // both regular at eps = 0, where h = 1/2 and r = 1 give the published
    // limits. The cap at 300 is the reference's: e^u overflows past 709.78 and
    // the product t r overflows below that, while beta is lambda/mu to within
    // 1e-130 from u around 40 upward, so the cap does not move a value.
    let u_raw = (del_rate - ins_rate) * t;
    let u = u_raw.min(300.0);
    let r_u = expm1_ratio(u);
    let h_u = expm1_ratio2(u);
    let one_plus_mtr = 1.0 + del_rate * t * r_u;

    let beta_dl_regular = t * ((h_u - r_u) / r_u) / one_plus_mtr;
    let dlog_beta = Deriv {
        dl: 1.0 / ins_rate + beta_dl_regular,
        dm: -t * (u.exp() / r_u) * (h_u / one_plus_mtr),
    };

    // log(1-beta) = -beta/(1-beta) d log beta, with the ratio taken whole
    // rather than formed from beta. Since 1-beta = (1 + u r)/(1 + mu t r) and
    // u r = expm1(u) exactly, the numerator is e^u and
    // beta/(1-beta) = lambda t r / e^u = lambda t (1 - e^-u)/u, an identity for
    // every real u. beta is a quotient rounded near 1 whenever kappa
    // approaches 1 with mu t past 1/(1-kappa), and 1-beta would inherit its
    // whole absolute error as a relative one.
    //
    // The floor on u_raw costs nothing for kappa <= 1, where u_raw >= 0 and
    // `expm1_ratio` of a non-positive argument lies in (0, 1]. It is there for
    // kappa > 1, which the model forbids and which is not repaired elsewhere,
    // but where the ratio would otherwise overflow past u_raw = -709 and an inf
    // would turn a zero count into NaN where a large finite number does not.
    let ratio_beta = ins_rate * t * expm1_ratio(-u_raw.max(-300.0));
    let dlog_1mbeta = Deriv {
        dl: -ratio_beta * dlog_beta.dl,
        dm: -ratio_beta * dlog_beta.dm,
    };

    // log(1-gamma) shares beta's regular part in lambda; in mu it is
    // 1/mu + d log beta / d mu - t alpha / Phi.
    let dlog_1mgamma = Deriv {
        dl: beta_dl_regular,
        dm: 1.0 / del_rate + dlog_beta.dm - t * alpha / phi_safe,
    };

    // The clamp here is load-bearing and is not a rounding convention. The
    // identity (1-gamma)/gamma = A/(1 - alpha(1+A)), A = mu t r, removes the
    // underflow at large u, but its denominator is Phi - alpha A, two terms of
    // order mu t that collapse to exactly zero in f64 where the truth is of
    // order (mu t)^2, so it returns inf below mu t around 1e-10 and NaN at
    // t = 0. A zero-length branch is ordinary and has a conformance case; on
    // one n[D][I] is zero, where 0 * 1e30 annihilates and 0 * inf does not.
    let ratio_gam = (1.0 - gamma) / gamma.max(1e-30);
    let dlog_gamma = Deriv {
        dl: -ratio_gam * dlog_1mgamma.dl,
        dm: -ratio_gam * dlog_1mgamma.dm,
    };

    // kappa is formed as lambda/mu, where (mu-lambda)/mu would not cancel.
    // d log(1-kappa) genuinely diverges at lambda = mu and no rewriting
    // removes it, the guard returning a large finite number.
    let dlog_kappa = Deriv {
        dl: 1.0 / ins_rate,
        dm: -1.0 / del_rate,
    };
    let r_kappa = -kappa / (1.0 - kappa).max(1e-30);
    let dlog_1mkappa = Deriv {
        dl: r_kappa / ins_rate,
        dm: -r_kappa / del_rate,
    };

    ScoreDerivs {
        log_alpha: dlog_alpha,
        log_1malpha: dlog_1malpha,
        log_beta: dlog_beta,
        log_1mbeta: dlog_1mbeta,
        log_gamma: dlog_gamma,
        log_1mgamma: dlog_1mgamma,
        log_kappa: dlog_kappa,
        log_1mkappa: dlog_1mkappa,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_second_order_ratio_is_one_half_at_zero() {
        assert_eq!(expm1_ratio2(0.0), 0.5);
    }

    #[test]
    fn the_second_order_ratio_beats_the_naive_quotient() {
        // At x = 1e-6 the quotient keeps about four digits; the series keeps
        // all of them. The true value is 1/2 + x/6 + x^2/24 + ..., which at
        // x = 1e-6 is 0.50000016666670833334...
        let x = 1e-6f64;
        let naive = (x.exp_m1() - x) / (x * x);
        let truth = 0.500_000_166_666_708_3;
        assert!(
            (expm1_ratio2(x) - truth).abs() < 1e-15,
            "series gave {}",
            expm1_ratio2(x)
        );
        assert!(
            (naive - truth).abs() > 1e-10,
            "the naive quotient was unexpectedly good: {naive}"
        );
    }

    #[test]
    fn the_series_and_the_quotient_meet_at_the_seam() {
        // Either side of 0.1 the two branches must agree to near f64
        // resolution, or the seam itself is a defect.
        for &x in &[0.1, -0.1, 0.100_000_1, -0.100_000_1] {
            let series = {
                let mut s = RATIO2_COEFFS[11];
                for &c in RATIO2_COEFFS[..11].iter().rev() {
                    s = s * x + c;
                }
                s
            };
            let quotient = (x.exp_m1() - x) / (x * x);
            let gap = (series - quotient).abs() / series.abs();
            assert!(gap < 1e-14, "at x={x} the branches differ by {gap}");
        }
    }

    #[test]
    fn beta_derivatives_are_regular_at_equal_rates() {
        // The published equal-rate limits: d log beta / d lambda is
        // 1/lambda - t/(3(1 + mu t)) ... no gate, no NaN, just a number.
        let d = score_derivatives(1.0, 1.0, 0.5);
        assert!(d.log_beta.dl.is_finite() && d.log_beta.dm.is_finite());
        // h(0) = 1/2 and r(0) = 1, so dl = 1/lambda + t(1/2 - 1)/(1 + mu t)
        let expect_dl = 1.0 / 1.0 + 0.5 * (0.5 - 1.0) / (1.0 + 0.5);
        assert!(
            (d.log_beta.dl - expect_dl).abs() < 1e-15,
            "got {} want {}",
            d.log_beta.dl,
            expect_dl
        );
        let expect_dm = -0.5 * (0.5) / (1.0 + 0.5);
        assert!((d.log_beta.dm - expect_dm).abs() < 1e-15);
    }

    #[test]
    fn a_zero_length_branch_gives_finite_derivatives() {
        // t = 0 is an ordinary zero-length branch, not a degenerate input.
        let d = score_derivatives(0.0311, 0.0317, 0.0);
        for (name, v) in [
            ("alpha", d.log_alpha),
            ("1malpha", d.log_1malpha),
            ("beta", d.log_beta),
            ("1mbeta", d.log_1mbeta),
            ("1mgamma", d.log_1mgamma),
            ("kappa", d.log_kappa),
        ] {
            assert!(
                v.dl.is_finite() && v.dm.is_finite(),
                "{name} was not finite at t=0: {v:?}"
            );
        }
        // d log beta / d lambda is 1/lambda at t = 0, exactly.
        assert_eq!(d.log_beta.dl, 1.0 / 0.0311);
    }

    #[test]
    fn forbidden_rates_do_not_overflow_to_nan() {
        // kappa > 1 is outside the model and its numbers are meaningless, but
        // they must stay finite: an inf multiplied by a zero count is NaN,
        // which would poison every group in a gradient sum.
        for &(lam, mu, t) in &[(1.0, 0.5, 2000.0), (2.0, 1.0, 710.0), (2.0, 1.0, 1e4)] {
            let d = score_derivatives(lam, mu, t);
            assert!(
                d.log_1mbeta.dl.is_finite() && d.log_1mbeta.dm.is_finite(),
                "log_1mbeta blew up at ({lam}, {mu}, {t}): {:?}",
                d.log_1mbeta
            );
            assert!(!(0.0 * d.log_1mbeta.dl).is_nan());
        }
    }
}
