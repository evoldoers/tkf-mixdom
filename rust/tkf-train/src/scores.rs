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
//! The second derivatives the equal-rate `E[S]` limit needs are here too,
//! in `score_second_derivatives`: two per group, `d2/dlambda2` and
//! `d2/dlambda dmu`, since `eq:ES-limit` asks for nothing purely in `mu`.
//! `jet` carried them until 2026-12-30 and is now compiled for the tests
//! alone, as a second opinion on these formulas.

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

/// `-B_{2n}/(2n)!` for n = 1..18, the Bernoulli coefficients of
/// `T(x) = 1/x - 1/(e^x - 1) = 1/2 + sum_n c_n x^(2n-1)`.
///
/// `T` is what both halves of `d log(1-gamma)/d mu` reduce to, and the series
/// is what makes that entry cancellation-free: every term carries a single
/// sign and nothing is subtracted. `|c_{n+1}/c_n|` tends to `(1/2pi)^2`, about
/// 0.0253, so eighteen terms are far past what f64 holds on `|x| <= 1`.
const T_SERIES_COEFFS: [f64; 18] = [
    -0.08333333333333333,
    0.001388888888888889,
    -3.306878306878307e-05,
    8.267195767195768e-07,
    -2.08767569878681e-08,
    5.284190138687493e-10,
    -1.3382536530684679e-11,
    3.3896802963225827e-13,
    -8.586062056277845e-15,
    2.174868698558062e-16,
    -5.5090028283602295e-18,
    1.3954464685812522e-19,
    -3.534707039629467e-21,
    8.953517427037546e-23,
    -2.267952452337683e-24,
    5.744790668872202e-26,
    -1.455172475614865e-27,
    3.6859949406653103e-29,
];

/// `T(x) = 1/x - 1/(e^x - 1)`, by series. For `|x| <= 2` only.
///
/// The direct form subtracts two poles, each about `1/x`, to reach 1/2, so it
/// keeps nothing as x falls: at `x = 1e-12` it returns 0.
#[inline]
pub fn bernoulli_t(x: f64) -> f64 {
    let mut acc = T_SERIES_COEFFS[17];
    let x2 = x * x;
    for &c in T_SERIES_COEFFS[..17].iter().rev() {
        acc = acc * x2 + c;
    }
    0.5 + x * acc
}

/// `(T(m) - T(u))/(m - u)`, by series. For `|u| <= 2` and `|m| <= 2` only.
///
/// u may be negative, which is kappa > 1: the terms then alternate in sign and
/// some cancellation returns, but the series still holds to 1e-16 out to
/// |u| = 2, measured against 200-digit arithmetic.
///
/// Taking it as written subtracts two values agreeing to about `|m-u|/12`, and
/// `m - u` is `lambda*t`, which goes to zero on its own. Term by term,
///
/// ```text
/// (m^(2n-1) - u^(2n-1))/(m - u) = sum_{j=0}^{2n-2} m^j u^(2n-2-j),
/// ```
///
/// the complete homogeneous polynomial, whose terms are all one sign for
/// `u, m >= 0`. They are accumulated by `h_k = m*h_{k-1} + u^k` from
/// `h_0 = 1`, 34 multiply-adds rather than the 324 the explicit double sum
/// costs, agreeing with it to 1.7e-16.
///
/// At `u = m = 0` it returns `c_1 = -1/12`, the right limit.
#[inline]
pub fn bernoulli_t_divided_difference(u: f64, m: f64) -> f64 {
    let mut acc = T_SERIES_COEFFS[0];
    let mut h = 1.0f64;
    let mut upow = 1.0f64;
    for &c in &T_SERIES_COEFFS[1..] {
        for _ in 0..2 {
            upow *= u;
            h = m * h + upow;
        }
        acc += c * h;
    }
    acc
}

/// `(e^x - 1 - x) / x^2`, continuous at zero where it is `1/2`.
///
/// The second-order analogue of [`expm1_ratio`], and the quantity that lets the
/// score derivatives drop their equal-rate branch. The quotient cancels for
/// small `x`: the numerator is about `x^2/2` formed from an `expm1` of about
/// `x`, so it loses two digits for every digit `x` falls below 1. The series is
/// used out to `|x| < 0.1`, where twelve terms hold it to 1e-23.
///
/// The seam is the worst case, on its quotient side: the reference measures
/// **2.357e-15** at `x = 0.1` and 1.1e-15 at `x = -0.1001`, against 8.0e-17 just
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
/// Accurate to 2.52e-15 (d/dlambda) and 3.06e-15 (d/dmu) relative over twelve
/// decades of `mu` and `t` and sixteen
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

    // log(1-gamma) shares beta's regular part in lambda. In mu the textbook
    // form is 1/mu + d log beta/d mu - t alpha / Phi, whose first and third
    // terms cancel: Phi is about mu t for small mu t, so t alpha / Phi is about
    // 1/mu and the pair has to reach an O(t^2) answer out of two O(1/mu) terms.
    //
    // Their difference is (Phi - mu t alpha)/(mu Phi) exactly, and with
    // m = mu t the numerator is
    //
    //     Phi - m alpha = m^2 (1 - (1+m) R2(-m)),   R2(x) = (e^x - 1 - x)/x^2,
    //
    // verified identically in sympy and formed without a subtraction.
    // Dividing m^2/mu gives mu t^2, so the pair is
    // mu t^2 (1 - (1+m) R2(-m)) / Phi.
    //
    // Against 250-digit arithmetic over mu t from 1e-12 to 1e3 the pair's worst
    // relative error falls from **2.30e-06 to 1.22e-15**. The reference carried
    // the same defect and was repaired in the same commit; the
    // `delete-then-insert` conformance case is what found it, being the first
    // vector to weight the gamma groups at all. At lambda=0.001, mu=0.002,
    // t=0.1 it moved this crate's E[S] from 2.94e-09 relative to truth, which
    // is outside the suite's 1e-10, to inside it.
    //
    // The closed form cancels at the OTHER end, (1+m) R2(-m) approaching 1 as m
    // grows, so the two are seamed at m = 1. The seam is flat: 0.5 through 8 all
    // give 1.224e-15, and only past m = 20 does it degrade. Neither branch
    // overflows outside its own region, so no clamp is needed to keep the
    // unused side in range.
    // Below m = 1 the whole entry is taken in one cancellation-free piece.
    // With T(x) = 1/x - 1/(e^x - 1), three identities collapse it:
    // 1/mu - t*alpha/Phi = t*T(m), h/r = T(u), and 1 + m*r - e^u = lambda*t*r.
    // Splitting the numerator on the last gives
    //
    //     d log(1-gamma)/d mu
    //        = lambda*t^2*(r*T(m) + e^u*(T(m)-T(u))/(m-u)) / (1 + m*r),
    //
    // verified identically in sympy with all three. The bracket's terms are
    // about +1/2 and -1/12, so nothing cancels, and the explicit lambda*t^2
    // makes the entry vanish at lambda = 0 as it must, gamma being identically
    // zero with no insertions.
    //
    // **This replaces a form that was catastrophically wrong in a reachable
    // corner.** `mu_pair + dlog_beta.dm` is exact algebra, but the two are
    // about +t/2 and -t/2 where their sum is O(t^2), so the entry loses
    // everything as m falls: against 250-digit arithmetic over 72 settings that
    // form is wrong by 2.37e+04 RELATIVE at m = 1e-12, mu = 1e3, kappa = 1e-8,
    // and by 1.00e+00 at four more. This one is 3.88e-16 worst over the same
    // grid and 1.65e-16 at the conformance case, where the sum gives 8.73e-13.
    //
    // 0 <= u <= m holds for lambda <= mu, so the series' domain is exactly
    // where it is selected and no term can overflow. Above the seam the
    // divided difference would subtract, so the sum is kept there; the
    // quantity is exponentially small in that corner and both forms sit at the
    // ulp level in absolute terms, the relative figures being noise (at m=100,
    // kappa=1e-8 the truth is 3.68e-48 and either form returns about 2e-16).
    let m_mu = del_rate * t;
    let dlog_1mgamma = Deriv {
        dl: beta_dl_regular,
        // Chosen on |u| and m, and on neither alone. The Bernoulli series
        // converges for |x| < 2*pi; it is taken on `(m <= 2) & (|u| <= 2)`
        // and the sum outside. Both halves were learned by being wrong:
        // selecting on m alone sent kappa > 1 into a series outside its
        // radius (82% off at lambda=5, mu=0.5, t=1), and adding `u >= 0`
        // then cut off the small-|u| part of kappa > 1, where the sum is
        // catastrophic rather than imprecise: it subtracts two O(1/mu) terms,
        // so its relative error goes as 1/(kappa*m^2), and at lambda=1.5e-3,
        // mu=1e-3, t=1e-6 it returns -5.74e-14 against a true 6.25e-16, 9284%
        // wrong and the wrong sign. The sign of u says nothing about which
        // form to use, only its size.
        //
        // Against 200-digit arithmetic the series holds to 1e-16 out to
        // |u| = 2 and degrades past it (3e-14 at 3, 5e-10 at 4). Widening m
        // from 1 to 2 also repairs the small-kappa band above the old seam,
        // where the sum is 4.4e-08 off at m = 2, kappa = 1e-8 and 249% off at
        // kappa = 1e-16.
        //
        // Left standing: the sum loses relative accuracy for 2 < m < 20 at
        // very small kappa (1.3e-07 at m = 5, kappa = 1e-8), keeping about one
        // ulp of t in absolute terms, and |u| > 2 with m <= 2 needs
        // kappa > 1 + 2/m, where it is 3.6e-07 at worst. Neither is reached by
        // a fitted model.
        dm: if m_mu <= 2.0 && u_raw.abs() <= 2.0 {
            ins_rate
                * t
                * t
                * (r_u * bernoulli_t(m_mu)
                    + u_raw.exp() * bernoulli_t_divided_difference(u_raw, m_mu))
                / one_plus_mtr
        } else {
            // The pair `1/mu - t*alpha/Phi` is `t*T(m)` exactly, so below
            // m = 2 the series helper replaces the subtraction. Taking it
            // directly there was a defect in both implementations: `|u| > 2`
            // sends m <= 2 back to the pair, where the two O(1/mu) terms cancel
            // to an O(t/2) answer and the loss grows as 2.2e-16/m. At
            // lambda=2.0000001, mu=1e-16, t=1 this returned -0.08885 against a
            // true +0.41115, 122% wrong and the wrong sign; t*T(m) gives
            // 6.1e-19 and changes nothing at m > 2.
            let pair = if m_mu <= 2.0 {
                t * bernoulli_t(m_mu)
            } else {
                1.0 / del_rate - t * alpha / phi_safe
            };
            pair + dlog_beta.dm
        },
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

/// `d2 log xi / d lambda2` and `d2 log xi / d lambda d mu` at `lambda == mu`.
///
/// `E[S]`'s L'Hopital limit needs exactly these two and no derivative purely
/// in `mu`, so only two are carried per group. The derivation is
/// `tex/lhopital-limits.tex`, `sec:second-derivatives`, and the reference is
/// `_score_second_derivatives` in `python/tkfmixdom/jax/core/bdi.py`.
///
/// Writing `s = mu t`, the regular part the beta pair shares with
/// `log(1-gamma)` has
///
/// ```text
/// K_ll = -t^2 (2s-1) / (12 (1+s)^2)      K_lm = t^2 (2s+5) / (12 (1+s)^2)
/// ```
///
/// from `N = h - r = -1/2`, `N' = h' - r' = -1/3`, `D = r(1+sr) = 1+s` and
/// `D' = (1+2s)/2` at `u = 0`, so `N'D - ND' = (2s-1)/12`. The second carries
/// an extra `-N r^2 = 1/2` in the bracket, because `D` depends on `mu`
/// explicitly as well as through `u`. `log beta` adds `-1/lambda^2` to the
/// first; `log alpha` and `log(1-alpha)` do not depend on `lambda`, so all
/// four of theirs vanish. The complements follow by the chain rule.
///
/// This replaced a forward-mode dual-number evaluation (`jet.rs`) on
/// 2026-12-30. Against a 150-digit extrapolation of the general identity, over
/// nine flow-conserving paths at each of fourteen `(mu, t)`, the closed form is
/// more accurate on 75 of 126 comparisons and less accurate on 27, with a worst
/// relative error of 1.2e-14 for `s = mu t >= 0.01`. Below `s` of about 1e-5
/// both routes lose most of their digits to the gamma cancellation the
/// first-derivative table carries, so a figure measured at one `s` does not
/// describe this function.
/// Coefficients of `C(s) = 12 B(s) / s^4`, the bracket the log gamma second
/// derivatives need. `B(s) = (1/2 - s/6) - e^-s (1/2 + s/3 + s^2/12)` vanishes
/// to fourth order: the `s^k` coefficient of `e^-s (6 + 4s + s^2)` is
/// `(-1)^k (k-2)(k-3)/k!`, which is zero at `k = 2` and `k = 3` and so cancels
/// against `6 - 2s`, leaving
///
/// ```text
/// 12 B(s) = -sum_{k>=4} (-1)^k (k-2)(k-3) s^k / k!
/// ```
///
/// so `C(s) = sum_{j>=0} (-1)^{j+1} (j+1)(j+2) s^j / (j+4)!`, starting
/// `-1/12 + s/20 - s^2/60`. Denominators below are `(j+4)!`.
const GAMMA_BRACKET_COEFFS: [f64; 24] = [
    -2.0 / 24.0,
    6.0 / 120.0,
    -12.0 / 720.0,
    20.0 / 5040.0,
    -30.0 / 40320.0,
    42.0 / 362880.0,
    -56.0 / 3628800.0,
    72.0 / 39916800.0,
    -90.0 / 479001600.0,
    110.0 / 6227020800.0,
    -132.0 / 87178291200.0,
    156.0 / 1307674368000.0,
    -182.0 / 20922789888000.0,
    210.0 / 355687428096000.0,
    -240.0 / 6402373705728000.0,
    272.0 / 121645100408832000.0,
    -306.0 / 2432902008176640000.0,
    342.0 / 51090942171709440000.0,
    -380.0 / 1124000727777607680000.0,
    420.0 / 25852016738884976640000.0,
    -462.0 / 620448401733239439360000.0,
    506.0 / 15511210043330985984000000.0,
    -552.0 / 403291461126605635584000000.0,
    600.0 / 10888869450418352160768000000.0,
];

/// Where the bracket stops using its series. See [`gamma_d2_bracket`].
const GAMMA_BRACKET_SEAM: f64 = 2.0;

/// `B(s) = (1/2 - s/6) - e^-s (1/2 + s/3 + s^2/12)`, without its cancellation.
///
/// Formed directly this vanishes to `O(s^4)` out of `O(1)` terms, so f64 keeps
/// nothing at the small end: at `s = 1e-4` and `s = 1e-8` the direct form
/// returns **exactly 0.0**, a relative error of 1. The series is used there.
///
/// Figures here are worst-over-a-sweep, not single points, because every
/// earlier version of this comment quoted a point and was wrong about the
/// interval. Over `(0, 2]` the series holds to **7.9e-16**, worst at
/// `s = 1.93` (2.7e-16 at `s = 2` itself, which the old text quoted for the
/// whole interval). Over `[2, 8]` the direct form holds to **1.2e-15**, worst
/// at `s = 2.15` (7.9e-17 at `s = 2` itself).
///
/// The seam is 2 and not 1 because the direct side is much worse lower down:
/// 2.9e-15 at `s = 1` exactly and 3.4e-14 worst over `[0.9, 1.1]`.
///
/// **Twenty terms do not reach this and twenty-four do**: at `s = 2` the
/// truncation is 2.66e-14 at twenty and 2.70e-16 at twenty-four.
/// `the_bracket_matches_exact_arithmetic` caught that, in both
/// implementations at once.
///
/// Rust branches rather than selecting, so neither the series overflow nor the
/// `alpha * s^2` product can be reached here; the reference has to clamp both,
/// `jnp.where` evaluating both sides. The cap at 800 is kept all the same so
/// the two read alike, and because `exp(-s)` is already exactly zero there, it
/// changes no value.
fn gamma_d2_bracket(s: f64) -> f64 {
    if s <= GAMMA_BRACKET_SEAM {
        let mut series = GAMMA_BRACKET_COEFFS[GAMMA_BRACKET_COEFFS.len() - 1];
        for &c in GAMMA_BRACKET_COEFFS.iter().rev().skip(1) {
            series = series * s + c;
        }
        let s2 = s * s;
        return s2 * s2 * series / 12.0;
    }
    let s_exp = s.min(800.0);
    let alpha = (-s_exp).exp();
    let alpha_s = alpha * s_exp;
    (0.5 - s / 6.0) - (0.5 * alpha + alpha_s / 3.0 + alpha_s * (s_exp / 12.0))
}

pub fn score_second_derivatives(del_rate: f64, t: f64) -> ScoreDerivs {
    let mu = del_rate;
    let s = mu * t;
    let one_plus_s = 1.0 + s;
    let denom = 12.0 * one_plus_s * one_plus_s;

    let k_ll = -(t * t) * (2.0 * s - 1.0) / denom;
    let k_lm = (t * t) * (2.0 * s + 5.0) / denom;

    let d2_beta = Deriv {
        dl: -1.0 / (mu * mu) + k_ll,
        dm: k_lm,
    };
    let d2_1mgamma = Deriv { dl: k_ll, dm: k_lm };

    // Values at lambda == mu. beta = s/(1+s) is the r = 1 case of
    // lambda t r / (1 + mu t r). gamma is ((1+s)Phi - s)/((1+s)Phi), whose
    // numerator cancels away entirely in f64 for small s: the quotient form
    // `1 - s/((1+s)Phi)` returns exactly 0 at s = 1e-18 where the true gamma
    // is s/2 = 5e-19. With R2 = (s - Phi)/s^2, which `expm1_ratio2` takes by
    // series, the numerator is s(Phi - s R2) identically, because
    // s Phi - s^2 R2 = s Phi - (s - Phi) = (1+s)Phi - s. That subtraction is
    // Phi against Phi/2, costing one bit rather than every digit. The
    // Phi -> 0 branch returns 0, which is the t -> 0 limit and the
    // convention `tkf_core`'s gamma already follows; returning 1 there is a
    // sign inversion that cost this port a bug once already.
    let phi = -(-s).exp_m1();
    let phi_degenerate = phi.abs() < 1e-30;
    // N = (1+s)Phi - s = Phi - s alpha, by two forms that cancel in opposite
    // places. s(Phi - s R2), with R2 = (s - Phi)/s^2, is the identity
    // s Phi - s^2 R2 = s Phi - (s - Phi) = (1+s)Phi - s, whose subtraction is
    // Phi against Phi/2 and so costs one bit rather than every digit as
    // s -> 0: the plain quotient returns exactly 0 at s = 1e-18 where the true
    // N is s^2/2. It cancels at the OTHER end though, forming
    // Phi - (1 - Phi/s) and losing log10(s) digits: 1.0e-14 at s = 100,
    // 8.9e-5 at 1e12, and exactly 0 from s = 7.19e15, which would make N^2
    // zero and both log gamma entries NaN. Phi - s alpha mirrors it, being
    // exact from s ~ 100 upward and cancelling only for small s, so the two
    // are taken either side of s = 1, where both sit at 9.4e-17 and agree.
    let gam_num = if s <= 1.0 {
        s * (phi - s * expm1_ratio2(-s))
    } else {
        phi - s * (-s.min(800.0)).exp()
    };

    // Grouped so neither numerator forms t^2 s^2 on its own. These are
    // quadratic in s where the K terms above are linear, so at t = 1e100 the
    // ungrouped t^2 s (4+s) overflows to inf although the answer, about
    // t^2/12, is representable; dividing by one factor of (1+s) first keeps
    // every partial product in range.
    let d2_log_d = {
        let t2 = t * t;
        Deriv {
            dl: t2 * (s / one_plus_s) * ((4.0 + s) / (12.0 * one_plus_s)),
            dm: -t2 * ((6.0 + 4.0 * s + s * s) / one_plus_s) / (12.0 * one_plus_s),
        }
    };

    let d2_gamma = if phi_degenerate {
        // gamma = 0 carries no weight in log P, for the reason `complement`
        // gives: a transition of probability zero cannot appear in a count
        // matrix drawn from the same (lambda, mu, t).
        Deriv { dl: 0.0, dm: 0.0 }
    } else {
        let n = gam_num;
        let n2 = n * n;
        let alpha_eq = (-s).exp();
        let s_alpha = s * alpha_eq;
        let t2 = t * t;
        Deriv {
            dl: -s_alpha * t2 * (n / 3.0 + s_alpha / 4.0) / n2 - d2_log_d.dl,
            dm: alpha_eq * t2 * gamma_d2_bracket(s) / n2 - d2_log_d.dm,
        }
    };

    // log(1-beta) is EXACT and needs no chain rule. With u = (mu-lambda)t the
    // identity u r = expm1(u) gives 1 - beta = e^u/(1 + mu t r), so
    // log(1-beta) = u + log Phi - log D. u is linear in lambda and Phi does
    // not depend on lambda at all, so both second derivatives are exactly
    // MINUS those of log D. Verified symbolically, residual 0.
    //
    // This took the complement rule until 2026-12-29 and lost digits as log
    // gamma did, though far less consequentially: the lambda^2 entry was off
    // by 4.2e-10 relative at s = 1e-3, 2.0e-04 at 1e-6 and 1.0 at 1e-8. The
    // entry's absolute size is O(t^2 s) and vanishes with s, so the large
    // relative error carried no weight: substituting the closed form moves
    // E[S] by at most 2.8e-16 relative. Replaced because it is exact and free.
    //
    // No guard, 1 - beta being 1/(1+s) at lambda == mu and so bounded below
    // for every finite s.
    let d2_1mbeta = Deriv {
        dl: -d2_log_d.dl,
        dm: -d2_log_d.dm,
    };

    ScoreDerivs {
        log_alpha: Deriv { dl: 0.0, dm: 0.0 },
        log_1malpha: Deriv { dl: 0.0, dm: 0.0 },
        log_beta: d2_beta,
        log_1mbeta: d2_1mbeta,
        log_gamma: d2_gamma,
        log_1mgamma: d2_1mgamma,
        // Not used by the limit, which sums the six WFST groups only. Zero
        // rather than a sentinel, so a caller that wrongly includes them is
        // wrong by a finite amount instead of by a NaN.
        log_kappa: Deriv { dl: 0.0, dm: 0.0 },
        log_1mkappa: Deriv { dl: 0.0, dm: 0.0 },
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

#[cfg(test)]
mod gamma_second_derivative_tests {
    use super::*;

    /// `B(s)` against 120-digit arithmetic, on both sides of its seam.
    ///
    /// The direct form keeps nothing at the small end, so these pin that the
    /// series is reached: at `s = 1e-3` the answer is -6.9e-15 out of terms of
    /// size 1/2, which is every digit gone.
    #[test]
    fn the_bracket_matches_exact_arithmetic() {
        for &(s, want) in &[
            (1e-3, -6.940_279_166_336_041e-15),
            (0.5, -3.231_618_857_688_120_6e-4),
            (2.0, -3.633_625_818_825_237e-2),
            (5.0, -3.619_696_080_794_465_6e-1),
        ] {
            let got = gamma_d2_bracket(s);
            let rel = (got - want).abs() / want.abs();
            assert!(
                rel < 1e-14,
                "B({s}) = {got:e} against {want:e}, {rel:e} relative"
            );
        }
    }

    /// The two branches agree where they meet.
    ///
    /// Both are evaluated AT the seam rather than either side of it. Sampling
    /// `SEAM - 1e-12` against `SEAM + 1e-12` instead measures the function's
    /// own slope across that interval, which is 3e-12 relative here and swamps
    /// any step: the first version of this test did that and failed on a
    /// correct implementation.
    #[test]
    fn the_two_bracket_branches_agree_where_they_meet() {
        let s = GAMMA_BRACKET_SEAM;

        let mut series = GAMMA_BRACKET_COEFFS[GAMMA_BRACKET_COEFFS.len() - 1];
        for &c in GAMMA_BRACKET_COEFFS.iter().rev().skip(1) {
            series = series * s + c;
        }
        let s2 = s * s;
        let from_series = s2 * s2 * series / 12.0;

        let alpha = (-s).exp();
        let from_direct =
            (0.5 - s / 6.0) - (0.5 * alpha + alpha * s / 3.0 + (alpha * s) * (s / 12.0));

        let rel = (from_series - from_direct).abs() / from_direct.abs();
        assert!(
            rel < 1e-14,
            "the branches disagree by {rel:e} at s = {s}: series {from_series:e} \
             against direct {from_direct:e}"
        );
    }

    /// Both log gamma entries against 120-digit arithmetic.
    ///
    /// The mixed one is the regression test for the complement route this
    /// replaced, which was off by 1.16e-06 relative at `mu = 1, t = 1e-3` and
    /// by a factor of 470 at `s = 1e-6`. No conformance vector reaches this
    /// entry: `log_gamma` is multiplied by zero in every committed stats case,
    /// which is why the defect survived a conformant port.
    #[test]
    fn the_log_gamma_second_derivatives_match_exact_arithmetic() {
        for &(mu, t, want_ll, want_lm) in &[
            (
                0.0317,
                1.0,
                -9.950_883_640_307_01e2,
                4.522_090_640_180_711_5e-1,
            ),
            (
                1.0,
                1.0,
                -1.052_800_063_935_629_6,
                2.086_740_635_159_256_3e-1,
            ),
            (
                1.0,
                1e-3,
                -9.999_999_447_808_995e-1,
                4.715_638_784_642_603_5e-7,
            ),
            (
                0.1,
                1e-2,
                -9.999_999_447_808_995e1,
                4.715_638_784_642_604e-5,
            ),
        ] {
            let got = score_second_derivatives(mu, t).log_gamma;
            for (got, want, which) in [
                (got.dl, want_ll, "d2/dlam2"),
                (got.dm, want_lm, "d2/dlam dmu"),
            ] {
                let rel = (got - want).abs() / want.abs();
                assert!(
                    rel < 1e-13,
                    "log_gamma {which} at mu={mu}, t={t}: {got:e} against \
                     {want:e}, {rel:e} relative"
                );
            }
        }
    }

    /// The small-s limits, approached at the right order.
    ///
    /// `d2 log gamma/dlam dmu -> 17 t^2/36` as `O(s)` and
    /// `d2 log gamma/dlam^2 -> -1/mu^2` as `O(s^2)`. A route losing digits as
    /// `1/s`, which the complement did, fails the first of these outright.
    #[test]
    fn the_log_gamma_limits_are_approached_at_the_right_order() {
        let t = 1e-3;
        let limit_lm = 17.0 * t * t / 36.0;
        let mut ratios = Vec::new();
        for &mu in &[1e-1, 1e-2, 1e-3, 1e-4, 1e-5] {
            let d2 = score_second_derivatives(mu, t);
            let s = mu * t;
            ratios.push(((d2.log_gamma.dm - limit_lm).abs() / limit_lm.abs()) / s);
            let limit_ll = -1.0 / (mu * mu);
            let rel = (d2.log_gamma.dl - limit_ll).abs() / limit_ll.abs();
            assert!(rel < 1e-8, "d2/dlam2 at mu={mu} is {rel:e} off -1/mu^2");
        }
        // Measured 1.396 at every decade. Bounded on both sides: a ratio that
        // collapses would mean the limit is substituted rather than reached.
        for (i, &r) in ratios.iter().enumerate() {
            assert!(
                (1.0..2.0).contains(&r),
                "the gap to 17t^2/36 is {r} times s at mu=1e-{}, against 1.396 \
                 at every decade; the set was {ratios:?}",
                i + 1
            );
        }
    }
}

#[cfg(test)]
mod gamma_numerator_tests {
    use super::*;

    /// `N` stays finite and accurate at large `s`.
    ///
    /// Regression test for a NaN this module briefly shipped. `N` was taken
    /// only as `s(Phi - s R2)`, which cancels as `s` grows and reaches exactly
    /// zero from `s = 7.19e15`; dividing by `N^2` then gave NaN for both log
    /// gamma entries. The answer itself is unharmed right up to that point,
    /// `alpha = e^-s` suppressing the terms `N` divides, so no value-level test
    /// on a sane grid catches it. A math-verifier review found it.
    #[test]
    fn the_second_derivatives_stay_finite_at_large_s() {
        for &e in &[12.0f64, 15.0, 16.0, 17.0, 20.0, 50.0, 100.0] {
            let t = 10.0f64.powf(e);
            let d2 = score_second_derivatives(1.0, t);
            for (v, which) in [
                (d2.log_gamma.dl, "log_gamma dl"),
                (d2.log_gamma.dm, "log_gamma dm"),
                (d2.log_1mbeta.dl, "log_1mbeta dl"),
                (d2.log_1mbeta.dm, "log_1mbeta dm"),
            ] {
                assert!(v.is_finite(), "{which} is {v} at s = 1e{e}");
            }
        }
    }

    /// The two forms of `N` agree where they meet, at `s = 1`.
    ///
    /// Both are 9.4e-17 there, so a disagreement means one arm is wrong rather
    /// than merely imprecise. Evaluated AT the crossover, for the reason
    /// `the_two_bracket_branches_agree_where_they_meet` gives.
    #[test]
    fn the_two_numerator_forms_agree_where_they_meet() {
        let s = 1.0f64;
        let phi = -(-s).exp_m1();
        let small = s * (phi - s * expm1_ratio2(-s));
        let large = phi - s * (-s).exp();
        let rel = (small - large).abs() / large.abs();
        assert!(
            rel < 1e-15,
            "the two forms of N differ by {rel:e} at s = {s}"
        );
        // 1 - (1+s)e^-s at s = 1 is 1 - 2/e.
        let want = 1.0 - 2.0 / std::f64::consts::E;
        assert!((large - want).abs() / want < 1e-15);
    }

    /// `log(1-beta)` is exactly minus the `log D` pair.
    ///
    /// With `u = (mu-lambda)t`, `u r = expm1(u)` gives
    /// `1 - beta = e^u/(1 + mu t r)`, so `log(1-beta) = u + log Phi - log D`;
    /// `u` is linear in lambda and `Phi` has no lambda, so both second
    /// derivatives are minus those of `log D`.
    ///
    /// Pinned against 150-digit arithmetic on the textbook `beta`, not against
    /// a finite difference of it: the first version of this test differenced
    /// with `h = mu*1e-5` and failed at 2.1e-05, which is the roundoff of a
    /// second central difference at that step (`eps*|f|/h^2`), not a defect.
    /// A second derivative by finite differences needs `h` near `eps^(1/4)`
    /// and still only buys about seven digits.
    #[test]
    fn log_one_minus_beta_matches_exact_arithmetic() {
        for &(mu, t, want_ll, want_lm) in &[
            (
                1.0f64,
                1.0f64,
                -1.041_666_666_666_666_7e-1,
                2.291_666_666_666_666_6e-1,
            ),
            (
                0.0317,
                1.0,
                -1.000_597_385_455_454e-2,
                4.797_520_307_333_424e-1,
            ),
            (
                1.0,
                0.1,
                -2.823_691_460_055_096_4e-4,
                4.414_600_550_964_187e-3,
            ),
            (
                2.0,
                1.0,
                -1.111_111_111_111_111e-1,
                1.666_666_666_666_666_6e-1,
            ),
            (
                1.0,
                1e-3,
                -3.327_508_322_513_318e-10,
                4.993_342_488_347_483e-7,
            ),
        ] {
            let got = score_second_derivatives(mu, t).log_1mbeta;
            for (got, want, which) in [
                (got.dl, want_ll, "d2/dlam2"),
                (got.dm, want_lm, "d2/dlam dmu"),
            ] {
                let rel = (got - want).abs() / want.abs();
                assert!(
                    rel < 1e-13,
                    "log_1mbeta {which} at mu={mu}, t={t}: {got:e} against \
                     {want:e}, {rel:e} relative"
                );
            }
        }
    }
}
