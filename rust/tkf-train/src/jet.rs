//! Second-order forward-mode derivatives in the two rates.
//!
//! The sufficient statistics need `dlogP/dlambda` and `dlogP/dmu`, and at
//! `lambda == mu` they need `d2logP/dlambda2` and `d2logP/dlambda dmu` as
//! well. **Neither implementation obtains any of them by autodiff**, and this
//! module is not on the path that produces them: `scores.rs` evaluates the
//! closed-form tables, as the reference does since 2026-12-29 and 2026-12-30.
//! This header said the reference "gets all four by autodiff" until
//! 2026-12-29, which was true when it was written and is the opposite of the
//! project's standing rule.
//!
//! What it is for now is an independent check. `scores.rs` evaluates limit
//! formulas in `s = mu t` alone; this propagates partials through the
//! expression tree of beta and gamma. The two share no algebra, which is what
//! makes `the_second_derivatives_agree_with_finite_differences` worth running,
//! and hand-differentiating beta and gamma twice through the `expm1`
//! reparameterization is the kind of algebra that is wrong in one term and
//! passes most tests anyway. It is `#[cfg(test)]`, so no shipped code path
//! builds one.
//!
//! The derivatives are carried rather than derived. A [`Jet`] holds a value
//! and its first and second partials with respect to lambda and mu; every
//! operation propagates them by the chain and product rules. Writing beta and
//! gamma once over `Jet` gives the same four numbers the reference's autodiff
//! gives, from the same expressions, with no second derivation to keep in step
//! with the first.
//!
//! The partials are true derivatives, not Taylor coefficients: the second
//! order carries no `1/2!`. `d2mu` is carried although nothing reads it,
//! because dropping it would make the type silently wrong for any later caller
//! that wants a mu-second derivative, and it costs one multiply-add per
//! operation.
//!
//! Branches are taken on the **value**, which is what `jnp.where` and
//! `jnp.maximum` do under autodiff: the selected branch's derivative is the
//! one that propagates, and a clamped quantity contributes a derivative of
//! zero. Matching that is the point, since the vectors were generated through
//! those operations.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A value with its first and second partials in lambda and mu.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet {
    /// The value itself.
    pub v: f64,
    /// `d/dlambda`.
    pub dl: f64,
    /// `d/dmu`.
    pub dm: f64,
    /// `d2/dlambda2`.
    pub dll: f64,
    /// `d2/dlambda dmu`.
    pub dlm: f64,
    /// `d2/dmu2`. Carried for completeness; the statistics do not read it.
    pub dmm: f64,
}

impl Jet {
    /// A constant: every partial is zero.
    #[inline]
    pub const fn constant(v: f64) -> Self {
        Jet {
            v,
            dl: 0.0,
            dm: 0.0,
            dll: 0.0,
            dlm: 0.0,
            dmm: 0.0,
        }
    }

    /// The lambda variable itself, seeded with `dlambda/dlambda = 1`.
    #[inline]
    pub const fn var_lambda(v: f64) -> Self {
        Jet {
            v,
            dl: 1.0,
            dm: 0.0,
            dll: 0.0,
            dlm: 0.0,
            dmm: 0.0,
        }
    }

    /// The mu variable itself, seeded with `dmu/dmu = 1`.
    #[inline]
    pub const fn var_mu(v: f64) -> Self {
        Jet {
            v,
            dl: 0.0,
            dm: 1.0,
            dll: 0.0,
            dlm: 0.0,
            dmm: 0.0,
        }
    }

    /// `exp(self)`.
    ///
    /// With `h = exp(g)`: `h' = h g'`, `h'' = h (g' g' + g'')`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.v.exp();
        Jet {
            v: e,
            dl: e * self.dl,
            dm: e * self.dm,
            dll: e * (self.dl * self.dl + self.dll),
            dlm: e * (self.dl * self.dm + self.dlm),
            dmm: e * (self.dm * self.dm + self.dmm),
        }
    }

    /// `exp(self) - 1`, by `exp_m1` so the value keeps its digits near zero.
    ///
    /// Subtracting a constant leaves every derivative alone, so the partials
    /// are exactly those of `exp`. They are formed from `exp`, not from
    /// `exp_m1 + 1`, because the derivative wants `exp` and reconstructing it
    /// by adding one back is what loses the digits `exp_m1` was called for.
    #[inline]
    pub fn exp_m1(self) -> Self {
        let e = self.v.exp();
        Jet {
            v: self.v.exp_m1(),
            dl: e * self.dl,
            dm: e * self.dm,
            dll: e * (self.dl * self.dl + self.dll),
            dlm: e * (self.dl * self.dm + self.dlm),
            dmm: e * (self.dm * self.dm + self.dmm),
        }
    }

    /// `ln(self)`.
    ///
    /// With `h = ln(g)`: `h' = g'/g`, `h'' = g''/g - g' g'/g^2`.
    #[inline]
    pub fn ln(self) -> Self {
        let inv = 1.0 / self.v;
        let inv2 = inv * inv;
        Jet {
            v: self.v.ln(),
            dl: self.dl * inv,
            dm: self.dm * inv,
            dll: self.dll * inv - self.dl * self.dl * inv2,
            dlm: self.dlm * inv - self.dl * self.dm * inv2,
            dmm: self.dmm * inv - self.dm * self.dm * inv2,
        }
    }

    /// `min(self, c)` for a constant `c`, branching on the value.
    ///
    /// Above the cap the result is a constant and every partial is zero, which
    /// is what `jnp.minimum` propagates and is also correct on the merits:
    /// beta is `lambda/mu` to 1e-130 by the time the cap binds, so the true
    /// derivative there is flat to far beyond f64's resolution.
    #[inline]
    pub fn min_const(self, c: f64) -> Self {
        if self.v <= c {
            self
        } else {
            Jet::constant(c)
        }
    }

    /// `ln(max(self, floor))`, with a clamped value contributing no derivative.
    ///
    /// This is the reference's `jnp.log(jnp.maximum(x, 1e-30))`. Under autodiff
    /// `maximum` passes the gradient to whichever argument won, so a clamped
    /// `x` yields `log(floor)` as a constant. A count of zero multiplies the
    /// result either way, so the clamp decides nothing in the healthy case; it
    /// keeps the degenerate case finite instead of `-inf`, and keeps the
    /// derivative finite rather than `NaN`.
    #[inline]
    pub fn ln_clamped(self, floor: f64) -> Self {
        if self.v > floor {
            self.ln()
        } else {
            Jet::constant(floor.ln())
        }
    }
}

impl Add for Jet {
    type Output = Jet;
    #[inline]
    fn add(self, o: Jet) -> Jet {
        Jet {
            v: self.v + o.v,
            dl: self.dl + o.dl,
            dm: self.dm + o.dm,
            dll: self.dll + o.dll,
            dlm: self.dlm + o.dlm,
            dmm: self.dmm + o.dmm,
        }
    }
}

impl Sub for Jet {
    type Output = Jet;
    #[inline]
    fn sub(self, o: Jet) -> Jet {
        Jet {
            v: self.v - o.v,
            dl: self.dl - o.dl,
            dm: self.dm - o.dm,
            dll: self.dll - o.dll,
            dlm: self.dlm - o.dlm,
            dmm: self.dmm - o.dmm,
        }
    }
}

impl Neg for Jet {
    type Output = Jet;
    #[inline]
    fn neg(self) -> Jet {
        Jet {
            v: -self.v,
            dl: -self.dl,
            dm: -self.dm,
            dll: -self.dll,
            dlm: -self.dlm,
            dmm: -self.dmm,
        }
    }
}

impl Mul for Jet {
    type Output = Jet;
    /// `(fg)'' = f'' g + 2 f' g' + f g''` in the pure second orders, and
    /// `(fg)_lm = f_lm g + f_l g_m + f_m g_l + f g_lm` in the mixed one.
    #[inline]
    fn mul(self, o: Jet) -> Jet {
        Jet {
            v: self.v * o.v,
            dl: self.dl * o.v + self.v * o.dl,
            dm: self.dm * o.v + self.v * o.dm,
            dll: self.dll * o.v + 2.0 * self.dl * o.dl + self.v * o.dll,
            dlm: self.dlm * o.v + self.dl * o.dm + self.dm * o.dl + self.v * o.dlm,
            dmm: self.dmm * o.v + 2.0 * self.dm * o.dm + self.v * o.dmm,
        }
    }
}

impl Div for Jet {
    type Output = Jet;
    /// By `f * (1/g)`, with the reciprocal's partials formed directly:
    /// `h = g^-1`, `h' = -g'/g^2`, `h'' = 2 g' g'/g^3 - g''/g^2`.
    #[inline]
    fn div(self, o: Jet) -> Jet {
        let inv = 1.0 / o.v;
        let inv2 = inv * inv;
        let inv3 = inv2 * inv;
        let recip = Jet {
            v: inv,
            dl: -o.dl * inv2,
            dm: -o.dm * inv2,
            dll: 2.0 * o.dl * o.dl * inv3 - o.dll * inv2,
            dlm: 2.0 * o.dl * o.dm * inv3 - o.dlm * inv2,
            dmm: 2.0 * o.dm * o.dm * inv3 - o.dmm * inv2,
        };
        let mut out = self * recip;
        // The value is a true IEEE division. `a * (1/b)` rounds twice and
        // differs from `a / b` by an ulp, which sounds harmless and is not:
        // gamma is `1 - mu beta / (lambda Phi)`, so a small gamma cancels two
        // digits off the leading 1 and multiplies beta's last-bit error by
        // around a hundred. That alone pushed gamma 1.5e-14 off tkf-core's
        // own value, which is the implementation the vectors were checked
        // against.
        out.v = self.v / o.v;
        // The first derivatives likewise, by `(a' - (a/b) b') / b` rather than
        // through the reciprocal. One division is better conditioned than the
        // reciprocal's two multiplications when `b` is far from a power of
        // two, and the exposure numerator downstream cancels five digits, so
        // the difference is visible in `E[S]`. The second derivatives keep the
        // reciprocal form: they are read only at the equal-rate point, where
        // the numerator does not cancel at all.
        out.dl = (self.dl - out.v * o.dl) / o.v;
        out.dm = (self.dm - out.v * o.dm) / o.v;
        out
    }
}

impl Add<f64> for Jet {
    type Output = Jet;
    #[inline]
    fn add(self, c: f64) -> Jet {
        Jet {
            v: self.v + c,
            ..self
        }
    }
}

impl Sub<f64> for Jet {
    type Output = Jet;
    #[inline]
    fn sub(self, c: f64) -> Jet {
        Jet {
            v: self.v - c,
            ..self
        }
    }
}

impl Mul<f64> for Jet {
    type Output = Jet;
    #[inline]
    fn mul(self, c: f64) -> Jet {
        Jet {
            v: self.v * c,
            dl: self.dl * c,
            dm: self.dm * c,
            dll: self.dll * c,
            dlm: self.dlm * c,
            dmm: self.dmm * c,
        }
    }
}

impl Div<f64> for Jet {
    type Output = Jet;
    /// Division by a constant, kept distinct from multiplying by its
    /// reciprocal. `x / 6.0` and `x * (1.0 / 6.0)` differ by an ulp, because
    /// one sixth is not a binary fraction, and the Taylor branch of
    /// `expm1_ratio` is reached exactly where that ulp is amplified: the
    /// exposure numerator there cancels five digits, so an ulp in `r` lands
    /// in the tenth digit of `E[S]`. Measured against 60-digit arithmetic,
    /// writing the polynomial with `*` in place of `/` costs a factor of six
    /// in accuracy across the near-equal cases.
    #[inline]
    fn div(self, c: f64) -> Jet {
        Jet {
            v: self.v / c,
            dl: self.dl / c,
            dm: self.dm / c,
            dll: self.dll / c,
            dlm: self.dlm / c,
            dmm: self.dmm / c,
        }
    }
}

impl Add<Jet> for f64 {
    type Output = Jet;
    #[inline]
    fn add(self, j: Jet) -> Jet {
        j + self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Central differences on a plain f64 function, for checking a Jet against
    /// something that knows nothing about Jets.
    fn fd1(f: impl Fn(f64, f64) -> f64, l: f64, m: f64, h: f64, wrt_l: bool) -> f64 {
        if wrt_l {
            (f(l + h, m) - f(l - h, m)) / (2.0 * h)
        } else {
            (f(l, m + h) - f(l, m - h)) / (2.0 * h)
        }
    }

    #[test]
    fn a_constant_has_no_derivatives() {
        let c = Jet::constant(3.5);
        assert_eq!(c.dl, 0.0);
        assert_eq!(c.dm, 0.0);
        assert_eq!(c.dll, 0.0);
        assert_eq!(c.dlm, 0.0);
    }

    #[test]
    fn the_product_rule_holds_against_finite_differences() {
        // f = lambda^2 * mu^3, whose partials are known in closed form.
        let (l, m) = (1.3_f64, 0.7_f64);
        let lj = Jet::var_lambda(l);
        let mj = Jet::var_mu(m);
        let f = lj * lj * mj * mj * mj;
        assert!((f.v - l * l * m * m * m).abs() < 1e-14);
        assert!((f.dl - 2.0 * l * m * m * m).abs() < 1e-13);
        assert!((f.dm - 3.0 * l * l * m * m).abs() < 1e-13);
        assert!((f.dll - 2.0 * m * m * m).abs() < 1e-13);
        assert!((f.dlm - 6.0 * l * m * m).abs() < 1e-13);
        assert!((f.dmm - 6.0 * l * l * m).abs() < 1e-13);
    }

    #[test]
    fn the_quotient_rule_holds_against_finite_differences() {
        let (l, m) = (0.9_f64, 1.7_f64);
        let g = |l: f64, m: f64| (l * l + m) / (m * m + 1.0 + l);
        let f = (Jet::var_lambda(l) * Jet::var_lambda(l) + Jet::var_mu(m))
            / (Jet::var_mu(m) * Jet::var_mu(m) + 1.0 + Jet::var_lambda(l));
        assert!((f.v - g(l, m)).abs() < 1e-14);
        assert!((f.dl - fd1(g, l, m, 1e-6, true)).abs() < 1e-8);
        assert!((f.dm - fd1(g, l, m, 1e-6, false)).abs() < 1e-8);
        // Second order by differencing the first-order Jet partial.
        let dl_at = |l: f64, m: f64| {
            let f = (Jet::var_lambda(l) * Jet::var_lambda(l) + Jet::var_mu(m))
                / (Jet::var_mu(m) * Jet::var_mu(m) + 1.0 + Jet::var_lambda(l));
            f.dl
        };
        assert!((f.dll - fd1(dl_at, l, m, 1e-5, true)).abs() < 1e-7);
        assert!((f.dlm - fd1(dl_at, l, m, 1e-5, false)).abs() < 1e-7);
    }

    #[test]
    fn exp_and_ln_invert_each_other_in_every_partial() {
        let (l, m) = (0.4_f64, 1.1_f64);
        let x = Jet::var_lambda(l) * Jet::var_mu(m) + 0.3;
        let round = x.exp().ln();
        assert!((round.v - x.v).abs() < 1e-14);
        assert!((round.dl - x.dl).abs() < 1e-13);
        assert!((round.dm - x.dm).abs() < 1e-13);
        assert!((round.dll - x.dll).abs() < 1e-12);
        assert!((round.dlm - x.dlm).abs() < 1e-12);
    }

    #[test]
    fn exp_m1_keeps_the_value_accurate_and_the_slope_right() {
        // At 1e-12, `exp(x) - 1` loses most of its digits and `exp_m1` does not.
        let x = Jet::var_lambda(1e-12);
        let e = x.exp_m1();
        assert!((e.v - 1e-12).abs() < 1e-24, "value was {}", e.v);
        // d/dx exp_m1(x) = exp(x) = 1 to within 1e-12.
        assert!((e.dl - 1.0).abs() < 1e-11);
        assert!((e.dll - 1.0).abs() < 1e-11);
    }

    #[test]
    fn the_cap_freezes_the_value_and_its_slope_together() {
        let under = Jet::var_lambda(100.0).min_const(300.0);
        assert_eq!(under.v, 100.0);
        assert_eq!(under.dl, 1.0);
        let over = Jet::var_lambda(900.0).min_const(300.0);
        assert_eq!(over.v, 300.0);
        assert_eq!(over.dl, 0.0, "a capped value must not carry a slope");
    }

    #[test]
    fn a_clamped_log_contributes_no_derivative() {
        let tiny = Jet::var_lambda(1e-40);
        let l = tiny.ln_clamped(1e-30);
        assert_eq!(l.v, 1e-30_f64.ln());
        assert_eq!(l.dl, 0.0, "the clamp won, so the gradient stops here");
        // Above the floor it is an ordinary log.
        let ok = Jet::var_lambda(0.5).ln_clamped(1e-30);
        assert!((ok.v - 0.5_f64.ln()).abs() < 1e-15);
        assert!((ok.dl - 2.0).abs() < 1e-14);
    }
}
