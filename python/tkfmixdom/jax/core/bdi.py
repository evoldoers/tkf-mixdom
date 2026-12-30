"""Indel model: TKF91/TKF92 BDI parameters and score derivatives.

Mirrors subst.py for the indel component of Rate EM.

β, γ and the score derivatives are continuous through λ=μ by construction
and take no branch there; see `tkf_beta` and `_score_derivatives_general`.
E[S] still resolves its 0/0 at λ=μ by an L'Hôpital limit, switched in by
ES_LHOPITAL_THRESHOLD (see lhopital-limits.tex for that derivation).
"""

import jax
import jax.numpy as jnp
import numpy as np

# Nothing switches on this any more. β and γ stopped using it first: they
# took the limit formula throughout |1 - κ| < threshold, which returned the
# limit rather than the value at the κ given and was wrong by 6.6e-7 at
# κ = 0.99998. `score_derivatives` followed on 2026-12-29, its β terms
# rewritten so the 1/ε poles cancel symbolically; inside this window it had
# kept an O(|1-κ|) relative error of up to 1e-4 against the exact derivative.
# The constant stays because `params.py` and four test modules import it, and
# because the tests use it to place cases either side of the old boundary.
EQUAL_RATE_THRESHOLD = 1e-4

# Threshold for switching E[S] computation from direct division
# (numer/(λ-μ)) to the analytic L'Hôpital limit (eq:ES-limit).
#
# At λ=μ exactly, direct division is 0/0; the L'Hôpital limit is the
# unique finite analytic value. For λ ≠ μ but close, direct division
# is numerically well-defined in float64 down to |1-κ| ~ 1e-10 — the
# L'Hôpital limit becomes an APPROXIMATION with O(ε) bias relative to
# the true finite-ε value (NOT O(ε²); the limit is the first term of
# the Taylor series, all higher-order terms are dropped). The previous
# 0.05 threshold was sized for float32 catastrophic cancellation; in
# current usage (float64 arithmetic throughout) it silently activated
# the limit-as-approximation path for κ ∈ [0.95, 1.05] — exactly the
# regime real Pfam fits hit (κ ≈ 0.93). That is also the source of the
# downstream conservation-law warnings (audit ledger #9).
#
# Where E[S] stops dividing by eps and takes its limit instead. The two routes
# fail in opposite directions, so the setting is a minimax: the exposure
# quotient loses digits as eps shrinks, and the limit carries an O(|1-kappa|)
# error that shrinks with it. Measured against 120-digit arithmetic over five
# flow-conserving paths, six (mu, t) spanning five decades each, and ten
# |1-kappa| from 1e-3 to 1e-12, the worst relative error over the whole grid is
#
#     1e-10   1.67e-03      1e-8   2.75e-05      1e-6   3.32e-07
#      1e-9   1.38e-04      1e-7   3.37e-06      1e-5   3.76e-07
#
# so 1e-6 is the optimum and the 1e-10 this replaced was the worst of the six,
# by about 5000x. The worst case is an I/D alternating path at mu=1, t=0.01;
# a grid of one path misses it and makes 1e-7 look best, so widen the grid
# before re-tuning this. An earlier comment here claimed "float64 div
# cancellation error is < 1e-5" at 1e-10, which is off by two orders, and cited
# tkf/lhopital-and-conservation.md, a path that does not exist in this
# repository. The derivation is sec:second-derivatives in tex/lhopital-limits.tex.
ES_LHOPITAL_THRESHOLD = 1e-6


# --- BDI parameters (α, β, γ, κ) ---

def tkf_alpha(del_rate, t):
    """Survival probability: α = exp(-μt)."""
    return jnp.exp(-del_rate * t)


def tkf_beta(ins_rate, del_rate, t):
    """Offspring parameter β.

    The textbook form is β = λ(η-α)/(μη-λα) with η=exp(-λt), α=exp(-μt),
    which is 0/0 at λ=μ. It is evaluated here in the algebraically
    identical form

        β = λ t r / (μ t r + 1),    r = expm1(εt)/(εt),    ε = μ - λ

    which is a reparameterization, not an approximation. Writing
    α = exp(-μt) and η = α·exp(εt),

        η - α   = α·(exp(εt) - 1)        = α·εt·r
        μη - λα = α·(μ·exp(εt) - λ)
                = α·(μ(1 + εt·r) - λ)    = α·ε·(1 + μt·r)

    so the quotient is λtr/(1 + μtr) identically, for every ε ≠ 0. At ε=0
    the expression is still defined, because r is continuous there with
    r=1, and gives β = λt/(μt+1) = s/(1+s), which is the L'Hôpital limit.
    One expression therefore covers both regimes exactly.

    This replaced a threshold switch to the λ=μ limit formula whenever
    |1-κ| < EQUAL_RATE_THRESHOLD. Inside that window the switch returned
    the limit rather than the value at the κ it was given, which at
    κ = 0.99998 is wrong by 6.6e-7 (checked against 50-digit arithmetic).
    The form above has no window and is accurate to 7e-18 at that point.

    The denominator μtr + 1 needs no guard: r > 0 for every real
    argument, so for non-negative rates and times it is at least 1. The
    old general branch divided by μη - λα, which vanishes as ε → 0 and so
    did need one, and which underflowed below that guard whenever
    min(λt, μt) was greater than about 69, returning 0 in place of an
    O(1) answer. On a log-grid over λ, μ ∈ [1e-6, 1e6] and t ∈ [1e-4,
    1e6] that happened in 2,943 of 13,520 cells, silently.

    εt is capped at 300. Above εt = 709.78 exp overflows, and the
    product tr overflows below that for large t, either of which sends
    numerator and denominator both to inf and β to NaN; without the cap β
    is NaN in 3,438 cells of that grid, and capping at 700 still leaves
    192. The cap costs nothing, because β reaches λ/μ to machine
    precision at about εt = 40: at εt = 300 the omitted term is of order
    exp(-300), or 1e-130. The derivative is flat there for the same
    reason. 300 also leaves tr below the overflow threshold for every t
    up to about 1e180.

    One difference from the old formula, for inputs the model does not
    admit: at κ > 1, which TKF forbids since the sequence-length process
    is then not stationary, β can come out as 1 + 1 ulp where the old
    code returned exactly 1 (860 cells of that grid, all with λ > μ).
    `1 - β` is then -2e-16 rather than 0. It is not clamped here, because
    κ > 1 is a caller error and silently rounding it away would hide it.
    """
    eps = del_rate - ins_rate
    r = _expm1_ratio(jnp.minimum(eps * t, 300.0))
    return ins_rate * t * r / (del_rate * t * r + 1.0)


_GAMMA_SERIES_TERMS = 35


def _G_diff(m, u, d):
    """G(m) - G(u) with G(x) = (e^x - 1 - x)/x, by whichever exact form here
    does not cancel.

    The loss is governed by the ratio u/m, which is 1 - κ, and not by the
    magnitudes: the difference of a smooth function at two points loses digits
    exactly as those points converge. So the branch keys on that ratio first.

    * u < 0, or u/m ≤ 1/2: the plain difference. For u < 0, G(m) > 0 > G(u),
      so it is a sum of magnitudes; for u ≤ m/2 the two values differ by at
      least a factor and nothing cancels.
    * u/m > 1/2 with u < 2: the divided-difference series

          G(m) - G(u) = (m-u) Σ_{k≥1} (Σ_{j<k} m^j u^{k-1-j}) / (k+1)!

      which is exact, and for m, u ≥ 0 every term is positive, so it cannot
      cancel at any magnitude. Here m < 2u < 4 bounds the term count: the
      term at k is at most k·4^{k-1}/(k+1)!, below 1e-19 by k = 35.
    * u/m > 1/2 with u ≥ 2: factor e^u out of the exact rearrangement
      G(m) - G(u) = [u e^m - m e^u + (m-u)]/(mu). Writing d = m - u, which is
      λt while β's εt cap is inactive, and using e^m = e^u e^d,

          G(m) - G(u) = d [e^u (u·expm1(d)/d - 1) + 1] / (mu)

      whose bracket is dominated by e^u·u for u ≥ 2 and so does not cancel.

    Every branch is computed and selected, there being no data-dependent
    control flow under `jit`; the unused large-u branch is held at u = 2 so
    its `exp` cannot overflow into a selected NaN.
    """
    m_safe = jnp.where(m > 0.0, m, 1.0)
    close = (u >= 0.0) & (u / m_safe > 0.5)

    total = jnp.zeros_like(m * u * d)
    h = jnp.ones_like(total)          # h_1 = 1
    u_pow = jnp.ones_like(total)      # u^0
    fact = 2.0                        # (k+1)! at k = 1
    for k in range(1, _GAMMA_SERIES_TERMS + 1):
        total = total + h / fact
        u_pow = u_pow * u
        h = m * h + u_pow             # h_{k+1} = m h_k + u^k
        fact = fact * (k + 2)
    series = d * total

    u_big = jnp.where(close & (u >= 2.0), u, 2.0)
    large = (d * (jnp.exp(u_big) * (u_big * _expm1_ratio(d) - 1.0) + 1.0)
             / (m_safe * u_big))

    direct = m * _expm1_ratio2(m) - u * _expm1_ratio2(u)

    return jnp.where(close, jnp.where(u >= 2.0, large, series), direct)


def tkf_gamma(ins_rate, del_rate, t):
    """Orphan parameter γ = 1 - μβ/(λ(1-α)).

    Written over the common denominator (1 + μtr)Φ, which has no vanishing
    factor, γ = N/D with

        D = (1 + μtr)Φ        N = Φ - μtr·α = α·μt·[G(μt) - G((μ-λ)t)]

    the second equality following from e^m - 1 - mr = m[G(m) - G(u)] with
    G(x) = (e^x - 1 - x)/x. Both forms of N are exact and each cancels where
    the other does not, so the branch is on ρ = μtrα/Φ, which is precisely
    what measures the loss in the subtraction: ρ → 1 is total cancellation,
    ρ → 0 none.

    The direct form Φ - μtrα is what a transcription writes, and it cancels
    as μt → 0, where the true γ is about μt/2.

    Measured against 200-digit arithmetic over 1721 points in μ, t and κ, all
    of them with γ > 1e-30 so that `ratio_gam`'s clamp cannot make two zeros
    look alike: this form holds to 4.92e-15 and the quotient reaches 3.93e+08,
    the one better on 1634 points, worse on 80 and tied on 7. Its worst case is
    at μ=3.16e-3, t=31.6, κ=0.5, where μt is 0.0999 and `_expm1_ratio2` is at
    its series/quotient seam; that is where the residual lives, not at any
    underflow boundary. The same figures are quoted in `tkf_gamma` in
    rust/tkf-core/src/lib.rs, from this measurement, since the two evaluate the
    same algorithm. Do not quote a number taken over a grid that includes
    γ below 1e-30: the comparison is meaningless there, and it was the source
    of two earlier figures in this docstring that did not reproduce.

    No L'Hôpital branch is needed. With β exact at λ=μ (see `tkf_beta`),
    substituting β = s/(1+s) and μ = λ gives 1 - 1/((1+s)·φ) with
    φ = (1-e^{-s})/s, which is the limit formula the old threshold switched
    to. At u = 0 it is the plain difference that is selected, `close` being
    false there, and it returns G(m) exactly; the series formula agrees at
    u = 0 but is not the path taken, so do not instrument it expecting to see
    the equal-rate case go through.

    The guard stays: as t → 0 both β and 1 - α vanish, the quotient is 0/0,
    and γ → 0. Returning 1 there instead is a sign inversion that the
    `zero-time` conformance case exists to catch.
    """
    m = del_rate * t
    # εt is capped at 300 exactly as in `tkf_beta`, and for the same reason:
    # above 709.78 the exponential overflows and γ goes to NaN. The two must
    # cap identically, since γ is defined through β and a mismatch would break
    # the relation between them. 300 is far past the point where β is λ/μ to
    # machine precision, so no value changes.
    u = jnp.minimum((del_rate - ins_rate) * t, 300.0)
    Phi = -jnp.expm1(-m)
    alpha = jnp.exp(-m)
    r = _expm1_ratio(u)
    mr = m * r

    Phi_safe = jnp.where(jnp.abs(Phi) < 1e-30, 1.0, Phi)
    mra = mr * alpha
    # `_G_diff` is handed λt directly, not m - u. The two agree analytically,
    # but at κ = 1e-12 the subtraction m - u cancels twelve digits and costs
    # the whole gain: 1.6e-4 relative against 1.1e-16 from λt. Where the εt
    # cap above is active the two also differ, and there m - u is the faithful
    # one, but that window is entirely below γ = 1e-30, which is the floor
    # `ratio_gam` clamps at and so the point past which no caller can tell one
    # zero from another.
    # `_G_diff`'s arguments are held in range wherever its answer is discarded.
    # `jnp.where` evaluates both sides, and while the unselected value is thrown
    # away, an `inf` in it still reaches the backward pass as a NaN: `_G_diff`
    # computes `exp(u)` and `_expm1_ratio2(m)`, which overflow past 709.78, and a
    # 35-term power of m, which overflows past m ≈ 1.1e9. Unclamped, γ's value
    # stayed in [0, 1] everywhere while 550 of the 1001 cells with κ ≤ 1 on the
    # grid in `tkf_beta`'s docstring returned a non-finite gradient, against none
    # before this form; at λ=0.99998, μ=1, t=800 the value is right to 8e-17 and
    # all three partials are NaN. `train/tkf92_adam_fb.py` differentiates this
    # path, so that is a silent NaN in a training step.
    #
    # Clamping cannot change a selected value: the G-difference form is reached
    # only where μtrα exceeds Φ/2, which over a grid of 37,026 points spanning
    # sixteen decades in each of λ, μ and t never happens past μt = 100 or
    # λt = 1, and `_G_diff` is finite throughout that region. Measured: no value
    # moves anywhere on the grid, and the non-finite gradients go to none.
    use_g = mra > 0.5 * Phi_safe
    m_g = jnp.where(use_g, m, 1.0)
    u_g = jnp.where(use_g, u, 0.5)
    d_g = jnp.where(use_g, ins_rate * t, 0.5)
    numerator = jnp.where(use_g,
                          alpha * m * _G_diff(m_g, u_g, d_g),
                          Phi_safe - mra)
    return jnp.where(jnp.abs(Phi) < 1e-30, 0.0,
                     numerator / ((1.0 + mr) * Phi_safe))


def tkf_kappa(ins_rate, del_rate):
    """Stationary geometric parameter: κ = λ/μ."""
    return ins_rate / del_rate


# --- Smooth (differentiable) formulations for autodiff through λ=μ ---

def _expm1_ratio(x):
    """Compute expm1(x)/x = (e^x - 1)/x, stable at x=0.

    Uses Taylor expansion 1 + x/2 + x²/6 + x³/24 when |x| is small.
    """
    return jnp.where(
        jnp.abs(x) < 1e-5,
        1.0 + x / 2.0 + x * x / 6.0 + x * x * x / 24.0,
        jnp.expm1(x) / jnp.where(jnp.abs(x) < 1e-30, 1.0, x))


# 1/(k+2)! for k = 0..11, the series coefficients of `_expm1_ratio2`.
# Twelve terms hold it to 1e-23 relative at |x| = 0.1, the crossover.
_RATIO2_COEFFS = tuple(1.0 / float(_d) for _d in (
    2, 6, 24, 120, 720, 5040, 40320, 362880,
    3628800, 39916800, 479001600, 6227020800))


# -B_{2n}/(2n)! for n = 1..18, the Bernoulli coefficients of
# T(x) = 1/x - 1/(e^x - 1) = 1/2 + sum_n c_n x^(2n-1).
#
# T is what both halves of d log(1-gamma)/d mu reduce to, and the series is
# what makes that entry cancellation-free: every term is a single sign and
# nothing is subtracted. The ratio |c_{n+1}/c_n| tends to (1/2pi)^2 = 0.0253,
# so eighteen terms are far past what f64 can hold on |x| <= 1; twelve would
# do, and the extra six cost two multiplies each.
_T_SERIES_COEFFS = (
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
)


def _bernoulli_T(x):
    """T(x) = 1/x - 1/(e^x - 1), by series. For |x| <= 2 only.

    The direct form subtracts two poles, each about 1/x, to reach 1/2, so it
    keeps nothing as x falls: at x = 1e-12 it returns 0. The series has no
    subtraction at all.
    """
    acc = _T_SERIES_COEFFS[-1]
    x2 = x * x
    for c in reversed(_T_SERIES_COEFFS[:-1]):
        acc = acc * x2 + c
    return 0.5 + x * acc


def _bernoulli_T_divided_difference(u, m):
    """(T(m) - T(u))/(m - u), by series. For |u| <= 2 and |m| <= 2 only.

    u may be negative, which is kappa > 1: the terms then alternate in sign
    and some cancellation returns, but the series still holds to 1e-16 out to
    |u| = 2 against 200-digit arithmetic, degrading to 3e-14 at |u| = 3.

    Taking it as written would subtract two values that agree to about
    |m-u|/12, and m - u is lambda*t, which goes to zero on its own. The series
    avoids the subtraction entirely: term by term,

        (m^(2n-1) - u^(2n-1))/(m - u) = sum_{j=0}^{2n-2} m^j u^(2n-2-j),

    the complete homogeneous polynomial, whose terms are all one sign for
    u, m >= 0. Those are accumulated by h_k = m*h_{k-1} + u^k from h_0 = 1,
    which costs 34 multiply-adds rather than the 324 the explicit double sum
    would, and agrees with it to 1.7e-16.

    At u = m = 0 it returns c_1 = -1/12, which is the right limit.
    """
    acc = _T_SERIES_COEFFS[0]
    h = jnp.ones_like(u)
    upow = jnp.ones_like(u)
    for c in _T_SERIES_COEFFS[1:]:
        for _ in range(2):
            upow = upow * u
            h = m * h + upow
        acc = acc + c * h
    return acc


def _expm1_ratio2(x):
    """Compute (e^x - 1 - x)/x² = Σ_{k≥0} x^k/(k+2)!, stable at x=0.

    The second-order analogue of `_expm1_ratio`, and the quantity that lets
    the score derivatives drop their equal-rate branch. It tends to 1/2.

    The quotient cancels for small x: the numerator is about x²/2 formed from
    an expm1 of about x, so it loses two digits for every digit x falls below
    1. The series is used out to |x| < 0.1, where twelve terms hold it to
    1e-23.

    The crossover is the worst case, on its quotient side: **2.34e-15 at
    x = 0.1** exactly, and 9.1e-16 at x = -0.1, against 2.7e-17 just inside the
    series at x = 0.099999. The β score derivatives built on this hold to
    2.52e-15 (∂/∂λ) and 3.06e-15 (∂/∂μ) relative against 120-digit
    arithmetic over twelve decades each of μ and t and sixteen of |1-κ|, the
    worst case at μ=1e-5, t=1e6, |1-κ|=0.01. They reproduce the published limit
    exactly at λ=μ.

    These read 4.5e-16 and 1.8e-15 until 2026-12-29, both measured on a grid
    that did not include the seam point itself. Include x = ±0.1 exactly in
    any grid that re-measures this.
    """
    # The series argument is held inside the series' own region. `jnp.where`
    # evaluates both sides, and this degree-11 Horner polynomial overflows
    # past |x| ~ 1e28, so for |x| larger the discarded side returned a finite
    # value with a NaN gradient. Reached at (mu-lambda)*t past 6.38e31, where
    # |x|^10 crosses 1.8e308: `u` is capped above at 300 by its callers but not
    # below, so kappa > 1 runs there. Clamping changes no selected value, the
    # series never being chosen outside |x| < 0.1.
    x_series = jnp.clip(x, -0.5, 0.5)
    series = _RATIO2_COEFFS[-1]
    for c in reversed(_RATIO2_COEFFS[:-1]):
        series = series * x_series + c
    safe = jnp.where(jnp.abs(x) < 1e-30, 1.0, x)
    return jnp.where(jnp.abs(x) < 0.1, series, (jnp.expm1(x) - x) / (safe * safe))


# `tkf_beta` and `tkf_gamma` are now these formulations. They were
# separate while the public pair still switched to a limit formula inside
# an equal-rate window and so was not differentiable through λ=μ; the
# gradient path used the smooth pair and the value path the switched one,
# which is how the two came to disagree by 6.6e-7 inside the window.
# Keeping the private names as aliases, since callers reach for them by
# name and the distinction they encoded no longer exists.
_tkf_beta_smooth = tkf_beta
_tkf_gamma_smooth = tkf_gamma


def _logP_wfst_smooth(lam, mu, t, n_alpha, n_1malpha, n_beta, n_1mbeta,
                       n_gamma, n_1mgamma):
    """WFST log-likelihood using smooth (differentiable) β, γ formulas.

    logP = Σ_g n_g · log(ξ_g) over the 6 WFST groups.
    Differentiable at lam=mu for use with jax.grad.
    """
    alpha = jnp.exp(-mu * t)
    beta = _tkf_beta_smooth(lam, mu, t)
    gamma = _tkf_gamma_smooth(lam, mu, t)

    # Clamp for safe log
    eps_log = 1e-30
    log_alpha = jnp.log(jnp.maximum(alpha, eps_log))
    log_1malpha = jnp.log(jnp.maximum(1.0 - alpha, eps_log))
    log_beta = jnp.log(jnp.maximum(beta, eps_log))
    log_1mbeta = jnp.log(jnp.maximum(1.0 - beta, eps_log))
    log_gamma = jnp.log(jnp.maximum(gamma, eps_log))
    log_1mgamma = jnp.log(jnp.maximum(1.0 - gamma, eps_log))

    return (n_alpha * log_alpha + n_1malpha * log_1malpha +
            n_beta * log_beta + n_1mbeta * log_1mbeta +
            n_gamma * log_gamma + n_1mgamma * log_1mgamma)


# Coefficients of C(s) = 12·B(s)/s⁴, the bracket `_score_second_derivatives`
# needs for log γ. B(s) = (1/2 - s/6) - e^{-s}(1/2 + s/3 + s²/12) is the exact
# numerator of ∂²log N/∂λ∂μ at λ=μ, and it vanishes to fourth order: writing
# the exponential as its series, the s^k coefficient of e^{-s}(6+4s+s²) is
# (-1)^k(k-2)(k-3)/k!, which kills k=2 and k=3 against 6-2s and leaves
#
#     12·B(s) = -Σ_{k≥4} (-1)^k (k-2)(k-3) s^k / k!
#
# so C(s) = Σ_{j≥0} (-1)^{j+1}(j+1)(j+2) s^j/(j+4)!, starting -1/12 + s/20.
_GAMMA_BRACKET_COEFFS = tuple(
    ((-1.0) ** (_j + 1)) * (_j + 1) * (_j + 2) / float(_f)
    for _j, _f in enumerate((
        24, 120, 720, 5040, 40320, 362880, 3628800, 39916800,
        479001600, 6227020800, 87178291200, 1307674368000,
        20922789888000, 355687428096000, 6402373705728000,
        121645100408832000, 2432902008176640000, 51090942171709440000,
        1124000727777607680000, 25852016738884976640000,
        620448401733239439360000, 15511210043330985984000000,
        403291461126605635584000000, 10888869450418352160768000000,
    )))

_GAMMA_BRACKET_SEAM = 2.0


def _gamma_d2_bracket(s):
    """B(s) = (1/2 - s/6) - e^{-s}(1/2 + s/3 + s²/12), without its cancellation.

    Formed directly this vanishes to O(s⁴) out of O(1) terms, so f64 keeps
    nothing at the small end: at s=1e-4 and s=1e-8 the direct form returns
    **exactly 0.0**, a relative error of 1. The series is used there instead.

    Figures below are worst-over-a-sweep, not single points, because every
    earlier version of this paragraph quoted a point and was wrong about the
    interval. Over (0, 2] the series holds to **7.9e-16**, worst at s=1.93
    (2.7e-16 at s=2 itself, which is what the old text quoted for the whole
    interval). Over [2, 8] the direct form holds to **1.2e-15**, worst at
    s=2.15 (7.9e-17 at s=2 itself).

    The seam is at s = 2 and not at 1 because the direct side is much worse
    lower down: 2.9e-15 at s=1 exactly and 3.4e-14 worst over [0.9, 1.1]. So
    the seam choice costs about 1.2e-15 where s=1 would cost 3.4e-14.

    **Twenty terms do not reach this and twenty-four do**: at s=2 the series
    carries 2.66e-14 truncated at twenty against 2.70e-16 at twenty-four. The
    table ran to twenty for about an hour on 2026-12-29, when a Rust test
    pinning the helper against exact arithmetic caught it in both
    implementations at once; s=2 is an ordinary point, mu=2 at t=1, so this
    was a live inaccuracy and not a boundary nicety.

    **The series branch overflows and so is held in range.** Its last term is
    s^23·C_23, which passes f64's ceiling at about s=1e14; `jnp.where`
    evaluates both sides, and an `inf` the forward pass discards still reaches
    the backward pass as a NaN. That is the same defect `tkf_gamma`'s
    `_G_diff` carried, measured there at 550 non-finite gradients in 1001
    cells, so the argument is clamped rather than the output.

    The direct branch needs a clamp of its own, on the exponential group
    alone. Regrouping `α(s²/12)` as `(αs)(s/12)` keeps the VALUE finite, since
    α underflows to zero at s≈745 while s² survives to s≈1.3e154, but it does
    not keep the GRADIENT finite: reverse mode sends the cotangent s/12 back
    through the product, forming s·(s/12) past f64's ceiling, and `inf` times
    the zero `d(e^{-s})/ds` is a NaN. Measured: finite to s=1e154 and NaN from
    s=1e155. So the exponential's argument is capped at 800, where α is
    already exactly zero, which changes neither the value nor the derivative:
    past that cap the whole group is zero and its true derivative is zero to
    machine precision, while `1/2 - s/6`, which carries the answer, keeps the
    uncapped s.
    """
    use_series = s <= _GAMMA_BRACKET_SEAM
    s_series = jnp.where(use_series, s, 1.0)

    series = _GAMMA_BRACKET_COEFFS[-1]
    for c in reversed(_GAMMA_BRACKET_COEFFS[:-1]):
        series = series * s_series + c
    s2 = s_series * s_series
    from_series = s2 * s2 * series / 12.0

    s_exp = jnp.minimum(s, 800.0)
    alpha = jnp.exp(-s_exp)
    alpha_s = alpha * s_exp
    direct = (0.5 - s / 6.0) - (0.5 * alpha + alpha_s / 3.0
                                + alpha_s * (s_exp / 12.0))

    return jnp.where(use_series, from_series, direct)


def _score_second_derivatives(del_rate, t):
    """∂²log ξ/∂λ² and ∂²log ξ/∂λ∂μ at λ=μ, for the six WFST groups.

    `eq:ES-limit` needs exactly these two and no derivative purely in μ, so
    only two are returned per group. The derivation is
    `tex/lhopital-limits.tex`, `sec:second-derivatives`.

    Writing s = μt, the regular part of the β pair shared with log(1-γ) has

        K_λλ = -t²(2s-1)/(12(1+s)²)      K_λμ = t²(2s+5)/(12(1+s)²)

    from N = h-r = -1/2, N' = h'-r' = -1/3, D = r(1+sr) = 1+s and
    D' = (1+2s)/2 at u = 0, giving N'D - ND' = (2s-1)/12. The second of the
    two carries an extra -N r² = 1/2 in the bracket, because D depends on μ
    explicitly as well as through u. log β adds -1/λ² to K_λλ; log α and
    log(1-α) do not depend on λ at all, so all four of theirs vanish. The two
    complementary groups follow by the chain rule with no further limits.

    Each expression was checked against the textbook β and γ differentiated
    numerically at λ = μ(1-d) in 120-digit arithmetic, where the discrepancy
    falls linearly in d: a correct limit rather than a correct value at one
    point.

    Returns dict mapping parameter name to (∂²/∂λ², ∂²/∂λ∂μ).
    """
    mu = del_rate
    s = mu * t
    one_plus_s = 1.0 + s
    denom = 12.0 * one_plus_s * one_plus_s

    K_ll = -(t * t) * (2.0 * s - 1.0) / denom
    K_lm = (t * t) * (2.0 * s + 5.0) / denom

    d2_beta = (-1.0 / (mu * mu) + K_ll, K_lm)
    d2_1mgamma = (K_ll, K_lm)

    # The values at λ=μ. β = s/(1+s) is the r=1 case of λtr/(1+μtr); γ follows
    # from γ = 1 - μβ/(λΦ) at λ=μ. Φ is `-expm1` for the reason given in
    # `_score_derivatives_general`. The Φ→0 branch is `tkf_gamma`'s, and it is
    # here rather than inlined away because γ=1 at t=0 instead of 0 is a sign
    # inversion that already cost the Rust port a bug, pinned since by the
    # `zero-time` case in `bdi_primitives`.
    Phi = -jnp.expm1(-s)
    Phi_degenerate = jnp.abs(Phi) < 1e-30
    # γ = ((1+s)Φ - s)/((1+s)Φ) = N/D, and the numerator N cancels completely
    # in f64 for small s: at s=1e-18 the quotient form gives exactly 0 where
    # the true γ is s/2 = 5e-19. Writing R2 = (s-Φ)/s², which `_expm1_ratio2`
    # evaluates by series, the numerator is s(Φ - sR2) identically, since
    # sΦ - s²R2 = sΦ - (s - Φ) = (1+s)Φ - s. That subtraction is Φ against
    # Φ/2, so it costs one bit instead of every digit. Only N is wanted here,
    # γ itself having gone with the complement route for log γ below.
    # N = (1+s)Phi - s = Phi - s*alpha, by two forms that cancel in opposite
    # places. s(Phi - sR2), with R2 = (s-Phi)/s^2 from `_expm1_ratio2`, is the
    # identity s*Phi - s^2*R2 = s*Phi - (s - Phi) = (1+s)Phi - s, whose
    # subtraction is Phi against Phi/2 and so costs one bit instead of every
    # digit as s -> 0: the plain quotient returns exactly 0 at s=1e-18 where
    # the true N is s^2/2. But it cancels at the OTHER end, forming
    # Phi - (1 - Phi/s) and losing log10(s) digits: 1.0e-14 at s=100, 8.9e-5 at
    # 1e12, and **exactly 0 from s = 7.19e15**, which made N^2 zero and both
    # log gamma entries NaN. Phi - s*alpha has the mirror behaviour, exact from
    # s ~ 100 upward and cancelling only for small s, so the two are taken on
    # either side of s = 1, where both sit at 9.4e-17 and agree.
    #
    # The small-s branch is held in range as well: `_expm1_ratio2(-s)` forms
    # s^2 in its quotient arm, which overflows past s ~ 1.3e154, and `jnp.where`
    # evaluates both sides.
    s_small = jnp.minimum(s, 1.0)
    ratio2 = _expm1_ratio2(-s_small)
    gam_num = jnp.where(s <= 1.0,
                        s_small * (Phi - s_small * ratio2),
                        Phi - s * jnp.exp(-jnp.minimum(s, 800.0)))

    # log(1-β) is EXACT and needs no chain rule. Writing u = (μ-λ)t, the
    # identity ur = expm1(u) gives 1-β = e^u/(1+μtr), so
    # log(1-β) = u + log Φ - log D. u is linear in λ and Φ does not depend on λ
    # at all, so both second derivatives are exactly MINUS those of log D,
    # which the γ block below already forms. Verified symbolically, residual 0.
    #
    # This took the complement rule until 2026-12-29 and lost digits the same
    # way log γ did, though far less consequentially: the λ² entry was off by
    # 4.2e-10 relative at s=1e-3, 2.0e-04 at 1e-6 and 1.0 at 1e-8. The entry's
    # absolute size is O(t²s) and vanishes with s, so the large relative error
    # carried no weight downstream: substituting the closed form moved E[S] by
    # at most 2.8e-16 relative over four flow-conserving count matrices at five
    # (μ, t). It is replaced because it is exact and free, not because the old
    # numbers were doing harm.
    #
    # The degenerate reasoning that lived in the removed `_complement` helper
    # is kept with the γ block, where a guard is still needed.

    # log γ does NOT take the complement route, though it is the complement of
    # log(1-γ) and the rule applies. The rule carries a factor (1-γ)/γ, which
    # is 2/s as s→0, against a bracket that has to cancel to O(s), so the loss
    # goes as 1/s and swallows the answer: against 250-digit arithmetic the
    # complement gave 1.16e-06 relative at s=1e-3, 3.51e-04 at 1e-4, 7.22e-01
    # at 1e-5 and 4.68e+02 at 1e-6, the last being an answer wrong by a factor
    # of 470. The λ² entry was unaffected (1.9e-15), the cancellation living in
    # the mixed one, but both are taken the new way here so the group has one
    # derivation rather than two.
    #
    # Instead γ = N/D is differentiated as it stands, log γ = log N - log D.
    # Both factors are elementary at λ=μ, where r=1, r'=1/2, r''=1/3:
    #
    #   N = Φ - sα            N_λ = sαt/2,  N_μ = sαt/2
    #                         N_λλ = -sαt²/3,  N_λμ = αt²(1/2 - s/6)
    #   D = (1+s)Φ            ∂²log D/∂λ² = t²s(4+s)/(12(1+s)²)
    #                         ∂²log D/∂λ∂μ = -t²(6+4s+s²)/(12(1+s)²)
    #
    # and (N_λλ N - N_λ²)/N², (N_λμ N - N_λ N_μ)/N² reduce to the two lines
    # below, the second through the bracket B(s) that `_gamma_d2_bracket`
    # evaluates. Verified against 250-digit arithmetic: both entries exact to
    # 1e-91 symbolically, and 2.2e-15 / 3.7e-16 worst in f64 over s from 1e-6
    # to 10, against the complement's 4.7e+02. The s→0 limits are -1/μ² and
    # 17t²/36.
    #
    # N is formed as `gam_num` above, which is already cancellation-free; the
    # λ² numerator adds two positive terms and so needs nothing further.
    N = gam_num
    N_safe = jnp.where(Phi_degenerate, 1.0, N)
    N2 = N_safe * N_safe
    alpha_eq = jnp.exp(-s)
    s_alpha = s * alpha_eq
    t2 = t * t

    d2_logN_ll = -s_alpha * t2 * (N_safe / 3.0 + s_alpha / 4.0) / N2
    d2_logN_lm = alpha_eq * t2 * _gamma_d2_bracket(s) / N2
    # Grouped so neither numerator forms t^2*s^2 on its own. These are
    # quadratic in s where the K terms above are linear, so at t = 1e100 the
    # ungrouped t^2*s*(4+s) overflows to inf although the answer, about
    # t^2/12, is representable; dividing by one factor of (1+s) first keeps
    # every partial product in range. Measured identical to the ungrouped
    # form to 1 ulp over s from 1e-6 to 1e3.
    d2_logD_ll = t2 * (s / one_plus_s) * ((4.0 + s) / (12.0 * one_plus_s))
    d2_logD_lm = -t2 * ((6.0 + 4.0 * s + s * s) / one_plus_s) / (12.0 * one_plus_s)

    # γ=0 carries no weight in log P: a transition of probability zero cannot
    # appear in a count matrix drawn from the same (λ, μ, t). Zero there, with
    # N held off zero above so the discarded branch reaches no gradient as a
    # NaN. Returning zero is also what the autodiff this route replaced did
    # implicitly, `log(max(·, 1e-30))` being constant in the clamped region and
    # so differentiating to zero. Clamping and dividing instead turns the floor
    # into a 1e30 amplifier: at λ=μ=1, t=1e-18 with n[D,I]=1 that put E[S] at
    # 2.5e23 against a true 2.3e-18, silently, the sign checks downstream only
    # firing on a negative.
    d2_gamma = (jnp.where(Phi_degenerate, 0.0, d2_logN_ll - d2_logD_ll),
                jnp.where(Phi_degenerate, 0.0, d2_logN_lm - d2_logD_lm))

    # And log(1-β), exactly, as the note above the γ block derives. No guard:
    # 1-β = 1/(1+s) at λ=μ is bounded below by 1/(1+s) for every finite s, so
    # it never degenerates the way γ does.
    d2_1mbeta = (-d2_logD_ll, -d2_logD_lm)

    return {
        'log_alpha': (0.0, 0.0),
        'log_1malpha': (0.0, 0.0),
        'log_beta': d2_beta,
        'log_1mbeta': d2_1mbeta,
        'log_gamma': d2_gamma,
        'log_1mgamma': d2_1mgamma,
    }


def _es_limit_core(groups, cons, del_rate, t, T_total):
    """E[S] at λ=μ from the closed forms, as pure jnp so it stays vmappable.

    `eq:ES-limit` is

        E[S] = μ ∂²logP/∂λ∂μ - ∂logP/∂λ - μ ∂²logP/∂λ² - T

    with every derivative at λ=μ, and log P a weighted sum of the group logs,
    so each derivative of log P is the same weighted sum of the table entries.
    """
    mu = del_rate
    d1 = _score_derivatives_general(mu, mu, t)
    d2 = _score_second_derivatives(mu, t)

    dlogP_dlam = 0.0
    d2logP_dlam2 = 0.0
    d2logP_dlamdmu = 0.0
    for g in _WFST_GROUPS:
        n_g = groups[g]
        dlogP_dlam = dlogP_dlam + n_g * d1[g][0]
        d2logP_dlam2 = d2logP_dlam2 + n_g * d2[g][0]
        d2logP_dlamdmu = d2logP_dlamdmu + n_g * d2[g][1]

    del cons  # fixed by the alignment; it differentiates away in f'(λ)
    return (mu * d2logP_dlamdmu - dlogP_dlam
            - mu * d2logP_dlam2 - T_total)


def _es_limit_analytic(groups, cons, del_rate, t, T_total):
    """E[S] at λ=μ by the closed-form L'Hôpital limit (eq:ES-limit).

        E[S] = μ ∂²logP/∂λ∂μ - ∂logP/∂λ - μ ∂²logP/∂λ² - T

    with every derivative at λ=μ and taken from the closed-form tables, not by
    differentiating the likelihood. This took `jax.grad` on
    `_logP_wfst_smooth` until 2026-12-30; the reason it no longer does is in
    CLAUDE.md, under the rule against autodiff in the BDI statistics.

    Measured against a 150-digit extrapolation of the general identity, over
    nine flow-conserving path-derived count matrices at each of fourteen
    (μ, t): more accurate than the autodiff it replaces on 75 of 126
    comparisons, less accurate on 27. For s = μt ≥ 0.01 its worst relative
    error is 1.2e-14. Below s ≈ 1e-5 both routes lose most of their digits to
    the γ cancellation `_score_derivatives_general` carries, and there autodiff
    is marginally ahead (1.2e-4 against 1.9e-4 at s = 1e-6), so quote no figure
    from this function that was not measured across s.

    This presumes the counts conserve flow, as the general branch does not.
    The numerator vanishes at λ=μ only for a flow, and forward-backward always
    produces one; hand-made counts give a plausible wrong answer here with no
    warning, which is a precondition rather than a defect.
    """
    return float(_es_limit_core(groups, cons, del_rate, t, T_total))


# --- Score derivatives ---

def score_derivatives(ins_rate, del_rate, t):
    """Compute ∂(log ξ)/∂λ and ∂(log ξ)/∂μ for all TKF parameters.

    Takes no branch at λ=μ. The β terms were the only ones singular in
    ε = μ-λ, and are now written so their 1/ε poles cancel symbolically rather
    than numerically. Against 120-digit arithmetic they hold to 2.52e-15
    (∂/∂λ) and 3.06e-15 (∂/∂μ) relative over twelve decades each of μ and t
    and sixteen of |1-κ| (this said 1.8e-15, off a grid that missed
    `_expm1_ratio2`'s seam), and
    reproduce the published limit exactly at λ=μ, where the old switch carried
    an O(|1-κ|) error of up to 1e-4 just inside its window and the general
    formulas it switched away from were already wrong by 5.7e-9. The change
    also repairs t=0, which used to return 1/λ + 1/(μ-λ) in place of 1/λ.

    This does not make the whole function accurate: two groups still carry
    defects that have nothing to do with λ=μ, listed in
    `_score_derivatives_general`. ∂log γ/∂μ was the worst of them, losing the
    answer entirely below μt ≈ 3e-8 and by 2.37e+04 relative in the small-κ
    corner; it was repaired on 2026-12-30 and only γ's own underflow at large
    (μ-λ)t is left. Three further defects were repaired on 2026-12-29 and are
    recorded there as history, not as live faults.

    `_score_derivatives_limit` is kept as an independent transcription of
    lhopital-limits.tex, used by the tests as a second opinion at λ=μ.

    Returns dict mapping parameter name to (d/dλ, d/dμ) tuple.
    """
    return _score_derivatives_general(ins_rate, del_rate, t)


def _score_derivatives_general(ins_rate, del_rate, t):
    """Score derivatives for every parameter group, with no equal-rate branch.

    The β pair is regular at λ=μ; see the derivation below. The rest are
    transcribed directly, and every expression here is algebraically exact:
    each was transcribed into 60-to-400-digit arithmetic unchanged and
    reproduced the true derivative, so what follows is lost precision in f64
    evaluation and not a wrong term. Two such losses remain, neither
    introduced here and neither singular in ε = μ-λ:

    - ∂log(1-γ)/∂μ, and so ∂log γ/∂μ, used to cancel 1/μ against tα/Φ to
      reach an answer of order t². **Fixed on 2026-12-30**, and the figures
      this entry carried are history: the loss went as (μt)^-2 with a fitted
      p = 1.98, passing 100% at μt ≈ 3e-8, and away from κ = 1 it was far
      worse, reaching **2.37e+04 relative** at μt = 1e-12, μ = 1e3, κ = 1e-8.
      With T(x) = 1/x - 1/(e^x - 1) the whole entry is
      λt²(r·T(m) + e^u·(T(m)-T(u))/(m-u))/(1+mr), whose bracket is about
      +1/2 and -1/12 and so does not cancel; T and the divided difference both
      come from the Bernoulli series below m = 1, where 0 ≤ u ≤ m holds.
      Worst over the same grid is now 3.88e-16. The identities are at the
      assembly.
    - γ itself underflows to 0 by cancellation once (μ-λ)t is large, so
      `ratio_gam` saturates its guard: γ is 7.4e-40 at (0.1, 1, 100) and
      `tkf_gamma` returns 0.0 there. The identity that removes it fails worse
      at small μt and at t=0, so the guard stays; the reasoning is at
      `ratio_gam`.

    Two more were repaired on 2026-12-29, recorded here so a reader of the
    history does not re-report them: Φ was formed as 1-α, costing 8.3e-8
    relative at μt = 1e-10, and 1-β was formed by subtraction, costing 3.9e-9
    at μt = 1e8. Across a 927-case grid no group is now worse than before that
    change and three are better, ∂log(1-α)/∂μ by 12 orders.

    ∂log(1-κ)/∂· genuinely diverges at λ=μ and no rewriting removes it, the
    guard returning a sentinel; κ is formed as λ/μ where (μ-λ)/μ would not
    cancel, costing 2.2e-4 relative at |1-κ| = 1e-12.
    """
    # β is no longer formed: its only use was β/(1-β), which has a closed form
    # below that does not go through β. γ is still formed, because the matching
    # rewrite of (1-γ)/γ was measured worse at small μt and at t=0; see there.
    alpha = jnp.exp(-del_rate * t)
    gamma = tkf_gamma(ins_rate, del_rate, t)
    kappa = ins_rate / del_rate
    # Φ = 1-α as `-expm1(-μt)`, the form `tkf_gamma` already uses. The
    # subtraction `1 - exp(-μt)` is itself exact by Sterbenz; what it exposes is
    # the rounding of `exp(-μt)`, whose absolute error of up to ulp(1)/2 becomes
    # Φ's entire error, relative size 1.11e-16/μt. Measured against 300-digit
    # arithmetic: the subtraction is wrong by 3.0e-14 at μt = 1e-3, 1.6e-11 at
    # 1e-6 and 2.2e-5 at 1e-12, where this form is correctly rounded and so
    # sits at one or two ulp, 1.3e-16 to 1.7e-16, throughout. ∂log(1-γ)/∂μ
    # divides by it, so at the fitted μ = 0.0317 this takes t = 1e-3 from
    # 1.0e-3 to 4.7e-7, t = 0.1 from 8.4e-10 to 1.4e-11, and t = 1 from 2.2e-12
    # to 1.7e-13; the two forms agree only from t ≈ 1e3 upward.
    #
    # `_logP_wfst_smooth` still forms the same quantity by subtraction, which
    # now matters only at λ=μ, the sole place it is still read.
    # `_score_derivatives_limit` does too, and stays that way on purpose: one
    # test reads it as an independent transcription of the published equal-rate
    # table, which sharing this rearrangement would spoil.
    Phi = -jnp.expm1(-del_rate * t)
    Phi_safe = jnp.maximum(Phi, 1e-30)

    # log α
    dlog_alpha = (0.0, -t)

    # log(1-α)
    dlog_1malpha = (0.0, t * alpha / Phi_safe)

    # log β = log λ + log(η-α) - log δ.
    #
    # Transcribed directly, the two singular terms each carry a 1/ε pole that
    # cancels only in their sum, which is why this needed an equal-rate branch
    # and why it loses every digit as λ approaches μ (5.7e-9 relative at
    # |1-κ| = 1e-4, 5.9e7 at 1e-12). Over a common denominator the poles
    # cancel symbolically instead. Writing ε = μ-λ, u = εt, r = expm1(u)/u and
    # h = (e^u-1-u)/u², the identities the value path already uses,
    #
    #     η - α = α·u·r        μη - λα = α·ε·(1 + μtr)
    #
    # put the bracket's numerator at exactly r·α - η = α·u·(h - r), so
    #
    #     ∂log β/∂λ = 1/λ + t·(h-r) / (r·(1 + μtr))
    #     ∂log β/∂μ =     - t·e^u·h / (r·(1 + μtr))
    #
    # with both ratios regular at ε = 0, where h(0) = 1/2 and r(0) = 1 give
    # back the published limits 1/μ - t/(2(1+μt)) and -t/(2(1+μt)).
    #
    # Grouped as below rather than written as the displayed quotients: for
    # large u both h and r grow like e^u, and (h-r)/r and e^u/r are each O(1)
    # where the ungrouped numerator and denominator are each about e^{2u} and
    # would overflow near the 300 cap.
    # `u_raw` is kept uncapped for `ratio_beta` below, which reads it through
    # `_expm1_ratio(-u_raw)`: that is bounded by 1/u for large u and so cannot
    # overflow, while capping it would put β/(1-β) at λt/300 instead of
    # λ/(μ-λ). Only the `exp(u)` on the next lines needs the cap.
    u_raw = (del_rate - ins_rate) * t
    u = jnp.minimum(u_raw, 300.0)
    r_u = _expm1_ratio(u)
    h_u = _expm1_ratio2(u)
    one_plus_mtr = 1.0 + del_rate * t * r_u
    # The part of ∂log β/∂λ that is not 1/λ. Named because log(1-γ) is
    # log β - log λ + (terms in μ alone), so its λ-derivative is this
    # exactly, and taking it from here avoids subtracting a large 1/λ back off.
    beta_dl_regular = t * ((h_u - r_u) / r_u) / one_plus_mtr
    dlog_beta_dl = 1.0 / ins_rate + beta_dl_regular
    dlog_beta_dm = -t * (jnp.exp(u) / r_u) * (h_u / one_plus_mtr)

    # log(1-β) = -β/(1-β) * d log β, with the ratio taken whole rather than
    # from β. Since 1-β = (1 + u r)/(1 + μtr) and u r = expm1(u) exactly, the
    # numerator is e^u and β/(1-β) = λtr/e^u = λt(1-e^{-u})/u, an identity for
    # every real u. The point is not the subtraction, which is exact by
    # Sterbenz, but that β is a quotient rounded near 1 when κ → 1 with
    # μt ≳ 1/(1-κ), so 1-β inherits its whole absolute error as a relative one.
    # At λ=μ=1, t=1e8 this takes the ratio from 3.9e-9 to exact, and over a
    # 927-case grid the worst error in both entries of log(1-β) falls from
    # 1.2e-5 to 1.6e-15. The old form is bounded at the fitted κ = 0.981 by
    # 1-β ≥ 1-κ, which gives relerr(β)/(1-κ) ≈ 6e-15 if β were correctly
    # rounded; `tkf_beta` chains about ten operations, so read that as an order
    # rather than a bound. Against the old form this one loses by up to 7x in
    # the 11th digit when κ sits within ulps of 1 at very large μt, and wins
    # everywhere else.
    #
    # The floor on u_raw costs nothing for κ ≤ 1, where u_raw ≥ 0 and
    # `_expm1_ratio` of a non-positive argument lies in (0,1]. It is there for
    # κ > 1, which the model forbids and `tkf_beta` deliberately does not
    # repair, but which `observed_ll` can still pass through: there u_raw < 0,
    # the ratio overflows past u_raw ≈ -709, and an inf makes a zero count
    # produce NaN that poisons every group in `vjp.py`'s gradient sum. That is
    # the argument the γ clamp below rests on, so it applies here too.
    ratio_beta = ins_rate * t * _expm1_ratio(-jnp.maximum(u_raw, -300.0))
    dlog_1mbeta = (-ratio_beta * dlog_beta_dl,
                   -ratio_beta * dlog_beta_dm)

    # log(1-γ) = log μ + log β - log λ - log(1-α), so its λ-derivative is
    # ∂log β/∂λ with the 1/λ removed. Taken from `beta_dl_regular` rather than
    # by subtracting, which would cancel to nothing for small λ.
    dlog_1mgamma_dl = beta_dl_regular

    # The μ-derivative's 1/μ and tα/Φ cancel: Φ is about μt for small μt, so
    # tα/Φ is about 1/μ and the pair has to reach an O(t²) answer out of two
    # O(1/μ) terms. Their difference is (Φ - μtα)/(μΦ) exactly, and with
    # m = μt the numerator is
    #
    #     Φ - mα = m²(1 - (1+m)·R₂(-m)),    R₂(x) = (e^x - 1 - x)/x²,
    #
    # which is sympy-verified identically and formed without a subtraction,
    # `_expm1_ratio2` being the helper the β derivatives already use. Dividing
    # m²/μ gives μt², so the pair is μt²(1 - (1+m)R₂(-m))/Φ.
    #
    # This was the second of the two defects CLAUDE.md recorded as surviving.
    # Against 250-digit arithmetic over μt from 1e-12 to 1e3 the pair's worst
    # relative error falls from **2.30e-06 to 1.22e-15**, and at μt = 1e-10 from
    # 2.30e-06 to 1.13e-17. It was found by the `delete-then-insert`
    # conformance case, which is the first vector to put any weight on the γ
    # groups at all: at λ=0.001, μ=0.002, t=0.1 this entry was wrong by 1.60e-08
    # while every other entry of the table sat at machine precision, and that
    # carried a 2.00e-08 relative error into E[S].
    #
    # **The earlier claim that this needed no clamp was wrong**, and a
    # math-verifier review refuted it: `jnp.where` evaluates both sides, and
    # two far-field regions gave a NaN gradient from the discarded branch.
    # `_expm1_ratio2`'s own discarded Horner polynomial overflows past
    # |x| ~ 1e28, so a `-m_mu` of 1e30 to 1e50 poisoned the backward pass (the
    # beta path never meets this, `u` being capped at 300 and 300^11 = 1.77e27,
    # just inside), and `pair_direct`'s 1/mu has derivative -1/mu^2, which
    # overflows below mu ~ 1e-154. Both are outside any physical rate times
    # time, so they were latent rather than live, but this file's whole
    # `_G_diff` lesson is that a discarded branch still reaches the gradient.
    # Every argument is now held in range where its answer is thrown away.
    m_mu = del_rate * t
    # **The pair `1/mu - t*alpha/Phi` is t*T(m) exactly**, T(x) = 1/x - 1/(e^x-1),
    # so wherever `_bernoulli_T` applies it replaces the subtraction outright.
    # Its domain is |m| <= 2, which is where the cancellation lives: the two
    # terms are each O(1/mu) and the answer is O(t/2), so the relative loss
    # grows as ulp(1/mu)/|f| ~ 2.2e-16/m.
    #
    # **Taking the pair directly below m = 2 was a defect** (fixed 2026-12-30,
    # second math-verifier review). It survived the previous round because the
    # series covers most of m <= 2 and was thought to cover all that mattered,
    # but `|u| > 2` sends m <= 2 back to the pair, and there it fails exactly as
    # it always did: at lambda=2.0000001, mu=1e-16, t=1 the entry was
    # **-0.08885 against a true +0.41115, 122% wrong and the wrong sign**, and
    # 2.97e-04 wrong at m = 1e-12. Using t*T(m) there takes the region from
    # 3.42e+00 worst to 2.82e-16 and changes no value at m > 2.
    #
    # **The floor this line used to carry was worse than the gradient it was
    # meant to fix.** `jnp.maximum(del_rate, 1e-150)` was added when a review
    # found that 1/mu's derivative -1/mu^2 overflows below mu ~ 1e-154 in the
    # branch `jnp.where` discards. But a floor changes the SELECTED value too:
    # at mu=1e-151, m=1e3 it returned -3.995e+150 against a true +5.005e+150,
    # 180% wrong, and at mu=1e-200 it was wrong by 2.44e+03 relative. That is
    # the one error in this entry that reaches the statistics, carrying 1.25e-03
    # to 4.37e-03 into E[B], E[D] and E[S], and the one place the Rust mirror
    # disagreed, Rust having no floor and being right. Neutralizing the
    # discarded side with `jnp.where` does the gradient's job without touching
    # a value: 1/mu itself is finite down to mu ~ 1e-308, and m > 2 forces
    # t > 2/mu, so the value is never evaluated where it could overflow.
    _pair_live = jnp.where(m_mu > 2.0, del_rate, 1.0)
    pair_direct = 1.0 / _pair_live - t * alpha / Phi_safe
    mu_pair = jnp.where(m_mu <= 2.0,
                        t * _bernoulli_T(jnp.clip(m_mu, 0.0, 2.0)),
                        pair_direct)

    # Below the seam the whole entry is taken in one cancellation-free piece,
    # not as the sum above. Writing T(x) = 1/x - 1/(e^x - 1), three identities
    # collapse it: 1/mu - t*alpha/Phi = t*T(m), h/r = T(u), and
    # 1 + m*r - e^u = lambda*t*r. Splitting the numerator on the last of those,
    #
    #     d log(1-gamma)/d mu
    #        = lambda*t^2*(r*T(m) + e^u*(T(m)-T(u))/(m-u)) / (1 + m*r),
    #
    # verified identically in sympy along with all three. The bracket's terms
    # are about +1/2 and -1/12, so nothing cancels, and the explicit
    # lambda*t^2 makes the entry vanish at lambda = 0 as it must, gamma being
    # identically zero with no insertions. The leading order falls out as
    # (1/2 - 1/12)*lambda*t^2 = (5/12)*lambda*t^2.
    #
    # **This replaces a form that was catastrophically wrong in a reachable
    # corner.** `mu_pair + dlog_beta_dm` is exact algebra, but the two are
    # about +t/2 and -t/2 where their sum is O(t^2), so the entry loses
    # everything as m falls: measured against 250-digit arithmetic over 72
    # settings, that form is wrong by **2.37e+04 relative** at m = 1e-12,
    # mu = 1e3, kappa = 1e-8, and by 1.00e+00 at four more. This one is
    # 3.88e-16 worst over the same grid, and 1.65e-16 at the conformance case
    # where the sum gives 8.73e-13. A math-verifier review found the corner and
    # derived this form; both were checked here before it went in.
    #
    # The seam is m = 1 because 0 <= u <= m holds for lambda <= mu, so the
    # series' domain is exactly where it is selected: e^u <= e and no term can
    # overflow. Above the seam the divided difference would subtract, so the
    # sum is kept there, where it is accurate.
    # **The branch is chosen on |u| and m, and on neither alone.** The
    # Bernoulli series converges for |x| < 2*pi and is selected on
    # `(m <= 2) & (|u| <= 2)`; the sum is kept outside. Both halves of that
    # condition were learned by being wrong:
    #
    # - **m alone sent kappa > 1 into a series outside its radius.** For
    #   lambda > mu, u goes negative without bound while m stays under the
    #   seam. With u clipped to [0, m] the answer was not a divergence but a
    #   plausible wrong number, 82% off at lambda=5, mu=0.5, t=1.
    # - **`u >= 0` then cut off the whole small-|u| region of kappa > 1**,
    #   where the sum is catastrophic rather than merely imprecise. The sum
    #   forms `1/mu - t*alpha/Phi` as a literal subtraction of two O(1/mu)
    #   terms, so its relative error goes as 1/(kappa*m^2): at lambda=1.5e-3,
    #   mu=1e-3, t=1e-6 it returns -5.74e-14 against a true 6.25e-16, **9284%
    #   wrong and the wrong sign**, which the statistics then turn into
    #   ordinary-looking B, D and S. The sign of u says nothing about which
    #   form to use; only its size does.
    #
    # Measured against 200-digit arithmetic, the series holds to 1e-16 out to
    # |u| = 2 and degrades past it (3e-14 at |u| = 3, 5e-10 at |u| = 4), so the
    # bound is 2 on both arguments and the sum takes over where the series
    # would start to lose. Widening m from 1 to 2 also repairs the small-kappa
    # band just above the old seam, where the sum is wrong by 4.4e-08 at m = 2,
    # kappa = 1e-8 and by **249%** at kappa = 1e-16, the series being 6e-16 and
    # 7.8e-16 there.
    #
    # **What is left.** The sum still loses relative accuracy for 2 < m < 20
    # with very small kappa (1.3e-07 at m = 5, kappa = 1e-8), and its absolute
    # error stays near one ulp of t, which is the scale the whole derivative
    # table shares. The region needing |u| > 2 with m <= 2 is
    # kappa > 1 + 2/m, a lambda billions of times mu, and the sum is 3.6e-07
    # there at worst. Neither is reached by a fitted model; both are recorded
    # rather than claimed covered. The quantity is NOT exponentially small
    # across the whole of m > 2, which an earlier version of this comment
    # asserted: at m = 2 the truth is 3.18e-9 with e^-m = 0.135, so the
    # smallness is the factor kappa and not the exponential, and the two
    # regions overlap only past m ~ 20.
    #
    # The clamps hold every argument of the discarded side in range, `jnp.where`
    # evaluating both: the prefactor and denominator are neutralized too, not
    # just T and Delta, because the VJP of the division overflowed for m past
    # 1e94 when only the series' own arguments were bounded.
    _in_series = (m_mu <= 2.0) & (jnp.abs(u_raw) <= 2.0)
    m_clamped = jnp.where(_in_series, jnp.clip(m_mu, 0.0, 2.0), 0.0)
    u_clamped = jnp.where(_in_series, jnp.clip(u_raw, -2.0, 2.0), 0.0)
    gamma_dm_series = jnp.where(_in_series, ins_rate * t, 0.0) * t * (
        jnp.where(_in_series, r_u, 1.0) * _bernoulli_T(m_clamped)
        + jnp.exp(u_clamped)
        * _bernoulli_T_divided_difference(u_clamped, m_clamped)
    ) / jnp.where(_in_series, one_plus_mtr, 1.0)
    dlog_1mgamma_dm = jnp.where(_in_series, gamma_dm_series,
                                mu_pair + dlog_beta_dm)

    # log γ = -(1-γ)/γ * d log(1-γ).
    #
    # This one keeps its clamp, after the alternative was tried and measured
    # worse where it matters. Writing A = μtr, the identity
    # (1-γ)/γ = A/(1 - α(1+A)) holds, and it is far better at large u: at
    # λ=0.9, μ=1, t=346 the form below is wrong by 9.4e+13 against that form's
    # 5.6e-15, because γ is formed as 1 minus a quotient that differs from 1 by
    # γ itself, so once γ drops under ulp(1) the subtraction returns 0 or one
    # ulp. But 1 - α(1+A) is Φ - αA, a difference of two O(μt) quantities, and
    # it collapses to exactly 0 in f64 for small μt where its true value is
    # about (μt)²/2: at μt = 3e-14 the identity returns inf, and at t = 0 it is
    # 0/0. The clamp below is load-bearing for the same case, since n[D,I] is
    # zero on a zero-length branch and 0 × 1e30 annihilates where 0 × inf does
    # not. Large u needs t ≈ 3e4 at the fitted rates and cannot arise; t = 0 is
    # an ordinary zero-length branch and `bdi_primitives` carries a case for it.
    # Trading the second for the first would be the wrong way round.
    ratio_gam = (1.0 - gamma) / jnp.maximum(gamma, 1e-30)
    dlog_gamma = (-ratio_gam * dlog_1mgamma_dl,
                  -ratio_gam * dlog_1mgamma_dm)

    # log κ
    dlog_kappa = (1.0 / ins_rate, -1.0 / del_rate)

    # log(1-κ) = -κ/(1-κ) * d log κ
    r_kappa = -kappa / jnp.maximum(1.0 - kappa, 1e-30)
    dlog_1mkappa = (r_kappa / ins_rate, -r_kappa / del_rate)

    return {
        'log_alpha': dlog_alpha,
        'log_1malpha': dlog_1malpha,
        'log_beta': (dlog_beta_dl, dlog_beta_dm),
        'log_1mbeta': dlog_1mbeta,
        'log_gamma': dlog_gamma,
        'log_1mgamma': (dlog_1mgamma_dl, dlog_1mgamma_dm),
        'log_kappa': dlog_kappa,
        'log_1mkappa': dlog_1mkappa,
    }


def _score_derivatives_limit(ins_rate, del_rate, t):
    """L'Hôpital limit score derivatives at λ≈μ.

    All formulas from lhopital-limits.tex Section 2.3.
    Returns ∂/∂λ and ∂/∂μ (not log-elasticities).
    """
    mu = del_rate
    s = mu * t
    alpha = jnp.exp(-s)
    Phi = 1.0 - alpha
    Phi_safe = jnp.maximum(Phi, 1e-30)
    # φ = (1-e^{-s})/s, with Taylor limit φ(0)=1
    phi = jnp.where(s < 1e-10, 1.0 - s / 2.0, Phi / jnp.maximum(s, 1e-30))
    # R = (1-γ)/γ = 1/((1+s)φ - 1)
    R = 1.0 / jnp.maximum((1.0 + s) * phi - 1.0, 1e-30)

    # α, 1-α: same as general (no λ dependence)
    dlog_alpha = (0.0, -t)
    dlog_1malpha = (0.0, t * alpha / Phi_safe)

    # β: ∂log β/∂λ → 1/μ - t/(2(1+s)), ∂log β/∂μ → -t/(2(1+s))
    half_t_1ps = t / (2.0 * (1.0 + s))
    dlog_beta_dl = 1.0 / mu - half_t_1ps
    dlog_beta_dm = -half_t_1ps

    # 1-β: β/(1-β) → s
    dlog_1mbeta_dl = -s * dlog_beta_dl
    dlog_1mbeta_dm = -s * dlog_beta_dm

    # 1-γ: ∂log(1-γ)/∂λ → -t/(2(1+s))
    #       ∂log(1-γ)/∂μ → 1/μ - t/(2(1+s)) - tα/Φ
    dlog_1mgamma_dl = -half_t_1ps
    dlog_1mgamma_dm = 1.0 / mu - half_t_1ps - t * alpha / Phi_safe

    # γ: -(1-γ)/γ * d log(1-γ) = -R * d log(1-γ)
    dlog_gamma_dl = -R * dlog_1mgamma_dl
    dlog_gamma_dm = -R * dlog_1mgamma_dm

    # κ, 1-κ: use general formulas (not singular in κ itself)
    kappa = ins_rate / del_rate
    dlog_kappa = (1.0 / ins_rate, -1.0 / del_rate)
    r_kappa = -kappa / jnp.maximum(1.0 - kappa, 1e-30)
    dlog_1mkappa = (r_kappa / ins_rate, -r_kappa / del_rate)

    return {
        'log_alpha': dlog_alpha,
        'log_1malpha': dlog_1malpha,
        'log_beta': (dlog_beta_dl, dlog_beta_dm),
        'log_1mbeta': (dlog_1mbeta_dl, dlog_1mbeta_dm),
        'log_gamma': (dlog_gamma_dl, dlog_gamma_dm),
        'log_1mgamma': (dlog_1mgamma_dl, dlog_1mgamma_dm),
        'log_kappa': dlog_kappa,
        'log_1mkappa': dlog_1mkappa,
    }


# --- Transition count groups ---

def transition_count_groups(n_trans):
    """Map 5x5 transition count matrix to log-parameter coefficient groups.

    Each TKF91 transition probability is a product of BDI parameters.
    For rows S,M,I: τ[s,M]=(1-β)κα, τ[s,I]=β, τ[s,D]=(1-β)κ(1-α), τ[s,E]=(1-β)(1-κ)
    For row D:      τ[D,M]=(1-γ)κα, τ[D,I]=γ, τ[D,D]=(1-γ)κ(1-α), τ[D,E]=(1-γ)(1-κ)
    """
    from .params import S, M, I, D, E

    n_log_alpha = n_trans[S, M] + n_trans[M, M] + n_trans[I, M] + n_trans[D, M]
    n_log_1malpha = n_trans[S, D] + n_trans[M, D] + n_trans[I, D] + n_trans[D, D]
    n_log_beta = n_trans[S, I] + n_trans[M, I] + n_trans[I, I]
    n_log_1mbeta = (n_trans[S, M] + n_trans[S, D] + n_trans[S, E] +
                    n_trans[M, M] + n_trans[M, D] + n_trans[M, E] +
                    n_trans[I, M] + n_trans[I, D] + n_trans[I, E])
    n_log_gamma = n_trans[D, I]
    n_log_1mgamma = n_trans[D, M] + n_trans[D, D] + n_trans[D, E]
    n_log_kappa = (n_trans[S, M] + n_trans[S, D] +
                   n_trans[M, M] + n_trans[M, D] +
                   n_trans[I, M] + n_trans[I, D] +
                   n_trans[D, M] + n_trans[D, D])
    n_log_1mkappa = n_trans[S, E] + n_trans[M, E] + n_trans[I, E] + n_trans[D, E]

    return {
        'log_alpha': n_log_alpha,
        'log_1malpha': n_log_1malpha,
        'log_beta': n_log_beta,
        'log_1mbeta': n_log_1mbeta,
        'log_gamma': n_log_gamma,
        'log_1mgamma': n_log_1mgamma,
        'log_kappa': n_log_kappa,
        'log_1mkappa': n_log_1mkappa,
    }


# --- BDI sufficient statistics from FB counts (tkf.tex eqs exposure-tkf, births-tkf, deaths-tkf) ---

# The 6 WFST groups (no κ, 1-κ geometric prior)
_WFST_GROUPS = ('log_alpha', 'log_1malpha', 'log_beta', 'log_1mbeta',
                'log_gamma', 'log_1mgamma')


def _wfst_scores(groups, ins_rate, del_rate, t):
    """Compute λ·∂logP/∂λ and μ·∂logP/∂μ using WFST groups only.

    Returns (lam_score, mu_score) where:
        lam_score = Σ_g n_g · (λ · ∂log(ξ_g)/∂λ)
        mu_score  = Σ_g n_g · (μ · ∂log(ξ_g)/∂μ)
    summing only over the 6 WFST groups (α, 1-α, β, 1-β, γ, 1-γ).

    `score_derivatives` no longer gates on EQUAL_RATE_THRESHOLD, so this and
    `_wfst_scores_general` now compute the same thing. Both are kept because
    the tests reach for them by name.

    This is the production route, for `tkf91_stats_from_counts` and for the
    vmapped `_bdi_general_core` alike. It took its scores by autodiff through
    `_wfst_scores_smooth` until 2026-12-29; the reason it no longer does is in
    CLAUDE.md, under the rule against autodiff in the BDI statistics.
    """
    derivs = score_derivatives(ins_rate, del_rate, t)
    lam_score = 0.0
    mu_score = 0.0
    for g in _WFST_GROUPS:
        dl, dm = derivs[g]
        lam_score = lam_score + groups[g] * (ins_rate * dl)
        mu_score = mu_score + groups[g] * (del_rate * dm)
    return lam_score, mu_score


def _wfst_scores_general(groups, ins_rate, del_rate, t):
    """Like _wfst_scores but always uses general (non-limit) formulas.

    Stable when λ ≠ μ. Used for finite-difference L'Hôpital computation.
    """
    derivs = _score_derivatives_general(ins_rate, del_rate, t)
    lam_score = 0.0
    mu_score = 0.0
    for g in _WFST_GROUPS:
        dl, dm = derivs[g]
        lam_score = lam_score + groups[g] * (ins_rate * dl)
        mu_score = mu_score + groups[g] * (del_rate * dm)
    return lam_score, mu_score


def _wfst_scores_smooth(groups, ins_rate, del_rate, t):
    """Compute λ·∂logP/∂λ and μ·∂logP/∂μ via autodiff on smooth β/γ formulas.

    Unlike _wfst_scores (which uses analytic derivatives with gated limits),
    this uses jax.grad on _logP_wfst_smooth, which is differentiable and
    numerically stable at all (λ, μ) including λ=μ.

    Returns (lam_score, mu_score) as Python floats.
    """
    n_a = groups['log_alpha']
    n_1a = groups['log_1malpha']
    n_b = groups['log_beta']
    n_1b = groups['log_1mbeta']
    n_g = groups['log_gamma']
    n_1g = groups['log_1mgamma']

    lam = jnp.asarray(float(ins_rate))
    mu = jnp.asarray(float(del_rate))

    dlogP_dlam = jax.grad(
        lambda l: _logP_wfst_smooth(l, mu, t, n_a, n_1a, n_b, n_1b, n_g, n_1g)
    )(lam)
    dlogP_dmu = jax.grad(
        lambda m: _logP_wfst_smooth(lam, m, t, n_a, n_1a, n_b, n_1b, n_g, n_1g)
    )(mu)

    return float(ins_rate) * float(dlogP_dlam), float(del_rate) * float(dlogP_dmu)


def _es_numerator(groups, cons, ins_rate, del_rate, t, T_total=None):
    """Numerator of E[S] formula (eq:exposure-tkf): Σ n̂(C^cons - C^λ + C^μ) - λT.

    Uses general (non-limit) score derivative formulas. Stable when λ ≠ μ.
    T_total is the total observation time (defaults to t if not provided).
    """
    if T_total is None:
        T_total = t
    lam_score, mu_score = _wfst_scores_general(groups, ins_rate, del_rate, t)
    return cons + mu_score - lam_score - ins_rate * T_total


def tkf91_stats_from_counts(n_trans, ins_rate, del_rate, t, T=None):
    """Compute E[B], E[D], E[S] from a TKF91 (5,5) WFST transition-count matrix.

    Implements tkf.tex eqs (eq:exposure-tkf)--(eq:deaths-tkf):
        E[S] = (Σ n̂_ij (C^cons - C^λ + C^μ) - λT) / (λ - μ)
        E[B] = λ · Σ n̂_ij C^λ + λ·E[S] + λT
        E[D] = μ · Σ n̂_ij C^μ + μ·E[S]

    where C^λ, C^μ are WFST log-elasticities (6 groups, no κ)
    and C^cons_ij = δ(j=I) - δ(j=D).

    .. note:: PURELY TKF91. The input n_trans MUST already be in TKF91
       state semantics — i.e. self-loops `n_trans[s, s]` (s ∈ {M, I, D})
       must represent "next fragment starts with state s in TKF91"
       events. For TKF92 chi counts, self-loops mix extension events
       with new-fragment events (see tkf92_trans in
       tkfmixdom/jax/core/params.py:92-108) and you MUST decompose them
       BEFORE calling this. Use `tkf92_stats_from_counts` (below) for
       raw TKF92 chi counts.

    Uses smooth (differentiable) β/γ parameterization for computing score
    derivatives, which is numerically stable at all λ/μ ratios.
    When λ ≈ μ, E[S] uses the analytic L'Hôpital limit (eq:ES-limit from
    lhopital-limits.tex) to avoid 0/0 cancellation.

    Args:
        n_trans: (5, 5) expected transition counts from Forward-Backward.
        ins_rate: insertion rate λ.
        del_rate: deletion rate μ.
        t: per-process evolutionary time.
        T: total BDI observation time. If None, defaults to t (single process).
           For aggregated counts over multiple processes, pass T = Σ t_n × M_n
           where M_n is the number of independent BDI processes per training
           example (sec:bw-mixdom, T accumulation).

    Returns:
        (E_B, E_D, E_S) tuple of floats.
    """
    from .params import S, M, I, D, E

    # Total observation time (sec:bw-mixdom, T accumulation)
    T_total = T if T is not None else t

    groups = transition_count_groups(n_trans)

    # The scores come from the closed-form derivative tables, which is the
    # paper's claim and so what the code has to demonstrate. `jax.grad` on
    # `_logP_wfst_smooth` gives the same numbers and stood here for most of a
    # year; the reason it no longer does is in CLAUDE.md, under the rule
    # against autodiff in the BDI statistics.
    #
    # The justification it used to carry, that the analytic formulas were
    # singular near λ=μ, expired when `score_derivatives` lost its gated limit
    # on 2026-12-29: the β pair is now regular at ε=0 and the two routes agree
    # to 1e-16 away from it. Autodiff is also not the safer of the two here.
    # `_logP_wfst_smooth` reaches its logs through `log(maximum(x, 1e-30))`,
    # and a clamped argument differentiates to exactly zero, so above
    # μt = 69.0776 it silently drops the α group: at λ=0.9, μ=1, t=100 that
    # returns ∂log α/∂μ as 0 where the closed form gives -t, and the public
    # statistics come back negative. The closed form needs no clamp there.
    lam_score, mu_score = _wfst_scores(groups, ins_rate, del_rate, t)

    # Conservation law: E[B] - E[D] = (I column sum) - (D column sum)
    # (eq:conservation-tkf)
    cons = float(jnp.sum(n_trans[:, I]) - jnp.sum(n_trans[:, D]))

    kappa = float(ins_rate) / float(del_rate)
    near_equal = abs(1.0 - kappa) < ES_LHOPITAL_THRESHOLD

    if not near_equal:
        # General case: direct division (eq:exposure-tkf)
        eps = float(ins_rate - del_rate)
        numer = cons + mu_score - lam_score - float(ins_rate) * T_total
        E_S = numer / eps
    else:
        # L'Hôpital limit (eq:ES-limit from lhopital-limits.tex):
        # E[S] = f'(μ) where f(λ) is the E[S] numerator.
        # Second derivatives from the closed-form table, not autodiff.
        E_S = _es_limit_analytic(groups, cons, del_rate, t, T_total)

    E_B = lam_score + float(ins_rate) * E_S + float(ins_rate) * T_total
    E_D = mu_score + float(del_rate) * E_S

    # Invariant checks (Phase 4)
    if not (E_S >= -1e-6):
        import warnings
        warnings.warn(f"bdi_stats_from_counts: E_S={E_S:.6g} < 0 "
                      f"(λ={float(ins_rate):.4g}, μ={float(del_rate):.4g}, t={t:.4g})")
    # Conservation: E_B - E_D ≈ I_col - D_col (eq:conservation-tkf)
    conservation_err = abs((E_B - E_D) - cons)
    tol = 1e-4
    if conservation_err > tol * (abs(E_B) + abs(E_D) + 1):
        import warnings
        warnings.warn(f"bdi_stats_from_counts: conservation violation "
                      f"|({E_B:.6g}-{E_D:.6g})-{cons:.6g}| = {conservation_err:.6g}")

    return E_B, E_D, E_S


# Backwards-compat alias. New code should call `tkf91_stats_from_counts`
# directly to make the input-semantics requirement (TKF91 n_trans only)
# explicit.
bdi_stats_from_counts = tkf91_stats_from_counts


def tkf92_stats_from_counts(n_trans, ins_rate, del_rate, t, ext, T=None):
    """Compute E[B], E[D], E[S] PLUS extension counts from a TKF92 (5,5)
    WFST transition-count matrix.

    Bridges raw TKF92 chi counts to the TKF91 BDI math. TKF92's chi
    self-loops mix two distinct event types:

        tkf92_trans[s, s] = ext + (1 - ext) * tkf91_trans[s, s]
                            └──────┘   └─────────────────────────┘
                            extension       new-fragment-with-s
                            event           event (TKF91-style)

    so n_trans[s, s] (for s ∈ {M, I, D}) cannot be passed directly to
    `tkf91_stats_from_counts` — the TKF91 formula expects only the
    (1-ext) part. We split each self-loop in proportion to those two
    components, hand the TKF91-only portion to the TKF91 BDI machinery,
    and accumulate the extension count separately for the ext M-step.

    The decomposition factor is

        ext_frac[s] = ext / tkf92_trans[s, s]

    so

        ext_count_s     = ext_frac[s]      * n_trans[s, s]
        tkf91_diag_s    = (1 - ext_frac[s]) * n_trans[s, s]

    The cleaned n_trans (TKF91 diagonals only) goes to
    `tkf91_stats_from_counts` and the (E_B, E_D, E_S) it returns is
    valid TKF91 stats for the underlying ins/del rates. The total
    `ext_count` (sum over s) and `notext_count` (= sum of all body
    transitions that are NOT extensions) are returned alongside, for
    use by an ext-Beta M-step:

        ext_new = ext_count / (ext_count + notext_count)

    Args:
        n_trans:    (5, 5) — TKF92 chi WFST n_trans matrix.
        ins_rate:   λ.
        del_rate:   μ.
        t:          per-process evolutionary time.
        ext:        current ext (used for the decomposition factor).
        T:          total BDI observation time. If None, defaults to t.

    Returns:
        dict with keys 'E_B', 'E_D', 'E_S', 'ext_count', 'notext_count'.
    """
    from .params import S as _S, M as _M, I as _I, D as _D, E as _E
    from .params import tkf91_trans, tkf92_trans

    n_trans = np.asarray(n_trans, dtype=np.float64).copy()
    tau91 = np.asarray(tkf91_trans(float(ins_rate), float(del_rate),
                                     float(t)))
    tau92 = np.asarray(tkf92_trans(float(ins_rate), float(del_rate),
                                     float(t), float(ext)))

    ext_count = 0.0
    for s in (_M, _I, _D):
        diag92 = float(tau92[s, s])
        if diag92 < 1e-30:
            continue
        ext_frac_s = float(ext) / diag92
        # Numerical safety: ext_frac should lie in [0, 1] by construction.
        ext_frac_s = max(0.0, min(1.0, ext_frac_s))
        loop_count = float(n_trans[s, s])
        ext_part = ext_frac_s * loop_count
        # Replace the diagonal with the TKF91-only component.
        n_trans[s, s] = (1.0 - ext_frac_s) * loop_count
        ext_count += ext_part

    # Per body-tkf92.tex sec:bw-tkf92:
    #   E = sum_{a ∈ {M,I,D}} sum_b ñ'_{ab} - F
    # i.e. total outgoing from body states (across ALL destinations
    # including E for chain ends), minus F = ext_count.  Equivalently
    # (since only the diagonals were modified above and modified
    # n̂_{a,a} = (1-ext_frac)·ñ'_{a,a}):
    #   E = sum_a sum_b n̂_{ab} = sum_a (modified row a sum).
    # Body→E transitions ARE counted in the denominator: a chain end
    # is a non-extension event (chi[s, E] = (1-ext)·tau91[s, E]).
    notext_count = float(
        n_trans[(_M, _I, _D), :].sum())

    E_B, E_D, E_S = tkf91_stats_from_counts(
        n_trans, ins_rate, del_rate, t, T=T)
    return {
        'E_B': float(E_B), 'E_D': float(E_D), 'E_S': float(E_S),
        'ext_count': float(ext_count),
        'notext_count': float(notext_count),
        # Resolved (TKF91-level after subtracting fragment extensions
        # F_a = ext_frac[s] · ñ'_{aa}) count matrix.  This is what
        # `transition_count_groups` should be applied to when computing
        # L = sum_i (n̂_{iM} + n̂_{iD}) and M = sum_i n̂_{iE} for the
        # κ-quadratic M-step (see body-tkf92.tex sec:bw-tkf92,
        # eq for n̂_{ab} = ñ'_{ab} - δ_{ab} F_a).
        'n_trans_resolved': n_trans,
    }


# ============================================================
# Batched (vmapped) BDI sufficient statistics
# ============================================================
#
# `bdi_stats_from_counts` is called once per pair (and per domain) inside
# `exact_suffstats_per_pair_batch`. The per-call cost that motivated batching
# was two `jax.grad` traces on a fresh closure capturing
# `(t, n_alpha, ..., n_1mgamma)`: for B=2000 pairs and 1+K domain-level calls
# that was the dominant per-iteration Python and JAX dispatch overhead,
# ≈ 540 sec/iter at d3f1. The general path now evaluates the closed-form
# derivative table instead and traces nothing, so that particular cost is
# gone; the batching stays, since the per-call dispatch it removes is
# independent of how the scores are obtained.
#
# The batched version vmaps the entire computation over a (B,) leading axis
# on `(n_trans, t, T)` while sharing the scalar `(ins_rate, del_rate)`. The
# Python-level `if not near_equal:` branch can stay outside the JIT because
# `(ins_rate, del_rate)` are scalars — `near_equal` is a single boolean for
# the whole batch.
#
# Per-pair-t coherence is preserved: each batch element uses its own t_p
# and n_trans_p; no averaging or representative-t shortcut is introduced.


def _bdi_general_core(n_trans, ins_rate, del_rate, t, T_total):
    """Pure-JAX general-case BDI for a single pair (vmappable).

    Replicates `bdi_stats_from_counts` for the |1-κ| ≥ ES_LHOPITAL_THRESHOLD
    branch. All ops are JAX, so this is safe under vmap.
    """
    from .params import S, M, I, D, E
    # Inline transition_count_groups (numpy-style indexing also works under
    # vmap, where leading batch axes are just transparent)
    n_la = n_trans[S, M] + n_trans[M, M] + n_trans[I, M] + n_trans[D, M]
    n_l1ma = n_trans[S, D] + n_trans[M, D] + n_trans[I, D] + n_trans[D, D]
    n_lb = n_trans[S, I] + n_trans[M, I] + n_trans[I, I]
    n_l1mb = (n_trans[S, M] + n_trans[S, D] + n_trans[S, E] +
              n_trans[M, M] + n_trans[M, D] + n_trans[M, E] +
              n_trans[I, M] + n_trans[I, D] + n_trans[I, E])
    n_lg = n_trans[D, I]
    n_l1mg = n_trans[D, M] + n_trans[D, D] + n_trans[D, E]

    # λ·∂logP/∂λ and μ·∂logP/∂μ from the closed-form derivative tables, as in
    # the scalar `tkf91_stats_from_counts`; the reasoning is there. Nothing in
    # `score_derivatives` falls outside jnp, so this stays vmappable, which is
    # the one property this function exists to have.
    lam_score, mu_score = _wfst_scores(
        {'log_alpha': n_la, 'log_1malpha': n_l1ma,
         'log_beta': n_lb, 'log_1mbeta': n_l1mb,
         'log_gamma': n_lg, 'log_1mgamma': n_l1mg},
        ins_rate, del_rate, t)

    # Conservation law
    cons = jnp.sum(n_trans[:, I]) - jnp.sum(n_trans[:, D])

    # General E[S] formula (eq:exposure-tkf)
    eps = ins_rate - del_rate
    numer = cons + mu_score - lam_score - ins_rate * T_total
    E_S = numer / eps

    E_B = lam_score + ins_rate * E_S + ins_rate * T_total
    E_D = mu_score + del_rate * E_S
    return E_B, E_D, E_S


def _bdi_limit_core(n_trans, ins_rate, del_rate, t, T_total):
    """Pure-JAX L'Hôpital-limit BDI for a single pair (vmappable).

    Replicates `bdi_stats_from_counts` for the |1-κ| < ES_LHOPITAL_THRESHOLD
    branch (eq:ES-limit). Inputs as in `_bdi_general_core`.
    """
    from .params import S, M, I, D, E
    n_la = n_trans[S, M] + n_trans[M, M] + n_trans[I, M] + n_trans[D, M]
    n_l1ma = n_trans[S, D] + n_trans[M, D] + n_trans[I, D] + n_trans[D, D]
    n_lb = n_trans[S, I] + n_trans[M, I] + n_trans[I, I]
    n_l1mb = (n_trans[S, M] + n_trans[S, D] + n_trans[S, E] +
              n_trans[M, M] + n_trans[M, D] + n_trans[M, E] +
              n_trans[I, M] + n_trans[I, D] + n_trans[I, E])
    n_lg = n_trans[D, I]
    n_l1mg = n_trans[D, M] + n_trans[D, D] + n_trans[D, E]

    grp = {'log_alpha': n_la, 'log_1malpha': n_l1ma,
           'log_beta': n_lb, 'log_1mbeta': n_l1mb,
           'log_gamma': n_lg, 'log_1mgamma': n_l1mg}

    # The scores are taken at the actual λ, which is near μ but not at it, so
    # they come from the general table; only E[S] is a limit. That asymmetry
    # was here before and is kept.
    lam_score, mu_score = _wfst_scores(grp, ins_rate, del_rate, t)

    cons = jnp.sum(n_trans[:, I]) - jnp.sum(n_trans[:, D])

    # L'Hôpital limit (eq:ES-limit), from the closed-form second-derivative
    # table rather than by differentiating the likelihood twice.
    E_S = _es_limit_core(grp, cons, del_rate, t, T_total)

    E_B = lam_score + ins_rate * E_S + ins_rate * T_total
    E_D = mu_score + del_rate * E_S
    return E_B, E_D, E_S


_bdi_general_batch_jit_cache = None
_bdi_limit_batch_jit_cache = None


def _get_bdi_general_batch_jit():
    global _bdi_general_batch_jit_cache
    if _bdi_general_batch_jit_cache is None:
        # in_axes: n_trans batched (axis 0), ins/del shared, t/T batched (axis 0)
        vmapped = jax.vmap(_bdi_general_core,
                           in_axes=(0, None, None, 0, 0))
        _bdi_general_batch_jit_cache = jax.jit(vmapped)
    return _bdi_general_batch_jit_cache


def _get_bdi_limit_batch_jit():
    global _bdi_limit_batch_jit_cache
    if _bdi_limit_batch_jit_cache is None:
        vmapped = jax.vmap(_bdi_limit_core,
                           in_axes=(0, None, None, 0, 0))
        _bdi_limit_batch_jit_cache = jax.jit(vmapped)
    return _bdi_limit_batch_jit_cache


def tkf91_stats_from_counts_batch(n_trans_batch, ins_rate, del_rate,
                                    t_batch, T_batch=None):
    """Vmapped per-pair `tkf91_stats_from_counts`.

    Same TKF91-input-semantics caveat as the scalar version: each per-pair
    n_trans must already be in TKF91 state semantics. For raw TKF92 chi
    counts, decompose self-loops via `tkf92_stats_from_counts` first.

    Single JAX call (vmapped over B) returns per-pair (E[B], E[D], E[S])
    arrays. Replaces the per-pair Python loop over `bdi_stats_from_counts`
    in `exact_suffstats_per_pair_batch` — at B=2000 with 1+K calls per pair
    this reduces 8000 jax.grad-tracing dispatches to 1+K dispatches.

    Per-pair-t coherence: each batch element uses its own (n_trans_p, t_p,
    T_p); the shared scalars are only `(ins_rate, del_rate)` — which IS the
    correct semantics, since the M-step parameters are frozen across this
    E-step iteration. No averaging across pairs, no representative-t.

    Branch on `|1 - κ| < ES_LHOPITAL_THRESHOLD` is at the Python (scalar)
    level since `(ins_rate, del_rate)` are shared — same logic as the
    scalar `bdi_stats_from_counts`.

    Args:
        n_trans_batch: (B, 5, 5) per-pair expected transition counts.
        ins_rate:      scalar λ (frozen for batch).
        del_rate:      scalar μ (frozen for batch).
        t_batch:       (B,) per-pair evolutionary times.
        T_batch:       (B,) per-pair total observation times.
                       If None, defaults to t_batch.

    Returns:
        (E_B, E_D, E_S) tuple of np.ndarray, each shape (B,).
    """
    import numpy as _np
    n_trans_batch = jnp.asarray(n_trans_batch)
    t_batch = jnp.asarray(t_batch)
    if T_batch is None:
        T_batch = t_batch
    else:
        T_batch = jnp.asarray(T_batch)
    ins_rate_j = jnp.asarray(float(ins_rate))
    del_rate_j = jnp.asarray(float(del_rate))

    kappa = float(ins_rate) / float(del_rate)
    near_equal = abs(1.0 - kappa) < ES_LHOPITAL_THRESHOLD

    if near_equal:
        fn = _get_bdi_limit_batch_jit()
    else:
        fn = _get_bdi_general_batch_jit()
    E_B, E_D, E_S = fn(n_trans_batch, ins_rate_j, del_rate_j,
                       t_batch, T_batch)
    E_B = _np.asarray(E_B)
    E_D = _np.asarray(E_D)
    E_S = _np.asarray(E_S)

    # Preserve scalar `bdi_stats_from_counts` invariant warnings, but emit
    # at most one per call (over potentially many pairs) to avoid log spam.
    es_neg = E_S < -1e-6
    if _np.any(es_neg):
        n_bad = int(es_neg.sum())
        worst_idx = int(_np.argmin(E_S))
        import warnings
        warnings.warn(
            f"bdi_stats_from_counts_batch: {n_bad}/{E_S.size} pairs have "
            f"E_S<-1e-6 (worst E_S={E_S[worst_idx]:.6g}, "
            f"λ={float(ins_rate):.4g}, μ={float(del_rate):.4g}, "
            f"t={float(t_batch[worst_idx]):.4g})")

    from .params import I as _I_idx, D as _D_idx
    n_trans_np = _np.asarray(n_trans_batch)
    cons_np = (n_trans_np[:, :, _I_idx].sum(axis=1)
               - n_trans_np[:, :, _D_idx].sum(axis=1))
    cons_err = _np.abs((E_B - E_D) - cons_np)
    cons_tol = 1e-4
    cons_bad = cons_err > cons_tol * (_np.abs(E_B) + _np.abs(E_D) + 1)
    if _np.any(cons_bad):
        n_bad = int(cons_bad.sum())
        worst_idx = int(_np.argmax(cons_err))
        import warnings
        warnings.warn(
            f"bdi_stats_from_counts_batch: {n_bad}/{E_S.size} pairs have "
            f"conservation violation (worst err={cons_err[worst_idx]:.6g} at "
            f"E_B={E_B[worst_idx]:.6g}, E_D={E_D[worst_idx]:.6g}, "
            f"cons={cons_np[worst_idx]:.6g})")

    return E_B, E_D, E_S


# Backwards-compat alias (see tkf91_stats_from_counts above).
bdi_stats_from_counts_batch = tkf91_stats_from_counts_batch


import math


def m_step_indel_quadratic(B, D, S, L, M, T,
                           prior_alpha_lam=1.0, prior_alpha_mu=1.0,
                           prior_beta=0.0):
    """Closed-form joint M-step via quadratic in κ.

    Implements tkf.tex eqs (eq:kappa-quadratic)--(eq:insrate-root):
        a = B + L,  b = D - L - M
        κ²(S+T)b - κ[S(a+b+2M) + T(b+M)] + Sa = 0
        μ = (b + M/(1-κ)) / S = (B + D) / (S + κ(S+T)),  λ = κμ
    each evaluated in a form with no avoidable cancellation (see the body).

    With Gamma(α_λ, β) prior on λ and Gamma(α_μ, β) on μ (shared rate β),
    pseudocounts are added before solving (sec:bw-mixdom):
        B → B + α_λ - 1,  D → D + α_μ - 1,  S → S + β.

    Args:
        B, D, S: BDI sufficient statistics (from bdi_stats_from_counts).
        L: expected ancestor length (n_kappa from count matrix).
        M: expected number of trajectory terminations (n_{1-kappa}).
        T: total BDI observation time.
        prior_alpha_lam, prior_alpha_mu: Gamma shape parameters.
        prior_beta: shared Gamma rate parameter (augments S).

    Returns:
        (ins_rate_new, del_rate_new) tuple of floats.
    """
    # Augment with prior pseudocounts (sec:bw-mixdom, Priors)
    B_aug = B + prior_alpha_lam - 1.0
    D_aug = D + prior_alpha_mu - 1.0
    S_aug = S + prior_beta

    a = B_aug + L
    b = D_aug - L - M

    # Quadratic coefficients (eq:kappa-quadratic).  B_k in the expanded form
    # S(B+D+M) + T(D-L), which is the same number as S(a+b+2M) + T(b+M).
    A_k = (S_aug + T) * b
    B_k = -(S_aug * (B_aug + D_aug + M) + T * (D_aug - L))
    C_k = S_aug * a

    # Every quantity below is evaluated in the form that subtracts nothing it
    # need not (ported from frameup's kappa_quadratic, where the textbook forms
    # lost the root as b -> 0 -- a b of one rounding unit returned lambda = 0 --
    # and lost digits near b = -L, where fits sit; at paper 1's Pfam fits the old
    # forms were within 1e-13 of these).
    #
    # The discriminant: B_k^2 - 4 A_k C_k = (p - q + s)^2 + 4 s q with p = S a,
    # q = b (S + T), s = M (2S + T).  The completed square adds nonnegatives when
    # q > 0, the textbook form when q <= 0 (A_k <= 0 <= C_k), so for admissible
    # statistics it is never negative and never cancels.
    if b > 0:
        pp, qq, ss = S_aug * a, b * (S_aug + T), M * (2.0 * S_aug + T)
        disc = (pp - qq + ss) ** 2 + 4.0 * ss * qq
    else:
        disc = B_k * B_k - 4.0 * A_k * C_k
    if not disc >= 0 or (B_k <= 0 and -B_k + math.sqrt(max(disc, 0.0)) == 0):
        # Only inadmissible statistics (a negative count), or no data at all
        # under flat priors (every coefficient zero), get here.
        # Degenerate: fall back to conditioned MLE (no geometric prior)
        ins_new = max(B_aug, 1e-10) / max(S_aug + T, 1e-30)
        del_new = max(D_aug, 1e-10) / max(S_aug, 1e-30)
        return float(ins_new), float(max(del_new, ins_new + 1e-10))

    # The root in (0, 1) (eq:kappa-root), as 2C/(-B + sqrt(disc)) when B_k <= 0
    # and (-B - sqrt(disc))/(2A) when B_k > 0, so -B_k and sqrt(disc) always add.
    # The first form is also the root at A_k = 0 (-C/B), which the textbook form
    # cannot reach and the old code sent to the fallback estimator instead; and
    # B_k > 0 forces A_k < 0 for admissible statistics.
    sqrt_disc = math.sqrt(disc)
    if B_k <= 0:
        kappa = 2.0 * C_k / (-B_k + sqrt_disc)
    else:
        kappa = (-B_k - sqrt_disc) / (2.0 * A_k)

    # Clamp κ to valid range
    kappa = max(min(kappa, 1.0 - 1e-10), 1e-10)

    # Recover rates (eq:insrate-root).  mu = (B + D)/(S + kappa (S + T)), the
    # two stationarity conditions weighted by lambda and mu and added: equal to
    # (b + M/(1-kappa))/S at the root, but with no b ~ -L to cancel.
    del_new = (B_aug + D_aug) / max(S_aug + kappa * (S_aug + T), 1e-30)
    ins_new = kappa * del_new

    # Ensure λ > 0 and μ > λ (Phase 4 invariant)
    ins_new = max(ins_new, 1e-10)
    del_new = max(del_new, ins_new + 1e-10)

    return float(ins_new), float(del_new)


def m_step_indel_conditioned(B, D, S, T,
                             prior_alpha_lam=1.0, prior_alpha_mu=1.0,
                             prior_beta_lam=0.0, prior_beta_mu=0.0):
    """Closed-form ancestor-length-conditioned M-step, `eq:mstep-cond`.

    `tex/joint-vs-conditional.tex` gives it as

        λ̂ = max(0, E[B] + α_λ - 1) / (E[S] + T + β_λ)
        μ̂ = max(0, E[D] + α_μ - 1) / (E[S] + β_μ)

    which is the maximizer of the conditioned Q-function, a pure BDI
    exponential family. It is the joint objective with the two ancestor-length
    terms deleted: `L log κ + M log(1-κ)` expanded with κ = λ/μ turns
    `eq:ell1`'s `(B+L) log λ + (D-L-M) log μ + M log(μ-λ)` back into
    `B log λ + D log μ`, so this is the joint M-step at L = M = 0. That is the
    cheapest way to check it, **but only where B < D**: past that the
    conditioned estimator wants λ̂ > μ̂ and `m_step_indel_quadratic` clamps,
    returning λ = μ where this returns the two separately. Over 96 (B, D, S, T)
    settings the two agree to 0 where the guard cannot bind and differ in every
    case where it can, which is the function's whole reason to exist.

    **This is not the production fit and nothing in the training path calls
    it.** `m_step_indel_quadratic` is, and it solves the κ-quadratic precisely
    so that a fit returns μ > λ; `models/compiled.py` asserts that of its
    output in four places. Ian, 2026-12-30: "Fits should not return lambda>mu,
    that's why we have that quadratic that we solve to get kappa."

    What this one is for is the regime the joint model cannot express. At κ > 1
    the geometric(κ) prior on ancestor length is not normalizable, so P(x,y)
    does not exist, while `P_cond(x,y | |x|)` is well-defined for every κ > 0
    (`tex/irreversible.tex`). Hence **no μ > λ guard here**: the paper says
    this M-step "is unconstrained in λ and μ and permits λ̂ > μ̂ if the data
    support it", and adding the guard would reproduce exactly the defect that
    the existing fallback below `m_step_indel_quadratic`'s degeneracy test has,
    where the conditioned estimator is computed and then forced back into
    μ > λ.

    Three deliberate departures from that fallback, which is otherwise the same
    arithmetic:

    - the numerators are floored at **0**, as the paper writes them, not at
      1e-10. The clamp engages only for a sub-unit Gamma shape (Jeffreys at
      α = 1/2, Haldane at α → 0) together with few expected events, where the
      conditioned objective `c log λ - λ(S+T+β)` with c < 0 is decreasing on
      (0, ∞) and its supremum sits on the boundary. λ̂ = 0 is the honest answer
      there, and it is degenerate rather than useful.
    - the Gamma **rate** is per-rate, `β_λ` and `β_μ`, as `eq:mstep-cond`
      subscripts them. `body-mixdom.tex` shares one `β_{λμ}` across both and
      `IndelPrior` has a single `beta`, which is the special case
      `β_λ = β_μ`; passing one value to both reproduces it.
    - no ordering guard, as above.

    The denominators keep a 1e-30 floor, which the paper does not discuss: with
    flat priors and no data every term is zero, and 0/0 is not an answer. The
    numerator is zero there too, so the floor returns 0 rather than NaN.

    Args:
        B, D, S: BDI sufficient statistics, from `tkf91_stats_from_counts`.
        T: total BDI observation time, summed over pairs (Σ_p t_p). The
            equation writes a single branch length; for one pair they agree.
        prior_alpha_lam, prior_alpha_mu: Gamma shape parameters.
        prior_beta_lam, prior_beta_mu: Gamma rate parameters, one per rate.

    Returns:
        (ins_rate, del_rate), either of which may be the larger.
    """
    ins_new = max(0.0, B + prior_alpha_lam - 1.0) / max(S + T + prior_beta_lam,
                                                        1e-30)
    del_new = max(0.0, D + prior_alpha_mu - 1.0) / max(S + prior_beta_mu, 1e-30)
    return float(ins_new), float(del_new)


# --- Invariant check utilities (Phase 4) ---

def check_count_sanity(n_trans, label=""):
    """Warn if transition counts contain NaN or negative values."""
    import warnings
    import numpy as _np
    n = _np.asarray(n_trans)
    if _np.any(_np.isnan(n)):
        warnings.warn(f"NaN in transition counts {label}")
    if _np.any(n < -1e-10):
        warnings.warn(f"Negative transition counts {label}: min={n.min():.6g}")
