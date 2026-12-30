"""Tests for TKF parameter computations."""

import jax.numpy as jnp
import pytest
from tkfmixdom.jax.core.params import (
    tkf_alpha, tkf_beta, tkf_gamma, tkf_kappa,
    tkf91_trans, tkf92_trans,
)
from tkfmixdom.jax.core.bdi import score_derivatives


def test_alpha_basic():
    assert jnp.isclose(tkf_alpha(0.2, 0.0), 1.0)
    assert jnp.isclose(tkf_alpha(0.2, 1.0), jnp.exp(-0.2))


def test_beta_zero_time():
    assert jnp.isclose(tkf_beta(0.1, 0.2, 0.0), 0.0, atol=1e-6)


def test_kappa():
    assert jnp.isclose(tkf_kappa(0.1, 0.2), 0.5)


def test_tkf91_rows_sum_to_one():
    tau = tkf91_trans(0.1, 0.2, 1.0)
    for i in range(4):  # S, M, I, D (not E)
        assert jnp.isclose(tau[i].sum(), 1.0, atol=1e-6), f"Row {i} sums to {tau[i].sum()}"
    assert jnp.isclose(tau[4].sum(), 0.0, atol=1e-6)  # E row


def test_tkf92_rows_sum_to_one():
    tau = tkf92_trans(0.1, 0.2, 1.0, 0.3)
    for i in range(4):
        assert jnp.isclose(tau[i].sum(), 1.0, atol=1e-6), f"Row {i} sums to {tau[i].sum()}"


def test_tkf92_reduces_to_tkf91():
    """With ext=0, TKF92 should equal TKF91."""
    tau91 = tkf91_trans(0.1, 0.2, 1.0)
    tau92 = tkf92_trans(0.1, 0.2, 1.0, 0.0)
    assert jnp.allclose(tau91, tau92, atol=1e-6)


def test_transition_probability_sums():
    """BDI transition probability should sum to 1."""
    ins_rate, del_rate, t = 0.1, 0.2, 1.0
    alpha = tkf_alpha(del_rate, t)
    beta = tkf_beta(ins_rate, del_rate, t)
    gamma = tkf_gamma(ins_rate, del_rate, t)

    # P(n|1) = alpha(1-beta)beta^{n-1} + (1-alpha)((1-gamma)delta_{n=0} + gamma(1-beta)beta^{n-1})
    # Sum for n=0: (1-alpha)(1-gamma)
    # Sum for n>=1: (alpha + (1-alpha)*gamma) * 1 (geometric sum)
    total = (1 - alpha) * (1 - gamma) + (alpha + (1 - alpha) * gamma)
    assert jnp.isclose(total, 1.0, atol=1e-6)


def test_score_derivatives_finite_diff():
    """Check score derivatives against finite differences."""
    ins_rate, del_rate, t = 0.15, 0.25, 1.5
    eps = 1e-5

    derivs = score_derivatives(ins_rate, del_rate, t)

    # Check d(log beta)/d(lambda) by finite diff
    beta_plus = tkf_beta(ins_rate + eps, del_rate, t)
    beta_minus = tkf_beta(ins_rate - eps, del_rate, t)
    fd = (jnp.log(beta_plus) - jnp.log(beta_minus)) / (2 * eps)
    analytic = derivs['log_beta'][0]
    assert jnp.isclose(fd, analytic, rtol=1e-3), f"d(log beta)/d(lambda): fd={fd}, analytic={analytic}"

    # Check d(log beta)/d(mu) by finite diff
    beta_plus = tkf_beta(ins_rate, del_rate + eps, t)
    beta_minus = tkf_beta(ins_rate, del_rate - eps, t)
    fd = (jnp.log(beta_plus) - jnp.log(beta_minus)) / (2 * eps)
    analytic = derivs['log_beta'][1]
    assert jnp.isclose(fd, analytic, rtol=1e-3), f"d(log beta)/d(mu): fd={fd}, analytic={analytic}"


def test_conservation_law():
    """E[B] - E[D] should equal j - i via bdi_stats_from_counts."""
    from tkfmixdom.jax.core.bdi import bdi_stats_from_counts
    from tkfmixdom.jax.core.params import S, M, I, D, E as EE
    import numpy as np

    ins_rate, del_rate, t = 0.1, 0.2, 1.0

    # Synthetic transition counts for a 1->1 alignment (j-i = 0)
    n_trans = np.zeros((5, 5))
    n_trans[S, M] = 1.0   # S -> M (start)
    n_trans[M, EE] = 1.0  # M -> E (end)

    T = t * 1.0  # one mortal link
    E_B, E_D, E_S = bdi_stats_from_counts(
        jnp.array(n_trans), ins_rate, del_rate, t, T=T)

    assert jnp.isclose(E_B - E_D, 0.0, atol=1e-4), f"E[B]-E[D]={E_B - E_D}, expected 0"
    assert E_S > 0, "E[S] should be positive"


class TestLambdaAboveMuIsRefused:
    """The joint Pair HMMs and the Singlet HMM assume the ancestor's equilibrium.

    All four carry a `(1 - kappa)` factor into End, kappa = lambda/mu being the
    success probability of the ancestor's own geometric length distribution.
    Past kappa = 1 that factor is negative while every row still sums to 1, so
    the result is a signed measure that nothing downstream can tell from a
    distribution. Ian, 2026-12-30: "the pair hmm (which assumes a stationary
    distribution) should refuse lambda>mu", and "lambda=mu shouldn't refuse,
    only lambda>mu".
    """

    EXTS = jnp.array([0.7])
    WEIGHTS = jnp.array([1.0])

    def builders(self):
        from tkfmixdom.jax.core.params import (mixfrag_singlet_trans,
                                               mixfrag_trans)
        return [
            ('tkf91_trans', lambda l, m: tkf91_trans(l, m, 1.0)),
            ('tkf92_trans', lambda l, m: tkf92_trans(l, m, 1.0, 0.7)),
            ('mixfrag_trans',
             lambda l, m: mixfrag_trans(l, m, 1.0, self.EXTS, self.WEIGHTS)),
            ('mixfrag_singlet_trans',
             lambda l, m: mixfrag_singlet_trans(l, m, self.EXTS, self.WEIGHTS)),
        ]

    def test_every_builder_refuses(self):
        for name, build in self.builders():
            with pytest.raises(ValueError, match='exceeds the deletion rate'):
                build(0.05, 0.03)

    def test_equal_rates_are_allowed_and_give_a_zero_end_column(self):
        """kappa = 1 is degenerate but representable, so it is not refused.

        There the factor is exactly zero rather than negative: the End column
        vanishes, the chain never terminates, and a DP over it returns log 0,
        which the reference reports as its -1e30 sentinel. That is an honest
        answer to an improper model, and the conformance vectors and the
        equal-rate tests depend on getting it rather than an exception.
        """
        for name, build in self.builders():
            tau = build(0.05, 0.05)
            assert jnp.allclose(tau[:, 4], 0.0), (
                f'{name}: the End column is not zero at kappa = 1')
            assert jnp.isfinite(tau).all(), f'{name}: not finite at kappa = 1'

    def test_the_predicate_is_strict_with_no_epsilon(self):
        """One ulp above is refused; one ulp below and exactly equal are not.

        The line is drawn where the entries actually go negative, so there is
        no tolerance band. A guard with an epsilon would refuse a band of
        admissible models to spare a boundary that is already well-defined.
        """
        mu = 0.05
        just_above = jnp.nextafter(jnp.float64(mu), jnp.float64(1.0))
        just_below = jnp.nextafter(jnp.float64(mu), jnp.float64(0.0))
        assert float(just_above) > mu > float(just_below)

        for name, build in self.builders():
            with pytest.raises(ValueError):
                build(float(just_above), mu)
            build(mu, mu)
            build(float(just_below), mu)

    def test_the_transducer_is_not_refused(self):
        """`tkf91_trans_cond` divides the geometric prior out and stays open.

        Ian, 2026-12-30: "only for the pair hmm, not for the WFST". The
        conditioned transducer has no kappa in it at all, so what fails past
        kappa = 1 is the ancestor's equilibrium and not the process conditioned
        on the ancestor. That route stays available in exactly the regime the
        joint one now refuses, which is what makes the refusal a redirection
        rather than a dead end.
        """
        from tkfmixdom.jax.core.params import tkf91_trans_cond

        for lam, mu in ((0.05, 0.03), (0.05, 0.05), (0.03, 0.05), (5.0, 0.05)):
            tau = tkf91_trans_cond(lam, mu, 1.0)
            assert jnp.isfinite(tau).all(), f'not finite at lambda={lam}, mu={mu}'
            assert (tau >= 0.0).all(), (
                f'the transducer went negative at lambda={lam}, mu={mu}, which '
                f'would mean it carries the equilibrium factor after all')

    def test_a_traced_rate_passes_through_unchecked(self):
        """The hole the check cannot close, pinned so it is not mistaken for safety.

        `tkf92_trans` runs under `vmap` and `jit` in `train/tkf92_svi_bw.py`,
        where the rates are tracers and no value exists to compare: a Python
        `if` on one raises `ConcretizationTypeError` rather than deciding
        anything. A traced call therefore builds the matrix whatever the rates
        are. Every caller that reaches these builders with concrete rates is
        covered, which is every caller that can be, and this test records that
        the jitted path is not.
        """
        import jax

        jitted = jax.jit(lambda lam, mu: tkf91_trans(lam, mu, 1.0))
        tau = jitted(0.05, 0.03)
        assert jnp.isfinite(tau).all()
        # The value it returns is exactly the signed measure the concrete path
        # refuses, which is why this is recorded rather than relied upon.
        assert float(tau[:, 4].min()) < 0.0

    def test_the_refusal_names_the_route_that_stays_open(self):
        """An error that only forbids leaves the caller stuck.

        At kappa > 1 the conditioned likelihood is well-defined
        (`tex/irreversible.tex`), so the message points at it rather than
        implying the regime is unmodellable.
        """
        with pytest.raises(ValueError) as excinfo:
            tkf91_trans(0.05, 0.03, 1.0)
        message = str(excinfo.value)
        assert 'tkf91_trans_cond' in message
        assert 'm_step_indel_conditioned' in message
        assert 'lambda == mu is' in message


def test_no_trainer_defaults_to_the_improper_point():
    """No trainer's default rates may sit at kappa = 1.

    kappa = lambda/mu, and at kappa = 1 every `tau[., E]` is
    `(1 - beta)(1 - kappa) = 0`: the chain never terminates and the indel
    likelihood is log 0. `svi_bw_tkf92` and `svi_bw_mixfrag` both defaulted to
    `init_lam = init_mu = 0.05`, and because the joint matrix floors its log at
    1e-30, a caller who omitted the inits got a finite, meaningless first
    E-step rather than an error. Both now default to mu = 0.051, which is
    kappa = 0.980, the kappa of both committed reference fits.

    Checked by introspection over every trainer that takes a rate pair, so a
    new one cannot arrive on the boundary. Equal rates remain legal at the
    matrix builders, which refuse only lambda > mu; this is about where a fit
    starts, not about what the model permits.
    """
    import importlib
    import inspect

    # (module, function) for every entrypoint that takes a default rate pair.
    trainers = [
        ('tkfmixdom.jax.train.tkf92_svi_bw', 'svi_bw_tkf92'),
        ('tkfmixdom.jax.train.mixfrag_svi_bw', 'svi_bw_mixfrag'),
    ]
    checked = 0
    for mod_name, fn_name in trainers:
        fn = getattr(importlib.import_module(mod_name), fn_name)
        params = inspect.signature(fn).parameters
        lam, mu = params.get('init_lam'), params.get('init_mu')
        assert lam is not None and mu is not None, (
            f'{fn_name} no longer takes init_lam and init_mu; update this test '
            f'rather than deleting it')
        lam, mu = lam.default, mu.default
        assert lam is not inspect.Parameter.empty, f'{fn_name}: init_lam has no default'
        assert mu is not inspect.Parameter.empty, f'{fn_name}: init_mu has no default'
        checked += 1
        assert lam < mu, (
            f'{fn_name} defaults to init_lam={lam}, init_mu={mu}, which is '
            f'kappa = {lam / mu if mu else float("inf")}. At kappa >= 1 the '
            f'model is improper and the first E-step is meaningless rather '
            f'than an error, the joint matrix flooring its log at 1e-30.')

    assert checked == len(trainers)
