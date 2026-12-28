"""Phase 3 of the Adam/SVI-BW unification refactor: the EM/score-function
identity GATE test.

The identity:
    ∇_θ log P(data | θ) |_{θ=θ_old} = ∇_θ Q(θ; θ_old) |_{θ=θ_old}

For each model in {TKF91, TKF91_cond, TKF92, MixDom1} (2D), we:
  1. Pick θ_old. Run E-step → δ (suff stats).
  2. Compute g_via_Q  = jax.grad(expected_ll)(θ; δ) at θ = θ_old.
  3. Compute g_via_FB = jax.grad(observed_ll)(θ_old) by direct
     autograd-through-FB (the slow but unambiguous reference).
  4. Assert g_via_Q == g_via_FB per-parameter at rtol=1e-5, atol=1e-5.

Tight tolerance is non-negotiable. **If any assertion fails, do NOT
relax the tolerance — surface the discrepancy as an analytic-formula
bug** (this is the rule-4 "no silent ad-hoc fallback" guarantee).

Coverage (chi-related parameters; see "Skipped axes" below):
  - TKF91 (n_dom = n_frag = 1, no fragment ext)
  - TKF92 (n_dom = n_frag = 1, ext > 0)
  - MixDom1 (n_dom > 1, n_frag ≥ 1, no site classes)
  - λ ≈ μ regimes (close, NOT exactly equal — common in practice for
    longer sequences) to flush out clamp-fallback regressions in the
    L'Hôpital path.

Skipped axes (with reason):
  - Q (the substitution rate matrix). `transition_matrix`
    symmetrizes Q internally before `eigh`, producing a different
    directional derivative than HR analytic (which assumes Q is
    "free" with no symmetrize coupling). This is a parameterization
    mismatch, NOT an EM identity violation. The MixDom2
    (class_S_exch, class_pis) parameterization avoids it entirely;
    Q-gradient correctness is also pinned by test_vjp.py at machine
    precision via the custom_vjp's HR analytic path.
  - π (equilibrium distribution): same parameterization issue as Q,
    plus simplex Jacobian subtleties. Deferred to MixDom2 tests.
  - t (evolutionary time): CTMC bridge latent measure depends on t
    (longer t → larger support), so the standard score identity on
    a fixed support doesn't directly apply. The production Adam
    path doesn't differentiate t (per-pair t is data-derived).
  - JC69-like Q (degenerate eigenvalues) was attempted but breaks
    autograd-through-eigh in the FB reference — that's an HR
    `safe_diff` numerical-stability concern handled by HR-specific
    tests, separate from the EM identity gate.

NOT covered in this commit (explicit follow-up):
  - MixDom2 (per-class HR + classdist + linear-π) — needs a single-pair
    e_step helper that produces the dict suff-stats (class_match_counts,
    class_insert_counts, class_delete_counts, class_W, class_U,
    classdist_counts) separately. MixDom2 gradients are also pinned by
    the existing test_vjp.py / test_constrained_vjp.py custom_vjp tests
    at machine precision; a unified Phase-3-style test will land in a
    sub-phase once the single-pair helper exists.
  - 1D constrained DP variants. Same formula; different DP. Adds
    after the 2D gate is green.
"""
import pytest
import numpy as np
import jax
import jax.numpy as jnp

from tkfmixdom.jax.train.likelihood import (
    e_step, observed_ll, expected_ll, substitution_suffstats,
)
from tkfmixdom.jax.core.ctmc import transition_matrix
from tkfmixdom.jax.core.params import S, M, I, D, E, tkf91_trans, tkf92_trans
from tkfmixdom.jax.dp.hmm import forward_backward_2d, safe_log
from tkfmixdom.jax.models.mixdom import build_nested_trans, state_types as mixdom_state_types


def _autograd_log_prob_2d(model, params, x, y):
    """Reference observed log-likelihood: direct
    `transition_matrix` + `forward_backward_2d` + jax autograd.

    This BYPASSES the `observed_ll` custom_vjp wrappers, which by
    design return None for Q/π gradients (their custom_vjp routes Q
    through the HR analytic path). To compute the autograd-through-FB
    reference for ALL parameters including Q and π, we need a function
    where every parameter enters analytically without a custom_vjp
    short-circuit. That's what this reference does.

    Slow (autograd through FB + eigh + expm chain), unambiguous, and
    only used inside the Phase 3 gate test — never in production.
    """
    Q, pi = params['Q'], params['pi']
    t = params['t']
    sub = transition_matrix(Q, t)
    x_jnp, y_jnp = jnp.asarray(x), jnp.asarray(y)
    if model in ('tkf91', 'tkf91_cond'):
        tau = tkf91_trans(params['ins_rate'], params['del_rate'], t)
        st = jnp.array([S, M, I, D, E])
    elif model == 'tkf92':
        tau = tkf92_trans(params['ins_rate'], params['del_rate'], t, params['ext'])
        st = jnp.array([S, M, I, D, E])
    elif model == 'mixdom':
        tau, _ = build_nested_trans(
            params['main_ins'], params['main_del'], t,
            jnp.asarray(params['dom_ins']), jnp.asarray(params['dom_del']),
            jnp.asarray(params['dom_weights']),
            jnp.asarray(params['frag_weights']),
            jnp.asarray(params['ext_rates']))
        K = jnp.asarray(params['dom_ins']).shape[0]
        F = jnp.asarray(params['frag_weights']).shape[1]
        st = mixdom_state_types(K, F)
    else:
        raise ValueError(f"Unknown model: {model}")
    log_prob, _, _ = forward_backward_2d(
        safe_log(tau), st, x_jnp, y_jnp, sub, pi)
    return log_prob


# ----------------------------------------------------------------------
# Test fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def generic_Q_pi():
    """A generic non-degenerate Q matrix (A=4, asymmetric rates,
    distinct eigenvalues).

    JC69 has degenerate eigenvalues which break autograd-through-eigh
    in the Q-gradient reference. The EM identity is tested at a
    non-degenerate Q here; HR's safe_diff/L'Hôpital branch at near-
    degenerate eigenvalues is a separate concern (covered by HR-
    specific stability tests, not the identity test itself).
    """
    rng = np.random.RandomState(7)
    A = 4
    pi = rng.dirichlet(np.ones(A) * 2.0)
    pi = jnp.asarray(pi)
    # Build a reversible Q via S * pi where S is symmetric with
    # asymmetric off-diagonal entries → distinct eigenvalues.
    S = rng.gamma(2.0, 1.0, (A, A))
    S = (S + S.T) / 2
    np.fill_diagonal(S, 0.0)
    Q_np = S * np.asarray(pi)[None, :]
    np.fill_diagonal(Q_np, 0.0)
    Q_np -= np.diag(Q_np.sum(axis=1))
    return jnp.asarray(Q_np), pi


@pytest.fixture
def seqs_long_enough():
    """Sequences long enough that the FB has non-trivial latent
    distribution (so suff stats are exercised)."""
    return (jnp.array([0, 1, 2, 0, 3, 1, 2, 0, 1, 2]),
            jnp.array([0, 1, 3, 0, 2, 1, 0, 2]))


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _match_count_matrix(match_pairs, A):
    """Aggregate match_pairs (list of (a, b, weight)) into an (A, A)
    posterior match-count matrix. Returns a numpy array (constant
    suff-stat input to the test's Q-function — does NOT trace through
    JAX)."""
    mc = np.zeros((A, A), dtype=np.float64)
    if match_pairs:
        mp = np.asarray(match_pairs)
        anc = mp[:, 0].astype(int)
        desc = mp[:, 1].astype(int)
        weights = mp[:, 2].astype(np.float64)
        np.add.at(mc, (anc, desc), weights)
    return mc


def _q_match_count_form_mixdom2(params, n_trans, ss):
    """Match-count Q-function for MixDom2 (Phase 5b t-axis pin).

    Per-class form:
        Σ_c Σ_{a,b} class_match_counts[c, a, b] · log M_c{ab}(t)
        + Σ_c Σ_a   V_c[c, a] · log π_c[a]                (linear-π)
        + Σ_{d,f,c} classdist_counts[d,f,c] · log classdist[d,f,c]
        + chi term

    Mirrors `_q_match_count_form` (single-Q) but per-class. Validates
    EM identity for class_S_exch, class_pis, classdist, classdist, t,
    and chi axes simultaneously — no skips.
    """
    from tkfmixdom.jax.train.vjp import _chi_weighted_loglik
    from tkfmixdom.jax.core.ctmc import build_Q_from_S_pi

    class_S_exch = jnp.asarray(params['class_S_exch'])         # (C, A, A)
    class_pis = jnp.asarray(params['class_pis'])               # (C, A)
    classdist = jnp.asarray(params['classdist'])               # (D, F, C)
    t = jnp.asarray(params['t'])

    # Chi term — same as expected_ll for MixDom2.
    q_struct = _chi_weighted_loglik(
        params['main_ins'], params['main_del'], t,
        jnp.asarray(params['dom_ins']), jnp.asarray(params['dom_del']),
        jnp.asarray(params['dom_weights']),
        jnp.asarray(params['frag_weights']),
        jnp.asarray(params['ext_rates']),
        n_trans)

    # Per-class M_c(t) = exp(t Q_c) where Q_c = S_c · π_c.
    class_Qs = jax.vmap(build_Q_from_S_pi)(class_S_exch, class_pis)  # (C, A, A)
    class_subs = jax.vmap(lambda Q: transition_matrix(Q, t))(class_Qs)
    log_class_subs = jnp.log(jnp.maximum(class_subs, 1e-30))    # (C, A, A)
    class_mc = jnp.asarray(ss['class_match_counts'])           # (C, A, A)
    q_subst = jnp.sum(class_mc * log_class_subs)

    # Linear-π per class: V_c[c, a] = match_anc + insert + delete (per c)
    V_c = (jnp.asarray(ss['class_match_counts']).sum(axis=-1)   # (C, A)
           + jnp.asarray(ss['class_insert_counts'])
           + jnp.asarray(ss['class_delete_counts']))
    q_pi = jnp.sum(V_c * jnp.log(jnp.maximum(class_pis, 1e-30)))

    # Classdist
    cd_counts = jnp.asarray(ss['classdist_counts'])            # (D, F, C)
    q_classdist = jnp.sum(cd_counts * jnp.log(jnp.maximum(classdist, 1e-30)))

    return q_struct + q_subst + q_pi + q_classdist


def _q_match_count_form(model, params, n_trans, ss, A):
    """Phase 5b match-count Q-function: instead of the HR-analytic form
    `Σ U log Q + Σ W Q_diag` (which integrates U(t), W(t) over t and
    bakes t in at the E-step, leaving the Q-function t-independent on
    the substitution side), this form keeps `M(t) = exp(tQ)` as a JAX
    trace and uses the per-pair-weighted observed-substitution form

        Σ_{a,b} match_count[a,b] · log M_{ab}(t).

    By the EM identity at θ = θ_old, match_count_θ_old · ∂_θ log M(t)
    = ∂_θ (substitution part of log P), so this form's gradient
    matches autograd-through-FB on every axis — including t, which the
    HR form structurally cannot. It is the correct Q-function for the
    full-axis EM identity test.

    The HR and match-count forms have IDENTICAL gradients at θ=θ_old
    on the Q axis (proof: differentiate Σ mc · log M(t) wrt Q and use
    the matrix-exponential VJP — equivalent to ∂U log Q + ∂W Q_diag
    at the saddle). So replacing HR with match-count for the test
    doesn't change the chi/Q/π pins; it just adds the t pin.
    """
    Q = jnp.asarray(params['Q'])
    pi = jnp.asarray(params['pi'])
    t = jnp.asarray(params['t'])

    # Chi term — identical to expected_ll's q_struct.
    if model in ('tkf91', 'tkf91_cond'):
        tau = tkf91_trans(params['ins_rate'], params['del_rate'], t)
        q_struct = jnp.sum(n_trans * safe_log(tau))
    elif model == 'tkf92':
        tau = tkf92_trans(params['ins_rate'], params['del_rate'], t,
                          params['ext'])
        q_struct = jnp.sum(n_trans * safe_log(tau))
    elif model == 'mixdom':
        from tkfmixdom.jax.train.vjp import _chi_weighted_loglik
        q_struct = _chi_weighted_loglik(
            params['main_ins'], params['main_del'], t,
            jnp.asarray(params['dom_ins']), jnp.asarray(params['dom_del']),
            jnp.asarray(params['dom_weights']),
            jnp.asarray(params['frag_weights']),
            jnp.asarray(params['ext_rates']),
            n_trans)
    else:
        raise ValueError(f"Unknown model: {model}")

    # Substitution: match-count form. M(t) = exp(tQ) keeps t as a JAX
    # trace; the resulting ∂q/∂t includes the substitution-side
    # contribution Σ mc · (QM)_{ab} / M_{ab} that HR-form lacks.
    M = transition_matrix(Q, t)
    log_M = jnp.log(jnp.maximum(M, 1e-30))
    mc = _match_count_matrix(ss['match_pairs'], A)
    q_subst = jnp.sum(jnp.asarray(mc) * log_M)

    # Linear-π term — V[a] · log π[a] (same as expected_ll's pi_obs branch).
    V = (jnp.asarray(ss['pi_obs_counts']['match_anc_count'])
         + jnp.asarray(ss['pi_obs_counts']['insert_count'])
         + jnp.asarray(ss['pi_obs_counts']['delete_count']))
    q_pi = jnp.sum(V * jnp.log(jnp.maximum(pi, 1e-30)))

    return q_struct + q_subst + q_pi


def _assert_grads_match(g_via_Q, g_via_FB, name, rtol=1e-5, atol=1e-5,
                         skip_keys=()):
    """Assert that two pytrees of gradients agree at tight tolerance.

    Both arguments are pytrees keyed by parameter name. We iterate keys
    and assert per-key. Failures are reported with the parameter name
    AND the maximum absolute discrepancy, so a regression is easy to
    localise.

    `skip_keys` lets the caller exclude specific keys (e.g. 'pi' which
    has the simplex-Jacobian subtlety on the autograd-through-eigh
    side that confounds a direct comparison without further care).
    """
    for k in g_via_Q:
        if k in skip_keys:
            continue
        assert k in g_via_FB, f"Param {k} missing from g_via_FB"
        a = np.asarray(g_via_Q[k])
        b = np.asarray(g_via_FB[k])
        np.testing.assert_allclose(
            a, b, rtol=rtol, atol=atol,
            err_msg=(f"[{name}] EM/score identity violated at param "
                     f"`{k}`: max |Δ| = {np.max(np.abs(a - b)):.3e}, "
                     f"rtol={rtol}. **Do NOT relax this tolerance — "
                     f"this indicates an analytic-formula bug.**"))


# ----------------------------------------------------------------------
# TKF91
# ----------------------------------------------------------------------

class TestEMIdentityTKF91:

    @pytest.mark.parametrize("lam,mu,label", [
        (0.05, 0.07, "generic"),                   # |1-κ| = 0.29, generic regime
        (0.099, 0.10, "near_equal_above_thresh"),  # |1-κ| = 1e-2, general path
        (0.0999, 0.10, "thresh_edge"),             # |1-κ| = 1e-3, just above L'Hôpital cutoff
        (0.099999, 0.10, "below_thresh"),          # |1-κ| = 1e-5, triggers L'Hôpital
    ])
    def test_em_identity_lambda_mu(self, lam, mu, label, generic_Q_pi, seqs_long_enough):
        """The EM/score identity must hold across all regimes of |1-κ|.

        This catches any silent clamp-fallback or epsilon-perturbation
        in the L'Hôpital limit of the chi-build at λ ≈ μ. Including
        regimes both above and below `EQUAL_RATE_THRESHOLD` (1e-4)
        forces both code branches in tkf_alpha/beta/gamma/kappa to
        agree with the FB-autograd reference.
        """
        Q, pi = generic_Q_pi
        x, y = seqs_long_enough
        params = {'ins_rate': lam, 'del_rate': mu, 't': 1.0,
                  'Q': Q, 'pi': pi}

        # E-step → suff stats
        _, n_trans, ss = e_step('tkf91', params, x, y)

        # ---- Gradient via match-count form Q-function (Phase 5b) ----
        # Match-count form keeps M(t) traced so ∂_t includes the
        # substitution-side contribution. By EM identity at θ=θ_old,
        # gradient matches autograd-through-FB on all axes including t.
        A = int(np.asarray(Q).shape[0])
        def q_fn(p):
            return _q_match_count_form('tkf91', p, n_trans, ss, A)
        g_via_Q = jax.grad(q_fn)(params)

        # ---- Gradient via direct autograd-through-FB (bypasses
        #      observed_ll's custom_vjp, which returns None for Q/π) ----
        def lp_fn(p):
            return _autograd_log_prob_2d('tkf91', p, x, y)
        g_via_FB = jax.grad(lp_fn)(params)

        # All axes lifted (Phase 5.6 Sub-phase A: Q/π via Padé;
        # Phase 5b: t via match-count Q-function).
        _assert_grads_match(g_via_Q, g_via_FB,
                             name=f"TKF91[{label}]")


# ----------------------------------------------------------------------
# TKF92
# ----------------------------------------------------------------------

class TestEMIdentityTKF92:

    @pytest.mark.parametrize("lam,mu,ext,label", [
        (0.05, 0.07, 0.3, "generic_ext_03"),
        (0.099, 0.10, 0.5, "near_equal_ext_05"),
        (0.099999, 0.10, 0.7, "below_thresh_ext_07"),
    ])
    def test_em_identity_lambda_mu_ext(self, lam, mu, ext, label,
                                          generic_Q_pi, seqs_long_enough):
        Q, pi = generic_Q_pi
        x, y = seqs_long_enough
        params = {'ins_rate': lam, 'del_rate': mu, 'ext': ext, 't': 1.0,
                  'Q': Q, 'pi': pi}

        _, n_trans, ss = e_step('tkf92', params, x, y)

        # Phase 5b: match-count Q-function — all axes including t pinned.
        A = int(np.asarray(Q).shape[0])
        def q_fn(p):
            return _q_match_count_form('tkf92', p, n_trans, ss, A)
        g_via_Q = jax.grad(q_fn)(params)

        def lp_fn(p):
            return _autograd_log_prob_2d('tkf92', p, x, y)
        g_via_FB = jax.grad(lp_fn)(params)

        _assert_grads_match(g_via_Q, g_via_FB,
                             name=f"TKF92[{label}]")


# ----------------------------------------------------------------------
# MixDom1
# ----------------------------------------------------------------------

class TestEMIdentityMixDom1:

    def _mixdom1_params(self, generic_Q_pi, scenario):
        """Per-domain rates with controlled |1-κ| regimes per domain.

        scenario='generic'    : both domains far from κ=1.
        scenario='one_near'   : one domain near κ=1 (|1-κ|=1e-2),
                                 other generic.
        scenario='one_below'  : one domain below threshold
                                 (|1-κ|=1e-5), other generic. Stresses
                                 per-domain L'Hôpital paths
                                 independently.
        """
        Q, pi = generic_Q_pi
        if scenario == "generic":
            dom_ins, dom_del = np.array([0.04, 0.06]), np.array([0.08, 0.10])
        elif scenario == "one_near":
            dom_ins, dom_del = np.array([0.099, 0.06]), np.array([0.10, 0.10])
        elif scenario == "one_below":
            dom_ins, dom_del = np.array([0.099999, 0.06]), np.array([0.10, 0.10])
        else:
            raise ValueError(scenario)
        return {
            'main_ins': 0.05, 'main_del': 0.10, 't': 1.0,
            'dom_ins': dom_ins,
            'dom_del': dom_del,
            'dom_weights': np.array([0.6, 0.4]),
            'frag_weights': np.array([[1.0], [1.0]]),
            'ext_rates': np.array([[0.3], [0.4]]),
            'Q': Q, 'pi': pi,
        }

    @pytest.mark.parametrize("scenario", ["generic", "one_near", "one_below"])
    def test_em_identity_mixdom1_per_domain_regimes(self, scenario, generic_Q_pi, seqs_long_enough):
        params = self._mixdom1_params(generic_Q_pi, scenario)
        Q, pi = generic_Q_pi
        x, y = seqs_long_enough

        _, n_trans, ss = e_step('mixdom', params, x, y)

        # Phase 5b: match-count Q-function — all axes including t pinned.
        A = int(np.asarray(Q).shape[0])
        def q_fn(p):
            return _q_match_count_form('mixdom', p, n_trans, ss, A)
        g_via_Q = jax.grad(q_fn)(params)

        def lp_fn(p):
            return _autograd_log_prob_2d('mixdom', p, x, y)
        g_via_FB = jax.grad(lp_fn)(params)

        _assert_grads_match(g_via_Q, g_via_FB,
                             name=f"MixDom1[{scenario}]")


# ----------------------------------------------------------------------
# MixDom2 (per-fragment site-class mixture)
# ----------------------------------------------------------------------

def _autograd_log_prob_mixdom2_2d(params, x, y):
    """Reference observed log P for MixDom2: builds chi + per-class P_c
    + per-class emit + forward_backward_2d, no custom_vjp wrapper.

    The (class_S_exch, class_pis) parameterization avoids the symmetrize
    confounder that affects single-Q TKF91/TKF92/MixDom1 (Q_c is built
    algebraically from class_S_exch and class_pis without
    symmetrization). The eigh in `_build_class_subs` operates on a
    genuinely-symmetric input so its gradient w.r.t. class_S_exch and
    class_pis is well-defined.
    """
    from tkfmixdom.jax.dp.hmm import pair_hmm_emissions_per_class
    from tkfmixdom.jax.train.vjp import _build_class_subs as _bcs

    n_dom = jnp.asarray(params['dom_ins']).shape[0]
    n_frag = jnp.asarray(params['frag_weights']).shape[1]
    t = params['t']
    chi, _ = build_nested_trans(
        params['main_ins'], params['main_del'], t,
        jnp.asarray(params['dom_ins']), jnp.asarray(params['dom_del']),
        jnp.asarray(params['dom_weights']),
        jnp.asarray(params['frag_weights']),
        jnp.asarray(params['ext_rates']))
    log_chi = safe_log(chi)
    st = mixdom_state_types(n_dom, n_frag)

    class_subs = _bcs(
        jnp.asarray(params['class_S_exch']),
        jnp.asarray(params['class_pis']),
        t)
    log_emit = pair_hmm_emissions_per_class(
        st, jnp.asarray(x), jnp.asarray(y),
        class_subs,
        jnp.asarray(params['class_pis']),
        jnp.asarray(params['classdist']),
        n_dom, n_frag)
    log_prob, _, _ = forward_backward_2d(
        log_chi, st, jnp.asarray(x), jnp.asarray(y),
        sub_matrix=jnp.eye(1), pi=jnp.ones(1),
        log_emit_table=log_emit)
    return log_prob


class TestEMIdentityMixDom2:
    """Phase 3.5: chi-related + classdist EM identity for MixDom2.

    The (class_S_exch, class_pis) parameterization is the natural one
    for MixDom2; the INNER `_build_class_subs` uses
    `transition_matrix(Q_c, t)` per class. After Phase 5.6 Sub-phase A
    (Padé), `transition_matrix` no longer symmetrises, so autograd ∂Q_c
    matches HR-analytic ∂Q_c — class_S_exch and class_pis skips lifted.

    The `t` skip remains pending Phase 5b (chi-side d_t in the wrapper
    bwds).

    The classdist axis enters `pair_hmm_emissions_per_class` directly,
    not through the eigh path; the EM identity for classdist already
    held independently and continues to.
    """

    def _params(self, n_dom=2, n_frag=2, n_classes=3, A=4, seed=11):
        rng = np.random.RandomState(seed)
        S = rng.gamma(2.0, 1.0, (n_classes, A, A))
        S = (S + np.transpose(S, (0, 2, 1))) / 2
        for c in range(n_classes):
            np.fill_diagonal(S[c], 0.0)
        pis = np.stack([rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_classes)])
        cd = np.stack(
            [[rng.dirichlet(np.ones(n_classes) * 2.0) for _ in range(n_frag)]
             for _ in range(n_dom)])
        return {
            'main_ins': 0.05, 'main_del': 0.10, 't': 1.0,
            'dom_ins': np.array([0.06, 0.07]),
            'dom_del': np.array([0.11, 0.13]),
            'dom_weights': np.array([0.6, 0.4]),
            'frag_weights': np.array([[0.6, 0.4], [0.5, 0.5]]),
            'ext_rates': np.array([[0.3, 0.2], [0.4, 0.1]]),
            'class_S_exch': S,
            'class_pis': pis,
            'classdist': cd,
        }

    def test_em_identity_mixdom2_full_axis(self, seqs_long_enough):
        params = self._params()
        x, y = seqs_long_enough

        # E-step → δ
        _, n_trans, ss = e_step('mixdom2', params, x, y)

        # Phase 5b: match-count Q-function for MixDom2 — all axes
        # including t pinned (per-class M_c(t) keeps t traced).
        def q_fn(p):
            return _q_match_count_form_mixdom2(p, n_trans, ss)
        g_via_Q = jax.grad(q_fn)(params)

        # Gradient via direct autograd-through-FB (no custom_vjp wrapper).
        def lp_fn(p):
            return _autograd_log_prob_mixdom2_2d(p, x, y)
        g_via_FB = jax.grad(lp_fn)(params)

        _assert_grads_match(g_via_Q, g_via_FB,
                             name="MixDom2[full]")


# ----------------------------------------------------------------------
# Phase 5.5 / observation_counts_2d-fix follow-up:
# EM identity for the (S_upper, log_pi_logits) parameterization.
#
# This is the parameterization Adam (Phase 5) would use for MixDom1's
# substitution Q if it differentiated S/π — and the parameterization
# the test_em_score_identity skip on Q/π was deferring testing of.
# Both leaves preserve detailed balance under perturbation:
#   - S_upper symmetric → Q = S·π[None,:] - row_sum stays detailed-balance.
#   - log_pi_logits → softmax(π) which appears symmetrically in
#     pi[a]·Q[a,b] = pi[b]·Q[b,a] (Q built from the same π).
#
# Post the observation_counts_2d boundary-cell fix (commit 19b18f18f),
# this test passes at machine precision (5e-9) for both leaves. Before
# the fix, log_pi_logits was off by ~0.086.
# ----------------------------------------------------------------------


class TestEMIdentityTKF91_S_upper:
    """EM-identity at (S_upper, log_pi_logits) parameterization for TKF91.

    Independent of the Q/π skip in TestEMIdentityTKF91 (which uses raw
    Q and π as autograd leaves; the symmetrize / sqrt(π) similarity
    confounder kicks in there). Pinning this parameterization gives
    test coverage of the V·log π and HR-substitution gradients via a
    leaf where the math is clean.
    """

    def test_em_identity_S_upper_log_pi_logits(self,
                                                  generic_Q_pi,
                                                  seqs_long_enough):
        from tkfmixdom.jax.core.ctmc import build_Q_from_S_pi
        Q0, pi0 = generic_Q_pi
        x, y = seqs_long_enough
        A = int(jnp.asarray(pi0).shape[0])
        # Decompose Q0 → (S0, pi0). S0 = Q0 / pi0[None,:] (off-diag).
        S0 = jnp.where(jnp.eye(A, dtype=bool), 0.0,
                        jnp.asarray(Q0) / jnp.asarray(pi0)[None, :])
        # Symmetrise (Q0 should be reversible w.r.t. pi0 by construction).
        S0 = (S0 + S0.T) / 2

        params0 = {'ins_rate': 0.05, 'del_rate': 0.07, 't': 1.0,
                   'Q': jnp.asarray(Q0), 'pi': jnp.asarray(pi0)}
        _, n_trans, ss = e_step('tkf91', params0, x, y)
        agg_u, agg_w = substitution_suffstats(
            params0['Q'], params0['pi'], 1.0, ss['match_pairs'])
        pi_obs = ss['pi_obs_counts']

        iu_i, iu_j = jnp.triu_indices(A, k=1)
        S_upper_init = S0[iu_i, iu_j]
        log_pi_logits_init = jnp.log(jnp.maximum(jnp.asarray(pi0), 1e-30))

        def _reconstruct(Su, lp):
            S = jnp.zeros((A, A), dtype=Su.dtype).at[iu_i, iu_j].set(Su)
            S = S + S.T
            pi = jax.nn.softmax(lp)
            Q = build_Q_from_S_pi(S, pi)
            return Q, pi

        # HR via expected_ll.
        def q_fn(Su, lp):
            Q, pi = _reconstruct(Su, lp)
            p = {**params0, 'Q': Q, 'pi': pi}
            return expected_ll('tkf91', p, n_trans,
                                subst_suffstats=(agg_u, agg_w),
                                pi_obs_counts=pi_obs)

        # FB reference via direct autograd-through-FB (no custom_vjp).
        # NOTE: uses transition_matrix (the legacy CTMC builder)
        # — JAX's eigh VJP correctly handles the symmetrization for the
        # similarity-transform's symmetric input under symmetric S.
        def lp_fn(Su, lp):
            Q, pi = _reconstruct(Su, lp)
            p = {**params0, 'Q': Q, 'pi': pi}
            return _autograd_log_prob_2d('tkf91', p, x, y)

        g_Q_S, g_Q_pi  = jax.grad(q_fn, argnums=(0, 1))(
            S_upper_init, log_pi_logits_init)
        g_FB_S, g_FB_pi = jax.grad(lp_fn, argnums=(0, 1))(
            S_upper_init, log_pi_logits_init)

        np.testing.assert_allclose(
            np.asarray(g_Q_S), np.asarray(g_FB_S),
            rtol=1e-5, atol=1e-5,
            err_msg=("EM identity violated for S_upper at θ_old: "
                     f"max|Δ| = {float(jnp.max(jnp.abs(g_Q_S - g_FB_S))):.3e}"))
        np.testing.assert_allclose(
            np.asarray(g_Q_pi), np.asarray(g_FB_pi),
            rtol=1e-5, atol=1e-5,
            err_msg=("EM identity violated for log_pi_logits at θ_old: "
                     f"max|Δ| = {float(jnp.max(jnp.abs(g_Q_pi - g_FB_pi))):.3e} "
                     "— may indicate observation_counts_2d boundary-cell "
                     "regression"))
