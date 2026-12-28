"""Tests for MixDom nested Pair HMM construction."""

import numpy as np
import jax.numpy as jnp
import pytest
from tkfmixdom.jax.models.mixdom import build_nested_trans, n_states
from tkfmixdom.jax.core.params import S, M, I, D, E, tkf91_trans


def test_n_states():
    assert n_states(1, 1) == 7   # SS, EE, + 5 compound states
    assert n_states(2, 3) == 32  # SS, EE, + 5*2*3 = 30


@pytest.fixture
def simple_mixdom():
    """Single domain, single fragment MixDom."""
    return dict(
        main_ins_rate=0.1,
        main_del_rate=0.2,
        t=1.0,
        dom_ins_rates=jnp.array([0.15]),
        dom_del_rates=jnp.array([0.25]),
        dom_weights=jnp.array([1.0]),
        frag_weights=jnp.array([[1.0]]),
        ext_rates=jnp.array([[0.3]]),
    )


@pytest.fixture
def two_dom_mixdom():
    """Two domains, two fragments each."""
    return dict(
        main_ins_rate=0.1,
        main_del_rate=0.2,
        t=1.0,
        dom_ins_rates=jnp.array([0.1, 0.15]),
        dom_del_rates=jnp.array([0.2, 0.25]),
        dom_weights=jnp.array([0.6, 0.4]),
        frag_weights=jnp.array([[0.7, 0.3], [0.5, 0.5]]),
        ext_rates=jnp.array([[0.2, 0.4], [0.3, 0.3]]),
    )


def test_build_simple(simple_mixdom):
    """Single domain/fragment: chi should be 7x7 with rows summing to ~1."""
    chi, state_map = build_nested_trans(**simple_mixdom)
    N = n_states(1, 1)
    assert chi.shape == (N, N)
    # Non-EE rows should sum to ~1 (EE is absorbing)
    for i in range(N):
        if i == 1:  # EE
            continue
        row_sum = chi[i].sum()
        assert jnp.isclose(row_sum, 1.0, atol=1e-10), f"Row {i} sums to {row_sum}"


def test_build_two_dom(two_dom_mixdom):
    """Two domains, two fragments: chi rows should sum to ~1."""
    chi, state_map = build_nested_trans(**two_dom_mixdom)
    N = n_states(2, 2)
    assert chi.shape == (N, N)
    for i in range(N):
        if i == 1:  # EE
            continue
        row_sum = chi[i].sum()
        assert jnp.isclose(row_sum, 1.0, atol=1e-10), f"Row {i} sums to {row_sum}"


def test_chi_nonnegative(two_dom_mixdom):
    """All entries should be non-negative."""
    chi, _ = build_nested_trans(**two_dom_mixdom)
    assert jnp.all(chi >= -1e-10)


def test_self_loop_fragment_extension(simple_mixdom):
    """Fragment extension should create self-loops for same (UV, d, f)."""
    chi, state_map = build_nested_trans(**simple_mixdom)
    # MM_00 self-loop should include ext term
    mm_idx = state_map[(0, 0, 0)]  # MM, dom 0, frag 0
    assert chi[mm_idx, mm_idx] > 0, "MM self-loop should be positive (fragment extension)"


# ============================================================
# Stochasticity and normalization tests
# ============================================================

# Parameter sets covering edge cases for nullability
PARAM_SETS = [
    pytest.param(dict(  # typical
        main_ins_rate=0.1, main_del_rate=0.2, t=1.0,
        dom_ins_rates=jnp.array([0.1, 0.15]),
        dom_del_rates=jnp.array([0.2, 0.25]),
        dom_weights=jnp.array([0.6, 0.4]),
        frag_weights=jnp.array([[0.7, 0.3], [0.5, 0.5]]),
        ext_rates=jnp.array([[0.2, 0.4], [0.3, 0.3]]),
    ), id="typical"),
    pytest.param(dict(  # high kappa (domains rarely empty)
        main_ins_rate=0.1, main_del_rate=0.2, t=1.0,
        dom_ins_rates=jnp.array([0.8, 0.7]),
        dom_del_rates=jnp.array([0.9, 0.8]),
        dom_weights=jnp.array([0.6, 0.4]),
        frag_weights=jnp.array([[0.7, 0.3], [0.5, 0.5]]),
        ext_rates=jnp.array([[0.2, 0.4], [0.3, 0.3]]),
    ), id="high_kappa"),
    pytest.param(dict(  # low kappa (domains frequently empty, large z_T, z_0)
        main_ins_rate=0.1, main_del_rate=0.2, t=1.0,
        dom_ins_rates=jnp.array([0.02, 0.03]),
        dom_del_rates=jnp.array([0.5, 0.6]),
        dom_weights=jnp.array([0.6, 0.4]),
        frag_weights=jnp.array([[0.7, 0.3], [0.5, 0.5]]),
        ext_rates=jnp.array([[0.2, 0.4], [0.3, 0.3]]),
    ), id="low_kappa"),
    pytest.param(dict(  # asymmetric (one domain high kappa, one very low)
        main_ins_rate=0.1, main_del_rate=0.2, t=1.0,
        dom_ins_rates=jnp.array([0.5, 0.01]),
        dom_del_rates=jnp.array([0.6, 1.0]),
        dom_weights=jnp.array([0.6, 0.4]),
        frag_weights=jnp.array([[0.7, 0.3], [0.5, 0.5]]),
        ext_rates=jnp.array([[0.2, 0.4], [0.3, 0.3]]),
    ), id="asymmetric"),
    pytest.param(dict(  # single domain, multiple frags
        main_ins_rate=0.1, main_del_rate=0.2, t=1.0,
        dom_ins_rates=jnp.array([0.15]),
        dom_del_rates=jnp.array([0.25]),
        dom_weights=jnp.array([1.0]),
        frag_weights=jnp.array([[0.6, 0.4]]),
        ext_rates=jnp.array([[0.3, 0.5]]),
    ), id="single_dom"),
    pytest.param(dict(  # 3 domains
        main_ins_rate=0.1, main_del_rate=0.2, t=1.0,
        dom_ins_rates=jnp.array([0.1, 0.3, 0.01]),
        dom_del_rates=jnp.array([0.2, 0.4, 0.5]),
        dom_weights=jnp.array([0.5, 0.3, 0.2]),
        frag_weights=jnp.array([[0.7, 0.3], [0.5, 0.5], [0.6, 0.4]]),
        ext_rates=jnp.array([[0.2, 0.4], [0.3, 0.3], [0.1, 0.5]]),
    ), id="three_dom"),
]


class TestTransnestStochasticity:
    """Verify that χ (transnest) is a valid stochastic matrix.

    Row sums must be exactly 1 (to machine precision) for all non-EE rows.
    This catches missing normalization factors like 1/(1-z_T) or 1/(1-z_0)
    in domenter, or missing 1/(1-tau[S,E]) in pSameDom.
    """

    @pytest.mark.parametrize("params", PARAM_SETS)
    def test_build_nested_trans_row_sums(self, params):
        """build_nested_trans rows must sum to 1 (tight tolerance)."""
        chi, _ = build_nested_trans(**params)
        N = chi.shape[0]
        for i in range(N):
            if i == 1:  # EE row
                continue
            row_sum = float(chi[i].sum())
            assert abs(row_sum - 1.0) < 1e-10, \
                f"Row {i}: sum = {row_sum}, error = {row_sum - 1:.2e}"

    @pytest.mark.parametrize("params", PARAM_SETS)
    def test_build_transnest_row_sums(self, params):
        """build_transnest (chi_free) rows must sum to 1 (tight tolerance)."""
        from tkfmixdom.jax.models.chi_free import build_transnest
        K = len(params['dom_ins_rates'])
        F = params['frag_weights'].shape[1]
        tau_0 = tkf91_trans(params['main_ins_rate'], params['main_del_rate'],
                            params['t'])
        dom_taus = [tkf91_trans(params['dom_ins_rates'][d],
                                params['dom_del_rates'][d], params['t'])
                    for d in range(K)]
        kappas = params['dom_ins_rates'] / params['dom_del_rates']
        notkappas = 1.0 - kappas
        er = params['ext_rates']
        nr = 1.0 - er
        chi = build_transnest(tau_0, dom_taus, kappas, notkappas,
                              params['dom_weights'], params['frag_weights'],
                              er, nr)
        N = chi.shape[0]
        for i in range(N):
            if i == 1:
                continue
            row_sum = float(chi[i].sum())
            assert abs(row_sum - 1.0) < 1e-10, \
                f"Row {i}: sum = {row_sum}, error = {row_sum - 1:.2e}"

    @pytest.mark.parametrize("params", PARAM_SETS)
    def test_elaborated_chi_matches_build_nested_trans(self, params):
        """Elaborated chi (null-eliminated from chi_full) must match
        build_nested_trans to machine precision.

        Disagreement indicates a missing normalization factor in one
        but not the other.
        """
        from tkfmixdom.jax.models.elaborated import mixdom_from_elaboration
        chi_prod, _ = build_nested_trans(**params)
        chi_elab, _, _ = mixdom_from_elaboration(**params)
        np.testing.assert_allclose(
            np.array(chi_prod), np.array(chi_elab), atol=1e-8,
            err_msg="build_nested_trans vs elaborated chi mismatch")

    @pytest.mark.parametrize("params", PARAM_SETS)
    def test_same_domain_normalization(self, params):
        """Same-domain (pSameDom) transitions must be correctly normalized.

        The paper's formula for chi_ij when src and dst are in the same domain
        includes pSameDom = (1-ext) * tau_d[X,Y] * w_f for M-type compounds.
        This test verifies that same-domain + inter-domain + extension = 1
        for each body row, by decomposing each row into its three components.

        If pSameDom is missing a 1/(1-tau[S,E]) factor (conditioning on the
        new fragment being non-empty), the intra-domain contribution will be
        too small and inter-domain will be correspondingly too large.
        """
        chi, state_map = build_nested_trans(**params)
        K = len(params['dom_ins_rates'])
        F = params['frag_weights'].shape[1]

        # For each body row, decompose into: extension self-loop,
        # intra-domain (same d, different or same f, not self-loop),
        # inter-domain (different d or via T_eff), and EE column.
        for d in range(K):
            tau_d = np.array(tkf91_trans(params['dom_ins_rates'][d],
                                         params['dom_del_rates'][d],
                                         params['t']))
            kappa_d = float(params['dom_ins_rates'][d] / params['dom_del_rates'][d])
            beta_d = 1.0 - tau_d[S, E]  # P(domain non-empty)

            for uv in range(5):
                for f in range(F):
                    src = state_map[(uv, d, f)]
                    ext_r = float(params['ext_rates'][d, f])

                    # Extension self-loop
                    ext_self = float(chi[src, src]) if ext_r > 0 else 0.0

                    # Intra-domain: same d, any (duv, df) except self-loop
                    intra = 0.0
                    for duv in range(5):
                        for df in range(F):
                            dst = state_map[(duv, d, df)]
                            if dst == src:
                                # Self-loop is extension; need to subtract it
                                # chi[src,src] = ext + intra_self_component
                                # But they're added together, so we need the
                                # weight decomposition to separate them.
                                # For this test, we just check the total.
                                pass
                            else:
                                intra += float(chi[src, dst])

                    # The same-domain self-loop cell contains both extension
                    # and intra-domain components: chi[src,src] = ext + intra_ss
                    # where intra_ss = (1-ext)*tau[X,X]*w_f for M-type.
                    # Total same-domain = ext_self + intra (off-diagonal same-d)
                    same_dom_total = ext_self + intra

                    # Inter-domain + EE: everything NOT in same domain
                    inter_plus_ee = float(chi[src].sum()) - same_dom_total

                    # Verify the decomposition sums to 1
                    total = same_dom_total + inter_plus_ee
                    assert abs(total - 1.0) < 1e-10, \
                        f"({uv},{d},{f}): total={total:.10f}"

                    # Verify INTRA-domain weight (pSameDom + pSameFrag only,
                    # excluding the inter-domain path that re-enters the same d).
                    #
                    # For M-type (uv=0,1,2), the intra-domain contribution is:
                    #   pSameDom: (1-ext)*Σ_{Y,g} tau_d[X,Y]*w_g
                    #           = (1-ext)*(1-tau_d[X,E])  (since Σ_Y tau=1-tau[X,E], Σ_g w=1)
                    #   pSameFrag: ext (self-loop)
                    #   Total intra = (1-ext)*(1-tau_d[X,E]) + ext = 1-(1-ext)*tau_d[X,E]
                    #
                    # For I/D-type (uv=3,4):
                    #   pSameDom: (1-ext)*kappa_d  (and Σ_g w_g = 1)
                    #   pSameFrag: ext
                    #   Total intra = (1-ext)*kappa_d + ext
                    #
                    # The INTER-domain re-entry to same domain d adds to the same cells:
                    #   (1-ext)*exit_inner * T_exit_k[d,U,V] * entry_factor[d,V] * w_f
                    #
                    # So: same_dom_total = intra + inter_same_d
                    #
                    # We can compute expected_intra and verify it separately:
                    if uv <= 2:
                        x_hmm = [M, I, D][uv]
                        tau_x_E = tau_d[x_hmm, E]
                        expected_intra = 1.0 - (1.0 - ext_r) * tau_x_E
                    else:
                        expected_intra = (1.0 - ext_r) * kappa_d + ext_r

                    # The inter-domain contribution to same-d cells is:
                    #   exit * T_exit_k[d, U(src), U(dst)] * entry * w_f
                    # This is > 0 whenever T_exit_k[d,...] > 0.
                    # We extract it as: same_dom_total - expected_intra
                    inter_same_d = same_dom_total - expected_intra

                    # Inter-domain-to-same-d should be non-negative
                    assert inter_same_d >= -1e-8, \
                        f"({uv},{d},{f}): inter_same_d={inter_same_d:.2e} < 0"

                    # DIAGNOSTIC: report the decomposition for review.
                    # A missing 1/(1-tau[S,E]) in pSameDom would show up as
                    # expected_intra being wrong (too small by factor beta_d).
                    # Since both build_nested_trans and build_transnest use
                    # the SAME formula, they agree — but could both be wrong.
                    # test_pSameDom_conditioning_on_nonempty below tests this.

    @pytest.mark.parametrize("params", PARAM_SETS)
    def test_pSameDom_conditioning_on_nonempty(self, params):
        """pSameDom must condition on the new fragment being non-empty.

        In the elaborated model, a same-domain M-type new-fragment entry goes
        through: domExit → tau_d[S,*] → {non-empty fragment, or S→E phantom}.
        The S→E phantom path is a null state that gets eliminated. After null
        elimination, the visible transition probability should be divided by
        (1 - tau_d[S,E]) = beta_d, conditioning on the fragment being non-empty.

        This test isolates the M-type same-domain new-fragment contribution
        by comparing build_nested_trans against the elaborated chi_full (which
        handles the null elimination mechanically and correctly).

        A missing 1/(1-tau[S,E]) factor in pSameDom would cause the
        build_nested_trans same-domain M-type entries to be too SMALL
        by a factor of beta_d = 1 - tau_d[S,E].
        """
        from tkfmixdom.jax.models.elaborated import mixdom_from_elaboration

        chi_prod, state_map = build_nested_trans(**params)
        chi_elab, _, _ = mixdom_from_elaboration(**params)
        chi_prod_np = np.array(chi_prod)
        chi_elab_np = np.array(chi_elab)

        K = len(params['dom_ins_rates'])
        F = params['frag_weights'].shape[1]

        max_diff = 0.0
        worst = None
        for d in range(K):
            tau_d = np.array(tkf91_trans(params['dom_ins_rates'][d],
                                         params['dom_del_rates'][d],
                                         params['t']))
            beta_d = 1.0 - tau_d[S, E]

            for src_uv in range(3):  # M-type only (MM, MI, MD)
                for src_f in range(F):
                    src = state_map[(src_uv, d, src_f)]
                    for dst_uv in range(3):  # M-type destinations
                        for dst_f in range(F):
                            if src_uv == dst_uv and src_f == dst_f:
                                continue  # skip self-loop (has extension)
                            dst = state_map[(dst_uv, d, dst_f)]
                            p = chi_prod_np[src, dst]
                            e = chi_elab_np[src, dst]
                            diff = abs(p - e)
                            if diff > max_diff:
                                max_diff = diff
                                worst = (src_uv, d, src_f, dst_uv, dst_f, p, e)

        # The elaborated path does null elimination correctly.
        # If build_nested_trans is missing a 1/beta_d factor,
        # the difference will be O(1) for non-trivial beta_d.
        assert max_diff < 1e-8, \
            f"Same-domain M-type mismatch: max_diff={max_diff:.2e}\n" \
            f"Worst at ({worst[0]},{worst[1]},{worst[2]})→({worst[3]},{worst[1]},{worst[4]}): " \
            f"prod={worst[5]:.8f}, elab={worst[6]:.8f}\n" \
            f"If prod < elab, build_nested_trans may be missing 1/(1-tau[S,E]) in pSameDom.\n" \
            f"If prod > elab, the elaborated path may have an extra factor."
