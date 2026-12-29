"""Tests for MixDom2 (Markovian fragments) generalization.

Verifies:
- F=1 MixDom2 produces identical chi to MixDom1
- Diagonal ext matrix produces identical chi to MixDom1
- Non-diagonal ext matrix produces valid stochastic matrix
- Row normalization with F > 1 and non-trivial ext matrices
- Auto-conversion from (D, F) to (D, F, F) format
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from tkfmixdom.jax.models.mixdom import build_nested_trans, n_states
from tkfmixdom.jax.core.params import S, M, I, D, E


class TestMixDom2Equivalence:
    """F=1 and diagonal MixDom2 must exactly match MixDom1."""

    def test_f1_identical(self):
        """F=1 MixDom2 (1x1 ext matrix) produces identical chi to MixDom1."""
        params_v1 = dict(
            main_ins_rate=0.1, main_del_rate=0.2, t=1.0,
            dom_ins_rates=jnp.array([0.15, 0.1]),
            dom_del_rates=jnp.array([0.25, 0.2]),
            dom_weights=jnp.array([0.6, 0.4]),
            frag_weights=jnp.array([[1.0], [1.0]]),
            ext_rates=jnp.array([[0.3], [0.4]]),  # (D, F) MixDom1
        )
        params_v2 = dict(params_v1)
        params_v2['ext_rates'] = jnp.array([[[0.3]], [[0.4]]])  # (D, F, F) MixDom2

        chi_v1, _ = build_nested_trans(**params_v1)
        chi_v2, _ = build_nested_trans(**params_v2)

        np.testing.assert_allclose(
            np.array(chi_v1), np.array(chi_v2), atol=1e-14,
            err_msg="F=1 MixDom2 must match MixDom1 exactly")

    def test_diagonal_ext_matches_v1(self):
        """Diagonal ext matrix diag(r_1, r_2) must match MixDom1 with (r_1, r_2)."""
        params_v1 = dict(
            main_ins_rate=0.1, main_del_rate=0.2, t=1.0,
            dom_ins_rates=jnp.array([0.1, 0.15]),
            dom_del_rates=jnp.array([0.2, 0.25]),
            dom_weights=jnp.array([0.6, 0.4]),
            frag_weights=jnp.array([[0.7, 0.3], [0.5, 0.5]]),
            ext_rates=jnp.array([[0.2, 0.4], [0.3, 0.3]]),  # (D, F) MixDom1
        )
        params_v2 = dict(params_v1)
        params_v2['ext_rates'] = jnp.array([
            [[0.2, 0.0], [0.0, 0.4]],
            [[0.3, 0.0], [0.0, 0.3]],
        ])  # (D, F, F) diagonal

        chi_v1, _ = build_nested_trans(**params_v1)
        chi_v2, _ = build_nested_trans(**params_v2)

        np.testing.assert_allclose(
            np.array(chi_v1), np.array(chi_v2), atol=1e-12,
            err_msg="Diagonal MixDom2 must match MixDom1")

    def test_auto_conversion(self):
        """Auto-conversion from (D, F) to (D, F, F) gives same result."""
        params = dict(
            main_ins_rate=0.1, main_del_rate=0.2, t=1.0,
            dom_ins_rates=jnp.array([0.1]),
            dom_del_rates=jnp.array([0.2]),
            dom_weights=jnp.array([1.0]),
            frag_weights=jnp.array([[0.6, 0.4]]),
            ext_rates=jnp.array([[0.3, 0.5]]),  # auto-converts to diagonal
        )
        chi_auto, _ = build_nested_trans(**params)

        params_explicit = dict(params)
        params_explicit['ext_rates'] = jnp.array([[[0.3, 0.0], [0.0, 0.5]]])
        chi_explicit, _ = build_nested_trans(**params_explicit)

        np.testing.assert_allclose(
            np.array(chi_auto), np.array(chi_explicit), atol=1e-14)


class TestMixDom2Stochasticity:
    """MixDom2 with non-diagonal ext must produce valid stochastic matrices."""

    @pytest.fixture
    def markov_params(self):
        """Two domains, two fragments, non-diagonal ext matrices."""
        return dict(
            main_ins_rate=0.1, main_del_rate=0.2, t=1.0,
            dom_ins_rates=jnp.array([0.1, 0.15]),
            dom_del_rates=jnp.array([0.2, 0.25]),
            dom_weights=jnp.array([0.6, 0.4]),
            frag_weights=jnp.array([[0.7, 0.3], [0.5, 0.5]]),
            ext_rates=jnp.array([
                [[0.15, 0.10], [0.05, 0.30]],  # domain 0: frag 0->0=0.15, 0->1=0.10
                [[0.20, 0.05], [0.10, 0.15]],  # domain 1
            ]),
        )

    def test_row_sums(self, markov_params):
        """All non-EE rows must sum to 1."""
        chi, _ = build_nested_trans(**markov_params)
        N = chi.shape[0]
        for i in range(N):
            if i == 1:  # EE row
                continue
            row_sum = float(chi[i].sum())
            assert abs(row_sum - 1.0) < 1e-10, \
                f"Row {i}: sum = {row_sum}, error = {row_sum - 1:.2e}"

    def test_nonnegative(self, markov_params):
        """All entries must be non-negative."""
        chi, _ = build_nested_trans(**markov_params)
        assert jnp.all(chi >= -1e-12), \
            f"Negative entry: min = {float(chi.min())}"

    def test_different_from_diagonal(self, markov_params):
        """Non-diagonal ext must give different chi than diagonal ext."""
        chi_markov, _ = build_nested_trans(**markov_params)

        # Make diagonal version with same total extension per row
        ext = np.array(markov_params['ext_rates'])
        ext_diag = np.zeros_like(ext)
        for d in range(ext.shape[0]):
            for f in range(ext.shape[1]):
                ext_diag[d, f, f] = ext[d, f, :].sum()
        params_diag = dict(markov_params)
        params_diag['ext_rates'] = jnp.array(ext_diag)
        chi_diag, _ = build_nested_trans(**params_diag)

        # They should differ (off-diagonal ext changes fragment transitions)
        diff = np.abs(np.array(chi_markov) - np.array(chi_diag)).max()
        assert diff > 1e-6, \
            "Non-diagonal ext should produce different chi than diagonal"

    def test_state_space_unchanged(self, markov_params):
        """State space size must be the same as MixDom1."""
        chi, _ = build_nested_trans(**markov_params)
        n_dom = len(markov_params['dom_ins_rates'])
        n_frag = markov_params['frag_weights'].shape[1]
        N = n_states(n_dom, n_frag)
        assert chi.shape == (N, N)

    def test_matches_elaborated(self, markov_params):
        """MixDom2 build_nested_trans must match elaborated reference."""
        from tkfmixdom.jax.models.elaborated import mixdom_from_elaboration
        chi_prod, _ = build_nested_trans(**markov_params)
        chi_elab, _, _ = mixdom_from_elaboration(**markov_params)
        np.testing.assert_allclose(
            np.array(chi_prod), np.array(chi_elab), atol=1e-8,
            err_msg="build_nested_trans vs elaborated chi mismatch for MixDom2")

    def test_matches_fully_exploded(self, markov_params):
        """MixDom2 must match null-eliminated fully exploded model."""
        from tkfmixdom.jax.models.fully_exploded import (
            build_fully_exploded, null_eliminate)
        chi_prod, _ = build_nested_trans(**markov_params)
        T_full, emit_idx, null_idx, names, idx = build_fully_exploded(
            markov_params['main_ins_rate'],
            markov_params['main_del_rate'],
            markov_params['t'],
            np.array(markov_params['dom_ins_rates']),
            np.array(markov_params['dom_del_rates']),
            np.array(markov_params['dom_weights']),
            np.array(markov_params['frag_weights']),
            np.array(markov_params['ext_rates']),
        )
        chi_elim, _, _, _ = null_eliminate(T_full, emit_idx, null_idx)
        np.testing.assert_allclose(
            np.array(chi_prod), np.array(chi_elim), atol=1e-8,
            err_msg="build_nested_trans vs null-eliminated exploded mismatch")


class TestMixDom2ThreeDom:
    """Test MixDom2 with 3 domains and 3 fragments."""

    @pytest.fixture
    def three_dom_params(self):
        return dict(
            main_ins_rate=0.1, main_del_rate=0.2, t=0.5,
            dom_ins_rates=jnp.array([0.1, 0.2, 0.05]),
            dom_del_rates=jnp.array([0.2, 0.3, 0.4]),
            dom_weights=jnp.array([0.5, 0.3, 0.2]),
            frag_weights=jnp.array([[0.5, 0.3, 0.2],
                                     [0.4, 0.4, 0.2],
                                     [0.6, 0.2, 0.2]]),
            ext_rates=jnp.array([
                [[0.10, 0.05, 0.03], [0.02, 0.15, 0.04], [0.01, 0.03, 0.20]],
                [[0.12, 0.08, 0.00], [0.05, 0.10, 0.05], [0.03, 0.07, 0.10]],
                [[0.08, 0.02, 0.05], [0.04, 0.12, 0.02], [0.06, 0.01, 0.15]],
            ]),
        )

    def test_row_sums(self, three_dom_params):
        chi, _ = build_nested_trans(**three_dom_params)
        N = chi.shape[0]
        for i in range(N):
            if i == 1:
                continue
            row_sum = float(chi[i].sum())
            assert abs(row_sum - 1.0) < 1e-10, \
                f"Row {i}: sum = {row_sum}"

    def test_nonnegative(self, three_dom_params):
        chi, _ = build_nested_trans(**three_dom_params)
        assert jnp.all(chi >= -1e-12)

    def test_state_space_size(self, three_dom_params):
        chi, _ = build_nested_trans(**three_dom_params)
        assert chi.shape == (n_states(3, 3), n_states(3, 3))
        assert n_states(3, 3) == 2 + 5 * 3 * 3


class TestConverter:
    """Test the ext_rates format converter."""

    def test_convert_v1_to_v2(self):
        from tkfmixdom.scripts.convert_to_mixdom2 import convert_ext_rates_v1_to_v2
        ext_v1 = np.array([[0.2, 0.4], [0.3, 0.3]])
        ext_v2 = convert_ext_rates_v1_to_v2(ext_v1)
        assert ext_v2.shape == (2, 2, 2)
        np.testing.assert_allclose(ext_v2[0], np.diag([0.2, 0.4]))
        np.testing.assert_allclose(ext_v2[1], np.diag([0.3, 0.3]))

    def test_ensure_idempotent(self):
        from tkfmixdom.scripts.convert_to_mixdom2 import ensure_mixdom2_ext_rates
        ext_3d = np.array([[[0.2, 0.1], [0.05, 0.3]]])
        result = ensure_mixdom2_ext_rates(ext_3d)
        np.testing.assert_allclose(result, ext_3d)

    def test_ensure_converts_2d(self):
        from tkfmixdom.scripts.convert_to_mixdom2 import ensure_mixdom2_ext_rates
        ext_2d = np.array([[0.3]])
        result = ensure_mixdom2_ext_rates(ext_2d)
        assert result.shape == (1, 1, 1)
        assert result[0, 0, 0] == 0.3
