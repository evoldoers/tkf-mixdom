"""Tests for DP algorithms."""

import ast
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tkfmixdom.jax.core.params import tkf91_trans, tkf92_trans, S, M, I, D, E
from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.dp.hmm import (forward_2d, backward_2d, forward_backward_2d, viterbi_2d, safe_log,
                               forward_2d_banded, forward_backward_2d_banded,
                               msa_to_band_center, _pad_to_bin)
from tkfmixdom.jax.dp import hmm, hmm_beam, pair_kernels, wfst
from tkfmixdom.jax.util.padding import NEG_INF


@pytest.fixture
def simple_model():
    """A simple TKF91 model with JC69 substitution."""
    ins_rate, del_rate, t = 0.1, 0.2, 1.0
    Q, pi = rate_matrix_jc69(4)
    sub_matrix = transition_matrix(Q, t)
    tau = tkf91_trans(ins_rate, del_rate, t)
    log_trans = safe_log(tau)
    state_types = jnp.array([S, M, I, D, E])
    return log_trans, state_types, sub_matrix, pi


def test_forward_identical_seqs(simple_model):
    """Forward prob should be finite for identical sequences."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2])  # ACG
    y = jnp.array([0, 1, 2])  # ACG
    log_prob, F = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    assert jnp.isfinite(log_prob)
    assert log_prob < 0  # log probability should be negative


def test_forward_empty_descendant(simple_model):
    """Forward prob for ancestor -> empty descendant."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1])
    y = jnp.array([], dtype=jnp.int32)
    # This tests the edge case; may need special handling
    # For now just check it doesn't crash with length-1 sequences
    x1 = jnp.array([0])
    y1 = jnp.array([0])
    log_prob, F = forward_2d(log_trans, state_types, x1, y1, sub_matrix, pi)
    assert jnp.isfinite(log_prob)


def test_viterbi_identical_seqs(simple_model):
    """Viterbi should prefer all-match for identical sequences."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1, 2])
    log_prob, path = viterbi_2d(log_trans, state_types, x, y, sub_matrix, pi)
    assert jnp.isfinite(log_prob)
    # Check that path uses M states
    states_in_path = [s for (i, j, s) in path if s != S]
    assert all(s == M for s in states_in_path), f"Expected all M states, got {states_in_path}"


def test_forward_vs_viterbi(simple_model):
    """Forward log-prob should be >= Viterbi log-prob (sum >= max)."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])
    log_prob_fwd, _ = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    log_prob_vit, _ = viterbi_2d(log_trans, state_types, x, y, sub_matrix, pi)
    assert log_prob_fwd >= log_prob_vit - 1e-6


# --- Forward-Backward consistency tests ---

def test_fb_log_prob_matches_forward(simple_model):
    """Forward-Backward log_prob should match Forward log_prob."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3, 0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 0, 3])
    lp_fwd, _ = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    lp_fb, _, _ = forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    assert jnp.allclose(lp_fwd, lp_fb, atol=1e-6)


def test_fb_matches_autodiff(simple_model):
    """Expected transition counts from FB should match autodiff gradient."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3, 0, 1, 2, 3])
    y = jnp.array([0, 1, 2, 0, 3])

    _, _, n_fb = forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    n_ad = jax.grad(lambda lt: forward_2d(lt, state_types, x, y, sub_matrix, pi)[0])(log_trans)

    assert jnp.allclose(n_fb, n_ad, atol=1e-3), \
        f"Max diff: {float(jnp.abs(n_fb - n_ad).max())}"


def test_fb_outgoing_counts_equal_posteriors(simple_model):
    """Sum of outgoing transition counts from state k should equal posterior mass of k."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])

    _, posteriors, n_trans = forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    # For each state k, sum of outgoing counts n[k,:] should equal posterior mass
    for k in [S, M, I, D]:
        outgoing = float(n_trans[k].sum())
        post_mass = float(posteriors[:, :, k].sum())
        assert abs(outgoing - post_mass) < 0.01, \
            f"State {k}: outgoing={outgoing:.4f}, posterior={post_mass:.4f}"


def test_fb_transition_count_conservation(simple_model):
    """Expected counts into M,I,D states should sum to Lx+Ly (total columns)."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])

    _, _, n_trans = forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    # Total incoming transitions to M, I, D should equal
    # expected number of alignment columns = sum of all state posteriors
    total_into_MID = float(n_trans[:, M].sum() + n_trans[:, I].sum() + n_trans[:, D].sum())
    total_into_E = float(n_trans[:, E].sum())

    # Into M+I+D + into E should equal outgoing from S + outgoing from M+I+D
    total_outgoing = float(n_trans.sum())
    total_incoming = total_into_MID + total_into_E
    assert abs(total_outgoing - total_incoming) < 0.01


def test_fb_tkf92(simple_model):
    """Forward-Backward works with TKF92 transition matrix."""
    _, _, sub_matrix, pi = simple_model
    tau92 = tkf92_trans(0.1, 0.2, 1.0, 0.5)
    log_trans = safe_log(tau92)
    state_types = jnp.array([S, M, I, D, E])
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])

    lp, posteriors, n_trans = forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)
    assert jnp.isfinite(lp)
    assert lp < 0

    # Self-loop counts should be positive for TKF92
    assert float(n_trans[M, M]) > 0
    assert float(n_trans[I, I]) > 0


# --- Banded DP tests ---

def _diagonal_band_center(Lx, Ly):
    """Band center along the diagonal: j = round(i * Ly / Lx)."""
    return jnp.array([round(i * Ly / Lx) for i in range(Lx + 1)], dtype=jnp.int32)


def test_banded_forward_wide_band_matches_unbanded(simple_model):
    """Banded forward with band wide enough to cover full grid = unbanded."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])
    Lx, Ly = x.shape[0], y.shape[0]

    lp_unbanded, _ = forward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    bc = _diagonal_band_center(Lx, Ly)
    W = max(Lx, Ly)  # wide enough to cover everything
    lp_banded, _ = forward_2d_banded(
        log_trans, state_types, x, y, sub_matrix, pi, bc, W)

    assert jnp.allclose(lp_unbanded, lp_banded, atol=1e-4), \
        f"unbanded={float(lp_unbanded):.6f}, banded={float(lp_banded):.6f}"


def test_banded_forward_identical_seqs(simple_model):
    """Banded forward gives finite log-prob for identical sequences."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2])
    y = jnp.array([0, 1, 2])
    Lx, Ly = x.shape[0], y.shape[0]

    bc = _diagonal_band_center(Lx, Ly)
    lp, _ = forward_2d_banded(
        log_trans, state_types, x, y, sub_matrix, pi, bc, band_width=2)
    assert jnp.isfinite(lp)
    assert lp < 0


def test_banded_fb_wide_band_matches_unbanded(simple_model):
    """Banded FB with wide band: log_prob and expected_trans match unbanded."""
    log_trans, state_types, sub_matrix, pi = simple_model
    x = jnp.array([0, 1, 2, 3])
    y = jnp.array([0, 2, 3])
    Lx, Ly = x.shape[0], y.shape[0]

    lp_u, _, n_u = forward_backward_2d(
        log_trans, state_types, x, y, sub_matrix, pi)

    bc = _diagonal_band_center(Lx, Ly)
    W = max(Lx, Ly)
    lp_b, _, n_b = forward_backward_2d_banded(
        log_trans, state_types, x, y, sub_matrix, pi, bc, W)

    assert jnp.allclose(lp_u, lp_b, atol=1e-4), \
        f"unbanded={float(lp_u):.6f}, banded={float(lp_b):.6f}"
    assert jnp.allclose(n_u, n_b, atol=0.05), \
        f"Max diff: {float(jnp.abs(n_u - n_b).max())}"


def test_msa_to_band_center():
    """MSA guide conversion gives correct band center."""
    # MSA: x = A-CG, y = ABC-  (gap=-1)
    msa_x = jnp.array([0, -1, 1, 2])   # A, -, C, G
    msa_y = jnp.array([0, 1, 1, -1])   # A, B, C, -
    # x has 3 chars (A, C, G), y has 3 chars (A, B, C)
    # At MSA col 0: x=A(1), y=A(1) → (1,1)
    # At MSA col 1: x=-(1), y=B(2) → (1,2)
    # At MSA col 2: x=C(2), y=C(3) → (2,3)
    # At MSA col 3: x=G(3), y=-(3) → (3,3)
    bc = msa_to_band_center(msa_x, msa_y, Lx=3)
    assert int(bc[0]) == 0  # i=0 → j=0
    assert int(bc[3]) == 3  # i=3 → j=3


class TestZeroMassChart:
    """A chart with no probability mass must report no counts.

    Caught on 2026-12-28. `forward_backward_2d` normalizes every output by
    subtracting `log_prob`, so on an empty chart it subtracted the NEG_INF
    sentinel from itself; the cancellation gave exp(0) = 1 and the DP returned
    a posterior of exactly 1.0 along with a full set of expected transition
    counts, for a pair the model assigns zero probability. The counts were
    finite and in range, so no downstream consumer could distinguish them from
    real sufficient statistics, and the closed-form M-steps would have taken
    them as such.

    The same cases are pinned in Rust, in `rust/tkf-align/src/dp.rs`, where the
    scaled DP reaches the condition by a different route and refuses outright.
    """

    @staticmethod
    def _run(ext, t, ins_rate=0.03, del_rate=0.031):
        Q, pi = rate_matrix_jc69(4)
        sub_matrix = transition_matrix(Q, max(t, 0.0))
        log_trans = safe_log(tkf92_trans(ins_rate, del_rate, t, ext))
        state_types = jnp.array([S, M, I, D, E])
        x = jnp.array([0, 1, 2, 3, 0, 1])
        y = jnp.array([0, 2, 1, 3])
        return forward_backward_2d(log_trans, state_types, x, y, sub_matrix, pi)

    @pytest.mark.parametrize('ext,t,why', [
        (1.0, 0.4, 'a fragment that never ends leaves no way to terminate'),
        (0.6, 0.0, 'a zero-length branch admits no indel history'),
    ])
    def test_no_counts_without_mass(self, ext, t, why):
        log_prob, posteriors, expected_trans = self._run(ext, t)
        assert log_prob < -1e29, f'expected the zero sentinel ({why})'
        assert float(jnp.max(jnp.abs(posteriors))) == 0.0, (
            f'a chart of zero probability returned a posterior of '
            f'{float(jnp.max(jnp.abs(posteriors)))}; {why}')
        assert float(jnp.sum(jnp.abs(expected_trans))) == 0.0, (
            f'a chart of zero probability returned '
            f'{float(jnp.sum(jnp.abs(expected_trans)))} expected transitions, '
            f'which the M-step would consume as sufficient statistics; {why}')
        assert not bool(jnp.any(jnp.isnan(posteriors)))
        assert not bool(jnp.any(jnp.isnan(expected_trans)))

    def test_a_healthy_chart_is_untouched(self):
        """The guard must not disturb the ordinary path."""
        log_prob, posteriors, expected_trans = self._run(0.6, 0.4)
        assert jnp.isfinite(log_prob) and log_prob < 0.0
        assert float(jnp.sum(expected_trans)) > 0.0
        # Expected transitions out of every state sum to the expected visits,
        # so the total counts the path's steps: a real statistic, not a zero.
        assert float(jnp.sum(expected_trans)) > 1.0

    @pytest.mark.parametrize('ext,t', [(0.6, 0.4), (1.0, 0.4), (0.6, 0.0)])
    def test_the_gradient_stays_finite(self, ext, t):
        """The sentinel exists to keep gradients finite; the guard must too.

        Posteriors and counts are in the objective because the guard is a
        `jnp.where`, which can turn a finite gradient into a NaN.
        """
        def objective(ins_rate):
            log_prob, posteriors, counts = self._run(ext, t, ins_rate)
            return log_prob + jnp.sum(posteriors) + jnp.sum(counts)

        g = jax.grad(objective)(0.03)
        assert bool(jnp.isfinite(g)), f'gradient went to {g}'

    @staticmethod
    def _blocked_machine():
        """TKF92 with every transition into End removed."""
        Q, pi = rate_matrix_jc69(4)
        log_trans = np.array(safe_log(tkf92_trans(0.03, 0.031, 0.4, 0.6)))
        log_trans[:, E] = NEG_INF
        return log_trans, np.array([S, M, I, D, E]), transition_matrix(Q, 0.4), pi

    @pytest.mark.parametrize('length', [0, 1, 9])
    @pytest.mark.parametrize('name', [
        'forward_backward_1d', 'forward_backward_1d_associative',
        'associative', 'sequential'])
    def test_the_1d_forward_backward_reports_no_counts_without_mass(
            self, name, length):
        log_trans, state_types, _, _ = self._blocked_machine()
        emit = np.full((12, 5), NEG_INF)
        emit[:length, 1:4] = np.log(0.3)
        if name in ('associative', 'sequential'):
            result = hmm.forward_backward_1d_padded(
                log_trans, emit, length, scan_mode=name)
        elif length:
            result = getattr(hmm, name)(log_trans, emit[:length])
        else:
            pytest.skip('only the padded kernel takes an empty table')
        log_prob, posteriors, counts = result
        assert log_prob < 0.5 * NEG_INF
        assert not np.any(posteriors) and not np.any(counts)

    @pytest.mark.parametrize('traversal', ['diagonal', 'associative', 'nested'])
    def test_no_2d_traversal_or_window_reports_counts_without_mass(
            self, traversal):
        log_trans, state_types, sub_matrix, pi = self._blocked_machine()
        x, y = np.array([0, 1, 2, 3, 0, 1]), np.array([0, 2, 1, 3])
        args = (log_trans, state_types, x, y, sub_matrix, pi)
        band = (np.rint(np.arange(7) * 4 / 6), 3)
        for log_prob, posteriors, counts in (
                forward_backward_2d(*args, traversal=traversal),
                forward_backward_2d_banded(*args, *band, traversal=traversal)):
            assert log_prob < 0.5 * NEG_INF
            assert not np.any(posteriors) and not np.any(counts)

    def test_the_beam_reports_no_posteriors_without_mass(self):
        log_trans, state_types, sub_matrix, pi = self._blocked_machine()
        log_prob, posteriors = hmm_beam.beam_forward_backward_2d(
            log_trans, state_types, np.array([0, 1, 2]), np.array([0, 2]),
            sub_matrix, pi)[:2]
        assert log_prob < 0.5 * NEG_INF and not np.any(posteriors)

    def test_the_wfst_reports_no_posteriors_without_mass(self):
        shapes = ((3, 4, 4, 4, 4), (3, 4, 4, 4), (3, 4, 4, 4), (3, 4, 4))
        log_prob, posteriors = wfst.sequence_posteriors(
            wfst.Wfst(*(np.full(shape, -3.0) for shape in shapes),
                      end=np.full((3, 4, 4), NEG_INF)),
            np.array([0, 1, 2]), np.array([0, 2]))
        assert log_prob < 0.5 * NEG_INF and not np.any(posteriors)

    def test_every_forward_backward_guards_its_outputs(self):
        """No DP in this package may subtract `log_prob` and skip the guard.

        Read from the source, so that a new Forward-Backward cannot appear
        unguarded. Four of five once were.
        """
        def names(tree):
            return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
                n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}

        found = set()
        for module in (hmm, hmm_beam, pair_kernels, wfst):
            for f in ast.parse(inspect.getsource(module)).body:
                if not isinstance(f, ast.FunctionDef):
                    continue
                normalizes = any(
                    isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub)
                    and 'log_prob' in names(n.right) for n in ast.walk(f))
                if normalizes:
                    found.add(f.name)
                    # Returns to a kernel in hmm.py, which has the guard.
                    if f.name != 'expected_transitions':
                        assert 'zero_if_no_mass' in names(f), (
                            f'{module.__name__}.{f.name} subtracts log_prob '
                            f'and does not call zero_if_no_mass')
        assert found == {
            'forward_backward_1d_padded', '_forward_backward_2d_kernel',
            '_posterior_kernel', '_sequence_posteriors',
            'expected_transitions'}


def _viterbi_by_loop(log_trans, state_types, x, y, sub_matrix, pi):
    """Cell-by-cell numpy Viterbi score, sharing nothing with the scan."""
    log_trans, state_types = np.asarray(log_trans), np.asarray(state_types)
    log_sub = np.log(np.asarray(sub_matrix) + 1e-30)
    log_pi = np.log(np.asarray(pi) + 1e-30)
    V = np.full((len(x) + 1, len(y) + 1, len(state_types)), -1e30)
    V[0, 0, S] = 0.0
    for i in range(len(x) + 1):
        for j in range(len(y) + 1):
            for k, st in enumerate(state_types):
                if st == M and i and j:
                    V[i, j, k] = (np.max(V[i-1, j-1] + log_trans[:, k])
                                  + log_pi[x[i-1]] + log_sub[x[i-1], y[j-1]])
                elif st == I and j:
                    V[i, j, k] = np.max(V[i, j-1] + log_trans[:, k]) + log_pi[y[j-1]]
                elif st == D and i:
                    V[i, j, k] = np.max(V[i-1, j] + log_trans[:, k]) + log_pi[x[i-1]]
    return np.max(V[-1, -1] + log_trans[:, int(np.argmax(state_types == E))])


def _tkf92_four_letter():
    from tkfmixdom.jax.models.left_regular import make_tkf92_pair_hmm
    Q, pi = rate_matrix_jc69(4)
    return make_tkf92_pair_hmm(0.1, 0.15, 0.6, 0.5, Q, pi)


# Lengths on a bin edge, off it on either axis alone, off it on both, and 1.
@pytest.mark.parametrize("Lx,Ly", [(10, 12), (9, 12), (10, 11), (9, 13), (1, 16), (13, 1)])
def test_viterbi_padding_does_not_change_the_answer(Lx, Ly):
    log_trans, state_types, sub, pi = _tkf92_four_letter()
    rng = np.random.default_rng(100 * Lx + Ly)
    x, y = rng.integers(0, 4, Lx), rng.integers(0, 4, Ly)
    score, path = viterbi_2d(log_trans, state_types, jnp.array(x), jnp.array(y), sub, pi)
    want = _viterbi_by_loop(log_trans, state_types, x, y, sub, pi)
    np.testing.assert_allclose(float(score), want, rtol=1e-12)

    # The path must be a real path, and must itself earn the score.
    assert path[0] == (0, 0, S) and path[-1][:2] == (Lx, Ly)
    lt, types = np.asarray(log_trans), np.asarray(state_types)
    log_sub, log_pi = np.log(np.asarray(sub)), np.log(np.asarray(pi))
    step = {M: (1, 1), I: (0, 1), D: (1, 0)}
    total = 0.0
    for (i0, j0, k0), (i, j, k) in zip(path, path[1:]):
        assert (i - i0, j - j0) == step[int(types[k])]
        total += lt[k0, k] + (log_pi[y[j-1]] if types[k] == I else log_pi[x[i-1]])
        if types[k] == M:
            total += log_sub[x[i-1], y[j-1]]
    total += lt[path[-1][2], int(np.argmax(types == E))]
    np.testing.assert_allclose(total, want, rtol=1e-12)


def test_viterbi_compiles_once_per_bin():
    """New lengths inside a warm bin must reuse the compiled kernel."""
    from tkfmixdom.jax.dp.hmm import _pad_to_bin, _viterbi_2d_kernel
    log_trans, state_types, sub, pi = _tkf92_four_letter()
    lengths = [n for n in range(26, 31)]
    assert {_pad_to_bin(n) for n in lengths} == {30}
    seq = np.random.default_rng(0).integers(0, 4, 30)
    viterbi_2d(log_trans, state_types, seq, seq, sub, pi)
    before = _viterbi_2d_kernel._cache_size()
    for n in lengths:
        viterbi_2d(log_trans, state_types, seq[:n], seq[:n], sub, pi)
    assert _viterbi_2d_kernel._cache_size() == before
