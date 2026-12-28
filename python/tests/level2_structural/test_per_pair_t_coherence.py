"""Regression tests for the "wrong t parameter" coherence bug (commit 5ec0b6db0).

Bug pattern: chi (TKF nested transition matrix) was built ONCE at a single
global t (typically t_rep = median t), while substitution emissions were
correctly constructed per-pair at each pair's own t_est. The joint pair-HMM
was thus evaluated with chi at one t and emissions at a different t —
incoherent, and not the likelihood at any real single t.

Fix (1D-constrained path, commit 5ec0b6db0):
  _build_log_chi_stack(params, t_array) vmaps build_nested_trans over a
  per-pair t array → (B, N, N) log_chi stack; batched FB uses per-pair chi.

Status at time of writing:
  - 1D-constrained path: FIXED (commit 5ec0b6db0)
  - 2D-unaligned path (_process_pairs_batched_2d): NOT YET FIXED
  - Match-aligned path (_process_pairs_batched_match_aligned): NOT YET FIXED
  - _evaluate_on_split 2D/match-aligned: NOT YET FIXED

Tests A, B, C (1D-constrained) should PASS now.
Tests A2, B2, C2 (2D-unaligned) and A3, B3, C3 (match-aligned) will FAIL
until the corresponding per-pair-t fix lands in each path.
Val-eval mirror tests (D series) follow the same pattern.
"""
import os
import sys
import numpy as np
import pytest

import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.models.mixdom import (
    build_nested_trans,
    n_states as mixdom_n_states,
    state_types as mixdom_state_types,
)
from tkfmixdom.jax.train.constrained import mixdom_constrained_emissions_vectorized
from tkfmixdom.jax.dp.hmm import (
    forward_backward_1d_padded,
    NEG_INF,
    safe_log,
)
from tkfmixdom.jax.core.ctmc import transition_matrix

# ---------------------------------------------------------------------------
# State indices (matching params.py convention)
# ---------------------------------------------------------------------------
_S, _M, _I, _D, _E = 0, 1, 2, 3, 4

AA = 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pad_to_bin(L):
    for b in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]:
        if L <= b:
            return b
    return ((L + 127) // 128) * 128


def _fresh_params(n_dom=2, n_frag=1, seed=0):
    """Build a minimal but non-trivial MixDom params dict."""
    rng = np.random.RandomState(seed)
    params = {
        'main_ins':  float(rng.uniform(0.04, 0.12)),
        'main_del':  float(rng.uniform(0.05, 0.15)),
        'dom_ins':   np.array([rng.uniform(0.03, 0.10) for _ in range(n_dom)]),
        'dom_del':   np.array([rng.uniform(0.04, 0.12) for _ in range(n_dom)]),
        'dom_weights': np.ones(n_dom) / n_dom,
        'frag_weights': np.ones((n_dom, n_frag)) / n_frag,
        'ext_rates': np.full((n_dom, n_frag, n_frag), 0.3),
    }
    return params


def _build_pair(seq_length=10, n_dom=2, n_frag=1, seed=0):
    """Build a deterministic (states, anc_chars, desc_chars) tuple."""
    rng = np.random.RandomState(seed)
    states = []
    anc_chars = []
    desc_chars = []
    for _ in range(seq_length):
        r = rng.rand()
        if r < 0.65:
            states.append(_M)
            anc_chars.append(int(rng.randint(0, AA)))
            desc_chars.append(int(rng.randint(0, AA)))
        elif r < 0.80:
            states.append(_I)
            desc_chars.append(int(rng.randint(0, AA)))
        else:
            states.append(_D)
            anc_chars.append(int(rng.randint(0, AA)))
    return states, anc_chars, desc_chars


def _single_pair_ll(params, states, anc_chars, desc_chars, t, Q_lg, pi_lg,
                    n_dom=1, n_frag=1):
    """Canonical single-pair LL: chi at t, emissions at t (coherent by construction).

    Uses the same init_state=0 (SS), final_state=1 (EE) convention as
    _get_batched_fb_per_chi_jit — state INDICES in the MixDom model, not
    the type values (_S=0, _E=4 are type values; indices 0 and 1 are the
    actual SS and EE states in the MixDom transition matrix).

    IMPORTANT: log_subs must have shape (n_dom, A, A) and log_pis (n_dom, A)
    so that mixdom_constrained_emissions_vectorized's dom_idx indexing works.
    With n_dom=1 this means shape (1, A, A) / (1, A).
    """
    N = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)

    chi, _ = build_nested_trans(
        main_ins_rate=jnp.array(params['main_ins']),
        main_del_rate=jnp.array(params['main_del']),
        t=t,
        dom_ins_rates=jnp.array(params['dom_ins']),
        dom_del_rates=jnp.array(params['dom_del']),
        dom_weights=jnp.array(params['dom_weights']),
        frag_weights=jnp.array(params['frag_weights']),
        ext_rates=jnp.array(params['ext_rates']),
    )
    log_chi = safe_log(chi)

    L = len(states)
    states_arr = np.array(states, dtype=np.int32)
    anc_full = np.zeros(L, dtype=np.int32)
    desc_full = np.zeros(L, dtype=np.int32)
    m_or_d = (states_arr == _M) | (states_arr == _D)
    m_or_i = (states_arr == _M) | (states_arr == _I)
    anc_full[m_or_d] = anc_chars
    desc_full[m_or_i] = desc_chars

    sub_mat = np.array(transition_matrix(Q_lg, t))
    # Shape (n_dom, A, A) — must match what _process_pairs_batched builds:
    # it uses [None] (i.e. (1, A, A)) for the shared-sub case.
    log_subs = np.log(np.maximum(sub_mat, 1e-30))[None].astype(np.float32)  # (1, A, A)
    log_pis = np.log(np.maximum(np.asarray(pi_lg), 1e-30))[None].astype(np.float32)  # (1, A)

    log_emit = mixdom_constrained_emissions_vectorized(
        states_arr, anc_full, desc_full, st, N, log_subs, log_pis,
        n_frag=n_frag)

    padded_L = _pad_to_bin(L)
    padded_emit = np.full((padded_L, N), NEG_INF, dtype=np.float32)
    padded_emit[:L] = np.asarray(log_emit)

    # State INDICES: 0=SS (start), 1=EE (end) — matches _get_batched_fb_per_chi_jit
    SS_IDX, EE_IDX = 0, 1
    result = forward_backward_1d_padded(
        log_chi, jnp.array(padded_emit),
        seq_length=L, init_state=SS_IDX, final_state=EE_IDX)
    return float(result[0])


def _batch_1d_ll(params, pairs, Q_lg, pi_lg, n_dom=2, n_frag=1):
    """Run 1D batched forward per-pair-chi (the FIXED path) and return per-pair LLs."""
    import importlib
    tp = importlib.import_module('tkfmixdom.scripts.train_pfam')

    N = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)

    # Build batch_pairs in the format _process_pairs_batched expects:
    # (x_int, y_int, states, anc_chars, desc_chars, t_est)
    batch_pairs = []
    for states, anc, desc, t in pairs:
        states_arr = np.array(states, dtype=np.int32)
        m_or_d = (states_arr == _M) | (states_arr == _D)
        m_or_i = (states_arr == _M) | (states_arr == _I)
        anc_chars = np.array(anc, dtype=np.int32)
        desc_chars = np.array(desc, dtype=np.int32)
        x_int = anc_chars  # not actually used in 1D path (reconstructed from states)
        y_int = desc_chars
        batch_pairs.append((x_int, y_int, list(states_arr), list(anc_chars), list(desc_chars), t))

    delta = tp._process_pairs_batched(
        batch_pairs, params, st, Q_lg, pi_lg, N,
        alignment_to_states=None,  # not used in this path
        n_dom=n_dom, n_frag=n_frag)

    return delta  # contains 'total_ll', 'n_pairs', 'agg_n_chi'


def _incoherent_single_pair_ll_at_t_rep(params, states, anc_chars, desc_chars,
                                         t_pair, t_rep, Q_lg, pi_lg,
                                         n_dom=1, n_frag=1):
    """Intentionally WRONG: chi at t_rep, emissions at t_pair (the bug)."""
    N = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)

    # chi at t_rep (wrong global t — the bug)
    chi, _ = build_nested_trans(
        main_ins_rate=jnp.array(params['main_ins']),
        main_del_rate=jnp.array(params['main_del']),
        t=t_rep,
        dom_ins_rates=jnp.array(params['dom_ins']),
        dom_del_rates=jnp.array(params['dom_del']),
        dom_weights=jnp.array(params['dom_weights']),
        frag_weights=jnp.array(params['frag_weights']),
        ext_rates=jnp.array(params['ext_rates']),
    )
    log_chi_rep = safe_log(chi)

    L = len(states)
    states_arr = np.array(states, dtype=np.int32)
    anc_full = np.zeros(L, dtype=np.int32)
    desc_full = np.zeros(L, dtype=np.int32)
    m_or_d = (states_arr == _M) | (states_arr == _D)
    m_or_i = (states_arr == _M) | (states_arr == _I)
    anc_full[m_or_d] = anc_chars
    desc_full[m_or_i] = desc_chars

    # emissions at t_pair (per-pair t) — shape (1, A, A) for n_dom=1
    sub_mat = np.array(transition_matrix(Q_lg, t_pair))
    log_subs = np.log(np.maximum(sub_mat, 1e-30))[None].astype(np.float32)
    log_pis = np.log(np.maximum(np.asarray(pi_lg), 1e-30))[None].astype(np.float32)

    log_emit = mixdom_constrained_emissions_vectorized(
        states_arr, anc_full, desc_full, st, N, log_subs, log_pis,
        n_frag=n_frag)

    padded_L = _pad_to_bin(L)
    padded_emit = np.full((padded_L, N), NEG_INF, dtype=np.float32)
    padded_emit[:L] = np.asarray(log_emit)

    SS_IDX, EE_IDX = 0, 1
    result = forward_backward_1d_padded(
        log_chi_rep, jnp.array(padded_emit),
        seq_length=L, init_state=SS_IDX, final_state=EE_IDX)
    return float(result[0])


# ===========================================================================
# SECTION A — 1D-constrained (FIXED, should PASS)
# ===========================================================================

class TestCoherence1D:
    """Per-pair t coherence for 1D-constrained E-step path.

    These tests verify commit 5ec0b6db0's fix: _process_pairs_batched now
    builds chi at each pair's own t_est (not a shared global t_rep).
    All tests in this class should PASS on fixed code.

    NOTE: We use n_dom=1 to stay on the well-tested code path in
    _process_pairs_batched.  With n_dom>1 and no explicit dom_Qs/dom_pis,
    the shared-substitution branch builds log_subs with shape (1,A,A)
    while constrained.py expects (n_dom,A,A) — a separate pre-existing
    inconsistency that is not the target of these tests.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.Q_lg, self.pi_lg = rate_matrix_lg()
        self.params = _fresh_params(n_dom=1, n_frag=1, seed=7)
        self.n_dom, self.n_frag = 1, 1

    def test_A_single_pair_matches_batch_1d(self):
        """A (1D): A specific pair's batched LL == standalone single-pair LL.

        The batch contains two pairs with very different t_est (0.1 and 2.0).
        We check that the first pair's contribution to total_ll equals
        what we get running a single-pair forward at t=0.1.

        Fails on buggy code (shared global chi at median t≈1.05).
        """
        t0, t1 = 0.1, 2.0
        states0, anc0, desc0 = _build_pair(seq_length=10, n_dom=self.n_dom, seed=10)
        states1, anc1, desc1 = _build_pair(seq_length=10, n_dom=self.n_dom, seed=11)

        # Reference: canonical single-pair LL at t=t0
        ll_ref = _single_pair_ll(self.params, states0, anc0, desc0, t0,
                                  self.Q_lg, self.pi_lg,
                                  n_dom=self.n_dom, n_frag=self.n_frag)

        # Batch: pair0 at t0, pair1 at t1 — only total_ll is returned,
        # but we verify total matches sum of individual correct LLs.
        ll_ref1 = _single_pair_ll(self.params, states1, anc1, desc1, t1,
                                   self.Q_lg, self.pi_lg,
                                   n_dom=self.n_dom, n_frag=self.n_frag)

        pairs = [(states0, anc0, desc0, t0), (states1, anc1, desc1, t1)]
        delta = _batch_1d_ll(self.params, pairs, self.Q_lg, self.pi_lg,
                              n_dom=self.n_dom, n_frag=self.n_frag)

        assert delta is not None, "batch returned None (no pairs processed)"
        assert delta['n_pairs'] == 2
        total_batched = delta['total_ll']
        total_ref = ll_ref + ll_ref1

        assert np.isfinite(total_ref), f"Reference LL not finite: {total_ref}"
        assert np.isfinite(total_batched), f"Batch LL not finite: {total_batched}"
        assert abs(total_batched - total_ref) < 0.01, (
            f"1D-batch LL ({total_batched:.4f}) != sum of per-pair refs "
            f"({total_ref:.4f}). Delta={total_batched - total_ref:.4f}. "
            f"Per-pair refs: ll0={ll_ref:.4f}, ll1={ll_ref1:.4f}. "
            f"Regression: per-pair-t fix may not be applied.")

    def test_B_per_pair_vs_shared_chi_differ_1d(self):
        """B (1D): Batched LL (per-pair chi) != LL computed with shared chi at median t.

        Synthesizes two pairs with t=0.1 and t=2.0.  The batch total with
        per-pair chi must differ from the total computed with shared chi at
        median t≈1.05.  This directly catches the regression: if chi is
        incorrectly shared, the two totals would coincide for certain params.

        NOTE: The test asserts total_batched == sum(single-pair LLs at per-pair t)
        AND that the buggy incoherent sum is DIFFERENT.  This proves the fix
        produced a different result from the bug.
        """
        t0, t1 = 0.1, 2.0
        t_median = (t0 + t1) / 2.0  # 1.05 — the old global t_rep approximation

        states0, anc0, desc0 = _build_pair(seq_length=8, n_dom=self.n_dom, seed=20)
        states1, anc1, desc1 = _build_pair(seq_length=8, n_dom=self.n_dom, seed=21)

        ll0_correct = _single_pair_ll(self.params, states0, anc0, desc0, t0,
                                       self.Q_lg, self.pi_lg,
                                       n_dom=self.n_dom, n_frag=self.n_frag)
        ll1_correct = _single_pair_ll(self.params, states1, anc1, desc1, t1,
                                       self.Q_lg, self.pi_lg,
                                       n_dom=self.n_dom, n_frag=self.n_frag)
        total_correct = ll0_correct + ll1_correct

        # Incoherent (buggy) sums: chi at t_median, emissions at per-pair t
        ll0_bug = _incoherent_single_pair_ll_at_t_rep(
            self.params, states0, anc0, desc0, t_pair=t0, t_rep=t_median,
            Q_lg=self.Q_lg, pi_lg=self.pi_lg,
            n_dom=self.n_dom, n_frag=self.n_frag)
        ll1_bug = _incoherent_single_pair_ll_at_t_rep(
            self.params, states1, anc1, desc1, t_pair=t1, t_rep=t_median,
            Q_lg=self.Q_lg, pi_lg=self.pi_lg,
            n_dom=self.n_dom, n_frag=self.n_frag)
        total_bug = ll0_bug + ll1_bug

        # Batch should match correct totals
        pairs = [(states0, anc0, desc0, t0), (states1, anc1, desc1, t1)]
        delta = _batch_1d_ll(self.params, pairs, self.Q_lg, self.pi_lg,
                              n_dom=self.n_dom, n_frag=self.n_frag)
        total_batched = delta['total_ll']

        # The batch total must be close to the per-pair correct sum
        assert abs(total_batched - total_correct) < 0.01, (
            f"Batch LL ({total_batched:.4f}) != correct per-pair sum "
            f"({total_correct:.4f}). Fix may not be applied.")

        # The bug total must differ from the correct total (to verify the
        # test is actually sensitive to this bug)
        assert abs(total_correct - total_bug) > 0.001, (
            f"Buggy total ({total_bug:.4f}) == correct total ({total_correct:.4f}) "
            f"— test insensitive to the bug (t0={t0}, t1={t1}, t_median={t_median}). "
            f"Try a wider t range.")

    def test_C_counts_coherence_1d(self):
        """C (1D): agg_n_chi from batch must equal sum of per-pair agg_n_chi.

        Under the buggy global-chi, counts were accumulated using posteriors
        from chi-at-t_rep rather than chi-at-t_pair, shifting the
        expected transition counts away from their per-pair-correct values.
        """
        t0, t1 = 0.1, 2.0
        states0, anc0, desc0 = _build_pair(seq_length=8, n_dom=self.n_dom, seed=30)
        states1, anc1, desc1 = _build_pair(seq_length=8, n_dom=self.n_dom, seed=31)

        N = mixdom_n_states(self.n_dom, self.n_frag)
        st = mixdom_state_types(self.n_dom, self.n_frag)

        def _single_pair_n_chi(states, anc, desc, t):
            """Run full FB at a single pair's t and return agg_n_chi."""
            chi, _ = build_nested_trans(
                main_ins_rate=jnp.array(self.params['main_ins']),
                main_del_rate=jnp.array(self.params['main_del']),
                t=t,
                dom_ins_rates=jnp.array(self.params['dom_ins']),
                dom_del_rates=jnp.array(self.params['dom_del']),
                dom_weights=jnp.array(self.params['dom_weights']),
                frag_weights=jnp.array(self.params['frag_weights']),
                ext_rates=jnp.array(self.params['ext_rates']),
            )
            log_chi = safe_log(chi)
            L = len(states)
            states_arr = np.array(states, dtype=np.int32)
            anc_full = np.zeros(L, dtype=np.int32)
            desc_full = np.zeros(L, dtype=np.int32)
            m_or_d = (states_arr == _M) | (states_arr == _D)
            m_or_i = (states_arr == _M) | (states_arr == _I)
            anc_full[m_or_d] = anc
            desc_full[m_or_i] = desc
            sub_mat = np.array(transition_matrix(self.Q_lg, t))
            log_subs = np.log(np.maximum(sub_mat, 1e-30))[None].astype(np.float32)
            log_pis = np.log(np.maximum(np.asarray(self.pi_lg), 1e-30))[None].astype(np.float32)
            log_emit = mixdom_constrained_emissions_vectorized(
                states_arr, anc_full, desc_full, st, N, log_subs, log_pis,
                n_frag=self.n_frag)
            padded_L = _pad_to_bin(L)
            padded_emit = np.full((padded_L, N), NEG_INF, dtype=np.float32)
            padded_emit[:L] = np.asarray(log_emit)
            SS_IDX, EE_IDX = 0, 1
            _, _, n_chi = forward_backward_1d_padded(
                log_chi, jnp.array(padded_emit),
                seq_length=L, init_state=SS_IDX, final_state=EE_IDX)
            return np.asarray(n_chi)

        n_chi0 = _single_pair_n_chi(states0, anc0, desc0, t0)
        n_chi1 = _single_pair_n_chi(states1, anc1, desc1, t1)
        n_chi_ref = n_chi0 + n_chi1

        pairs = [(states0, anc0, desc0, t0), (states1, anc1, desc1, t1)]
        delta = _batch_1d_ll(self.params, pairs, self.Q_lg, self.pi_lg,
                              n_dom=self.n_dom, n_frag=self.n_frag)

        n_chi_batch = delta['agg_n_chi']
        max_err = float(np.max(np.abs(n_chi_batch - n_chi_ref)))
        assert max_err < 0.02, (
            f"agg_n_chi from batch diverges from sum of per-pair n_chi. "
            f"Max absolute error: {max_err:.6f}. "
            f"Buggy global-chi would shift posteriors and transition counts.")


# ===========================================================================
# SECTION — Val-eval 1D path (FIXED, should PASS)
# ===========================================================================

class TestCoherenceValEval1D:
    """Per-pair t coherence for _evaluate_on_split's 1D path.

    Commit 5ec0b6db0 also fixed _evaluate_on_split's 1D forward-only path
    (the `else:` branch, not unaligned/match-aligned).  These tests verify
    that the val path also produces per-pair-correct LLs.

    NOTE: n_dom=1 for the same reason as TestCoherence1D (avoid separate
    pre-existing n_dom>1 inconsistency in shared-sub path).
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.Q_lg, self.pi_lg = rate_matrix_lg()
        self.params = _fresh_params(n_dom=1, n_frag=1, seed=42)
        self.n_dom, self.n_frag = 1, 1

    def test_D_val_1d_coherence(self):
        """D (val 1D): Val eval per-pair LLs must match standalone single-pair LLs.

        Exercises _build_log_chi_stack + _get_batched_fwd_per_chi_jit inside
        the 1D branch of _evaluate_on_split.
        """
        import importlib
        tp = importlib.import_module('tkfmixdom.scripts.train_pfam')

        t0, t1 = 0.1, 2.0
        states0, anc0, desc0 = _build_pair(seq_length=8, n_dom=self.n_dom, seed=50)
        states1, anc1, desc1 = _build_pair(seq_length=8, n_dom=self.n_dom, seed=51)

        ll0_ref = _single_pair_ll(self.params, states0, anc0, desc0, t0,
                                   self.Q_lg, self.pi_lg,
                                   n_dom=self.n_dom, n_frag=self.n_frag)
        ll1_ref = _single_pair_ll(self.params, states1, anc1, desc1, t1,
                                   self.Q_lg, self.pi_lg,
                                   n_dom=self.n_dom, n_frag=self.n_frag)
        total_ref = ll0_ref + ll1_ref

        # Replicate the 1D forward-only inner loop of _evaluate_on_split directly.
        # We don't call _evaluate_on_split (it needs MSA files) but reproduce
        # its logic here to test the chi-building part.
        N = mixdom_n_states(self.n_dom, self.n_frag)
        st = mixdom_state_types(self.n_dom, self.n_frag)

        from collections import defaultdict
        buckets = defaultdict(list)

        for (states, anc, desc, t) in [(states0, anc0, desc0, t0),
                                        (states1, anc1, desc1, t1)]:
            L = len(states)
            states_arr = np.array(states, dtype=np.int32)
            m_or_d = (states_arr == _M) | (states_arr == _D)
            m_or_i = (states_arr == _M) | (states_arr == _I)
            anc_full = np.zeros(L, dtype=np.int32)
            desc_full = np.zeros(L, dtype=np.int32)
            anc_full[m_or_d] = anc
            desc_full[m_or_i] = desc
            sub_mat = np.array(transition_matrix(self.Q_lg, t))
            # (1, A, A) shape for n_dom=1 — matches _process_pairs_batched's [None] convention
            log_subs = np.log(np.maximum(sub_mat, 1e-30))[None].astype(np.float32)
            log_pis = np.log(np.maximum(np.asarray(self.pi_lg), 1e-30))[None].astype(np.float32)
            log_emit = mixdom_constrained_emissions_vectorized(
                states_arr, anc_full, desc_full, st, N, log_subs, log_pis,
                n_frag=self.n_frag)
            padded_L = _pad_to_bin(L)
            padded_emit = np.full((padded_L, N), NEG_INF, dtype=np.float32)
            padded_emit[:L] = np.asarray(log_emit)
            buckets[padded_L].append((padded_emit, L, float(t)))

        batched_fwd_per_chi = tp._get_batched_fwd_per_chi_jit()
        total_ll = 0.0
        for padded_L, bucket in buckets.items():
            emit_stack = jnp.array(np.stack([item[0] for item in bucket]))
            lengths = jnp.array([item[1] for item in bucket], dtype=jnp.int32)
            t_ests = jnp.array([item[2] for item in bucket], dtype=jnp.float32)
            log_chi_stack = tp._build_log_chi_stack(self.params, t_ests)
            log_probs = batched_fwd_per_chi(log_chi_stack, emit_stack, lengths)
            total_ll += float(jnp.sum(log_probs))

        assert abs(total_ll - total_ref) < 0.01, (
            f"Val-eval 1D path: total_ll ({total_ll:.4f}) != "
            f"per-pair-correct sum ({total_ref:.4f}). "
            f"Fix to _evaluate_on_split 1D path may not be applied.")


# ===========================================================================
# SECTION — 2D-unaligned path (FIXED by other agent — tests should PASS)
# ===========================================================================

class TestCoherence2D:
    """Per-pair t coherence for 2D-unaligned E-step path.

    _process_pairs_batched_2d now also takes chi_params and builds per-pair
    chi (matching the 1D fix).  These tests verify that fix.

    NOTE: Params are set to have small main_ins/main_del so that the 2D DP
    does not hit NEG_INF on short sequences (very large main_ins drives
    chi[S,I] near 1 and makes 2D DP numerically unstable for short seqs).
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.Q_lg, self.pi_lg = rate_matrix_lg()
        # Use fixed numerically stable params (small ins/del rates so 2D DP converges)
        self.params = {
            'main_ins':  0.03,
            'main_del':  0.04,
            'dom_ins':   np.array([0.05]),
            'dom_del':   np.array([0.06]),
            'dom_weights': np.array([1.0]),
            'frag_weights': np.array([[1.0]]),
            'ext_rates': np.full((1, 1, 1), 0.3),
        }
        self.n_dom, self.n_frag = 1, 1

    def _build_2d_pairs(self, t0, t1, seed=60):
        """Build (x_int, y_int, t_est) tuples (no alignment needed for 2D path)."""
        rng = np.random.RandomState(seed)
        L0 = 8  # use longer sequences to avoid 2D DP NEG_INF with small indel rates
        L1 = 8
        x0 = np.array([int(rng.randint(0, AA)) for _ in range(L0)], dtype=np.int32)
        y0 = np.array([int(rng.randint(0, AA)) for _ in range(L0 + 1)], dtype=np.int32)
        x1 = np.array([int(rng.randint(0, AA)) for _ in range(L1)], dtype=np.int32)
        y1 = np.array([int(rng.randint(0, AA)) for _ in range(L1)], dtype=np.int32)
        # Build minimal "aligned" states just to satisfy the tuple format
        states0 = [_M] * L0
        anc0 = list(x0)
        desc0 = list(y0[:L0])
        states1 = [_M] * L1
        anc1 = list(x1)
        desc1 = list(y1)
        pair0 = (x0, y0, states0, anc0, desc0, t0)
        pair1 = (x1, y1, states1, anc1, desc1, t1)
        return pair0, pair1

    def _single_2d_ll(self, x, y, t):
        """Canonical 2D single-pair LL: chi and emissions both at t."""
        from tkfmixdom.jax.dp.hmm import forward_backward_2d, pair_hmm_emissions_per_domain
        N = mixdom_n_states(self.n_dom, self.n_frag)
        st = mixdom_state_types(self.n_dom, self.n_frag)
        st_j = jnp.array(st)
        chi, _ = build_nested_trans(
            main_ins_rate=jnp.array(self.params['main_ins']),
            main_del_rate=jnp.array(self.params['main_del']),
            t=t,
            dom_ins_rates=jnp.array(self.params['dom_ins']),
            dom_del_rates=jnp.array(self.params['dom_del']),
            dom_weights=jnp.array(self.params['dom_weights']),
            frag_weights=jnp.array(self.params['frag_weights']),
            ext_rates=jnp.array(self.params['ext_rates']),
        )
        log_chi = safe_log(chi)
        sub_mat = np.array(transition_matrix(self.Q_lg, t))
        sub_matrices = np.tile(sub_mat[None], (self.n_dom, 1, 1))
        pis_arr = np.tile(np.array(self.pi_lg)[None], (self.n_dom, 1))
        log_emit = pair_hmm_emissions_per_domain(
            st_j, jnp.array(x), jnp.array(y),
            jnp.array(sub_matrices), jnp.array(pis_arr),
            self.n_dom, self.n_frag)
        log_prob, _, _ = forward_backward_2d(
            log_chi, st_j, jnp.array(x), jnp.array(y), None, None,
            log_emit_table=log_emit, real_Lx=len(x), real_Ly=len(y))
        return float(log_prob)

    def test_A2_single_pair_matches_batch_2d(self):
        """A (2D): Each pair's 2D-batched LL must match standalone 2D single-pair LL.

        Two pairs with t=0.1 and t=2.0.  The fix in _process_pairs_batched_2d
        builds per-pair chi (and sub_matrices) at each pair's t_est, so total
        batch LL must equal the sum of single-pair LLs at per-pair t.

        A buggy global-chi at t_rep would give a different total LL.
        """
        import importlib
        tp = importlib.import_module('tkfmixdom.scripts.train_pfam')

        t0, t1 = 0.1, 2.0
        pair0, pair1 = self._build_2d_pairs(t0, t1, seed=60)
        x0, y0 = pair0[0], pair0[1]
        x1, y1 = pair1[0], pair1[1]

        ll0_ref = self._single_2d_ll(x0, y0, t0)
        ll1_ref = self._single_2d_ll(x1, y1, t1)
        total_ref = ll0_ref + ll1_ref

        N = mixdom_n_states(self.n_dom, self.n_frag)
        st = mixdom_state_types(self.n_dom, self.n_frag)
        batch_pairs = [pair0, pair1]
        delta = tp._process_pairs_batched_2d(
            batch_pairs, self.params, st, self.Q_lg, self.pi_lg, N,
            n_dom=self.n_dom, n_frag=self.n_frag)

        assert delta is not None
        total_batched = delta['total_ll']

        assert np.isfinite(total_ref), f"Reference LL not finite: {total_ref}"
        assert np.isfinite(total_batched), f"Batch LL not finite: {total_batched}"
        assert abs(total_batched - total_ref) < 0.01, (
            f"2D-batch LL ({total_batched:.4f}) != correct per-pair sum "
            f"({total_ref:.4f}). Delta={total_batched - total_ref:.4f}. "
            f"Per-pair refs: ll0={ll0_ref:.4f}, ll1={ll1_ref:.4f}. "
            f"Regression: 2D per-pair-t fix may not be applied.")

    def test_B2_per_pair_vs_shared_chi_differ_2d(self):
        """B (2D): Batch LL == correct per-pair sum, and 1D-verified chi sensitivity.

        Verifies that chi at t matters (via 1D comparison, which is reliable)
        AND that the 2D batch total matches the per-pair correct sum.
        """
        import importlib
        tp = importlib.import_module('tkfmixdom.scripts.train_pfam')

        t0, t1 = 0.1, 2.0
        t_median = (t0 + t1) / 2.0
        pair0, pair1 = self._build_2d_pairs(t0, t1, seed=62)
        x0, y0 = pair0[0], pair0[1]
        x1, y1 = pair1[0], pair1[1]

        total_correct = self._single_2d_ll(x0, y0, t0) + self._single_2d_ll(x1, y1, t1)

        # Sensitivity check via 1D LL (avoids 2D NEG_INF for short sequences):
        # chi at t0 vs chi at t_median for any alignment of x0 produces different LL.
        # Use a known-good alignment (all-match for just the x0 chars).
        min_L = min(len(x0), len(y0))
        states_probe = [_M] * min_L
        anc_probe = list(x0[:min_L])
        desc_probe = list(y0[:min_L])
        ll_correct_1d = _single_pair_ll(self.params, states_probe, anc_probe, desc_probe, t0,
                                         self.Q_lg, self.pi_lg, n_dom=1, n_frag=1)
        ll_bug_1d = _incoherent_single_pair_ll_at_t_rep(
            self.params, states_probe, anc_probe, desc_probe,
            t_pair=t0, t_rep=t_median,
            Q_lg=self.Q_lg, pi_lg=self.pi_lg, n_dom=1, n_frag=1)
        assert abs(ll_correct_1d - ll_bug_1d) > 0.001, (
            f"1D chi-sensitivity check: correct LL ({ll_correct_1d:.4f}) == "
            f"buggy LL ({ll_bug_1d:.4f}) — chi at t doesn't matter here. "
            f"Try wider t range.")

        # Batch must match correct total
        N = mixdom_n_states(self.n_dom, self.n_frag)
        st = mixdom_state_types(self.n_dom, self.n_frag)
        batch_pairs = [pair0, pair1]
        delta = tp._process_pairs_batched_2d(
            batch_pairs, self.params, st, self.Q_lg, self.pi_lg, N,
            n_dom=self.n_dom, n_frag=self.n_frag)

        assert delta is not None
        total_batched = delta['total_ll']

        assert abs(total_batched - total_correct) < 0.01, (
            f"2D-batch LL ({total_batched:.4f}) != correct per-pair sum "
            f"({total_correct:.4f}). "
            f"Regression: 2D per-pair-t fix may not be applied.")


# ===========================================================================
# SECTION — Match-aligned path (FIXED by other agent — tests should PASS)
# ===========================================================================

class TestCoherenceMatchAligned:
    """Per-pair t coherence for match-aligned E-step path.

    _process_pairs_batched_match_aligned now also takes chi_params and
    builds per-pair chi + sub_matrices at each pair's t_est.  These tests
    verify that fix.

    NOTE: Same numerically stable params as TestCoherence2D (small ins/del).
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.Q_lg, self.pi_lg = rate_matrix_lg()
        # Use fixed numerically stable params (small ins/del rates)
        self.params = {
            'main_ins':  0.03,
            'main_del':  0.04,
            'dom_ins':   np.array([0.05]),
            'dom_del':   np.array([0.06]),
            'dom_weights': np.array([1.0]),
            'frag_weights': np.array([[1.0]]),
            'ext_rates': np.full((1, 1, 1), 0.3),
        }
        self.n_dom, self.n_frag = 1, 1

    def _build_match_pairs(self, t0, t1, seed=70):
        rng = np.random.RandomState(seed)
        # Use slightly different Lx/Ly so the 2D DP has room for insertions/deletions.
        # Longer sequences (8+) avoid 2D DP NEG_INF with small indel rates.
        L0x, L0y = 7, 8
        L1x, L1y = 8, 7
        x0 = np.array([int(rng.randint(0, AA)) for _ in range(L0x)], dtype=np.int32)
        y0 = np.array([int(rng.randint(0, AA)) for _ in range(L0y)], dtype=np.int32)
        x1 = np.array([int(rng.randint(0, AA)) for _ in range(L1x)], dtype=np.int32)
        y1 = np.array([int(rng.randint(0, AA)) for _ in range(L1y)], dtype=np.int32)
        # All-match alignment up to min(Lx, Ly); extra positions become inserts/deletes
        Lm0 = min(L0x, L0y)
        Lm1 = min(L1x, L1y)
        states0 = [_M] * Lm0 + [_I] * (L0y - Lm0)
        anc0 = list(x0[:Lm0])
        desc0 = list(y0)
        states1 = [_M] * Lm1 + [_D] * (L1x - Lm1)
        anc1 = list(x1)
        desc1 = list(y1[:Lm1])
        pair0 = (x0, y0, states0, anc0, desc0, t0)
        pair1 = (x1, y1, states1, anc1, desc1, t1)
        return pair0, pair1

    def _single_match_aligned_ll(self, x, y, states, t):
        """Canonical match-aligned 2D single-pair LL: chi and emissions both at t,
        with match states constrained to alignment positions from `states`."""
        from tkfmixdom.jax.dp.hmm import (
            forward_backward_2d, pair_hmm_emissions_per_domain,
            mask_emissions_match_aligned)
        st_j = jnp.array(mixdom_state_types(self.n_dom, self.n_frag))
        chi, _ = build_nested_trans(
            main_ins_rate=jnp.array(self.params['main_ins']),
            main_del_rate=jnp.array(self.params['main_del']),
            t=t,
            dom_ins_rates=jnp.array(self.params['dom_ins']),
            dom_del_rates=jnp.array(self.params['dom_del']),
            dom_weights=jnp.array(self.params['dom_weights']),
            frag_weights=jnp.array(self.params['frag_weights']),
            ext_rates=jnp.array(self.params['ext_rates']),
        )
        log_chi = safe_log(chi)
        sub_mat = np.array(transition_matrix(self.Q_lg, t))
        sub_matrices = np.tile(sub_mat[None], (self.n_dom, 1, 1))
        pis_arr = np.tile(np.array(self.pi_lg)[None], (self.n_dom, 1))
        log_emit = pair_hmm_emissions_per_domain(
            st_j, jnp.array(x), jnp.array(y),
            jnp.array(sub_matrices), jnp.array(pis_arr),
            self.n_dom, self.n_frag)
        # Extract match positions from states
        states_arr = np.array(states, dtype=np.int32)
        xi, yj = 0, 0
        match_is, match_js = [], []
        for s in states_arr:
            if s == _M:
                match_is.append(xi)
                match_js.append(yj)
                xi += 1
                yj += 1
            elif s == _I:
                yj += 1
            elif s == _D:
                xi += 1
        mi = jnp.array(match_is, dtype=jnp.int32)
        mj = jnp.array(match_js, dtype=jnp.int32)
        log_emit_masked = mask_emissions_match_aligned(log_emit, st_j, mi, mj)
        log_prob, _, _ = forward_backward_2d(
            log_chi, st_j, jnp.array(x), jnp.array(y), None, None,
            log_emit_table=log_emit_masked, real_Lx=len(x), real_Ly=len(y))
        return float(log_prob)

    def test_A3_single_pair_matches_batch_match_aligned(self):
        """A (match-aligned): Batch LL must match correct per-pair sum.

        Two pairs with t=0.1 and t=2.0.  The fix in
        _process_pairs_batched_match_aligned builds per-pair chi + sub_matrices,
        so total batch LL must equal the sum of single-pair LLs at per-pair t.

        Reference uses the same match-alignment constraints as the batch function
        (unconstrained 2D DP would give a different LL and is not the right reference).
        """
        import importlib
        tp = importlib.import_module('tkfmixdom.scripts.train_pfam')

        t0, t1 = 0.1, 2.0
        pair0, pair1 = self._build_match_pairs(t0, t1, seed=70)
        x0, y0, states0 = pair0[0], pair0[1], pair0[2]
        x1, y1, states1 = pair1[0], pair1[1], pair1[2]

        ll0_ref = self._single_match_aligned_ll(x0, y0, states0, t0)
        ll1_ref = self._single_match_aligned_ll(x1, y1, states1, t1)
        total_ref = ll0_ref + ll1_ref

        N = mixdom_n_states(self.n_dom, self.n_frag)
        st = mixdom_state_types(self.n_dom, self.n_frag)
        batch_pairs = [pair0, pair1]
        delta = tp._process_pairs_batched_match_aligned(
            batch_pairs, self.params, st, self.Q_lg, self.pi_lg, N,
            n_dom=self.n_dom, n_frag=self.n_frag)

        assert delta is not None
        total_batched = delta['total_ll']

        assert np.isfinite(total_ref), f"Reference LL not finite: {total_ref}"
        assert np.isfinite(total_batched), f"Batch LL not finite: {total_batched}"
        assert abs(total_batched - total_ref) < 0.01, (
            f"match-aligned batch LL ({total_batched:.4f}) != correct "
            f"per-pair sum ({total_ref:.4f}). "
            f"Per-pair refs: ll0={ll0_ref:.4f}, ll1={ll1_ref:.4f}. "
            f"Regression: match-aligned per-pair-t fix may not be applied.")

    def test_B3_per_pair_vs_shared_chi_differ_match_aligned(self):
        """B (match-aligned): Batch LL == correct per-pair sum, and chi sensitivity verified.

        Verifies that chi at t matters (via reliable 1D comparison) AND that the
        match-aligned batch total matches the per-pair correct sum.
        """
        import importlib
        tp = importlib.import_module('tkfmixdom.scripts.train_pfam')

        t0, t1 = 0.1, 2.0
        t_median = (t0 + t1) / 2.0
        pair0, pair1 = self._build_match_pairs(t0, t1, seed=72)
        x0, y0, states0 = pair0[0], pair0[1], pair0[2]
        x1, y1, states1 = pair1[0], pair1[1], pair1[2]

        total_correct = (self._single_match_aligned_ll(x0, y0, states0, t0) +
                         self._single_match_aligned_ll(x1, y1, states1, t1))

        # Sensitivity check via 1D LL (chi at t0 vs t_median produces different LL):
        min_L = min(len(x0), len(y0))
        states_probe = [_M] * min_L
        anc_probe = list(x0[:min_L])
        desc_probe = list(y0[:min_L])
        ll_correct_1d = _single_pair_ll(self.params, states_probe, anc_probe, desc_probe, t0,
                                         self.Q_lg, self.pi_lg, n_dom=1, n_frag=1)
        ll_bug_1d = _incoherent_single_pair_ll_at_t_rep(
            self.params, states_probe, anc_probe, desc_probe,
            t_pair=t0, t_rep=t_median,
            Q_lg=self.Q_lg, pi_lg=self.pi_lg, n_dom=1, n_frag=1)
        assert abs(ll_correct_1d - ll_bug_1d) > 0.001, (
            f"1D chi-sensitivity check: correct LL ({ll_correct_1d:.4f}) == "
            f"buggy LL ({ll_bug_1d:.4f}) — chi at t doesn't matter here. "
            f"Try wider t range.")

        # Batch must match correct total
        N = mixdom_n_states(self.n_dom, self.n_frag)
        st = mixdom_state_types(self.n_dom, self.n_frag)
        batch_pairs = [pair0, pair1]
        delta = tp._process_pairs_batched_match_aligned(
            batch_pairs, self.params, st, self.Q_lg, self.pi_lg, N,
            n_dom=self.n_dom, n_frag=self.n_frag)

        assert delta is not None
        total_batched = delta['total_ll']

        assert abs(total_batched - total_correct) < 0.01, (
            f"match-aligned batch LL ({total_batched:.4f}) != correct "
            f"per-pair sum ({total_correct:.4f}). "
            f"Regression: match-aligned per-pair-t fix may not be applied.")
