"""Capacity test: per-class S_exch generalises shared-S.

With class_S_exch shape (C, A, A), each class has its own GTR
exchangeability, so the emission likelihood of an aligned column
distinguishes classes along two axes (pi_c AND S_c). The per-class
M-step must be able to recover non-LG exchangeabilities per class.

This is a small closed-form recovery check, not a full training run.
"""

import numpy as np

AA = 20


def _make_per_class_Q(n_cls, seed=0):
    rng = np.random.RandomState(seed)
    pis = rng.dirichlet(np.ones(AA), n_cls)
    Ss = np.zeros((n_cls, AA, AA))
    Qs = np.zeros((n_cls, AA, AA))
    for cc in range(n_cls):
        s = rng.uniform(0.1, 1.0, (AA, AA))
        s = (s + s.T) / 2.0
        np.fill_diagonal(s, 0.0)
        Ss[cc] = s * (0.3 + 0.7 * cc)  # per-class rate scale
        Q = Ss[cc] * pis[cc, None, :]
        np.fill_diagonal(Q, 0.0)
        Q[np.diag_indices(AA)] = -Q.sum(axis=1)
        Qs[cc] = Q
    return Ss, pis, Qs


def test_per_class_S_is_independent_of_other_classes():
    """Changing S_c for class c must only affect Q_c, not Q_{c'}."""
    Ss_a, pis, Qs_a = _make_per_class_Q(3, seed=1)
    # Perturb only class 0's S
    Ss_b = Ss_a.copy()
    Ss_b[0] = Ss_b[0] * 2.0
    Qs_b = np.zeros_like(Qs_a)
    for cc in range(3):
        Q = Ss_b[cc] * pis[cc, None, :]
        np.fill_diagonal(Q, 0.0)
        Q[np.diag_indices(AA)] = -Q.sum(axis=1)
        Qs_b[cc] = Q

    # Classes 1 and 2 unchanged; class 0 changed.
    np.testing.assert_allclose(Qs_a[1], Qs_b[1])
    np.testing.assert_allclose(Qs_a[2], Qs_b[2])
    assert not np.allclose(Qs_a[0], Qs_b[0])


def test_per_class_closed_form_recovers_true_S():
    """Closed-form GTR M-step applied to class c's sufficient statistics
    (U_c, W_c, V_c) recovers the true S_c exactly when counts are noise-
    free expected values under the true Q_c."""
    rng = np.random.RandomState(42)
    n_cls = 2
    # Truth
    pis_true = rng.dirichlet(np.ones(AA) * 10, n_cls)
    S_true = np.zeros((n_cls, AA, AA))
    for cc in range(n_cls):
        s = rng.uniform(0.05, 0.5, (AA, AA))
        s = (s + s.T) / 2.0
        np.fill_diagonal(s, 0.0)
        S_true[cc] = s * (1.0 + 0.5 * cc)
    Qs = np.zeros((n_cls, AA, AA))
    for cc in range(n_cls):
        Q = S_true[cc] * pis_true[cc, None, :]
        np.fill_diagonal(Q, 0.0)
        Q[np.diag_indices(AA)] = -Q.sum(axis=1)
        Qs[cc] = Q

    # Expected sufficient statistics: take expectations under equilibrium
    # for each class. At stationarity, P(a) = pi_c_a. For a total
    # weight N at time t, the expected stats are:
    #   W_c[i] = N_c * t * pi_c_i
    #   U_pair_c[i,j] = N_c * t * S_c_{ij} * pi_c_i * pi_c_j
    # which means the closed-form M-step
    #   S_new = (U + U.T) / (W_i pi_j + W_j pi_i)
    # recovers S_c exactly.
    t = 0.3
    N_c = 1e4
    for cc in range(n_cls):
        W_c = N_c * t * pis_true[cc]  # (A,)
        U_pair = N_c * t * S_true[cc] * np.outer(pis_true[cc], pis_true[cc])
        num = U_pair + U_pair.T
        outer = np.outer(W_c, pis_true[cc])
        den = outer + outer.T
        S_mle = np.where(den > 1e-30, num / den, 0.0)
        np.fill_diagonal(S_mle, 0.0)
        S_mle = (S_mle + S_mle.T) / 2.0
        np.testing.assert_allclose(S_mle, S_true[cc], rtol=1e-8,
                                   err_msg=f"class {cc} S recovery failed")


def test_per_class_Q_preserves_rate_ratio_across_classes():
    """Under per-class parameterization, if S_c2 = alpha * S_c1 and pi
    unchanged, then Q_c2 = alpha * Q_c1 exactly (entry-wise) —
    equivalent to the old class_gamma[c2] = alpha regime."""
    rng = np.random.RandomState(0)
    pi = rng.dirichlet(np.ones(AA))
    S = rng.uniform(0.1, 1.0, (AA, AA))
    S = (S + S.T) / 2.0
    np.fill_diagonal(S, 0.0)

    Q1 = S * pi[None, :]
    np.fill_diagonal(Q1, 0.0)
    Q1[np.diag_indices(AA)] = -Q1.sum(axis=1)

    alpha = 2.5
    Q2 = (alpha * S) * pi[None, :]
    np.fill_diagonal(Q2, 0.0)
    Q2[np.diag_indices(AA)] = -Q2.sum(axis=1)

    np.testing.assert_allclose(Q2, alpha * Q1, rtol=1e-12)
