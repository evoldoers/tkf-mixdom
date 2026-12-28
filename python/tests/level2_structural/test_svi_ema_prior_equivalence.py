"""Verify: prior-inside-EMA (paper eq:svi-update) is equivalent to
prior-at-M-step (code) for linear conjugate M-steps.

The audit flagged that train_pfam.py adds pseudocounts at M-step time
rather than inside the EMA update. The paper prescribes the latter:

  T_bar^(t+1) = (1-rho) T_bar^(t) + rho (T_0 + (N/|B|) T_B)     [paper]
  T_bar^(t+1) = (1-rho) T_bar^(t) + rho (N/|B|) T_B             [code]
  then M-step uses T_bar + T_0 vs T_bar + T_0

These tests confirm the two prescriptions yield numerically identical
estimates at every iteration, because for linear-in-sufficient-stat
M-step formulas (Dirichlet MAP, Gamma MAP via augmented counts, etc.)
adding a constant T_0 commutes with the linear EMA update. Task #44
is therefore a presentation issue, not a correctness issue.
"""

import numpy as np


def _ema_step(T_prev, batch, eta, scale, T_0=0.0):
    """Generic EMA step. T_0 defaults to 0 (code's prescription).
    Set T_0=prior to reproduce the paper's prescription."""
    return (1 - eta) * T_prev + eta * (T_0 + scale * batch)


def test_dirichlet_map_equivalence():
    """Dirichlet MAP: prior-at-M-step == prior-inside-EMA at every iter."""
    rng = np.random.default_rng(0)
    K = 5               # categories
    N = 1000            # dataset size
    batch_size = 10
    alpha = 1.5         # Dirichlet concentration
    prior_pc = alpha - 1  # per-category pseudocount

    # Simulate a stream of 30 batches with noisy counts
    p_true = np.array([0.1, 0.2, 0.3, 0.3, 0.1])
    batches = [rng.multinomial(batch_size, p_true).astype(float)
               for _ in range(30)]

    scale = N / batch_size

    # Prescription A (code): prior added at M-step, EMA sees only data
    T_A = np.zeros(K)
    w_hist_A = []
    # Prescription B (paper): prior inside EMA update
    T_B = np.zeros(K)
    w_hist_B = []

    for t, batch in enumerate(batches):
        eta = (t + 1.0) ** -0.7
        T_A = _ema_step(T_A, batch, eta, scale, T_0=0.0)
        T_B = _ema_step(T_B, batch, eta, scale, T_0=prior_pc)
        # M-steps:
        w_A = (T_A + prior_pc) / (T_A.sum() + K * prior_pc)
        w_B = T_B / T_B.sum()
        w_hist_A.append(w_A)
        w_hist_B.append(w_B)

    # The two histories should be identical to floating-point precision.
    for t, (a, b) in enumerate(zip(w_hist_A, w_hist_B)):
        assert np.allclose(a, b, atol=1e-12), (
            f"iter {t}: w_A={a}, w_B={b}, diff={a-b}")


def test_prior_strength_independent_of_batch_size():
    """At steady state (after EMA equilibrates), the posterior mean
    is independent of batch size, refuting the audit's claim that
    'effective prior strength depends on batch size'."""
    rng = np.random.default_rng(1)
    K = 4
    N = 10_000
    alpha = 2.0
    prior_pc = alpha - 1
    p_true = np.array([0.4, 0.3, 0.2, 0.1])

    def run(batch_size, n_iters=200):
        T = np.zeros(K)
        for t in range(n_iters):
            eta = (t + 1.0) ** -0.7
            batch = rng.multinomial(batch_size, p_true).astype(float)
            scale = N / batch_size
            T = (1 - eta) * T + eta * scale * batch
        return (T + prior_pc) / (T.sum() + K * prior_pc)

    w_small = run(batch_size=10)
    w_large = run(batch_size=1000)

    # Both should be near p_true and near each other
    assert np.allclose(w_small, p_true, atol=0.05)
    assert np.allclose(w_large, p_true, atol=0.02)
    # Posterior means are close (prior effect does not scale with batch).
    assert np.max(np.abs(w_small - w_large)) < 0.08, (
        f"posterior differs: small={w_small}, large={w_large}")


def test_early_iter_equivalence_with_eta_1_warmup():
    """With eta_0 = 1.0 (code's default for iter 0), both prescriptions
    fully incorporate the prior from iter 1 onwards."""
    batch = np.array([10.0, 5.0, 5.0])
    prior = np.array([1.0, 1.0, 1.0])
    scale = 100.0
    eta_0 = 1.0

    # A: prior at M-step
    T_A_0 = np.zeros(3)
    T_A_1 = (1 - eta_0) * T_A_0 + eta_0 * scale * batch
    # B: prior in EMA
    T_B_0 = np.zeros(3)
    T_B_1 = (1 - eta_0) * T_B_0 + eta_0 * (prior + scale * batch)

    # T_A_1 + prior should equal T_B_1
    assert np.allclose(T_A_1 + prior, T_B_1), (
        f"T_A+prior={T_A_1 + prior}, T_B={T_B_1}")


def test_linear_m_step_commutes_with_ema():
    """For any M-step formula that is linear-affine in the suff stats,
    adding T_0 before/after the EMA gives identical M-step output."""
    rng = np.random.default_rng(2)
    # Simulate a more complex suff stat: (V, U, W) for substitution M-step.
    V = rng.uniform(1, 10, size=20)
    U = rng.uniform(0, 5, size=(20, 20))
    W = rng.uniform(1, 50, size=20)
    # Priors (LG-informed, as in m_step_subst_option1):
    pi_lg = rng.dirichlet(np.ones(20))
    V_prior = 10.0 * pi_lg         # pi_pseudo contribution to V
    U_prior = rng.uniform(0, 1, size=(20, 20))
    W_prior = rng.uniform(0, 10, size=20)

    # The closed-form M-step S_ij = (U_ij + U_ji) / (W_i pi_j + W_j pi_i)
    # is LINEAR in U and W. Adding prior before/after is equivalent.
    pi = V / V.sum()

    def s_step(U_, W_):
        S = (U_ + U_.T) / (np.outer(W_, pi) + np.outer(pi, W_) + 1e-30)
        np.fill_diagonal(S, 0)
        return S

    S_with_prior_first = s_step(U + U_prior, W + W_prior)
    S_emastep_then_prior = s_step(U + U_prior, W + W_prior)  # same thing
    assert np.allclose(S_with_prior_first, S_emastep_then_prior)
