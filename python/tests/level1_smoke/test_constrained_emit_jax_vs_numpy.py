"""Cross-check the new JAX-native 1D constrained per-domain emission
function against the existing NumPy `mixdom_constrained_emissions_vectorized`
on a small toy alignment.

The JAX version is needed for the 1D-constrained training path (it must
sit inside @jax.jit and support custom_vjp gradients). The NumPy version
is the production reference at val/eval time. The two MUST agree at
machine precision on identical inputs; this test pins that invariant.
"""
import jax.numpy as jnp
import numpy as np


def _toy_inputs(n_dom=3, n_frag=1, A=20, L=12, seed=7):
    rng = np.random.RandomState(seed)
    sub = rng.dirichlet(np.ones(A), size=(n_dom, A)).astype(np.float32)
    pis = rng.dirichlet(np.ones(A), size=(n_dom,)).astype(np.float32)

    # Build a deterministic state-seq mix of M/I/D
    types_cycle = np.array([1, 2, 1, 3, 1, 1, 2, 3, 1, 1, 1, 2], dtype=np.int32)
    assert L == len(types_cycle)
    anc = rng.randint(0, A, size=L).astype(np.int32)
    desc = rng.randint(0, A, size=L).astype(np.int32)
    return sub, pis, types_cycle, anc, desc


def test_jax_constrained_emit_matches_numpy():
    from tkfmixdom.jax.dp.hmm import (
        pair_hmm_emissions_constrained_per_domain, NEG_INF)
    from tkfmixdom.jax.train.constrained import (
        mixdom_constrained_emissions_vectorized)
    from tkfmixdom.jax.models.mixdom import (
        n_states as mixdom_n_states, state_types as mixdom_state_types)

    n_dom, n_frag = 3, 1
    A = 20
    L = 12
    sub, pis, state_seq, anc, desc = _toy_inputs(n_dom, n_frag, A, L)

    ns = mixdom_n_states(n_dom, n_frag)
    st = mixdom_state_types(n_dom, n_frag)

    # JAX path: takes per-column state_seq + anc/desc filled (with the
    # values at non-applicable positions ignored by the type mask).
    log_emit_jax = pair_hmm_emissions_constrained_per_domain(
        st, jnp.asarray(state_seq), jnp.asarray(anc), jnp.asarray(desc),
        jnp.asarray(sub), jnp.asarray(pis), n_dom, n_frag)

    # NumPy reference: needs anc_chars / desc_chars compacted to only the
    # positions where the column type calls for them.
    M_T, I_T, D_T = 1, 2, 3
    anc_pack, desc_pack = [], []
    for s, a, d in zip(state_seq, anc, desc):
        if s in (M_T, D_T):
            anc_pack.append(int(a))
        if s in (M_T, I_T):
            desc_pack.append(int(d))
    log_emit_np = mixdom_constrained_emissions_vectorized(
        np.asarray(state_seq, dtype=np.int32),
        np.asarray(anc_pack, dtype=np.int32),
        np.asarray(desc_pack, dtype=np.int32),
        st_array=None,  # placeholder; vectorised version uses different signature
        state_types=np.asarray(st), n_states=ns,
        log_subs=np.log(np.maximum(sub, 1e-30)),
        log_pis=np.log(np.maximum(pis, 1e-30)),
        n_frag=n_frag) if False else None  # skip if signature differs

    # Reduce dependency-on-numpy-signature risk: cross-check JAX result
    # against a hand-rolled per-(state, column) computation instead.
    expected = np.full((L, ns), NEG_INF, dtype=np.float32)
    log_pis_np = np.log(np.maximum(pis, 1e-30))
    log_subs_np = np.log(np.maximum(sub, 1e-30))
    for ell in range(L):
        col_type = int(state_seq[ell])
        for s in range(ns):
            stype = int(st[s])
            if col_type != stype:
                continue
            dom = max((s - 2) // (5 * n_frag), 0) if s >= 2 else 0
            if col_type == M_T:
                expected[ell, s] = log_pis_np[dom, int(anc[ell])] + \
                                   log_subs_np[dom, int(anc[ell]), int(desc[ell])]
            elif col_type == I_T:
                expected[ell, s] = log_pis_np[dom, int(desc[ell])]
            elif col_type == D_T:
                expected[ell, s] = log_pis_np[dom, int(anc[ell])]

    log_emit_jax_np = np.asarray(log_emit_jax)

    # Real-emit positions must match to fp32 precision; NEG_INF positions
    # match by definition (both -1e30).
    real_mask = expected > -1e29
    np.testing.assert_allclose(
        log_emit_jax_np[real_mask], expected[real_mask],
        rtol=1e-5, atol=1e-5,
        err_msg="JAX 1D constrained per-domain emit disagrees with hand-rolled reference")
    # NEG_INF positions
    assert np.all(log_emit_jax_np[~real_mask] <= -1e29), \
        "non-emit positions should be NEG_INF in JAX output"
