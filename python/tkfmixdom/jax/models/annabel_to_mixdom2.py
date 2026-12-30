"""Convert Annabel's hierarchical-mixture parameters to MixDom2 flat-class format.

Exact import (no marginalization). Annabel's hierarchy:

    c_dom    ~ Categorical(domain_class_probs)              # (D,)
    c_frag   ~ Categorical(frag_class_probs[c_dom])         # (D, F)
    c_site   ~ Categorical(site_class_probs[c_dom, c_frag]) # (D, F, S)
    c_subrate ~ Categorical(rate_mult_probs[d,f,s])         # (D, F, S, R)
    pi[d,f,s,a]                                             # (D, F, S, A)
    rate_mult[d,f,s,r]                                      # (D, F, S, R)
    S_GTR shared, normalized inside Q construction

is mapped to MixDom2 (flat global classes) by enumerating C = D*F*S*R global
class indices, with classdist[d, f, c] non-zero only when c corresponds to
(d, f, *, *).

For a class c = (d, f, s, r):
    class_pis[c]     = pi[d, f, s]
    class_S_exch[c]  = (rate_mult[d,f,s,r] / mean_rate(S_GTR, pi[d,f,s])) * S_GTR
    classdist[d,f,c] = site_class_probs[d,f,s] * rate_mult_probs[d,f,s,r]

Then in MixDom2 emission:
    P(a, b | match, d, f, t) = sum_c classdist[d,f,c] · class_pis[c,a]
                                      · [exp(class_S_exch[c]·class_pis[c]·t)]_{a,b}

This reproduces Annabel's joint emission exactly (verified by
`verify_import_matches_annabel` below).
"""

import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np

from ..core.ctmc import transition_matrix

AA = 20


def load_annabel_params(params_dir):
    """Load all parameter files from an Annabel model directory.

    Args:
        params_dir: path to directory containing PARAMS-* files

    Returns:
        dict with keys:
            domain_class_probs: (C_dom,)
            frag_class_probs: (C_dom, C_frag)
            site_class_probs: (C_dom, C_frag, C_site)
            rate_mult_probs: (C_dom, C_frag, C_site, C_subrate)
            equilibriums: (C_dom, C_frag, C_site, 20)
            rate_multipliers: (C_dom, C_frag, C_site, C_subrate)
            gtr_exch: (20, 20) or None
            top_lambda: float
            top_mu: float
            frag_lambda: (C_dom,)
            frag_mu: (C_dom,)
            r_extend: (C_dom, C_frag)
            n_dom: int
            n_frag: int
            n_site: int
            n_subrate: int
    """
    d = {}

    d['domain_class_probs'] = np.load(
        os.path.join(params_dir, 'PARAMS-MAT_domain_class_probs.npy'))
    d['frag_class_probs'] = np.load(
        os.path.join(params_dir, 'PARAMS-MAT_frag_class_probs.npy'))
    d['site_class_probs'] = np.load(
        os.path.join(params_dir, 'PARAMS-MAT_site_class_probs.npy'))
    d['rate_mult_probs'] = np.load(
        os.path.join(params_dir, 'PARAMS-MAT_rate_mult_probs.npy'))
    d['equilibriums'] = np.load(
        os.path.join(params_dir, 'PARAMS-MAT_equilibriums-per-site-class.npy'))
    d['rate_multipliers'] = np.load(
        os.path.join(params_dir, 'PARAMS-MAT_rate_multipliers.npy'))

    gtr_path = os.path.join(params_dir, 'PARAMS-MAT_gtr-exchangeabilities.npy')
    if os.path.exists(gtr_path):
        d['gtr_exch'] = np.load(gtr_path)
    else:
        d['gtr_exch'] = None

    with open(os.path.join(params_dir,
              'PARAMS-DICT_top_level_tkf91_indel_params.pkl'), 'rb') as f:
        tkf91 = pickle.load(f)
    d['top_lambda'] = float(tkf91['lambda'])
    d['top_mu'] = float(tkf91['mu'])

    with open(os.path.join(params_dir,
              'PARAMS-DICT_fragment_tkf92_indel_params.pkl'), 'rb') as f:
        tkf92 = pickle.load(f)
    d['frag_lambda'] = np.asarray(tkf92['lambda'])
    d['frag_mu'] = np.asarray(tkf92['mu'])
    d['r_extend'] = np.asarray(tkf92['r_extend'])

    d['n_dom'] = d['domain_class_probs'].shape[0]
    d['n_frag'] = d['frag_class_probs'].shape[1]
    d['n_site'] = d['site_class_probs'].shape[2]
    d['n_subrate'] = d['rate_mult_probs'].shape[3]

    return d


def build_emission_tables(annabel_params, t):
    """Build per-(domain, fragment) emission log-probability tables.

    Pure JAX — safe inside jax.vmap. Uses transition_matrix +
    build_rate_matrix instead of scipy.expm.

    Returns:
        log_match_emit: (n_dom, n_frag, 21, 21) log P(a,b | match)
        log_ins_emit: (n_dom, n_frag, 21) log pi(a) for inserts
        log_del_emit: (n_dom, n_frag, 21) log pi(a) for deletes
    """
    # Annabel deliberately factorises evolutionary rate as
    # P(a -> b | t) = transition_matrix(Q, rate_mult * t) where Q is
    # built from per-(domain, fragment, site) (S_exch, pi_s) and
    # unit-normalised to mean rate 1. The absolute rate scale lives
    # entirely in `rate_multipliers` (see `_single_joint` below). Hence
    # unit normalisation here is intentional, not a bug — without it
    # `rate_multipliers` and the equilibrium-mean-rate of (S, pi_s)
    # would double-count rate scale. We pass acknowledged_lossy=True to
    # silence the UserWarning that the unnormalised-by-default policy
    # raises at all call sites of build_rate_matrix_unit_normalized.
    from functools import partial as _partial
    from ..core.ctmc import build_rate_matrix_unit_normalized
    _build_Q = _partial(build_rate_matrix_unit_normalized,
                        acknowledged_lossy=True)

    p = annabel_params
    n_dom, n_frag, n_site, n_subrate = p['n_dom'], p['n_frag'], p['n_site'], p['n_subrate']
    A = 20

    site_probs = jnp.array(p['site_class_probs'], dtype=jnp.float64)   # (D, F, S)
    rate_probs = jnp.array(p['rate_mult_probs'], dtype=jnp.float64)    # (D, F, S, R)
    pis_raw = jnp.array(p['equilibriums'][:, :, :, :A], dtype=jnp.float64)
    rate_mults = jnp.array(p['rate_multipliers'], dtype=jnp.float64)   # (D, F, S, R)
    S_exch = jnp.array(p['gtr_exch'][:A, :A], dtype=jnp.float64) if p['gtr_exch'] is not None \
             else jnp.ones((A, A), dtype=jnp.float64)

    pis = jnp.maximum(pis_raw, 1e-30)
    pis = pis / pis.sum(axis=-1, keepdims=True)

    # Flatten (D, F, S, R) → (N,) for vmap over all expm calls at once
    N = n_dom * n_frag * n_site * n_subrate
    pis_flat = jnp.broadcast_to(
        pis[:, :, :, None, :], (n_dom, n_frag, n_site, n_subrate, A)
    ).reshape(N, A)
    rates_flat = rate_mults.reshape(N)
    # weights = P(s|d,f) * P(r|d,f,s)
    weights_flat = (site_probs[:, :, :, None] * rate_probs).reshape(N)
    # (d, f) indices for segment_sum
    df_flat = jnp.arange(n_dom * n_frag).repeat(n_site * n_subrate)

    def _single_joint(pi_s, rm):
        Q_s = _build_Q(S_exch, pi_s)
        Pt = transition_matrix(Q_s, rm * t)
        return pi_s[:, None] * Pt  # (A, A) joint

    all_joints = jax.vmap(_single_joint)(pis_flat, rates_flat)  # (N, A, A)
    weighted = weights_flat[:, None, None] * all_joints

    # Sum per (d, f)
    match_emit = jax.ops.segment_sum(weighted, df_flat, n_dom * n_frag)  # (D*F, A, A)
    match_emit = match_emit.reshape(n_dom, n_frag, A, A)

    # Marginal pi per (d, f): sum_s P(s|d,f) * pi(d,f,s)
    marginal_pi = jnp.einsum('dfs,dfsa->dfa', site_probs, pis)  # (D, F, A)

    # Pad to 21 for wildcard
    log_match = jnp.log(jnp.maximum(match_emit, 1e-300))
    log_match = jnp.pad(log_match, ((0, 0), (0, 0), (0, 1), (0, 1)),
                        constant_values=0.0)
    log_ins = jnp.log(jnp.maximum(marginal_pi, 1e-300))
    log_ins = jnp.pad(log_ins, ((0, 0), (0, 0), (0, 1)),
                      constant_values=0.0)
    log_del = log_ins

    return log_match, log_ins, log_del


def annabel_to_mixdom2_params(params_dir):
    """Load Annabel params and convert to MixDom2 params dict.

    Args:
        params_dir: path to Annabel params directory (e.g.
            /home/shared/mixdom_params/GTR_3dom_3frag_3site)

    Returns:
        params dict compatible with the train_pfam.py val-eval path. Keys:
        main_ins, main_del (scalars), dom_ins, dom_del (D,), dom_weights (D,),
        frag_weights (D,F), ext_rates (D,F) — auto-converted to (D,F,F) diag
        downstream — dom_pis (D,A), dom_S_exch (D,A,A), dom_Qs (D,A,A) [legacy],
        class_pis (C,A), class_S_exch (C,A,A), classdist (D,F,C), n_classes (int).
    """
    p = load_annabel_params(params_dir)
    n_dom = p['n_dom']
    n_frag = p['n_frag']
    n_site = p['n_site']
    n_subrate = p['n_subrate']
    n_classes = n_dom * n_frag * n_site * n_subrate

    # Equilibrium frequencies (D, F, S, A) — clip + renormalize for safety
    eq = np.asarray(p['equilibriums'][:, :, :, :AA], dtype=np.float64)
    eq = np.maximum(eq, 1e-30)
    eq = eq / eq.sum(axis=-1, keepdims=True)

    site_probs = np.asarray(p['site_class_probs'], dtype=np.float64)   # (D, F, S)
    rate_probs = np.asarray(p['rate_mult_probs'], dtype=np.float64)    # (D, F, S, R)
    rate_mult = np.asarray(p['rate_multipliers'], dtype=np.float64)    # (D, F, S, R)

    if p['gtr_exch'] is not None:
        S_GTR = np.asarray(p['gtr_exch'][:AA, :AA], dtype=np.float64)
        # Symmetrize for safety (already should be symmetric)
        S_GTR = 0.5 * (S_GTR + S_GTR.T)
    else:
        # F81: S_exch = ones (off-diagonal) so Q_ij = pi_j for i!=j
        S_GTR = np.ones((AA, AA), dtype=np.float64) - np.eye(AA)

    def _flat_idx(d, f, s, r):
        return ((d * n_frag + f) * n_site + s) * n_subrate + r

    class_pis = np.zeros((n_classes, AA), dtype=np.float64)
    class_S_exch = np.zeros((n_classes, AA, AA), dtype=np.float64)
    classdist = np.zeros((n_dom, n_frag, n_classes), dtype=np.float64)

    for d in range(n_dom):
        for f in range(n_frag):
            for s in range(n_site):
                pi_dfs = eq[d, f, s]
                # Mean rate of unscaled GTR Q with this pi:
                # Q[i,i] = -sum_{j != i} S_GTR[i,j] * pi_dfs[j]
                # mean_rate = -sum_i pi_dfs[i] * Q[i,i] = sum_i pi_dfs[i] sum_j!=i S[i,j] pi[j]
                Q_off = S_GTR * pi_dfs[None, :]
                np.fill_diagonal(Q_off, 0.0)
                row_sums = Q_off.sum(axis=1)  # (A,) = -Q[i,i]
                mean_rate = float((pi_dfs * row_sums).sum())
                mean_rate = max(mean_rate, 1e-30)
                for r in range(n_subrate):
                    c = _flat_idx(d, f, s, r)
                    class_pis[c] = pi_dfs
                    # class_S_exch[c]·class_pis[c]·t in MixDom2 is the per-class
                    # rate matrix exponent. We want it equal to
                    #   rate_mult[d,f,s,r] · Q_normalized(pi_dfs) · t
                    # where Q_normalized = S_GTR · pi / mean_rate. So
                    #   class_S_exch[c] = (rate_mult[d,f,s,r] / mean_rate) · S_GTR
                    scale = rate_mult[d, f, s, r] / mean_rate
                    class_S_exch[c] = scale * S_GTR
                    classdist[d, f, c] = site_probs[d, f, s] * rate_probs[d, f, s, r]

    # Sanity: classdist row sums (over c) should be 1 for each (d,f)
    row_sums = classdist.sum(axis=-1)
    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise ValueError(
            f"classdist row sums not 1: min={row_sums.min():.6f}, "
            f"max={row_sums.max():.6f}")

    # Top-level + per-domain TKF rates / weights / fragment weights
    main_ins = float(p['top_lambda'])
    main_del = float(p['top_mu'])
    dom_ins = np.asarray(p['frag_lambda'], dtype=np.float64)
    dom_del = np.asarray(p['frag_mu'], dtype=np.float64)
    dom_weights = np.asarray(p['domain_class_probs'], dtype=np.float64)
    frag_weights = np.asarray(p['frag_class_probs'], dtype=np.float64)
    ext_rates = np.asarray(p['r_extend'], dtype=np.float64)  # (D, F)

    # Legacy MixDom1 fields — populate with sensible per-domain marginals
    # (these are used only by the MixDom1 code path; under MixDom2 they are
    # ignored once classdist/class_pis/class_S_exch are present).
    marg_pi_df = np.einsum('dfs,dfsa->dfa', site_probs, eq)  # (D, F, A)
    dom_pis = np.einsum('df,dfa->da', frag_weights, marg_pi_df)  # (D, A)
    dom_pis = dom_pis / dom_pis.sum(axis=-1, keepdims=True)
    dom_S_exch = np.tile(S_GTR[None], (n_dom, 1, 1))
    dom_Qs = np.zeros((n_dom, AA, AA))
    for d in range(n_dom):
        Q = S_GTR * dom_pis[d, None, :]
        np.fill_diagonal(Q, 0.0)
        Q[np.diag_indices(AA)] = -Q.sum(axis=1)
        dom_Qs[d] = Q

    return {
        'main_ins': main_ins,
        'main_del': main_del,
        'dom_ins': dom_ins,
        'dom_del': dom_del,
        'dom_weights': dom_weights,
        'frag_weights': frag_weights,
        'ext_rates': ext_rates,
        'dom_Qs': dom_Qs,
        'dom_pis': dom_pis,
        'dom_S_exch': dom_S_exch,
        'class_S_exch': class_S_exch,
        'class_pis': class_pis,
        'classdist': classdist,
        'n_classes': n_classes,
    }


def verify_import_matches_annabel(params_dir, t=0.5, atol=1e-8, rtol=1e-6):
    """Verify the imported MixDom2 params reproduce Annabel's per-(d,f) joint
    match emission `pi · expm(Q·t)` exactly (modulo float precision).

    Compares:
      MixDom2 reconstructed: sum_c classdist[d,f,c] · pi_c[a] · [expm(Q_c t)]_{ab}
      Annabel direct:        from build_emission_tables(p, t) → log_match (D, F, A, A)

    Both should equal Annabel's hierarchical mixture joint.
    """
    import os
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    p_ann = load_annabel_params(params_dir)
    p_mxd = annabel_to_mixdom2_params(params_dir)

    # Annabel direct
    log_m_ann, _, _ = build_emission_tables(p_ann, t)
    joint_ann = np.exp(np.asarray(log_m_ann[:, :, :AA, :AA]))  # (D, F, A, A)

    # MixDom2 reconstructed via our class formulation
    n_dom = p_mxd['classdist'].shape[0]
    n_frag = p_mxd['classdist'].shape[1]
    n_classes = p_mxd['n_classes']

    # Build per-class joint = pi_c[a] · [expm(Q_c t)]_{ab}
    def _per_class_joint(c):
        pi_c = jnp.asarray(p_mxd['class_pis'][c])
        S_c = jnp.asarray(p_mxd['class_S_exch'][c])
        # Build Q from S * pi (off-diag) + diag adjustment
        Q_off = S_c * pi_c[None, :]
        Q_off = Q_off - jnp.diag(jnp.diag(Q_off))
        Q = Q_off - jnp.diag(Q_off.sum(axis=1))
        Pt = transition_matrix(Q, t)
        return pi_c[:, None] * Pt  # (A, A)

    per_class = np.stack([np.asarray(_per_class_joint(c)) for c in range(n_classes)])
    cd = p_mxd['classdist']  # (D, F, C)
    joint_mxd = np.einsum('dfc,cab->dfab', cd, per_class)

    diff = np.abs(joint_mxd - joint_ann)
    rel = diff / np.maximum(np.abs(joint_ann), 1e-30)
    max_abs = float(diff.max())
    max_rel = float(rel.max())
    ok = max_abs < atol or max_rel < rtol

    return {
        'ok': bool(ok),
        'max_abs_diff': max_abs,
        'max_rel_diff': max_rel,
        'shape': joint_ann.shape,
        'n_classes': n_classes,
    }


if __name__ == '__main__':
    import sys
    pdir = sys.argv[1] if len(sys.argv) > 1 else \
        '/home/shared/mixdom_params/GTR_3dom_3frag_3site'
    print(f"Importing {pdir}")
    res = verify_import_matches_annabel(pdir, t=0.5)
    print(res)
    print("OK" if res['ok'] else "MISMATCH")
