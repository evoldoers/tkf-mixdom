# WRONG/RIGHT: per-pair-t recidivism via the diagnostic `agg_n_chi`

**Date logged**: 2026-04-29
**Reporter**: user, after Claude proposed the WRONG path during Phase 5
of the Adam refactor.

## The pattern (one-line)

A previously-fixed silent-simplification bug, surfacing again because the
old (broken) aggregate was left in the data dict for diagnostic logging,
and a future agent (Claude) used the diagnostic as if it were a
sufficient statistic — regressing to the t_rep approximation.

## Backstory

The TKF training pipeline went through this trajectory on per-pair-t:

1. **Original (wrong)**: The chi-axis E-step aggregated transition counts
   `n_chi` across all pairs in a minibatch into a single `(N, N)` tensor
   `agg_n_chi`, then computed the M-step gradient via
   `Σ_ij agg_n_chi[i,j] · log τ_ij(λ, μ, t_rep)`. Because `τ_ij`
   depends on the per-pair `t_p` and `t_rep` is a single representative
   time (median of `t_est` from the manifest), this is a
   **t_rep approximation** — incorrect for any pair whose `t_p ≠ t_rep`.
   The error grows with the spread of `t_est` across the dataset (which
   is large for Pfam: a few-decade spread in pair distances).

2. **Fix (right)**: The user pushed through a per-pair-t-correct
   computation. `_process_pairs_batched(_2d)` now accumulates per-pair
   `(n_chi_p, t_p)` records and feeds them through
   `exact_suffstats_per_pair_batch` (in
   `tkfmixdom/jax/models/exact_suffstats.py`). The output is a dict
   `delta['exact_ss']` of **BDI sufficient statistics** computed per
   pair at that pair's own `t_p`, then summed:

   - top-level: `top_E_B`, `top_E_D`, `top_E_S`, `top_T_obs`
   - per-domain: `dom_E_B`, `dom_E_D`, `dom_E_S`, `dom_T_obs`
   - plus `top_5x5`, `dom_M_5x5`, `dom_kappa`, `dom_1mkappa`, `ext`,
     `term`, `dom_w`, `frag_w` (per-pair-t-restored count tensors).

   The TKF Q-function in BDI form (tkf.tex eq lines 783–786) is
   **t-parameter-free**:

   ```
   ℓ_1(λ, μ; B, D, L, M, S, T)
     = (B + L) log λ + (D - L - M) log μ + M log(μ - λ)
       - (λ + μ) S - λ T
   ```

   where `t` enters only through aggregated `S` and `T` (each a sum of
   per-pair-t-correct integrals). Differentiating in (λ, μ) and setting
   to zero recovers the κ-quadratic of `m_step_indel_quadratic`. The
   SVI-BW M-step (`train_pfam.py:5497-5560`) consumes this BDI form.

3. **The trap**: After the fix, the OLD `agg_n_chi` was *kept in the
   delta dict for diagnostic logging* (e.g. printing
   "top_5x5 sum: %.1f" in the iteration block). The user did not ask
   for this — Claude left it as a courtesy. From outside, `agg_n_chi`
   looks like a legitimate sufficient statistic of shape `(N, N)`.

4. **Recidivism**: When Claude began designing Phase 5 (Adam loop using
   the SVI-BW E-step's δ), Claude saw `agg_n_chi` in the delta and
   proposed:

   ```python
   # WRONG — regresses to t_rep, even though exact_ss is right there.
   def adam_loss_from_delta(uc, delta, ..., t):
       params = to_constrained(uc, ...)
       params['t'] = t  # 'rep time'
       n_trans = delta['agg_n_chi']
       log_p = expected_ll('mixdom', params, n_trans,
                           subst_suffstats=(agg_u, agg_w),
                           pi_obs_counts=...)
       ...
   ```

   `expected_ll`'s chi term is `Σ_ij n_trans[i,j] · log τ_ij(t)` — i.e.
   exactly the t_rep approximation that step 2 fixed. Claude even
   *acknowledged in writing* that this would be a t_rep approximation,
   and suggested it as an "MVP" for Phase 5.

5. **User catch**: "WHOA. STOP. ... That is INCORRECT. Another example
   of why rigor-auditor is crucial. I had thought we had fixed this."

## The lesson

**Diagnostic aggregates that share a data dict with corrected sufficient
statistics are a trap.** A future agent will not always remember (or
read carefully enough to notice) that the diagnostic value is NOT a
sufficient statistic — and will use it as one, regressing the bug it
once replaced.

Two acceptable mitigations (in priority order):

1. **Remove the diagnostic from the suff-stat dict.** Compute it
   separately for the log message; do not let it sit alongside the
   per-pair-t-correct values in the same dict.
2. **If you must keep it**, prefix the key with `_diag_` (or similar)
   and add a docstring on the producing function that says
   "**NOT A SUFFICIENT STATISTIC** — for logging only. The
   per-pair-t-correct equivalent is `exact_ss['top_5x5']` /
   `exact_ss['top_E_B']` / ...". Make it impossible for a downstream
   reader to mistake the value for a math input.

## What the WRONG and RIGHT paths look like

### WRONG — uses `agg_n_chi` (t_rep approximation)

```python
# tkfmixdom/jax/train/adam_train.py — proposed but NOT committed.
def adam_loss_from_delta(uc, delta, n_dom, n_frag, t,
                          ins_prior, ..., model_name='auto'):
    """Per-minibatch Adam loss = -[expected_ll(θ; δ) + log_prior(θ)]/n_pairs.

    [Per-pair-t handling: substitution gradients are per-pair-t-correct
    via dom_W/dom_U/class_W/class_U; chi-axis gradient uses the t passed
    to expected_ll (single-t approximation — see module docstring).]
    """
    params = to_constrained(uc, n_dom, n_frag)
    params['t'] = t  # rep time (TRAP: this is the t_rep regression)

    n_trans = jnp.asarray(delta['agg_n_chi'])  # diagnostic aggregate!
    if model_name == 'mixdom2':
        subst_ss = {...}
        log_p = expected_ll('mixdom2', params, n_trans, subst_suffstats=subst_ss)
    else:
        agg_u = jnp.sum(jnp.asarray(delta['dom_U']), axis=0)
        agg_w = jnp.sum(jnp.asarray(delta['dom_W']), axis=0)
        pi_obs_counts = {...}
        log_p = expected_ll('mixdom', params, n_trans,
                              subst_suffstats=(agg_u, agg_w),
                              pi_obs_counts=pi_obs_counts)
    ...
```

What's wrong:
- `n_trans = delta['agg_n_chi']` reads the diagnostic aggregate, which
  has lost per-pair t info.
- `params['t'] = t` introduces a single representative t.
- `expected_ll(... params, n_trans)` evaluates `Σ n_ij · log τ(t)` — the
  t_rep approximation that the user explicitly fixed in the SVI-BW
  pipeline.

### RIGHT — uses `exact_ss` (per-pair-t-correct BDI form)

```python
# Sketch — chi-axis Q from BDI suff stats.
def chi_q_from_bdi(params, exact_ss, n_dom, n_frag):
    """TKF Q-function for the chi-axis parameters in BDI form.

    Per-pair-t-correct: each pair's contributions to (B, D, L, M, S, T)
    are computed at the pair's own t_p in `exact_suffstats_per_pair_batch`,
    then summed. The Q function below has NO `t` parameter — t enters
    only through the aggregated S and T.

    Reference: tkf.tex sec `bw-tkf91`, eqs at line 783-786.
    """
    # Top-level (λ_main, μ_main) using top-level BDI stats.
    lam, mu = params['main_ins'], params['main_del']
    top_5x5 = jnp.asarray(exact_ss['top_5x5'])  # (5, 5)
    L = jnp.sum(top_5x5[S_idx, :])              # entries to M states
    M = jnp.sum(top_5x5[:, E_idx])              # terminations
    B = jnp.asarray(exact_ss['top_E_B'])
    D = jnp.asarray(exact_ss['top_E_D'])
    S = jnp.asarray(exact_ss['top_E_S'])
    T = jnp.asarray(exact_ss['top_T_obs'])
    q_top = ((B + L) * jnp.log(lam)
             + (D - L - M) * jnp.log(mu)
             + M * jnp.log(mu - lam)
             - (lam + mu) * S
             - lam * T)

    # Per-domain (dom_ins[d], dom_del[d]) using per-domain BDI stats —
    # analog of the top-level expression. Vectorise over d.
    ...

    # Domain weights (Dirichlet form).
    q_dom_w = jnp.sum(jnp.asarray(exact_ss['dom_w'])
                       * jnp.log(params['dom_weights']))
    # Fragment weights, ext_rates: analogous from frag_w, ext, term.
    ...

    return q_top + q_dom + q_dom_w + q_frag_w + q_ext

def adam_loss_from_delta(uc, delta, n_dom, n_frag,
                          ins_prior, ..., model_name='auto'):
    """Per-minibatch Adam loss (per-pair-t correct, no t_rep)."""
    params = to_constrained(uc, n_dom, n_frag)
    # NO params['t'] = t — there is no `t` in the BDI Q function.

    chi_q = chi_q_from_bdi(params, delta['exact_ss'], n_dom, n_frag)
    # Substitution Q via existing expected_ll machinery (dom_W / dom_U /
    # class_W / class_U / ... already per-pair-t-correct).
    subst_q = ...
    return -(chi_q + subst_q + log_prior(uc, ...)) / delta['n_pairs']
```

Note that the RIGHT path does not pass any `t` value into the loss —
because there is no representative `t` to pass. Per-pair `t_p` lived
through `exact_suffstats_per_pair_batch` and was integrated out into
`S` and `T`; from this point on the math is `t`-parameter-free.

## Rigor-auditor checklist additions

When auditing any code that consumes a δ / suff-stat dict from an
SVI-BW-style E-step:

1. Search for references to `agg_n_chi` (or any other key whose name
   suggests "aggregated counts at t_rep"). For each hit:
   - Is the consumer **diagnostic-only** (a log message, a single
     scalar print)? OK.
   - Is the consumer used as input to a likelihood, gradient, or
     M-step? **CRITICAL — flag immediately.** This is the t_rep
     regression pattern.

2. Search for `params['t'] = ...` in any Adam / training loss path.
   `t` should not appear as a parameter in the chi-axis Q function;
   if it does, the Q function is in the count-times-log-tau form (t_rep
   approximation), not the BDI form. **CRITICAL.**

3. Search for `_chi_weighted_loglik(..., t, ..., n_trans)` calls in
   training loops. Single-pair, single-t calls (e.g. inside
   `expected_ll` for a unit test) are fine; minibatch-aggregated calls
   that pass `agg_n_chi` are the t_rep regression.

4. The valid per-pair-t-correct chi-axis stats live in `exact_ss`
   (keys: `top_E_B`, `top_E_D`, `top_E_S`, `top_T_obs`, `dom_E_B`,
   `dom_E_D`, `dom_E_S`, `dom_T_obs`, `top_5x5`, `dom_M_5x5`,
   `dom_kappa`, `dom_1mkappa`, `ext`, `term`, `dom_w`, `frag_w`).
   Any other "n_chi-shaped aggregate" in the same dict is suspect.

## What CLAUDE.md should know

A new section in CLAUDE.md (under "Per-pair-t threading") should call
out:

- Per-pair-t correctness is enforced via
  `exact_suffstats_per_pair_batch` (BDI form of the sufficient stats).
  This is a SOLVED PROBLEM in the SVI-BW M-step.
- The `agg_n_chi` key in the delta dict from
  `_process_pairs_batched(_2d)` is **for diagnostic logging only**.
  It is NOT a sufficient statistic. Do not consume it in any
  likelihood / gradient / M-step path. Use `exact_ss` instead.
- `params['t']` does not appear in the chi-axis Q function under the
  BDI parameterization. If a proposed loss has `params['t'] = t_rep`,
  it is the t_rep regression — reject.
