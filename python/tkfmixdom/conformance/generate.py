"""Generate the conformance vectors from the JAX reference.

Run as a module:
    python -m tkfmixdom.conformance.generate [--out DIR] [--check]

``--check`` regenerates into memory and compares against what is on disk,
exiting non-zero on any difference. That is what the test uses.

The comparison is numeric, within each field's declared tolerance, which is
the contract the vectors carry and the one the Rust tests read them under. It
was a byte-exact comparison of the serialized JSON until 2026-12-28, which made
the check a test of the local JAX and NumPy build rather than of the numerics:
CI runs jax 0.12 against a development machine's 0.4, and nine of the ten
suites differed in their last digits, so the gate was red on an unchanged
reference. Structure is still compared exactly, so an added, removed or renamed
suite, case or field fails, as does any change to a tolerance, an input or a
note, and a numeric change past tolerance fails with the worst gap named.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

VECTOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectors")

# Tolerances are a property of the suite, not of whoever is reading it, so
# they live here and travel in manifest.json. These are absolute, on
# quantities that are probabilities or O(1) statistics.
#
# Absolute, on quantities that are probabilities or O(1) statistics.
#
# gamma used to carry a looser bound of its own. It divides by 1 - alpha,
# which the reference formed as `1 - exp(-mu t)`, a subtraction that
# cancels for small mu t: at mu t = 5e-6 an implementation forming the
# same quantity accurately, as -expm1(-mu t), differed from the reference
# by 2.2e-12. The reference now forms it that way too, so the override is
# gone and gamma holds to the same bound as everything else.
TOLERANCES = {
    "tkf91_trans": 1e-13,
    "tkf92_trans": 1e-13,
    "bdi_primitives": 1e-13,
    "tkf91_stats": 1e-10,
    "tkf92_stats": 1e-10,
    # The emission table is one log of a product, so it holds to the same
    # bound as the transition matrices.
    "pair_hmm_emit": 1e-13,
    # The DP sums over exponentially many paths, and the posteriors come
    # from a forward and a backward table that meet. A different but
    # equally valid summation order moves the last bits around, so this is
    # looser than the closed forms above, and no looser than it has to be:
    # the measured worst case is quoted in vectors/README.md.
    "pair_hmm_dp": 1e-10,
    # Viterbi is max-plus, so it adds logs along one path rather than summing
    # over many, and it holds to the tighter closed-form bound. The bound
    # applies to log_prob only: the path is discrete and must match exactly.
    "pair_hmm_viterbi": 1e-13,
    # MEA sums posteriors along one monotone pairing, so the scores and the
    # distances hold to the closed-form bound. It applies to those alone: the
    # pairings, the merge list and the column assignments are discrete and
    # must match exactly.
    "mea": 1e-13,
    # The transform is sums of products of posteriors, so it holds to the
    # closed-form bound. The matrix products sum in a different order here
    # than in the reference's BLAS, which is what the last bits are for.
    "consistency": 1e-13,
    # The substitution kernel is the one suite an implementation is expected
    # to reach by a *different method* than the reference, which is why it is
    # looser than the closed forms. The reference takes exp(Qt) by Pade
    # scaling-and-squaring (`jax.scipy.linalg.expm`), which assumes nothing
    # about Q. A port serving a tree wants the symmetric diagonalization
    # instead, because that pays for one factorization and then serves every
    # branch length, so what this suite pins is the matrix and not the route
    # to it.
    #
    # The tolerance is set by the reference's own method, not by the port's.
    # Measured worst gap across the suite: 5.013e-13, at jc69-a2 and t = 5.
    # Checked against the exact Jukes-Cantor closed form, which neither method
    # uses, the reference's Pade is off by 5.013e-13 at that point and the
    # symmetric route by 1.1e-16, so the whole of the gap is the reference's.
    # Scaling-and-squaring is weakest exactly there: exp(Qt) is approaching a
    # singular matrix, one squaring is needed, and the Pade denominator is
    # poorly conditioned on the way. A port that beats this tolerance has not
    # done anything wrong.
    #
    # The generator and the mean rate are closed forms on both sides and hold
    # to about 1e-16, but they are not given their own override: a suite with
    # one tolerance is easier to reason about than one with three.
    "gtr_subst": 1e-12,
    # Closed form from f64 inputs: no iteration, nothing ill conditioned
    # left once the statistics are given, so these hold tightly.
    "m_step_indel": 1e-12,
    # Two divisions of f64 inputs, so there is nothing to lose here.
    "m_step_cond": 1e-13,
    "m_step_ext": 1e-12,
}

# Per-field overrides, read by any implementation checking itself against
# these vectors. None are needed at present; the mechanism stays because
# the next suites (the sufficient statistics under autodiff) are likely to
# want one, and because removing it would silently widen anything that
# already reads it.
FIELD_TOLERANCES = {}

# (lambda, mu, t) triples. The equal-rate cases are deliberate: at
# lambda = mu the textbook expressions for beta and gamma are 0/0, and the
# reference resolves them by a L'Hopital limit that switches on within
# EQUAL_RATE_THRESHOLD of kappa = 1. An implementation that clamps instead
# of taking the limit fails exactly here.
RATE_CASES = [
    ("typical", 0.03, 0.04, 0.5),
    ("fast", 0.2, 0.3, 1.0),
    ("slow", 0.001, 0.002, 0.1),
    ("short-time", 0.05, 0.06, 1e-3),
    ("long-time", 0.05, 0.06, 10.0),
    ("near-equal", 0.05, 0.050001, 0.7),
    # |1 - kappa| = 1e-7, inside ES_LHOPITAL_THRESHOLD and outside the 1e-10 it
    # replaced, so this case takes the limit branch where it used to take the
    # quotient. Without it no vector lies anywhere in that window and the
    # threshold could move either way unnoticed: `near-equal` above is at 2e-5,
    # outside both settings.
    ("just-inside-limit", 0.049999995, 0.05, 0.7),
    ("equal", 0.05, 0.05, 0.7),
    ("equal-short-time", 0.05, 0.05, 1e-4),
    ("equal-long-time", 0.05, 0.05, 20.0),
    ("pfam-tkf92", 0.0311, 0.0317, 0.4),
    ("pfam-mixfrag", 0.0339, 0.0347, 0.4),
]

# Degenerate cases, for the primitives suite only. They are kept out of
# RATE_CASES because the sufficient-statistic suites run a DP at each case,
# and t = 0 admits no indel history at all, so those suites would be
# pinning -inf rather than a number.
#
# Both are here because an implementation can pass every case above and
# still get these wrong, and one did: the Rust port returned gamma = 1 at
# t = 0, the far end of the interval from the limit, because it clamped the
# vanishing denominator instead of returning the limit.
DEGENERATE_CASES = [
    # t = 0: beta and 1 - alpha both vanish and gamma is their 0/0
    # quotient. The limit is 0, since beta ~ lambda t and 1 - alpha ~ mu t
    # make the quotient tend to 1.
    ("zero-time", 0.05, 0.07, 0.0),
    # (mu - lambda) t = 800, past the point where exp overflows a double.
    # beta is lambda/mu here to within 1e-130, and an implementation that
    # forms expm1((mu - lambda) t) uncapped returns NaN.
    ("overflow-regime", 1e-4, 0.8, 1000.0),
]

EXT_CASES = [0.2, 0.5, 0.674, 0.86, 0.95]


def _tolist(a):
    """numpy or JAX array to nested Python floats, exactly."""
    import numpy as np
    return np.asarray(a, dtype=np.float64).tolist()


# --------------------------------------------------------------- suites --

def suite_bdi_primitives():
    """alpha, beta, gamma, kappa: everything else is built from these.

    ``beta_smooth`` and ``gamma_smooth`` are emitted alongside ``beta``
    and ``gamma`` and are now equal to them, which is the point of
    recording both.

    Until 2026-12-28 the public ``tkf_beta`` and ``tkf_gamma`` switched to
    the exact lambda = mu limit formula whenever |1 - kappa| < 1e-4, so
    inside that window they returned the limit rather than the value at
    the kappa they were given: at kappa = 0.99998 that was wrong by
    6.6e-7. They now use the reparameterization

        beta = lambda t r / (mu t r + 1),  r = expm1(eps t)/(eps t)

    with eps = mu - lambda, which is algebraically identical to the
    textbook quotient and is also exact at eps = 0, so there is no window
    and nothing to switch. The private ``_tkf_beta_smooth`` that the
    gradient path used is now an alias of the public function.

    Both fields are kept so that the two can be compared: a port, and the
    reference itself, should find them equal to the last bit at every
    case. ``rust/tkf-core`` asserts exactly that, so the window cannot
    come back unnoticed.
    """
    from tkfmixdom.jax.core.bdi import (tkf_alpha, tkf_beta, tkf_gamma, tkf_kappa,
                                        _tkf_beta_smooth, _tkf_gamma_smooth)
    cases = []
    for name, lam, mu, t in RATE_CASES + DEGENERATE_CASES:
        b, g = float(tkf_beta(lam, mu, t)), float(tkf_gamma(lam, mu, t))
        bs, gs = float(_tkf_beta_smooth(lam, mu, t)), float(_tkf_gamma_smooth(lam, mu, t))
        if lam == mu:
            note = ("lambda = mu exactly, where the textbook quotient is 0/0; "
                    "beta is the limit lambda t / (1 + lambda t)")
        elif abs(1.0 - lam / mu) < 1e-4:
            note = ("inside what used to be the reference's equal-rate "
                    "window: beta and beta_smooth agreed to 6.6e-7 before "
                    "2026-12-28 and are identical now")
        elif t == 0.0:
            note = ("t = 0: beta and 1 - alpha both vanish, so gamma is a "
                    "0/0 whose limit is 0, not 1")
        elif (mu - lam) * t > 709.78:
            note = ("(mu - lambda) t is past the overflow point of exp; "
                    "beta is lambda/mu to within 1e-130")
        else:
            note = ""
        cases.append({
            "name": name,
            "inputs": {"ins_rate": lam, "del_rate": mu, "t": t},
            "expected": {
                "alpha": float(tkf_alpha(mu, t)),
                "beta": b,
                "gamma": g,
                "beta_smooth": bs,
                "gamma_smooth": gs,
                "kappa": float(tkf_kappa(lam, mu)),
            },
            "notes": note,
        })
    return cases


def suite_tkf91_trans():
    from tkfmixdom.jax.core.params import tkf91_trans, tkf91_trans_cond
    cases = []
    for name, lam, mu, t in RATE_CASES:
        cases.append({
            "name": name,
            "inputs": {"ins_rate": lam, "del_rate": mu, "t": t},
            "expected": {
                "trans": _tolist(tkf91_trans(lam, mu, t)),
                "trans_cond": _tolist(tkf91_trans_cond(lam, mu, t)),
            },
            "notes": "row and column order S, M, I, D, E",
        })
    return cases


def suite_tkf92_trans():
    from tkfmixdom.jax.core.params import tkf92_trans
    cases = []
    for name, lam, mu, t in RATE_CASES:
        for ext in EXT_CASES:
            cases.append({
                "name": f"{name}-ext{ext}",
                "inputs": {"ins_rate": lam, "del_rate": mu, "t": t, "ext": ext},
                "expected": {"trans": _tolist(tkf92_trans(lam, mu, t, ext))},
                "notes": "row and column order S, M, I, D, E",
            })
    return cases


# Transition-count matrices to push through the sufficient statistics.
# Each is a 5x5 count of how often the chain took each transition, which is
# what a forward-backward E-step produces.
COUNT_CASES = [
    ("single-match", [[0, 1, 0, 0, 0], [0, 0, 0, 0, 1],
                      [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    ("match-run", [[0, 1, 0, 0, 0], [0, 4, 0, 0, 1],
                   [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    ("with-indels", [[0, 1, 0, 0, 0], [0, 3, 2, 1, 1],
                     [0, 1, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 0]]),
    ("insert-only", [[0, 0, 1, 0, 0], [0, 0, 0, 0, 0],
                     [0, 0, 3, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    ("delete-only", [[0, 0, 0, 1, 0], [0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0], [0, 0, 0, 3, 1], [0, 0, 0, 0, 0]]),
    ("empty", [[0, 0, 0, 0, 1], [0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    # S -> D -> I -> E. The only case here with a Delete-to-Insert
    # transition, and so the only one that puts any weight on the log gamma
    # group: gamma is the probability of inserting after a deletion, and
    # every other matrix above multiplies it by zero. That gap let a real
    # defect survive a conformant port. The group's second derivatives were
    # reached from log(1-gamma) by the chain rule until 2026-12-29, which
    # carries a factor (1-gamma)/gamma ~ 2/s against a bracket cancelling to
    # O(s) and so loses the answer as s = mu*t falls: 4.68e+02 relative at
    # s = 1e-6, against 250-digit arithmetic. On this matrix at mu = 0.05,
    # t = 1e-4 the old route moves E[S] by 2.86e-06 relative, 2800x the
    # suite's tolerance, so these cases would have caught it.
    #
    # It conserves flow, which the equal-rate limit requires: inflow equals
    # outflow at each of M (0), I (1) and D (1), because it is a genuine
    # single path and not a hand-made matrix.
    ("delete-then-insert", [[0, 0, 0, 1, 0], [0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 1], [0, 0, 1, 0, 0],
                            [0, 0, 0, 0, 0]]),
]


# tkf91_stats_from_counts returns a bare (E_B, E_D, E_S) tuple;
# tkf92_stats_from_counts returns a dict with two more entries plus the
# resolved count matrix, which is not a scalar and is not part of the
# contract a port has to meet.
TUPLE_FIELDS = ("E_B", "E_D", "E_S")


def _stats_case(fn, name, lam, mu, t, counts, extra=None):
    import numpy as np
    args = (np.asarray(counts, dtype=np.float64), lam, mu, t)
    out = fn(*args, **(extra or {}))
    if not hasattr(out, "items"):
        out = dict(zip(TUPLE_FIELDS, out))
    expected = {k: float(np.asarray(v)) for k, v in sorted(out.items())
                if np.asarray(v).ndim == 0}
    inputs = {"ins_rate": lam, "del_rate": mu, "t": t, "n_trans": counts}
    if extra:
        inputs.update({k: float(v) for k, v in extra.items() if v is not None})
    return {"name": name, "inputs": inputs, "expected": expected, "notes": ""}


def suite_tkf91_stats():
    """The BDI sufficient statistics: births, deaths, exposures."""
    from tkfmixdom.jax.core.bdi import tkf91_stats_from_counts
    cases = []
    for rate_name, lam, mu, t in RATE_CASES:
        for count_name, counts in COUNT_CASES:
            cases.append(_stats_case(tkf91_stats_from_counts,
                                     f"{rate_name}-{count_name}",
                                     lam, mu, t, counts))
    return cases


def suite_tkf92_stats():
    from tkfmixdom.jax.core.bdi import tkf92_stats_from_counts
    cases = []
    for rate_name, lam, mu, t in RATE_CASES:
        for count_name, counts in COUNT_CASES:
            for ext in (0.5, 0.674):
                cases.append(_stats_case(
                    tkf92_stats_from_counts,
                    f"{rate_name}-{count_name}-ext{ext}",
                    lam, mu, t, counts, extra={"ext": ext}))
    return cases


def _jc69_4():
    """A 4-letter Jukes-Cantor rate matrix and its equilibrium.

    Four letters rather than the protein alphabet's twenty, so that a whole
    emission table fits in a vector file a person can read. The emission
    builder is generic in the alphabet size: it pads the substitution matrix
    to A+1 and puts the wildcard at index A.
    """
    from tkfmixdom.jax.core.ctmc import rate_matrix_jc69
    return rate_matrix_jc69(4)


# Sequence pairs for the DP suites, over the 4-letter alphabet.
#
# `padded` is the pair whose lengths are 9 and 9. The geometric bins in
# dp/hmm.py run ... 8, 10, 12 ..., so 9 pads to 10 in both axes and the DP
# runs on a grid a row and a column larger than the sequences. Padding must
# not change the answer, and this is the case that would catch it if it did.
DP_PAIRS = [
    ("short", [0, 1, 2], [0, 2, 1, 3]),
    ("equal-length", [0, 1, 2, 3], [3, 2, 1, 0]),
    ("x-longer", [0, 1, 2, 3, 1, 0], [0, 3]),
    ("y-longer", [2, 1], [2, 0, 1, 3, 3, 1]),
    ("single", [1], [1]),
    ("identical", [0, 1, 2, 3], [0, 1, 2, 3]),
    ("padded", [0, 1, 2, 3, 0, 1, 2, 3, 0], [1, 2, 3, 0, 1, 2, 3, 0, 1]),
]

# Indel parameters for the DP suites.
#
# The last is kappa = 1 - 2e-5, as near lambda = mu as the DP can be taken.
# **lambda = mu itself is not here, because the model is improper there.** The
# transition-to-End column is (1 - beta)(1 - kappa), which vanishes identically
# at kappa = 1, so the chain never terminates and P(x, y) = 0 for every finite
# pair: the sequence-length process is null recurrent. The reference returns
# its -1e30 sentinel and an implementation working in plain logs returns -inf,
# and both are log 0, so pinning the point would be pinning one sentinel
# against another rather than a number. The transition matrices at lambda = mu
# are still pinned, by `tkf91_trans` and `tkf92_trans`, where they are finite
# and meaningful.
DP_RATES = [
    ("typical", 0.03, 0.04, 0.5),
    ("pfam-tkf92", 0.0311, 0.0317, 0.4),
    ("near-equal", 0.05, 0.050001, 0.7),
]


def suite_pair_hmm_emit():
    """The log emission table, which the 2D DP consumes.

    Pinned separately from the recursion so that a port whose DP disagrees
    can tell which half is at fault. Two conventions here are easy to get
    wrong and are both pinned by these numbers: row 0 and column 0 hold a
    dummy emission computed from residue index 0 rather than a neutral
    value, because the grid cell (i,j) emits the pair that ARRIVES at it;
    and the substitution matrix is padded to A+1 with log-probability 0 at
    index A, so a wildcard residue emits with probability 1.
    """
    import jax.numpy as jnp
    from tkfmixdom.jax.dp.hmm import pair_hmm_emissions
    from tkfmixdom.jax.models.left_regular import make_tkf91_pair_hmm

    Q, pi = _jc69_4()
    _, state_types, sub_matrix, _ = make_tkf91_pair_hmm(0.03, 0.04, 0.5, Q, pi)
    cases = []
    for pair_name, x, y in DP_PAIRS:
        emit = pair_hmm_emissions(
            state_types, jnp.array(x), jnp.array(y), sub_matrix, pi)
        cases.append({
            "name": pair_name,
            "inputs": {
                "x": list(x),
                "y": list(y),
                "sub_matrix": _tolist(sub_matrix),
                "pi": _tolist(pi),
                "state_types": [int(v) for v in _tolist(state_types)],
            },
            "expected": {"log_emit": _tolist(emit)},
            "notes": ("log_emit is (len(x)+1, len(y)+1, n_states), indexed "
                      "[i][j][state]; state order S, M, I, D, E and type "
                      "codes S=0, M=1, I=2, D=3, E=4. Rows and columns are "
                      "NOT padded here: padding happens inside the DP."),
        })
    return cases


def suite_pair_hmm_dp():
    """Forward-backward on the 2D pair-HMM grid.

    Each case gives the transition matrix and the emission inputs, and
    expects the log partition function, the posterior occupancies and the
    expected transition counts. The transition matrix is an INPUT rather
    than something the port rebuilds, so that a failure here is a failure of
    the recursion and not of `tkf91_trans`, which its own suite already
    pins.

    Three conventions a port gets wrong by default are pinned by these
    numbers. The End state is found by scanning `state_types` for the code
    4, not taken to be the last column: it is index 4 for TKF91 and TKF92
    but index 1 for MixDom. The backward value at the real corner is set to
    the transition-to-End column and carries no continuation mass. And the
    answer must not depend on padding, which the `padded` pair, 9 against 9
    where the bins step 8 to 10, is here to establish.

    See `DP_RATES` for why lambda = mu is absent: the model is improper
    there, and the suite would be pinning a sentinel rather than a value.
    """
    import jax.numpy as jnp
    import numpy as np
    from tkfmixdom.jax.dp.hmm import forward_backward_2d
    from tkfmixdom.jax.models.left_regular import (
        make_tkf91_pair_hmm, make_tkf92_pair_hmm)

    Q, pi = _jc69_4()
    cases = []
    for rate_name, lam, mu, t in DP_RATES:
        for model, ext in (("tkf91", None), ("tkf92", 0.674)):
            if model == "tkf91":
                lt, st, sm, _ = make_tkf91_pair_hmm(lam, mu, t, Q, pi)
            else:
                lt, st, sm, _ = make_tkf92_pair_hmm(lam, mu, t, ext, Q, pi)
            for pair_name, x, y in DP_PAIRS:
                xa, ya = jnp.array(x), jnp.array(y)
                log_prob, post, exp_trans = forward_backward_2d(
                    lt, st, xa, ya, sm, pi)
                # Posteriors come back at the padded grid size; the real
                # grid is what a port is asked to reproduce.
                post = np.asarray(post)[:len(x) + 1, :len(y) + 1, :]
                inputs = {
                    "x": list(x),
                    "y": list(y),
                    "ins_rate": lam,
                    "del_rate": mu,
                    "t": t,
                    "log_trans": _tolist(lt),
                    "state_types": [int(v) for v in _tolist(st)],
                    "sub_matrix": _tolist(sm),
                    "pi": _tolist(pi),
                }
                if ext is not None:
                    inputs["ext"] = ext
                cases.append({
                    "name": f"{model}-{rate_name}-{pair_name}",
                    "inputs": inputs,
                    "expected": {
                        "log_prob": float(log_prob),
                        "posteriors": _tolist(post),
                        "expected_trans": _tolist(exp_trans),
                    },
                    "notes": ("posteriors are (len(x)+1, len(y)+1, "
                              "n_states) on the REAL grid, trimmed from the "
                              "padded one the reference returns; "
                              "expected_trans is (n_states, n_states), "
                              "indexed [from][to]"),
                })
    return cases


def suite_pair_hmm_viterbi():
    """Viterbi decoding: the single most probable path, and its score.

    This suite differs from every other one in kind, because most of what it
    pins is DISCRETE. The score is a float and holds to the usual bound, but
    the path is a sequence of integer triples that must match exactly. A port
    whose score agrees to 1e-13 while its path differs by one step has a real
    disagreement, and only the path shows it.

    Three conventions carry the suite, each of which a reasonable
    implementation gets wrong by default.

    Ties go to the LOWEST state index. The reference takes its winner with
    ``jnp.argmax``, which returns the first maximal entry, where Rust's
    ``Iterator::max_by`` returns the last. The TKF cases below do NOT produce
    ties, which was established by flipping the rule and watching all of them
    keep passing, so the last case, ``tied-match-states``, is built to force
    them.

    The maximum runs over EVERY predecessor state, Start and End included. At
    a cell next to the origin the Start row wins, because it alone holds zero
    while the rest hold the sentinel.

    The path opens at ``(0, 0, start)`` and closes at ``(Lx, Ly, v)`` with v
    the last emitting state. The End state is not a step of the path, though
    the transition into it is in the score.

    The reference is ``viterbi_2d``, a jitted anti-diagonal scan at
    geometric-bin padded sizes with a host-side traceback. It was an unjitted
    Python loop when these cases were chosen, which is why they are small.
    """
    import jax.numpy as jnp
    from tkfmixdom.jax.dp.hmm import viterbi_2d
    from tkfmixdom.jax.models.left_regular import (
        make_tkf91_pair_hmm, make_tkf92_pair_hmm)

    Q, pi = _jc69_4()
    cases = []
    for rate_name, lam, mu, t in DP_RATES:
        for model, ext in (("tkf91", None), ("tkf92", 0.674)):
            if model == "tkf91":
                lt, st, sm, _ = make_tkf91_pair_hmm(lam, mu, t, Q, pi)
            else:
                lt, st, sm, _ = make_tkf92_pair_hmm(lam, mu, t, ext, Q, pi)
            for pair_name, x, y in DP_PAIRS:
                log_prob, path = viterbi_2d(
                    lt, st, jnp.array(x), jnp.array(y), sm, pi)
                inputs = {
                    "x": list(x),
                    "y": list(y),
                    "ins_rate": lam,
                    "del_rate": mu,
                    "t": t,
                    "log_trans": _tolist(lt),
                    "state_types": [int(v) for v in _tolist(st)],
                    "sub_matrix": _tolist(sm),
                    "pi": _tolist(pi),
                }
                if ext is not None:
                    inputs["ext"] = ext
                cases.append({
                    "name": f"{model}-{rate_name}-{pair_name}",
                    "inputs": inputs,
                    "expected": {
                        "log_prob": float(log_prob),
                        "path": [[int(i), int(j), int(v)] for i, j, v in path],
                    },
                    "notes": ("path is a list of [i, j, state] triples from "
                              "(0, 0, start) to (Lx, Ly, last emitting "
                              "state), inclusive of both; the End state is "
                              "not a step. It must match EXACTLY: it is "
                              "discrete, so the suite tolerance applies to "
                              "log_prob alone"),
                })

    # A machine built to force exact ties, because none of the cases above
    # produce any: flipping the tie rule leaves every one of them passing,
    # which was measured, so without this case the convention is documented
    # and unpinned.
    #
    # TKF91's Match state is split into two that are exactly interchangeable.
    # Every transition into Match is halved and given to each, and both carry
    # the same outgoing row and the same emission, so the two score
    # identically at every cell. The reference's argmax then takes the lower
    # index, state 1, everywhere. A port whose tie goes the other way returns
    # state 2 and the same score, which is why only the path catches it.
    lt5, st5, sm5, _ = make_tkf91_pair_hmm(0.03, 0.04, 0.5, Q, pi)
    import numpy as np
    tkf = np.exp(np.asarray(lt5))
    S_, M_, I_, D_, E_ = 0, 1, 2, 3, 4
    src = [S_, M_, M_, I_, D_, E_]        # which old row each new state copies
    dst = [S_, M_, M_, I_, D_, E_]        # which old column each new state is
    split = [False, True, True, False, False, False]
    t6 = np.zeros((6, 6))
    for u in range(6):
        for v in range(6):
            w = tkf[src[u], dst[v]]
            t6[u, v] = w / 2.0 if split[v] else w
    with np.errstate(divide="ignore"):
        lt6 = np.where(t6 > 0.0, np.log(t6), -1e30)
    st6 = [0, 1, 1, 2, 3, 4]
    x, y = [0, 1, 2, 3], [0, 2, 1]
    log_prob, path = viterbi_2d(
        jnp.asarray(lt6), jnp.asarray(st6),
        jnp.array(x), jnp.array(y), sm5, pi)
    cases.append({
        "name": "tied-match-states",
        "inputs": {
            "x": x,
            "y": y,
            "ins_rate": 0.03,
            "del_rate": 0.04,
            "t": 0.5,
            "log_trans": _tolist(lt6),
            "state_types": st6,
            "sub_matrix": _tolist(sm5),
            "pi": _tolist(pi),
        },
        "expected": {
            "log_prob": float(log_prob),
            "path": [[int(i), int(j), int(v)] for i, j, v in path],
        },
        "notes": ("TKF91 with its Match state split into two exactly "
                  "interchangeable copies, states 1 and 2, so every match "
                  "cell ties. The reference breaks the tie toward the LOWER "
                  "state index, so the path uses state 1 and never state 2. "
                  "An implementation whose tie goes to the last maximal "
                  "entry, which is what Rust's Iterator::max_by does, "
                  "returns the identical score with state 2 in the path"),
    })
    return cases


def suite_mea():
    """Maximum expected accuracy: the DP, the guide tree and the progressive merge.

    Almost everything here is DISCRETE. The pairings, the merge list and the
    column assignments are integers that must match exactly; only the scores
    and the distances carry a tolerance. A port that agrees on every score and
    disagrees on one pairing has a real disagreement, and only the discrete
    fields show it.

    Three conventions carry the suite.

    Gaps are FREE. There is no gap penalty, no open-and-extend and no gap
    factor, so the only trade-off is one match score against another. The
    ``all-zero`` case is here to make that unmissable: with nothing to gain
    anywhere the DP still returns a FULL diagonal matching rather than an
    empty one. A port carrying over the gap factor from sequence annealing,
    which is a different decoder, fails that case immediately.

    Ties go DIAGONAL, then up, then left, from the reference's
    ``where(diag >= best, 1, where(up >= best, 2, 3))``. Since gaps cost
    nothing and zeros are everywhere, ties are the normal case rather than the
    exception, so this ordering decides most of the output. The ``uniform``
    case consists of nothing but ties.

    Profile-profile scores are an unweighted SUM over cross-group sequence
    pairs with no denominator, so entries exceed one freely and must not be
    clamped or renormalised. Pairs with no posterior contribute zero in
    silence.

    The refinement bipartitions are recorded as INPUTS rather than drawn.  The
    reference takes them from numpy's MT19937, which a port would have to
    reproduce bit for bit to agree; recording them keeps the comparison exact
    without anyone porting a generator. They are drawn here by the same numpy
    calls the reference makes, with the same seed, so the reference's own run
    uses these very partitions. The merge list is recorded for the same
    reason, and the distances alongside it, so that the guide tree and the
    progressive merge can be checked apart.
    """
    import numpy as np
    from tkfmixdom.jax.tree.fsa_anneal import (
        _dense_posteriors, _mea_dp, _upgma_order, progressive_mea_align)

    cases = []

    # --- the pairwise DP, on score matrices given directly -----------------
    def ridge(n, m, floor, peak, offs):
        S = np.full((n, m), floor)
        for r, c in offs:
            S[r, c] = peak
        return S

    rng = np.random.RandomState(7)
    dp_cases = [
        ("all-zero", np.zeros((4, 4))),
        ("uniform", np.full((3, 3), 0.5)),
        ("clean-diagonal", np.eye(4) * 0.95),
        ("ridge-offset", ridge(5, 4, 0.01, 0.9, [(1, 0), (2, 1), (3, 2)])),
        ("one-row", np.array([[0.1, 0.8, 0.2, 0.4]])),
        ("one-column", np.array([[0.1], [0.8], [0.2]])),
        ("empty-rows", np.zeros((0, 3))),
        ("empty-cols", np.zeros((3, 0))),
        ("wide", rng.rand(3, 7)),
        ("tall", rng.rand(7, 3)),
        ("two-equal-ridges", ridge(4, 4, 0.0, 0.5,
                                   [(0, 0), (1, 1), (0, 1), (1, 2)])),
    ]
    for name, S in dp_cases:
        score, pairs = _mea_dp(np.asarray(S, dtype=np.float64))
        cases.append({
            "name": f"mea_dp-{name}",
            "kind": "mea_dp",
            "inputs": {
                "n": int(S.shape[0]),
                "m": int(S.shape[1]),
                "score_matrix": _tolist(np.asarray(S, dtype=np.float64)),
            },
            "expected": {
                "score": float(score),
                "pairs": [[int(i), int(j)] for i, j in pairs],
            },
            "notes": ("score_matrix is n by m row-major; pairs are "
                      "[row, col], strictly increasing in both. Gaps are "
                      "free, so an all-zero matrix pairs everything"),
        })

    # --- UPGMA, including a matrix of nothing but ties ---------------------
    tie = np.full((4, 4), 0.5)
    np.fill_diagonal(tie, 0.0)
    close = np.array([[0.0, 0.8, 0.1, 0.9],
                      [0.8, 0.0, 0.7, 0.2],
                      [0.1, 0.7, 0.0, 0.6],
                      [0.9, 0.2, 0.6, 0.0]])
    for name, D in (("ties", tie), ("distinct", close)):
        merges = _upgma_order(D.shape[0], D)
        cases.append({
            "name": f"upgma-{name}",
            "kind": "upgma",
            "inputs": {"n": int(D.shape[0]), "dist": _tolist(D)},
            "expected": {
                "merges": [[[int(v) for v in A], [int(v) for v in B]]
                           for A, B in merges],
            },
            "notes": ("merges are (group, group) with the root last. The "
                      "least distance wins, and a tie goes to the pair "
                      "inserted first, which starts lexicographic and then "
                      "gains each merge's new cluster at the end"),
        })

    # --- the progressive merge, end to end --------------------------------
    for case_name, n_seqs, lengths, seed, refine_iters in (
            ("three-seq", 3, [5, 4, 6], 42, 0),
            ("four-seq-refined", 4, [4, 5, 4, 3], 42, 3),
            ("sparse-pairs", 4, [4, 4, 4, 4], 7, 2),
    ):
        r = np.random.RandomState(1000 + n_seqs)
        pair_posteriors = {}
        for x in range(n_seqs):
            for y in range(x + 1, n_seqs):
                # "sparse-pairs" leaves one pair absent, which is ordinary:
                # the reference's pair selection leaves most pairs out, and a
                # missing pair contributes zero rather than raising.
                if case_name == "sparse-pairs" and (x, y) == (0, 3):
                    continue
                P = r.rand(lengths[x], lengths[y]) * 0.6
                for d in range(min(lengths[x], lengths[y])):
                    P[d, d] = 0.9
                pair_posteriors[(x, y)] = P

        # The reference's own bipartitions, drawn by the same numpy calls it
        # makes, so its run and these vectors use the same ones.
        rng_ref = np.random.RandomState(seed)
        sides = []
        for _ in range(refine_iters):
            side = rng_ref.rand(n_seqs) < 0.5
            if side.all() or (~side).all():
                k = rng_ref.randint(n_seqs)
                side[k] = ~side[k]
            sides.append([bool(v) for v in side])

        dense = _dense_posteriors(pair_posteriors)
        dist = np.ones((n_seqs, n_seqs))
        for x in range(n_seqs):
            for y in range(x + 1, n_seqs):
                P = dense.get((x, y))
                if P is None or lengths[x] == 0 or lengths[y] == 0:
                    continue
                sc, _ = _mea_dp(P)
                ea = sc / max(1, min(lengths[x], lengths[y]))
                dist[x, y] = dist[y, x] = 1.0 - ea
        merges = _upgma_order(n_seqs, dist)

        cols, n_cols = progressive_mea_align(
            n_seqs, lengths, pair_posteriors,
            consistency_iters=0, refine_iters=refine_iters, seed=seed)

        cases.append({
            "name": f"progressive-{case_name}",
            "kind": "progressive",
            "inputs": {
                "n_seqs": n_seqs,
                "seq_lengths": [int(v) for v in lengths],
                "pairs": [
                    {
                        "x": int(x), "y": int(y),
                        "rows": int(P.shape[0]), "cols": int(P.shape[1]),
                        "p": _tolist(P),
                    }
                    for (x, y), P in sorted(pair_posteriors.items())
                ],
                "merges": [[[int(v) for v in A], [int(v) for v in B]]
                           for A, B in merges],
                "refinements": sides,
            },
            "expected": {
                "expected_accuracy_distances": _tolist(dist),
                "col_assignments": [[int(c) for c in a] for a in cols],
                "n_cols": int(n_cols),
            },
            "notes": ("refinements are one boolean per sequence per round, "
                      "recorded rather than drawn, and are the very ones the "
                      "reference's run used. merges is the guide tree with "
                      "the root last. A port may either consume merges or "
                      "rebuild it from the distances"),
        })

    return cases


def suite_consistency():
    """The probabilistic consistency transform.

    Each pair's posterior is re-estimated from what every other sequence says
    about it, which is the step that lets a pairwise decoder behave as though
    it had seen the whole family. Four parts of it are easy to get wrong, and
    each has a case here.

    The direct term is counted TWICE, standing for the two witnesses z = x and
    z = y whose products are the identity times the pair. The reference
    counted it once until 2026-11-07, which halves the weight of the direct
    evidence against ProbCons and MUSCLE 5. The ``two-seq`` case isolates the
    factor: with no third sequence there is no witness, so the answer is
    2P/n, and at n = 2 that is the input unchanged.

    Rounds are SYNCHRONOUS. Round k+1 reads only round k's matrices, never one
    already rewritten within round k+1. Reading and writing one store is a
    different operator, and the difference appears WITHIN a single round, not
    only across rounds, because a pair transformed later in a round would read
    an earlier pair's new value. Each case therefore carries
    ``in_place_gap``, the largest disagreement measured against an in-place
    variant run here at generation time, so a reader can tell which cases
    discriminate the two and which cannot. A case with no witness product at
    all, such as ``two-seq`` or ``one-sided-witness``, necessarily reports
    zero and settles nothing about round semantics; the cases with three or
    more fully connected sequences report between 8e-2 and 3e4.

    Witnesses are the sequences PRESENT IN THE SUPPLIED PAIRS, ascending, not
    range(n_seqs), and one connected to only a single side contributes
    nothing. ``one-sided-witness`` covers that.

    The divisor is the FULL sequence count, not the number of contributing
    witnesses and not n - 2, and nothing is renormalised afterwards: the total
    mass falls from round to round, which is the operator as defined rather
    than drift to correct. ``explicit-n`` pins the divisor by passing one
    larger than the indices present.

    The reverse orientation is the transpose of the forward one rather than a
    second computation, so the output is exactly symmetric. A port that
    recomputes it agrees only to about 1e-16 and breaks callers that rely on
    the symmetry.
    """
    import numpy as np
    from tkfmixdom.jax.tree.fsa_anneal import consistency_transform

    def mk(n_seqs, lengths, seed, drop=()):
        r = np.random.RandomState(seed)
        out = {}
        for x in range(n_seqs):
            for y in range(x + 1, n_seqs):
                if (x, y) in drop:
                    continue
                P = r.rand(lengths[x], lengths[y]) * 0.5
                for d in range(min(lengths[x], lengths[y])):
                    P[d, d] = 0.85
                out[(x, y)] = P
        return out

    specs = [
        ("two-seq", mk(2, [3, 3], 11), 1, None),
        ("three-seq-1", mk(3, [3, 4, 3], 12), 1, None),
        ("three-seq-2", mk(3, [3, 4, 3], 12), 2, None),
        ("three-seq-5", mk(3, [3, 4, 3], 12), 5, None),
        ("four-seq-ragged", mk(4, [2, 5, 3, 4], 13), 2, None),
        ("one-sided-witness", mk(3, [3, 3, 3], 14, drop=((1, 2),)), 1, None),
        ("explicit-n", mk(3, [3, 3, 3], 15), 1, 6),
        ("zero-rounds", mk(3, [3, 3, 3], 16), 0, None),
    ]

    # Both orientations supplied for one pair, so the first-inserted wins and
    # the output's symmetry can be read directly.
    both = mk(3, [2, 3, 2], 17)
    both[(1, 0)] = np.asarray(both[(0, 1)]).T.copy()
    specs.append(("both-orientations", both, 1, None))

    def _in_place(pp, n_iters, n_seqs=None):
        """The operator a port writes by accident: one store, updated as it goes.

        Here only to measure whether a case can tell it from the real
        transform. Never a reference for anything.
        """
        dense = {(i, j): np.asarray(a, dtype=np.float64)
                 for (i, j), a in pp.items() if i != j}
        for (i, j) in list(dense):
            dense.setdefault((j, i), dense[(i, j)].T)
        seqs = sorted({k for key in dense for k in key})
        n = n_seqs or max(seqs) + 1
        for _ in range(int(n_iters)):
            done = set()
            for (x, y) in list(dense.keys()):
                if (x, y) in done or (y, x) in done:
                    continue
                acc = 2.0 * dense[(x, y)]
                for z in seqs:
                    if z in (x, y):
                        continue
                    a, b = dense.get((x, z)), dense.get((z, y))
                    if a is None or b is None:
                        continue
                    acc = acc + a @ b
                P = acc / n
                dense[(x, y)] = P          # written back now, not to a new store
                dense[(y, x)] = P.T
                done.add((x, y))
        return {k: dense[k] for k in pp if k[0] != k[1] and k in dense}

    cases = []
    for name, pp, iters, n_seqs in specs:
        out = consistency_transform(pp, n_iters=iters, n_seqs=n_seqs)
        bad = _in_place(pp, iters, n_seqs)
        gap = max((float(np.abs(np.asarray(out[k]) - np.asarray(bad[k])).max())
                   for k in out), default=0.0)
        cases.append({
            "name": name,
            "inputs": {
                "n_iters": int(iters),
                "n_seqs": n_seqs,
                "pairs": [
                    {
                        "x": int(x), "y": int(y),
                        "rows": int(np.asarray(P).shape[0]),
                        "cols": int(np.asarray(P).shape[1]),
                        "p": _tolist(np.asarray(P, dtype=np.float64)),
                    }
                    for (x, y), P in pp.items()
                ],
            },
            "in_place_gap": gap,
            "expected": {
                "pairs": [
                    {
                        "x": int(x), "y": int(y),
                        "rows": int(P.shape[0]), "cols": int(P.shape[1]),
                        "p": _tolist(P),
                    }
                    for (x, y), P in out.items()
                ],
            },
            "notes": ("pairs come back in the SAME orientations and the same "
                      "order as the input, so a caller that supplied only "
                      "(x, y) gets only (x, y). n_seqs null means infer it as "
                      "one past the largest index present. in_place_gap is "
                      "how far this case's answer sits from the one an "
                      "in-place implementation gives, measured at generation "
                      "time: zero means the case cannot discriminate the two"),
        })
    return cases


# Times to evaluate the substitution kernel at, in expected substitutions per
# site. 0.4 is the branch length the Pfam fits in `python/params/best/` were
# trained at, and so the one a caller is most likely to pass; the rest bracket
# it over nine orders of magnitude. The two ends are the cases that fail
# differently from the middle: at t = 0 the kernel is the identity, and at
# t = 100 every row has reached the equilibrium and the decaying eigenvalues
# have underflowed, which is where an implementation that carries a positive
# stationary eigenvalue goes visibly wrong.
GTR_TIMES = [0.0, 1e-6, 0.01, 0.1, 0.4, 1.0, 5.0, 100.0]


def _gtr_models():
    """The (name, S, pi, notes) the substitution suite runs at every time."""
    import numpy as np

    def jc(a):
        """Jukes-Cantor on `a` letters, normalized to unit mean rate.

        Every off-diagonal entry of S equal makes the generator exactly
        c (1 pi^T - I) with c = a / (a - 1), so the spectrum is {0, -c
        repeated a - 1 times}. That degeneracy is the reason these cases are
        here, and it is structural: no choice of frequencies avoids it.
        """
        c = a / (a - 1.0)
        S = np.full((a, a), c)
        np.fill_diagonal(S, 0.0)
        return S, np.full(a, 1.0 / a)

    def generic(a, seed):
        """A symmetric S with no structure and a skewed pi."""
        rng = np.random.default_rng(seed)
        S = rng.uniform(0.05, 1.05, size=(a, a))
        S = np.tril(S, -1)
        S = S + S.T
        pi = rng.uniform(0.02, 1.02, size=a)
        return S, pi / pi.sum()

    models = [
        ("jc69-a2", *jc(2),
         "two letters, the smallest degenerate spectrum"),
        ("jc69-a4", *jc(4),
         "four letters: the DNA case, spectrum {0, -4/3 three times}"),
        ("jc69-a20", *jc(20),
         "twenty letters: an eigenvalue of multiplicity 19. A general "
         "eigensolver returns a rank-deficient basis here, and inverting it "
         "gave rows of exp(Qt) summing to 25 and entries of -8 in the "
         "sibling project before this was fixed. An implementation that "
         "reaches exp(Qt) by diagonalizing Q itself fails this case and "
         "passes most of the others."),
        ("generic-a4", *generic(4, 20261229),
         "no structure in S, skewed pi"),
        ("generic-a20", *generic(20, 20261230),
         "no structure in S, skewed pi, protein-sized"),
    ]

    # The amino-acid model the library actually ships and the Pfam fits hold
    # fixed. Its exchangeability is exactly symmetric and its frequencies run
    # from 0.0121 to 0.0991, so the similarity's condition number is 2.87.
    try:
        from tkfmixdom.jax.core.protein import lg_exchangeability
        S_lg, pi_lg = lg_exchangeability()
        models.append((
            "lg08", np.asarray(S_lg, dtype=np.float64),
            np.asarray(pi_lg, dtype=np.float64),
            "the LG08 amino-acid model, in alphabetical order, as "
            "`protein.lg_exchangeability` returns it. Normalized to unit mean "
            "rate, which was measured rather than assumed: the published S is "
            "used exactly as published and its mean rate comes out at "
            "1.0000008458360086, the residual being the rounding in the "
            "published table and not a choice made here. That value is pinned "
            "below, so a port can check its own arithmetic against it.",
        ))
    except Exception as exc:  # pragma: no cover - a missing optional model
        raise RuntimeError(
            "the LG08 exchangeability is part of this suite and could not be "
            f"loaded: {exc}"
        ) from exc

    # One deliberately ill-conditioned case. pi_min = 1e-3 puts the
    # similarity's condition number near 32, which costs about one digit of
    # sixteen; that is inside this suite's tolerance and is the point. A
    # smaller floor would need the tolerance loosened for every case, so the
    # steeper degradation is pinned where it belongs, in the port's own unit
    # tests against its own general exponential.
    S_sk, _ = generic(4, 20261231)
    pi_sk = np.array([1e-3, 0.333, 0.333, 0.333])
    models.append((
        "skewed-pi-a4", S_sk, pi_sk / pi_sk.sum(),
        "pi_min = 1e-3, so sqrt(pi_max / pi_min) is about 32 and the "
        "symmetric route loses roughly one digit of sixteen",
    ))

    return models


def suite_gtr_subst():
    import numpy as np
    from tkfmixdom.jax.core.ctmc import build_Q_from_S_pi, transition_matrix

    cases = []
    for name, S, pi, notes in _gtr_models():
        S = np.asarray(S, dtype=np.float64)
        pi = np.asarray(pi, dtype=np.float64)
        Q = np.asarray(build_Q_from_S_pi(S, pi), dtype=np.float64)

        # The spectrum, which is a property of Q and not of any route to it.
        # Taken from the symmetric similarity rather than from Q directly,
        # because that is where it is real by construction: D^{1/2} Q D^{-1/2}
        # is symmetric when S is, so LAPACK's symmetric driver applies and
        # returns the eigenvalues ascending. This is the one field here the
        # JAX reference does not itself compute, the reference having no
        # eigendecomposition at all; it comes from `numpy.linalg.eigvalsh`,
        # which is an independent implementation of a uniquely defined
        # quantity. Eigen*vectors* are deliberately not pinned: a degenerate
        # eigenvalue has no unique basis, so an implementation can be exactly
        # right and still disagree about them.
        sq = np.sqrt(pi)
        Q_sym = Q * (sq[:, None] / sq[None, :])
        Q_sym = 0.5 * (Q_sym + Q_sym.T)
        eigenvalues = np.linalg.eigvalsh(Q_sym)

        cases.append({
            "name": name,
            "inputs": {
                "exchangeability": _tolist(S),
                "equilibrium": _tolist(pi),
                "times": list(GTR_TIMES),
            },
            "expected": {
                "generator": _tolist(Q),
                "eigenvalues": _tolist(eigenvalues),
                "mean_rate": float(-(pi * np.diag(Q)).sum() / pi.sum()),
                "transition": [
                    _tolist(transition_matrix(Q, t)) for t in GTR_TIMES
                ],
            },
            "notes": notes,
        })
    return cases


# The M-steps are closed form, so a port needs no optimizer and no autodiff;
# what it needs is the exact algebra, including the rearrangements that avoid
# cancellation. These two suites pin that.
#
# The sufficient statistics are not invented. Each case runs the count matrix
# through `tkf91_stats_from_counts` first and feeds the result to the M-step,
# so a vector is an end-to-end check of counts -> statistics -> parameters,
# the step an EM iteration actually takes. `L` and `M` are the two kappa count
# groups, which the statistics themselves do not use but the M-step does.

# Gamma(alpha_lam, beta) on lambda and Gamma(alpha_mu, beta) on mu. The flat
# setting exercises the bare MLE; the second is the training default.
MSTEP_PRIORS = [
    ("flat", 1.0, 1.0, 0.0),
    ("gamma", 2.0, 2.0, 10.0),
]


# The statistics the rate M-step consumes, recomputed from the counts.
#
# They were a frozen literal table until 2026-12-29, written out because
# `--check` regenerates every suite and recomputing them would have put
# `jax.grad` back in the path. That objection died with commit 669b8dc, which
# took the statistics onto the closed forms: `tkf91_stats_from_counts` is now
# pure jnp and recomputing it reintroduces no autodiff.
#
# Freezing them had already gone wrong by the time it was noticed. The table was
# produced by the autodiff route and 669b8dc changed how the reference computes
# the same quantities, so the two drifted apart by up to 3.7e-4 relative (at
# `short-time`/`delete-only`, E_B 5.4976757005677419e-09 frozen against
# 5.4997236233257662e-09 live) with nothing able to detect it: the suite read the
# table, so its vectors stayed self-consistent with a stale input.
#
# The cross-build fragility that motivated freezing is real and is handled where
# it belongs, by a floor on this suite's E_S input alone (CROSS_BUILD_FLOORS).
# The M-step's own outputs stay at the suite tolerance, which is the thing these
# vectors exist to pin: perturbing its inputs by one ulp moves its output by
# 3.8e-13 relative at worst, measured over all 132 cases.
#
# `jax_enable_x64` must be on, which `generate_all` does and module import does
# not. A script that imports the reference directly and forgets it gets float32
# and no warning at all: the first version of the frozen table was built that way
# and had E_B wrong in the fifth significant digit. The assertion below is there
# because the symptom is a plausible number rather than an error.
def _mstep_stats(rate_name, count_name, lam, mu, t, counts):
    """(B, D, S, L, M, T) for one (rates, counts) pair, from the reference."""
    import numpy as _np
    from tkfmixdom.jax.core.bdi import (tkf91_stats_from_counts,
                                        transition_count_groups)
    import jax as _jax
    assert _jax.config.read("jax_enable_x64"), (
        "generate the vectors with jax_enable_x64 on: float32 statistics are "
        "plausible numbers, not an error")
    n = _np.asarray(counts, dtype=float)
    B, D, S = (float(x) for x in tkf91_stats_from_counts(n, lam, mu, t))
    groups = transition_count_groups(n)
    L = float(groups["log_kappa"])
    M = float(groups["log_1mkappa"])
    return B, D, S, L, M, float(t)


def suite_m_step_indel():
    """The kappa-quadratic joint M-step on the two rates."""
    from tkfmixdom.jax.core.bdi import m_step_indel_quadratic

    cases = []
    for rate_name, _lam, _mu, _t in RATE_CASES:
        for count_name, _counts in COUNT_CASES:
            B, D, S, L, M, T = _mstep_stats(rate_name, count_name, _lam, _mu, _t,
                                            _counts)
            for prior_name, a_lam, a_mu, beta in MSTEP_PRIORS:
                ins, dele = m_step_indel_quadratic(
                    B=B, D=D, S=S, L=L, M=M, T=T,
                    prior_alpha_lam=a_lam, prior_alpha_mu=a_mu,
                    prior_beta=beta)
                cases.append({
                    "name": f"{rate_name}-{count_name}-{prior_name}",
                    "inputs": {
                        "B": B, "D": D, "S": S, "L": L, "M": M, "T": T,
                        "prior_alpha_lam": a_lam,
                        "prior_alpha_mu": a_mu,
                        "prior_beta": beta,
                    },
                    "expected": {
                        "ins_rate": float(ins),
                        "del_rate": float(dele),
                    },
                    "notes": "",
                })

    # The fallback estimator, which admissible statistics never reach. Every
    # coefficient of the quadratic is zero under flat priors with no data, and
    # a negative count makes the discriminant negative. Both were reachable in
    # the reference before the rearranged forms went in, so both are pinned.
    for name, kw in [
        ("degenerate-no-data",
         dict(B=0.0, D=0.0, S=0.0, L=0.0, M=0.0, T=0.0)),
        ("degenerate-negative-count",
         dict(B=-5.0, D=1.0, S=0.5, L=2.0, M=1.0, T=0.5)),
    ]:
        ins, dele = m_step_indel_quadratic(
            prior_alpha_lam=1.0, prior_alpha_mu=1.0, prior_beta=0.0, **kw)
        inputs = {k: float(v) for k, v in kw.items()}
        inputs.update({"prior_alpha_lam": 1.0, "prior_alpha_mu": 1.0,
                       "prior_beta": 0.0})
        cases.append({
            "name": name, "inputs": inputs,
            "expected": {"ins_rate": float(ins), "del_rate": float(dele)},
            "notes": "the fallback branch, which admissible statistics do not reach",
        })
    return cases


# Gamma priors for the conditioned M-step. `eq:mstep-cond` subscripts the rate
# per indel rate, where MSTEP_PRIORS carries one shared value; "split" is the
# case that tells the two apart, and "gamma" reproduces the shared reading.
MSTEP_COND_PRIORS = [
    ("flat", 1.0, 1.0, 0.0, 0.0),
    ("gamma", 2.0, 2.0, 10.0, 10.0),
    ("split", 2.0, 3.0, 5.0, 20.0),
    ("jeffreys", 0.5, 0.5, 0.0, 0.0),
]


def suite_m_step_cond():
    """The ancestor-length-conditioned M-step on the two rates."""
    from tkfmixdom.jax.core.bdi import m_step_indel_conditioned

    cases = []
    for rate_name, _lam, _mu, _t in RATE_CASES:
        for count_name, _counts in COUNT_CASES:
            B, D, S, _L, _M, T = _mstep_stats(rate_name, count_name, _lam, _mu,
                                              _t, _counts)
            for prior_name, a_lam, a_mu, b_lam, b_mu in MSTEP_COND_PRIORS:
                ins, dele = m_step_indel_conditioned(
                    B=B, D=D, S=S, T=T,
                    prior_alpha_lam=a_lam, prior_alpha_mu=a_mu,
                    prior_beta_lam=b_lam, prior_beta_mu=b_mu)
                cases.append({
                    "name": f"{rate_name}-{count_name}-{prior_name}",
                    "inputs": {
                        "B": B, "D": D, "S": S, "T": T,
                        "prior_alpha_lam": a_lam,
                        "prior_alpha_mu": a_mu,
                        "prior_beta_lam": b_lam,
                        "prior_beta_mu": b_mu,
                    },
                    "expected": {
                        "ins_rate": float(ins),
                        "del_rate": float(dele),
                    },
                    "notes": "",
                })

    # The three things this M-step does that the joint one cannot, each pinned
    # by a case built to reach it rather than left to the cross product.
    for name, kw, note in [
        ("unordered-lambda-above-mu",
         dict(B=20.0, D=2.0, S=10.0, T=1.0),
         "lambda > mu, which eq:mstep-cond permits and the quadratic clamps"),
        ("zero-numerator-jeffreys",
         dict(B=0.2, D=5.0, S=3.0, T=1.0, prior_alpha_lam=0.5),
         "a sub-unit shape drives the numerator negative; max(0, .) returns 0"),
        ("degenerate-no-data",
         dict(B=0.0, D=0.0, S=0.0, T=0.0),
         "flat priors and no data, where the denominator floor stops 0/0"),
    ]:
        call = dict(prior_alpha_lam=1.0, prior_alpha_mu=1.0,
                    prior_beta_lam=0.0, prior_beta_mu=0.0)
        call.update(kw)
        ins, dele = m_step_indel_conditioned(**call)
        cases.append({
            "name": name,
            "inputs": {k: float(v) for k, v in call.items()},
            "expected": {"ins_rate": float(ins), "del_rate": float(dele)},
            "notes": note,
        })
    return cases


def suite_m_step_ext():
    """The Beta posterior mean for the fragment-extension probability."""
    from tkfmixdom.jax.train.tkf92_svi_bw import m_step_ext

    # (ext_count, notext_count) pairs: ordinary fits, both boundaries, and the
    # empty case where the posterior falls back to one half.
    COUNTS = [
        ("typical", 10.0, 5.0),
        ("pfam-tkf92", 67.4, 32.6),
        ("extension-heavy", 999.0, 1.0),
        ("extension-free", 0.0, 12.0),
        ("never-ends", 12.0, 0.0),
        ("empty", 0.0, 0.0),
        ("tiny", 1e-12, 1e-12),
    ]
    PRIORS = [("flat", 1.0, 1.0), ("beta23", 2.0, 3.0)]

    cases = []
    for name, f, e in COUNTS:
        for prior_name, a, b in PRIORS:
            got = m_step_ext({"ext_count": f, "notext_count": e},
                             prior_alpha=a, prior_beta=b)
            cases.append({
                "name": f"{name}-{prior_name}",
                "inputs": {"ext_count": f, "notext_count": e,
                           "prior_alpha": a, "prior_beta": b},
                "expected": {"ext": float(got)},
                "notes": "",
            })
    return cases


SUITES = {
    "bdi_primitives": suite_bdi_primitives,
    "tkf91_trans": suite_tkf91_trans,
    "tkf92_trans": suite_tkf92_trans,
    "tkf91_stats": suite_tkf91_stats,
    "tkf92_stats": suite_tkf92_stats,
    "pair_hmm_emit": suite_pair_hmm_emit,
    "pair_hmm_dp": suite_pair_hmm_dp,
    "pair_hmm_viterbi": suite_pair_hmm_viterbi,
    "mea": suite_mea,
    "consistency": suite_consistency,
    "gtr_subst": suite_gtr_subst,
    "m_step_indel": suite_m_step_indel,
    "m_step_cond": suite_m_step_cond,
    "m_step_ext": suite_m_step_ext,
}


# ------------------------------------------------------------ machinery --

def _build(name):
    payload = {
        "suite": name,
        "reference": "tkfmixdom (JAX), the reference implementation",
        "tolerance": TOLERANCES[name],
        "cases": SUITES[name](),
    }
    if name in FIELD_TOLERANCES:
        payload["field_tolerances"] = FIELD_TOLERANCES[name]
    return payload


def generate_all():
    """Every suite, as {suite name: payload}. Needs JAX."""
    import jax
    jax.config.update("jax_enable_x64", True)
    return {name: _build(name) for name in SUITES}


def load_suite(name, directory=VECTOR_DIR):
    """Read one suite's vectors from disk. Needs nothing but json."""
    with open(os.path.join(directory, f"{name}.json")) as fh:
        return json.load(fh)


def _dumps(payload):
    return json.dumps(payload, indent=1, sort_keys=True) + "\n"


# `--check` compares a freshly generated reference against the committed
# vectors, and in CI the two come from different JAX and NumPy builds. That is
# a weaker guarantee than the one the vectors exist for, which is that an
# independent implementation reproduces them on one machine, and it needs its
# own floor: the suite tolerances stay as they are, so the Rust tests keep
# reading them unchanged.
#
# The floor is set by E[S] near lambda = mu. E[S] there is a resolvable
# L'Hopital limit requiring second derivatives of log P, so it is the least
# well conditioned quantity in the suites, and it is the only one that has
# exceeded a suite tolerance across builds: CI measured absolute gaps of
# 3.19e-10, 4.44e-10 and 5.69e-10 on values between 0.70 and 5.93, which is a
# relative error of 1e-10 to 4e-10, against a 1e-10 suite tolerance.
#
# The floor does NOT separate real changes from build noise in general, and an
# earlier version of this comment claimed it did, on the grounds that a changed
# Viterbi state is a gap of at least 1. That is true of a changed Viterbi state
# and false of everything else: a precision defect shows up at exactly the scale
# a floor hides. The floor is therefore confined to the one field whose
# cross-build variance has been measured, and `_numeric_gap` is absolute, so a
# value below the tolerance in play is not verified by this gate at all. Under
# the declared tolerances 420 nonzero leaves across the suites sit in that
# window; the Rust tests, which compare an independent implementation on one
# machine, are what cover them.
#
# The floor is declared per (suite, field), and only where a cross-build gap has
# actually been measured. A single blanket constant was wrong: the loosest suite
# tolerance in the set is 1e-10, so `max(tolerance, 1e-8)` returned 1e-8 for
# every field of every suite and the declared tolerances stopped reaching the
# gate at all. Seven suites declare 1e-13 or 1e-12, so that was a loosening of
# four to five orders on fields with no cross-build history, and it was loose
# enough to pass a defect this repository has shipped and fixed: restoring
# `1 - exp(-mu*t)` in place of `-expm1(-mu*t)` moves the `equal-short-time`
# gamma vector by 2.178e-12, which fails the declared 1e-13 and passed at 1e-8.
# Because `--check` is the only comparison between the live reference and the
# committed vectors, that left no red signal anywhere.
CROSS_BUILD_FLOORS = {
    ("tkf91_stats", "E_S"): 1e-8,
    ("tkf92_stats", "E_S"): 1e-8,
    # The two M-step suites take the same statistics as their inputs, so they
    # carry the same cross-build variance. Their outputs need a floor too, in
    # `CROSS_BUILD_RELATIVE_FLOORS` below; this comment used to say they did
    # not, "one ulp on an input moves them by 3.8e-13 relative at worst", and
    # CI refuted it. One ulp does, but the floor these inputs are granted is
    # 1e-8 ABSOLUTE, which on a small S is many ulp.
    ("m_step_indel", "B"): 1e-8,
    ("m_step_indel", "D"): 1e-8,
    ("m_step_indel", "S"): 1e-8,
    ("m_step_cond", "B"): 1e-8,
    ("m_step_cond", "D"): 1e-8,
    ("m_step_cond", "S"): 1e-8,
}


# The same loosening, expressed relatively, for fields whose magnitude varies
# too much across a suite for one absolute number to serve. The two M-step
# suites return rates from 2.51 to 10000.01, so an absolute floor generous
# enough for the largest means nothing on the smallest.
#
# **An output cannot be more reproducible than its input, and leaving these at
# the suite tolerance while flooring B, D and S was self-contradictory.** Both
# suites divide by `S` or `S + T`, which the `slow-*` and `equal-short-time-*`
# rate cases make tiny, so a drift of `dS` reaches the output multiplied by
# `rate / S`. That is why the inputs stay inside their 1e-8 floor while the
# outputs move by up to 1.3e-06 absolute.
#
# Measured in CI on 2026-12-30, generating under jax 0.12 and numpy 2.6 against
# vectors built here under 0.4 and 2.4: 33 fields moved across the two suites,
# worst **3.6e-08 relative** (`m_step_indel/slow-empty-flat`, del_rate, 1.302e-06
# on a value of 36.459). The floor is 1e-6, about 28x that, and still four
# decades tighter than any change to the M-step algebra, which moves a rate by
# percent. The declared suite tolerances are untouched, so the Rust tests, which
# compare on one machine, keep reading 1e-12 and 1e-13.
CROSS_BUILD_RELATIVE_FLOORS = {
    ("m_step_indel", "ins_rate"): 1e-6,
    ("m_step_indel", "del_rate"): 1e-6,
    ("m_step_cond", "ins_rate"): 1e-6,
    ("m_step_cond", "del_rate"): 1e-6,
}


def _field_tol(suite, field):
    """The tolerance for one field: its own override, else the suite's."""
    return suite.get("field_tolerances", {}).get(field, suite["tolerance"])


def _check_tol(suite, field):
    """The tolerance `--check` compares under, which is never tighter.

    Only the fields in `CROSS_BUILD_FLOORS` are loosened, and only to the
    measured cross-build gap. Every other field is compared under the tolerance
    its own suite declares, which is what the Rust tests read.
    """
    return max(_field_tol(suite, field),
               CROSS_BUILD_FLOORS.get((suite.get("suite"), field), 0.0))


def _check_rel(suite, field):
    """The relative part of `--check`'s tolerance, zero for most fields."""
    return CROSS_BUILD_RELATIVE_FLOORS.get((suite.get("suite"), field), 0.0)


def _numeric_gap(a, b, path, field, tol, problems, label, rel=0.0):
    """Walk two expected-value trees together, recording the worst gap.

    Returns the largest absolute difference seen. Shape and type differences
    are structural, so they go to `problems` rather than being measured.

    `rel` adds a relative term, for fields whose magnitude varies too much
    across one suite for a single absolute tolerance to mean the same thing at
    both ends. Zero for every field but the M-step suites' output rates; see
    `CROSS_BUILD_RELATIVE_FLOORS`.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            problems.append(f"{label}: {path} is {b!r}, reference has {a!r}")
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        gap = abs(float(a) - float(b))
        allowed = max(tol, rel * max(abs(float(a)), abs(float(b))))
        if not gap <= allowed:
            problems.append(
                f"{label}: {path} differs by {gap:.3e}, past the "
                f"{allowed:.0e} tolerance for {field} "
                f"(reference {a!r}, on disk {b!r})")
        return gap
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(
                f"{label}: {path} has {len(b)} entries, reference has {len(a)}")
            return 0.0
        return max((_numeric_gap(x, y, f"{path}[{i}]", field, tol, problems,
                                 label, rel)
                    for i, (x, y) in enumerate(zip(a, b))), default=0.0)
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            problems.append(
                f"{label}: {path} keys differ "
                f"(only in reference: {sorted(a.keys() - b.keys())}; "
                f"only on disk: {sorted(b.keys() - a.keys())})")
            return 0.0
        return max((_numeric_gap(a[k], b[k], f"{path}.{k}", field, tol,
                                 problems, label, rel)
                    for k in a), default=0.0)
    if a != b:
        problems.append(f"{label}: {path} is {b!r}, reference has {a!r}")
    return 0.0


def _compare_suite(name, on_disk, built):
    """Compare one suite on disk against the regenerated reference.

    Structure is compared exactly and numbers within each field's tolerance.
    Returns the problems found and the worst numeric gap.
    """
    problems = []
    if on_disk.keys() != built.keys():
        problems.append(
            f"{name}: suite keys differ "
            f"(only in reference: {sorted(built.keys() - on_disk.keys())}; "
            f"only on disk: {sorted(on_disk.keys() - built.keys())})")
        return problems, 0.0
    for key in ("suite", "reference", "tolerance", "field_tolerances"):
        if key in built and on_disk.get(key) != built.get(key):
            problems.append(
                f"{name}: {key} is {on_disk.get(key)!r}, "
                f"reference has {built.get(key)!r}")
    if problems:
        return problems, 0.0

    ref_cases, disk_cases = built["cases"], on_disk["cases"]
    ref_names = [c["name"] for c in ref_cases]
    disk_names = [c["name"] for c in disk_cases]
    if ref_names != disk_names:
        problems.append(
            f"{name}: case list differs "
            f"(only in reference: {sorted(set(ref_names) - set(disk_names))}; "
            f"only on disk: {sorted(set(disk_names) - set(ref_names))})")
        return problems, 0.0

    worst = 0.0
    for ref, disk in zip(ref_cases, disk_cases):
        label = f"{name}/{ref['name']}"
        # `notes` is prose, so it must match exactly. `inputs` is not purely
        # specification: several suites pass a precomputed log_trans matrix in
        # it, so it is compared the way expected values are. A real change to
        # an input moves it by far more than a tolerance.
        if ref.get("notes") != disk.get("notes"):
            problems.append(f"{label}: notes differs from the reference")
        ref_in, disk_in = ref.get("inputs", {}), disk.get("inputs", {})
        if ref_in.keys() != disk_in.keys():
            problems.append(
                f"{label}: input fields differ "
                f"(only in reference: {sorted(ref_in.keys() - disk_in.keys())}; "
                f"only on disk: {sorted(disk_in.keys() - ref_in.keys())})")
        else:
            for field in ref_in:
                worst = max(worst, _numeric_gap(
                    ref_in[field], disk_in[field], f"inputs.{field}", field,
                    _check_tol(built, field), problems, label,
                    _check_rel(built, field)))
        ref_exp, disk_exp = ref.get("expected", {}), disk.get("expected", {})
        if ref_exp.keys() != disk_exp.keys():
            problems.append(
                f"{label}: expected fields differ "
                f"(only in reference: {sorted(ref_exp.keys() - disk_exp.keys())}; "
                f"only on disk: {sorted(disk_exp.keys() - ref_exp.keys())})")
            continue
        for field in ref_exp:
            worst = max(worst, _numeric_gap(
                ref_exp[field], disk_exp[field], f"expected.{field}", field,
                _check_tol(built, field), problems, label,
                    _check_rel(built, field)))
        # Every other case-level key, compared the same way. Without this the
        # comparison covered `name`, `notes`, `inputs` and `expected` alone, and
        # two further keys exist and are read by the Rust tests: `in_place_gap`
        # in all nine `consistency` cases gates the `discriminating >= 4`
        # assertion that proves the suite can tell a synchronous round from an
        # in-place one, and `kind` in all sixteen `mea` cases selects which
        # routine each case exercises. Both could be set to anything with
        # `--check` still passing. The byte-for-byte comparison this replaced
        # covered them, and the hole would have grown with any new key.
        structural = {"name", "notes", "inputs", "expected"}
        for key in sorted(set(ref.keys()) | set(disk.keys())):
            if key in structural:
                continue
            if key not in ref or key not in disk:
                problems.append(
                    f"{label}: case key {key!r} is "
                    f"{'missing on disk' if key not in disk else 'not in the reference'}")
                continue
            worst = max(worst, _numeric_gap(
                ref[key], disk[key], key, key,
                _check_tol(built, key), problems, label))
    return problems, worst


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=VECTOR_DIR, help="where to write")
    p.add_argument("--check", action="store_true",
                   help="compare against what is on disk; write nothing")
    a = p.parse_args(argv)

    built = generate_all()

    if a.check:
        bad = []
        worst = 0.0
        for name, payload in built.items():
            path = os.path.join(a.out, f"{name}.json")
            if not os.path.exists(path):
                bad.append(f"{name}: missing")
                continue
            with open(path) as fh:
                try:
                    on_disk = json.load(fh)
                except json.JSONDecodeError as exc:
                    bad.append(f"{name}: on disk is not valid JSON ({exc})")
                    continue
            problems, gap = _compare_suite(name, on_disk, payload)
            bad.extend(problems)
            worst = max(worst, gap)
        if bad:
            print("Conformance vectors are stale:")
            for line in bad:
                print(f"  {line}")
            print("\nRegenerate with: python -m tkfmixdom.conformance.generate")
            return 1
        print(f"{len(built)} suites match the reference "
              f"({sum(len(p['cases']) for p in built.values())} cases, "
              f"worst gap {worst:.2e}).")
        return 0

    os.makedirs(a.out, exist_ok=True)
    total = 0
    for name, payload in built.items():
        with open(os.path.join(a.out, f"{name}.json"), "w") as fh:
            fh.write(_dumps(payload))
        total += len(payload["cases"])
        print(f"  {name:16s} {len(payload['cases']):4d} cases")

    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        fh.write(_dumps({
            "generated_by": "python -m tkfmixdom.conformance.generate",
            "reference": "tkfmixdom (JAX)",
            "suites": {n: {"cases": len(p["cases"]), "tolerance": p["tolerance"],
                           **({"field_tolerances": p["field_tolerances"]}
                              if "field_tolerances" in p else {})}
                       for n, p in sorted(built.items())},
        }))
    print(f"  {total} cases in {len(built)} suites")
    return 0


if __name__ == "__main__":
    sys.exit(main())
