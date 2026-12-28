"""Generate the conformance vectors from the JAX reference.

Run as a module:
    python -m tkfmixdom.conformance.generate [--out DIR] [--check]

``--check`` regenerates into memory and compares against what is on disk,
exiting non-zero on any difference. That is what the test uses.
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
# Most quantities here agree between independent implementations to within
# a few units in the last place. One does not: gamma divides by 1 - alpha,
# and the reference forms that as `1 - exp(-mu t)`, which for small mu t
# throws away most of its significant digits. At the `equal-short-time`
# case (mu t = 5e-6) an implementation forming the same quantity as
# -expm1(-mu t), which is accurate, differs from the reference by 2.2e-12,
# and 60-digit arithmetic puts the accurate one nearer the truth.
#
# Loosening the whole suite to cover that would stop it noticing a real
# error of 1e-13 in alpha or beta, so gamma carries its own bound, and so
# do the transition-matrix entries that are computed from it: the D row,
# which uses gamma where the other rows use beta.
GAMMA_TOLERANCE = 1e-11

TOLERANCES = {
    "tkf91_trans": 1e-13,
    "tkf92_trans": 1e-13,
    "bdi_primitives": 1e-13,
    "tkf91_stats": 1e-10,
    "tkf92_stats": 1e-10,
}

# Per-field overrides, read by any implementation checking itself against
# these vectors. "row_D" names row index 3 of a transition matrix.
FIELD_TOLERANCES = {
    "bdi_primitives": {"gamma": GAMMA_TOLERANCE, "gamma_smooth": GAMMA_TOLERANCE},
    "tkf91_trans": {"row_D": GAMMA_TOLERANCE},
    "tkf92_trans": {"row_D": GAMMA_TOLERANCE},
}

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
    ("equal", 0.05, 0.05, 0.7),
    ("equal-short-time", 0.05, 0.05, 1e-4),
    ("equal-long-time", 0.05, 0.05, 20.0),
    ("pfam-tkf92", 0.0311, 0.0317, 0.4),
    ("pfam-mixfrag", 0.0339, 0.0347, 0.4),
]

EXT_CASES = [0.2, 0.5, 0.674, 0.86, 0.95]


def _tolist(a):
    """numpy or JAX array to nested Python floats, exactly."""
    import numpy as np
    return np.asarray(a, dtype=np.float64).tolist()


# --------------------------------------------------------------- suites --

def suite_bdi_primitives():
    """alpha, beta, gamma, kappa: everything else is built from these.

    Two values are emitted for beta and gamma, because the reference has
    two implementations of each and they do not agree everywhere.

    ``beta`` and ``gamma`` are what the public ``tkf_beta`` and
    ``tkf_gamma`` return. Those switch to the exact lambda = mu limit
    whenever |1 - kappa| < 1e-4, so inside that window they return the
    limit rather than the value at the kappa they were given.

    ``beta_smooth`` and ``gamma_smooth`` come from the reparameterization
    beta = lambda t r / (mu t r + 1) with r = expm1(eps t)/(eps t),
    eps = mu - lambda, which has no branch and is accurate at and around
    kappa = 1 alike.

    At the ``near-equal`` case, kappa = 0.99998, the two differ by 6.6e-7,
    and 50-digit arithmetic puts the smooth one within 7e-18 of the truth.
    **A port should implement the smooth form** and check against
    ``beta_smooth``; ``beta`` is recorded so that agreement with today's
    reference can also be measured.
    """
    from tkfmixdom.jax.core.bdi import (tkf_alpha, tkf_beta, tkf_gamma, tkf_kappa,
                                        _tkf_beta_smooth, _tkf_gamma_smooth)
    cases = []
    for name, lam, mu, t in RATE_CASES:
        b, g = float(tkf_beta(lam, mu, t)), float(tkf_gamma(lam, mu, t))
        bs, gs = float(_tkf_beta_smooth(lam, mu, t)), float(_tkf_gamma_smooth(lam, mu, t))
        inside = abs(1.0 - lam / mu) < 1e-4
        if inside and lam != mu:
            note = ("inside the public API's equal-rate window but not at "
                    "lambda = mu, so beta and beta_smooth disagree; "
                    "beta_smooth is the accurate one")
        elif lam == mu:
            note = "lambda = mu exactly: beta is the limit lambda t / (1 + lambda t)"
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


SUITES = {
    "bdi_primitives": suite_bdi_primitives,
    "tkf91_trans": suite_tkf91_trans,
    "tkf92_trans": suite_tkf92_trans,
    "tkf91_stats": suite_tkf91_stats,
    "tkf92_stats": suite_tkf92_stats,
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
        for name, payload in built.items():
            path = os.path.join(a.out, f"{name}.json")
            if not os.path.exists(path):
                bad.append(f"{name}: missing")
                continue
            with open(path) as fh:
                if fh.read() != _dumps(payload):
                    bad.append(f"{name}: differs from the reference")
        if bad:
            print("Conformance vectors are stale:")
            for line in bad:
                print(f"  {line}")
            print("\nRegenerate with: python -m tkfmixdom.conformance.generate")
            return 1
        print(f"{len(built)} suites match the reference "
              f"({sum(len(p['cases']) for p in built.values())} cases).")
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
