"""How accurate are the reference's `E[B]` and `E[D]`, not just its `E[S]`?

`near_equal_es_check.py` next door judges one field of one suite: it reads
`expected["E_S"]` from `tkf91_stats.json` and nothing else. `E[B]` and `E[D]`
were judged by nothing at all, in any suite, against any independent oracle.

The answer, now that they are, is that both hold: the worst `E_B` sits 9.7e-12
from 60-digit truth and the worst `E_D` 2.1e-11, against the suite's 1e-10.
That null result is the point of the script, and it is worth recording because
the obvious way to measure these invites the wrong conclusion. `E_B` is
5.5e-9 on the short-time cases, so a *relative* reading of the same deviation
is 3.7e-4 and looks alarming. The suites do not read it that way: both
`rust/tkf-train/tests/conformance.rs` and this script scale by
`max(|want|, 1)`, which is absolute below 1. That is the right convention here
rather than a loose one, since these counts are summed by an M-step, where
5.4977e-9 against 5.4997e-9 cannot move anything downstream.

This script judges all three statistics, over every case of `tkf91_stats`
rather than the near-equal subset. As next door, nothing from the package is
imported and numpy is not used, so the answer is independent of the
implementation it judges, and `beta` is formed as the textbook quotient rather
than the `expm1` rearrangement the f64 code needs, so the two share no algebra
beyond the definitions.

Why `E_B` is the worst of the three, and why that is structural rather than a
bug in any formula. The three come off the same two scores:

    lam_score = lambda dlogP/dlambda          mu_score = mu dlogP/dmu
    E[S] = (cons + mu_score - lam_score - lambda T) / (lambda - mu)
    E[B] = lam_score + lambda E[S] + lambda T
    E[D] = mu_score  + mu E[S]

`E[B]` is assembled by adding three terms that cancel. At
`lambda = 0.05, mu = 0.06, t = 1e-3` the terms are of size 5e-5 and the answer
is 5.5e-9, so four digits go in the assembly itself, before any question of how
the scores were obtained. `E[D]` sits at 4.0 for the same case and loses
nothing. That is why `E_B` is where a relative reading misleads and `E_D` is
where it does not.

What the numbers do say, as of 2026-12-29, is a statement about routes rather
than about vectors. The committed values were generated through the autodiff
score route; evaluating the closed-form route in the same f64 puts it about
2,500x closer to 60-digit truth on `E_B` at the short-time cases. Both are
inside the suite tolerance, so this is a reason to prefer the closed forms on
their merits and not a defect being repaired. Re-baselining onto them should
leave every gap here no worse, and this script is how that gets checked
rather than asserted.

TKF92 is not judged here. Its statistics route through this same TKF91 core
after the self-loop decomposition, so the root cause is shared and the
`tkf92_stats` cases show the same magnitude (2.0e-4 on `E_B`); replicating the
decomposition would need the transition matrix transcribed, and then the oracle
would be testing the transcription.

Run it with:

    python3 checks/bdi_stats_oracle_check.py

from `python/`. It needs only the standard library. A non-zero exit means a
vector is further from 60-digit truth than the margin below allows.
"""

import json
import os
import sys
from decimal import Decimal as Dec, getcontext

getcontext().prec = 60

S, M, I, D, E = 0, 1, 2, 3, 4

# How far from 60-digit truth a vector may sit before this script fails. The
# worst gap today is 3.0e-10, on `E_S` near equal rates, where the exposure
# numerator cancels; the suite itself declares 1e-10. This margin is set to
# `CROSS_BUILD_FLOOR` from `conformance/generate.py`, two orders above what is
# observed and far below any change that would mean something: a wrong term
# moves these by a factor, not by a few ulps.
MARGIN = Dec("1e-8")

VECTORS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "tkfmixdom",
    "conformance",
    "vectors",
)


def groups(n):
    """The six WFST count groups: each total multiplying one log parameter."""
    return dict(
        a=n[S][M] + n[M][M] + n[I][M] + n[D][M],
        na=n[S][D] + n[M][D] + n[I][D] + n[D][D],
        b=n[S][I] + n[M][I] + n[I][I],
        nb=(n[S][M] + n[S][D] + n[S][E] + n[M][M] + n[M][D] + n[M][E]
            + n[I][M] + n[I][D] + n[I][E]),
        g=n[D][I],
        ng=n[D][M] + n[D][D] + n[D][E],
    )


def logp(lam, mu, t, gr):
    """The WFST log-likelihood at 60 digits.

    `beta` is the textbook quotient, which is 0/0 at `lambda == mu`; cases that
    sit there are skipped by `main`, so the form is never evaluated where it
    fails. Keeping it different from the code's `expm1` rearrangement is the
    point, since an oracle sharing the rearrangement would not test it.
    """
    alpha = (-mu * t).exp()
    eta = (-lam * t).exp()
    beta = lam * (eta - alpha) / (mu * eta - lam * alpha)
    gamma = 1 - mu * beta / (lam * (1 - alpha))
    return (gr["a"] * alpha.ln() + gr["na"] * (1 - alpha).ln()
            + gr["b"] * beta.ln() + gr["nb"] * (1 - beta).ln()
            + gr["g"] * gamma.ln() + gr["ng"] * (1 - gamma).ln())


def stats(n, lam, mu, t, total_time):
    """`(E[B], E[D], E[S])` at 60 digits, by the identities of the docstring.

    The scores come from central differences with a step of 1e-25, which at 60
    digits leaves about 50 correct, forty more than the quantities being judged.
    """
    gr = groups(n)
    h = Dec(10) ** -25
    dl = (logp(lam + h, mu, t, gr) - logp(lam - h, mu, t, gr)) / (2 * h)
    dm = (logp(lam, mu + h, t, gr) - logp(lam, mu - h, t, gr)) / (2 * h)
    lam_score = lam * dl
    mu_score = mu * dm
    cons = sum(r[I] for r in n) - sum(r[D] for r in n)
    e_s = (cons + mu_score - lam_score - lam * total_time) / (lam - mu)
    e_b = lam_score + lam * e_s + lam * total_time
    e_d = mu_score + mu * e_s
    return e_b, e_d, e_s


def scaled_gap(got, want):
    """Relative where the value is large, absolute where it is near zero."""
    return abs(got - want) / max(abs(want), Dec(1))


def main():
    with open(os.path.join(VECTORS, "tkf91_stats.json")) as fh:
        suite = json.load(fh)
    declared = Dec(str(suite["tolerance"]))

    rows = []
    skipped = 0
    for case in suite["cases"]:
        inp = case["inputs"]
        lam = Dec(str(inp["ins_rate"]))
        mu = Dec(str(inp["del_rate"]))
        t = Dec(str(inp["t"]))
        # At `lambda == mu` every one of the three needs the L'Hopital limit,
        # which the textbook quotient above cannot reach. Those cases are the
        # business of `near_equal_es_check.py` and of the limit vectors.
        if lam == mu:
            skipped += 1
            continue
        n = [[Dec(str(v)) for v in row] for row in inp["n_trans"]]
        got = dict(zip(("E_B", "E_D", "E_S"), stats(n, lam, mu, t, t)))
        for field, truth in got.items():
            vector = Dec(repr(case["expected"][field]))
            rows.append((scaled_gap(vector, truth), case["name"], field,
                         vector, truth, abs(1 - lam / mu), mu * t))

    rows.sort(reverse=True)
    print("  %d cases judged on three fields each, %d skipped at lambda == mu"
          % (len(suite["cases"]) - skipped, skipped))
    print("  suite tolerance %.1e, this script's margin %.1e\n"
          % (float(declared), float(MARGIN)))
    print("    %-26s %-5s %-12s %-10s %s"
          % ("case", "field", "gap vs 60dp", "|1-kappa|", "mu*t"))
    for gap, name, field, _vec, _tru, kap, mt in rows[:10]:
        print("    %-26s %-5s %-12.3e %-10.3g %.3g"
              % (name[:26], field, float(gap), float(kap), float(mt)))

    worst = rows[0]
    print("\n  worst: %s %s, %.3e" % (worst[1], worst[2], float(worst[0])))
    print("    vector %s" % ("%.17g" % float(worst[3])))
    print("    truth  %s" % ("%.17g" % float(worst[4])))

    by_field = {}
    for gap, _n, field, _v, _tr, _k, _m in rows:
        by_field[field] = max(by_field.get(field, Dec(0)), gap)
    print("\n  worst by field:")
    for field in ("E_B", "E_D", "E_S"):
        over = by_field[field] / declared
        print("    %-4s %.3e  (%.2gx the suite's own tolerance)"
              % (field, float(by_field[field]), float(over)))

    if worst[0] > MARGIN:
        print("\n  FAIL: %s %s is %.3e from 60-digit truth, past the %.0e margin."
              % (worst[1], worst[2], float(worst[0]), float(MARGIN)))
        print("  That is a factor past what cancellation explains, so look for")
        print("  a wrong term. Do not loosen the margin to pass.")
        return 1
    print("\n  All fields sit inside the margin against 60-digit arithmetic.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
