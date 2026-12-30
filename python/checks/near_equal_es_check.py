"""How accurate are the reference's own E[S] values near equal rates?

`E[S]` is the time-integrated sequence length, recovered from the exposure
identity of `tex/body-tkf91.tex`:

    E[S] = (cons + mu dlogP/dmu - lambda dlogP/dlambda - lambda T) / (lambda - mu)

At `lambda == mu` this is 0/0 and `tex/lhopital-limits.tex` gives the limit,
which the code takes. The awkward region is neither of those: it is the
*approach*, where the denominator is small but not zero and the numerator
cancels most of its digits before being divided by it.

This script quantifies that, by evaluating the same quantity in 60-digit
decimal arithmetic and comparing the committed conformance vectors against it.
Nothing from the package is imported and numpy is not used, so the answer is
independent of the implementation it judges. The formulas are transcribed from
the white paper, and `beta` is formed as the textbook quotient rather than the
`expm1` rearrangement the f64 code needs, so the two share no algebra beyond
the definitions.

The finding, as of 2026-12-30: the committed `E[S]` vectors are off by up to
**5.4e-10** against 60-digit arithmetic on the approach to equal rates, and by
**5.2e-13** away from it. The error is confined to that approach. The worst
case is `just-inside-limit-insert-only` at `|1 - kappa| = 1e-7`, and the ten
worst are all at `1e-7` or `2e-5`.

An earlier version of this docstring said 3.0e-10 and that the error was **not**
confined to small `|1 - kappa|`, citing `slow-delete-only` at `|1 - kappa| =
0.5` as off by 2.3e-10, and concluded that delete-heavy cases head the list
whatever their rates. That was measured before the closed-form score
derivatives went in and no longer holds: the 49 cases away from equal rates now
sit at 5.202e-13 worst. It also blamed
`gamma = 1 - mu beta / (lambda (1 - alpha))`, which is not the form the code
uses. **Re-run this script before quoting either figure; it has been wrong
twice.**

The suite declares a tolerance of 1e-10, which the near-equal cases are
therefore tighter than the numbers they compare against. That is a statement
about the identity, not about any implementation of it: `rust/tkf-train`
inherits the same cancellation, which is why `NEAR_EQUAL_ES_TOL` exists there
and why `CROSS_BUILD_FLOORS` names `E_S` in both stats suites. (`--check`'s
floor is per (suite, field) since 2026-12-29; it was a blanket 1e-8, and that
was a defect, so do not cite the single figure this paragraph used to give.)

The `delete-then-insert` cases added on 2026-12-30 are the first in the suite
to weight the gamma groups, every other count matrix multiplying them by zero.
This script was the independent confirmation that their vectors are sound:
`near-equal-delete-then-insert` sits 1.820e-10 from 60-digit truth and
`just-inside-limit-delete-then-insert` 9.458e-11, both computed here from
textbook formulas that share no algebra with the code.

Run it with:

    python3 checks/near_equal_es_check.py

from `python/`. It needs only the standard library.
"""

import json
import os
import sys
from decimal import Decimal as Dec, getcontext

getcontext().prec = 60

S, M, I, D, E = 0, 1, 2, 3, 4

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

    `beta = lambda (eta - alpha) / (mu eta - lambda alpha)` is the textbook
    quotient. It is 0/0 at `lambda == mu` and would be useless there, but the
    cases this script looks at sit 2e-5 away, where at 60 digits the quotient
    is resolved with 50-odd digits to spare. The f64 code cannot use this form
    and uses an `expm1` rearrangement instead; keeping them different is the
    point, since an oracle that shared the rearrangement would not test it.
    """
    alpha = (-mu * t).exp()
    eta = (-lam * t).exp()
    beta = lam * (eta - alpha) / (mu * eta - lam * alpha)
    gamma = 1 - mu * beta / (lam * (1 - alpha))
    return (gr["a"] * alpha.ln() + gr["na"] * (1 - alpha).ln()
            + gr["b"] * beta.ln() + gr["nb"] * (1 - beta).ln()
            + gr["g"] * gamma.ln() + gr["ng"] * (1 - gamma).ln())


def e_s(n, lam, mu, t, total_time):
    """E[S] by the exposure identity, with the scores by central differences.

    A step of 1e-25 at 60 digits leaves about 50 correct, which is forty more
    than the quantity being judged.
    """
    gr = groups(n)
    h = Dec(10) ** -25
    dl = (logp(lam + h, mu, t, gr) - logp(lam - h, mu, t, gr)) / (2 * h)
    dm = (logp(lam, mu + h, t, gr) - logp(lam, mu - h, t, gr)) / (2 * h)
    cons = sum(r[I] for r in n) - sum(r[D] for r in n)
    return (cons + mu * dm - lam * dl - lam * total_time) / (lam - mu)


def scaled_gap(got, want):
    """Relative where the value is large, absolute where it is near zero."""
    return abs(got - want) / max(abs(want), Dec(1))


def main():
    suite_path = os.path.join(VECTORS, "tkf91_stats.json")
    with open(suite_path) as fh:
        suite = json.load(fh)
    declared = Dec(str(suite["tolerance"]))

    rows = []
    for case in suite["cases"]:
        inp = case["inputs"]
        lam = Dec(str(inp["ins_rate"]))
        mu = Dec(str(inp["del_rate"]))
        kappa_gap = abs(1 - lam / mu)
        # At kappa == 1 the code takes the limit, which is well conditioned
        # and is not what this script is about.
        if kappa_gap == 0:
            continue
        n = [[Dec(str(c)) for c in row] for row in inp["n_trans"]]
        t = Dec(str(inp["t"]))
        truth = e_s(n, lam, mu, t, t)
        vector = Dec(repr(case["expected"]["E_S"]))
        rows.append((case["name"], kappa_gap, truth, vector,
                     scaled_gap(vector, truth)))

    rows.sort(key=lambda r: -r[4])

    print("How far the committed E[S] vectors sit from 60-digit arithmetic\n")
    print("  %-34s %-10s %-22s %s" % ("case", "|1-kappa|", "60-digit E[S]", "gap"))
    for name, kg, truth, _vector, gap in rows[:10]:
        print("  %-34s %-10.1e %-22s %.3e" % (name, float(kg), str(truth)[:20], float(gap)))

    near = [r for r in rows if r[1] < Dec("1e-3")]
    far = [r for r in rows if r[1] >= Dec("1e-3")]
    worst_near = max((r[4] for r in near), default=Dec(0))
    worst_far = max((r[4] for r in far), default=Dec(0))

    print("\n  %d cases on the approach to equal rates: worst gap %.3e"
          % (len(near), float(worst_near)))
    print("  %d cases away from it:                   worst gap %.3e"
          % (len(far), float(worst_far)))
    print("  the suite declares a tolerance of        %.1e" % float(declared))

    # A bound rather than a report, so this can run as a guard. 1e-9 is three
    # times the worst gap measured on 2026-12-29 and far below any change that
    # would matter: E[S] is an expected residue count, and a real error moves
    # it by order one. Crossing it means the vectors were regenerated by
    # something materially less accurate, which is worth stopping for.
    #
    # This is checked before the improvement report below, and not after. Until
    # 2026-12-29 the order was reversed, so whenever the near-equal cases met
    # the declared tolerance the function returned 0 without ever reaching the
    # bound, and a regression in the cases away from equal rates passed
    # unnoticed. Those are the majority of the suite.
    bound = Dec("1e-9")
    worst = max(worst_near, worst_far)
    if worst > bound:
        print("\n  REGRESSION: the worst gap is %.3e, past the %.0e bound this"
              % (float(worst), float(bound)))
        print("  check records. The vectors have become less accurate than they")
        print("  were when rust/tkf-train's tolerances were set against them.")
        return 1

    if worst_near <= declared:
        print("\n  The near-equal vectors now meet the suite tolerance against "
              "60-digit\n  arithmetic. The conditioning has improved; "
              "rust/tkf-train's widened\n  E[S] bound can be revisited.")
        return 0

    ratio = worst_near / declared
    print("\n  The near-equal vectors miss the suite's own tolerance by a factor")
    print("  of %.1f, against arithmetic that has fifty digits to spare. The"
          % float(ratio))
    print("  vectors are not wrong: the quantity is ill conditioned there, and")
    print("  the cancellation is in the identity rather than in any one")
    print("  implementation of it. Away from the equal-rate point the same")
    print("  vectors are exact to %.0e." % float(worst_far))
    return 0


if __name__ == "__main__":
    sys.exit(main())
