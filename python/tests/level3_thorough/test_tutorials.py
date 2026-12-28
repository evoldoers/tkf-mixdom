"""The tutorials run, and still say what they claim.

A tutorial that has quietly stopped working is worse than no tutorial, so
each is executed here as a reader would run it, and its output is checked
for the facts it asserts. Both take most of a minute, nearly all of it JIT
compilation.
"""

import os
import subprocess
import sys

import pytest

pytest.importorskip("jax")

pytestmark = pytest.mark.slow

PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TUTORIALS = os.path.join(PYTHON_DIR, "tutorials")


def _run(name):
    env = dict(os.environ, PYTHONPATH=PYTHON_DIR, PYTHONWARNINGS="ignore")
    proc = subprocess.run([sys.executable, os.path.join(TUTORIALS, name)],
                          capture_output=True, text=True, env=env, timeout=900)
    assert proc.returncode == 0, f"{name} failed:\n{proc.stderr[-3000:]}"
    return proc.stdout


def test_alignment_tutorial_aligns_the_shared_block():
    out = _run("01_align_and_read_posteriors.py")
    assert "model d2f1: 2 domain types" in out
    # All five sequences share this N-terminal block, so it must come out
    # gap-free in every row.
    block = "MKTAYIAKQRQ"
    rows = [l.split()[-1] for l in out.splitlines()
            if l.startswith("  ") and set(l.split()[-1]) <= set("ACDEFGHIKLMNPQRSTVWY-")
            and len(l.split()) == 2 and "-" in l.split()[-1] + "-"]
    aligned = [r for r in rows if len(r) > 20]
    assert len(aligned) == 5, f"expected five aligned rows, parsed {len(aligned)}"
    for row in aligned:
        assert row[:len(block)] == block
    assert "Columns holding the least confident pair" in out


def test_fitting_tutorial_recovers_its_generative_parameters():
    out = _run("02_fit_indel_parameters.py")
    assert "MixFrag (F=2)" in out and "TKF92 (F=1)" in out

    # Parse the fitted table: true, then F=1, then F=2.
    def row(label):
        for line in out.splitlines():
            if line.strip().startswith(label):
                return line
        raise AssertionError(f"no {label!r} row in:\n{out}")

    import re
    true_lam, true_mu = (float(x) for x in re.findall(r"0\.\d+", row("true"))[:2])
    f2 = row("MixFrag (F=2)")
    lam, mu = (float(x) for x in re.findall(r"\d\.\d{4}", f2)[:2])
    assert abs(lam - true_lam) < 0.02, f"lambda {lam} far from {true_lam}"
    assert abs(mu - true_mu) < 0.02, f"mu {mu} far from {true_mu}"

    # The two fragment types must come out separated, which is the whole
    # point of fitting a second one.
    exts = [float(x) for x in re.findall(r"(\d\.\d{3}) \(", f2)]
    assert len(exts) == 2 and exts[1] - exts[0] > 0.3, f"extensions {exts} not separated"

    # Two extra parameters have to earn their place.
    assert "Log-likelihood gain from the second fragment type: +" in out

    # And the published numbers it quotes come from the committed fits, so
    # they must still be the published ones.
    assert "361,930 Pfam cherries" in out
    assert "19,660 families" in out
    assert "+9,910 nats" in out


def test_every_tutorial_is_covered_by_this_file():
    """A new tutorial should not slip in untested."""
    present = {f for f in os.listdir(TUTORIALS) if f.endswith(".py")}
    tested = {"01_align_and_read_posteriors.py", "02_fit_indel_parameters.py"}
    assert present == tested, (
        f"untested tutorials: {sorted(present - tested)}; "
        f"missing files: {sorted(tested - present)}")
