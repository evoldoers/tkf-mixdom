"""The conformance vectors still describe the reference.

These files are what a second implementation is checked against, so they
have to stay in step with the JAX code they came from. The test
regenerates them and fails on any difference: a change in the numerics
then appears as a changed vector file in the diff rather than as a silently
passing test in another language.

A handful of cases are also checked against closed forms derived by hand,
so that a wrong reference cannot be frozen into the vectors and declared
correct by agreement with itself.
"""

import json
import math
import os

import pytest

jax = pytest.importorskip("jax")

from tkfmixdom.conformance.generate import (VECTOR_DIR, SUITES, TOLERANCES,  # noqa: E402
                                            load_suite, main as generate_main)

pytestmark = pytest.mark.medium


def test_vectors_on_disk_match_the_reference():
    """Regenerate and compare. Fails if the numerics moved."""
    assert generate_main(["--check"]) == 0, (
        "the committed vectors no longer match the JAX reference; "
        "regenerate with `python -m tkfmixdom.conformance.generate` and "
        "look at the diff before committing it")


def test_every_suite_has_a_file_and_a_tolerance():
    for name in SUITES:
        assert os.path.exists(os.path.join(VECTOR_DIR, f"{name}.json")), name
        assert name in TOLERANCES, f"{name} has no tolerance"
        assert 0 < TOLERANCES[name] < 1e-6, f"{name}'s tolerance is not tight"


def test_manifest_agrees_with_the_files():
    with open(os.path.join(VECTOR_DIR, "manifest.json")) as fh:
        manifest = json.load(fh)
    assert set(manifest["suites"]) == set(SUITES)
    for name, entry in manifest["suites"].items():
        assert entry["cases"] == len(load_suite(name)["cases"])
        assert entry["tolerance"] == TOLERANCES[name]


def test_cases_are_plain_json_with_no_nan_or_infinity():
    """A port reads these with an ordinary JSON parser, which has no NaN."""
    def walk(value, where):
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            assert math.isfinite(value), f"{where} is {value}"
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, f"{where}[{i}]")
        elif isinstance(value, dict):
            for k, v in value.items():
                walk(v, f"{where}.{k}")
        elif isinstance(value, str) or value is None:
            return
        else:
            raise AssertionError(f"{where} is a {type(value).__name__}")

    for name in SUITES:
        suite = load_suite(name)
        assert suite["cases"], f"{name} has no cases"
        names = [c["name"] for c in suite["cases"]]
        assert len(set(names)) == len(names), f"{name} has duplicate case names"
        for case in suite["cases"]:
            assert case["inputs"] and case["expected"], case["name"]
            walk(case, f"{name}:{case['name']}")


# ------------------------------------------------------------------------
# Independent checks on the reference itself.
# ------------------------------------------------------------------------

def _case(suite, name):
    for c in load_suite(suite)["cases"]:
        if c["name"] == name:
            return c
    raise AssertionError(f"no case {name!r} in {suite}")


@pytest.mark.parametrize("case_name", ["equal", "equal-short-time", "equal-long-time"])
def test_equal_rate_beta_matches_its_closed_form(case_name):
    """At lambda = mu the limit of beta is lambda*t / (1 + lambda*t).

    The general expression is 0/0 there. An implementation that clamps
    kappa away from 1 instead of taking the limit lands near this value
    but not on it, so the check is tight.
    """
    case = _case("bdi_primitives", case_name)
    lam, t = case["inputs"]["ins_rate"], case["inputs"]["t"]
    assert case["inputs"]["ins_rate"] == case["inputs"]["del_rate"]
    assert case["expected"]["beta"] == pytest.approx(lam * t / (1.0 + lam * t),
                                                     rel=1e-12)


def test_equal_rate_alpha_matches_its_closed_form():
    """alpha is exp(-mu t) whether or not the rates are equal."""
    for case_name in ("equal", "equal-long-time", "typical", "fast"):
        case = _case("bdi_primitives", case_name)
        mu, t = case["inputs"]["del_rate"], case["inputs"]["t"]
        assert case["expected"]["alpha"] == pytest.approx(math.exp(-mu * t), rel=1e-12)


def test_transition_rows_are_distributions():
    """Every row of the joint transition matrix sums to one.

    The E row is absorbing and stays all zero, so it is excluded. Only the
    joint matrix is checked: `trans_cond` is deliberately unnormalized, and
    its own invariant is the next test.
    """
    for suite, keys in (("tkf91_trans", ["trans"]), ("tkf92_trans", ["trans"])):
        for case in load_suite(suite)["cases"]:
            for key in keys:
                matrix = case["expected"][key]
                for r, row in enumerate(matrix[:4]):        # S, M, I, D
                    assert sum(row) == pytest.approx(1.0, abs=1e-12), (
                        f"{suite}:{case['name']}:{key} row {r} sums to {sum(row)}")
                    assert min(row) >= 0.0
                assert all(v == 0.0 for v in matrix[4]), "E row is not absorbing"


def test_conditional_matrix_is_the_joint_one_with_the_prior_divided_out():
    """`trans_cond` drops kappa^i (1-kappa), and exactly those factors.

    Written as a product rather than a quotient, so it holds at kappa = 1,
    where dividing by 1-kappa is the thing the conditional form exists to
    avoid: there both sides of the E identity are zero.
    """
    from tkfmixdom.jax.core.params import M, I, D, E
    for case in load_suite("tkf91_trans")["cases"]:
        joint = case["expected"]["trans"]
        cond = case["expected"]["trans_cond"]
        kappa = case["inputs"]["ins_rate"] / case["inputs"]["del_rate"]
        for src in range(4):
            where = f"{case['name']} row {src}"
            for col in (M, D):
                assert joint[src][col] == pytest.approx(kappa * cond[src][col],
                                                        rel=1e-12, abs=1e-15), where
            assert joint[src][I] == pytest.approx(cond[src][I],
                                                  rel=1e-12, abs=1e-15), where
            assert joint[src][E] == pytest.approx((1.0 - kappa) * cond[src][E],
                                                  rel=1e-12, abs=1e-15), where
        assert all(v == 0.0 for v in cond[4])


def test_conditional_matrix_stays_finite_at_equal_rates():
    """The case it exists for: kappa = 1 zeroes the joint E column."""
    case = _case("tkf91_trans", "equal")
    joint, cond = case["expected"]["trans"], case["expected"]["trans_cond"]
    for src in range(4):
        assert joint[src][4] == 0.0, "the joint E entry should vanish at kappa = 1"
        assert cond[src][4] > 0.0, "the conditional E entry should not"
        assert math.isfinite(cond[src][4])


def test_birth_and_death_counts_obey_the_conservation_law():
    """i + B - D = j, which is what makes the score identity recoverable.

    The expected counts have to satisfy it exactly, not approximately: B
    and D are both recovered from the same transition counts.
    """
    from tkfmixdom.jax.core.params import S, M, I, D, E
    for case in load_suite("tkf91_stats")["cases"]:
        n = case["inputs"]["n_trans"]
        # Ancestral residues read: every arrival in M or D.
        i = sum(n[src][M] + n[src][D] for src in range(5))
        # Descendant residues written: every arrival in M or I.
        j = sum(n[src][M] + n[src][I] for src in range(5))
        B, Dd = case["expected"]["E_B"], case["expected"]["E_D"]
        assert i + B - Dd == pytest.approx(j, abs=1e-9), (
            f"{case['name']}: {i} + {B} - {Dd} != {j}")


def test_exposure_is_positive_whenever_anything_happened():
    for case in load_suite("tkf91_stats")["cases"]:
        if case["name"].endswith("empty"):
            continue
        assert case["expected"]["E_S"] > 0.0, case["name"]


def test_tkf92_extension_counts_split_the_fragment_transitions():
    """Each emitted column either extends a fragment or ends one."""
    for case in load_suite("tkf92_stats")["cases"]:
        e = case["expected"]
        total = e["ext_count"] + e["notext_count"]
        assert total > 0 or case["name"].split("-")[-2] == "empty"
        assert e["ext_count"] >= -1e-12 and e["notext_count"] >= -1e-12, case["name"]
