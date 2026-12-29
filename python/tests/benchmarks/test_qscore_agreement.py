"""The authoritative SP/TC scorer must agree with qscore (the MUSCLE benchmark
collection's scorer) and must pin the TC convention: a reference column is
correct when all of its residues share one test column; residues from
sequences gapped in that reference column are not examined."""
import json
import os

import numpy as np
import pytest

from tkfmixdom.util.msa_benchmark import parse_fasta, sp_tc_score
from tkfmixdom.jax.evaluate.metrics import sp_score, tc_score
from tkfmixdom.jax.util.data import compute_sp_score, compute_tc_score

HERE = os.path.join(os.path.dirname(__file__), 'data', 'qscore_fixtures')
_INDEX = os.path.join(HERE, 'qscore_results.json')
# Read at import, so a missing fixture has to be handled here rather than in a
# test body. Loading it unguarded aborts COLLECTION with FileNotFoundError,
# which takes down the whole run and looks nothing like a missing fixture.
CASES = json.load(open(_INDEX))['cases'] if os.path.exists(_INDEX) else []
pytestmark = pytest.mark.skipif(
    not CASES, reason=f'qscore fixtures are not present at {HERE}')


@pytest.mark.parametrize('case', CASES or [None],
                         ids=[c['family'] for c in CASES] or ['no-fixtures'])
def test_matches_qscore(case):
    test = parse_fasta(os.path.join(HERE, case['test']))
    ref = parse_fasta(os.path.join(HERE, case['ref']))
    sp, tc = sp_tc_score(test, ref, core_only=True)
    assert sp == pytest.approx(case['qscore_Q'], abs=5e-4)
    assert tc == pytest.approx(case['qscore_TC'], abs=5e-4)


def test_over_alignment_is_not_penalised():
    """b and c each have a residue the reference leaves unaligned; aligning
    them to each other changes neither SP nor TC (both are recall measures)."""
    ref = {'a': 'AAAA--AA', 'b': 'BBBB-BBB', 'c': 'CCCCC-CC'}
    over = {'a': 'AAAA-AA', 'b': 'BBBBBBB', 'c': 'CCCCCCC'}
    assert sp_tc_score(over, ref, core_only=True) == (1.0, 1.0)


def test_misplacing_a_core_residue_costs_both():
    ref = {'a': 'AAAA-A', 'b': 'BBBB-B', 'c': 'CCCCCC'}
    bad = {'a': 'AAAAA-', 'b': 'BBBBB-', 'c': 'CCCCCC'}
    sp, tc = sp_tc_score(bad, ref, core_only=True)
    assert sp < 1.0 and tc < 1.0


def test_wrappers_delegate():
    """The int-array entry points give the same numbers as the authoritative
    scorer with every column scored."""
    def to_int(aln):
        return {n: np.array([-1 if c == '-' else 1 for c in s]) for n, s in aln.items()}
    ref = {'a': 'AAAA-A', 'b': 'BBBB-B', 'c': 'CCCCCC'}
    bad = {'a': 'AAAAA-', 'b': 'BBBBB-', 'c': 'CCCCCC'}
    sp, tc = sp_tc_score(bad, ref, core_only=False)
    assert sp_score(to_int(bad), to_int(ref)) == pytest.approx(sp)
    assert tc_score(to_int(bad), to_int(ref)) == pytest.approx(tc)
    assert compute_sp_score(to_int(bad), to_int(ref)) == pytest.approx(sp)
    assert compute_tc_score(to_int(bad), to_int(ref)) == pytest.approx(tc)
