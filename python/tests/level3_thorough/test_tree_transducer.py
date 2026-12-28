"""Tests for parse tree transducer and pair SCFG."""

import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import rate_matrix_jc69, transition_matrix
from tkfmixdom.jax.tree.transducer import (
    ParseTree, tree_from_cyk, evolve_tree,
    build_pair_scfg_from_singlet, pair_scfg_inside,
)
from tkfmixdom.jax.models.tkf_grammar import (
    build_tkf91_singlet_grammar, build_tkf91_pair_grammar,
    encode_pair_sequence,
)
from tkfmixdom.jax.grammar.scfg import inside_logprob, cyk


@pytest.fixture
def jc69():
    return rate_matrix_jc69(4)


@pytest.fixture
def sub_matrix(jc69):
    Q, pi = jc69
    return np.array(transition_matrix(Q, 0.5))


@pytest.fixture
def pi_arr(jc69):
    return np.array(jc69[1])


# --- ParseTree ---

def test_parse_tree_leaves():
    """ParseTree.leaves() returns terminal symbols in order."""
    tree = ParseTree(0, children=[
        ParseTree(1, is_terminal=True),
        ParseTree(0, children=[
            ParseTree(2, is_terminal=True),
            ParseTree(3, is_terminal=True),
        ]),
    ])
    assert tree.leaves() == [1, 2, 3]


def test_parse_tree_size():
    tree = ParseTree(0, children=[
        ParseTree(1, is_terminal=True),
        ParseTree(2, is_terminal=True),
    ])
    assert tree.size() == 3


def test_parse_tree_depth():
    tree = ParseTree(0, children=[
        ParseTree(0, children=[
            ParseTree(1, is_terminal=True),
        ]),
    ])
    assert tree.depth() == 2


# --- tree_from_cyk ---

def test_tree_from_cyk_simple():
    """CYK parse tuple converts to ParseTree."""
    grammar = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    seq = np.array([0, 1, 2])
    lp, parse = cyk(grammar, seq)
    if parse is not None:
        tree = tree_from_cyk(parse, grammar)
        assert tree is not None
        assert tree.leaves() == [0, 1, 2]


# --- evolve_tree ---

def test_evolve_tree_no_indel(sub_matrix, pi_arr):
    """Without indels, evolved tree preserves structure."""
    tree = ParseTree(0, children=[
        ParseTree(0, is_terminal=True),
        ParseTree(1, is_terminal=True),
        ParseTree(2, is_terminal=True),
    ])
    rng = np.random.RandomState(42)
    target, alignment, lp = evolve_tree(rng, tree, sub_matrix, pi_arr)

    assert len(target.leaves()) == 3
    assert np.isfinite(lp)
    # All source positions mapped
    src_positions = [a for a, d in alignment if a is not None]
    assert sorted(src_positions) == [0, 1, 2]


def test_evolve_tree_with_indels(sub_matrix, pi_arr):
    """With indels, evolved tree may differ in length."""
    tree = ParseTree(0, children=[
        ParseTree(0, is_terminal=True),
        ParseTree(1, is_terminal=True),
        ParseTree(2, is_terminal=True),
        ParseTree(3, is_terminal=True),
    ])
    indel_model = {'ins_prob': 0.1, 'del_prob': 0.1, 'ext_prob': 0.3}
    rng = np.random.RandomState(42)
    target, alignment, lp = evolve_tree(rng, tree, sub_matrix, pi_arr, indel_model)

    assert np.isfinite(lp)
    # All source positions appear in alignment (matched or deleted)
    src_positions = [a for a, d in alignment if a is not None]
    assert sorted(src_positions) == [0, 1, 2, 3]


def test_evolve_tree_short_branch_identity(sub_matrix, pi_arr):
    """Very short branch should mostly preserve sequence."""
    Q, pi = rate_matrix_jc69(4)
    short_sub = np.array(transition_matrix(Q, 0.001))
    tree = ParseTree(0, children=[
        ParseTree(i, is_terminal=True) for i in [0, 1, 2, 3, 0, 1, 2, 3]
    ])

    n_identical = 0
    for seed in range(20):
        rng = np.random.RandomState(seed + 100)
        target, _, _ = evolve_tree(rng, tree, short_sub, np.array(pi))
        if target.leaves() == tree.leaves():
            n_identical += 1
    assert n_identical > 10


def test_evolve_tree_diversity(sub_matrix, pi_arr):
    """Different seeds produce different descendants."""
    tree = ParseTree(0, children=[
        ParseTree(i, is_terminal=True) for i in [0, 1, 2, 3]
    ])
    descendants = set()
    for seed in range(20):
        rng = np.random.RandomState(seed + 200)
        target, _, _ = evolve_tree(rng, tree, sub_matrix, pi_arr)
        descendants.add(tuple(target.leaves()))
    assert len(descendants) > 3


def test_evolve_tree_empty():
    """Empty tree evolves to empty tree."""
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    tree = ParseTree(0)  # no children, no terminals
    rng = np.random.RandomState(42)
    target, alignment, lp = evolve_tree(rng, tree, sub, np.array(pi))
    assert target.leaves() == []
    assert len(alignment) == 0


def test_evolve_tree_nested(sub_matrix, pi_arr):
    """Deeply nested tree preserves structure."""
    inner = ParseTree(1, children=[
        ParseTree(0, is_terminal=True),
        ParseTree(1, is_terminal=True),
    ])
    tree = ParseTree(0, children=[inner, ParseTree(2, is_terminal=True)])
    rng = np.random.RandomState(42)
    target, alignment, lp = evolve_tree(rng, tree, sub_matrix, pi_arr)

    assert len(target.leaves()) == 3
    assert target.children[0].children is not None


# --- build_pair_scfg_from_singlet ---

def test_pair_scfg_structure():
    """Pair SCFG has expected nonterminals and productions."""
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    assert pair_g.n_nonterminals == singlet.n_nonterminals
    assert n_chars == 4
    assert pair_g.is_regular()  # TKF91 singlet -> pair should still be regular


# --- pair_scfg_inside ---

def test_pair_scfg_inside_identity():
    """Pair SCFG inside for identical sequences gives finite probability."""
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    x = np.array([0, 1])
    y = np.array([0, 1])
    lp = pair_scfg_inside(pair_g, x, y, n_chars)
    assert np.isfinite(lp)
    assert lp < 0  # log-prob should be negative


def test_pair_scfg_vs_grammar_inside():
    """Pair SCFG inside should match grammar inside for aligned pair."""
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    x = np.array([0, 1])
    y = np.array([0, 1])

    # Pair SCFG inside marginalizes over all alignments
    scfg_lp = pair_scfg_inside(pair_g, x, y, n_chars)

    # Grammar inside with specific alignment is a lower bound
    alignment = [(0, 0), (1, 1)]
    pair_seq = encode_pair_sequence(x, y, alignment, n_chars)
    grammar_lp = inside_logprob(pair_g, pair_seq)

    # SCFG inside >= grammar inside (marginal >= single alignment)
    assert scfg_lp >= grammar_lp - 0.01


def test_pair_scfg_inside_empty():
    """Pair SCFG inside for empty sequences."""
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    x = np.array([], dtype=np.int32)
    y = np.array([], dtype=np.int32)
    lp = pair_scfg_inside(pair_g, x, y, n_chars)
    assert np.isfinite(lp)


# --- Banded pair_scfg_inside ---

def test_pair_scfg_inside_banded_matches_unbanded():
    """Banded pair SCFG inside with large band should match unbanded."""
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    x = np.array([0, 1])
    y = np.array([0, 1])

    # Unbanded
    lp_unbanded = pair_scfg_inside(pair_g, x, y, n_chars)

    # Banded with k = Lx + Ly (effectively unbanded)
    guide_aln = [(0, 0), (1, 1)]
    lp_banded = pair_scfg_inside(pair_g, x, y, n_chars,
                                  guide_alignment=guide_aln,
                                  band_width=len(x) + len(y))

    assert np.isclose(lp_unbanded, lp_banded, atol=0.01), \
        f"Unbanded: {lp_unbanded:.6f}, Banded(wide): {lp_banded:.6f}"


def test_pair_scfg_inside_banded_is_lower_bound():
    """Banded pair SCFG inside should be <= unbanded (fewer paths)."""
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    x = np.array([0, 1, 2])
    y = np.array([0, 2])

    lp_unbanded = pair_scfg_inside(pair_g, x, y, n_chars)

    guide_aln = [(0, 0), (1, None), (2, 1)]
    lp_banded = pair_scfg_inside(pair_g, x, y, n_chars,
                                  guide_alignment=guide_aln, band_width=1)

    assert lp_banded <= lp_unbanded + 0.01, \
        f"Banded {lp_banded:.4f} > Unbanded {lp_unbanded:.4f}"


def test_pair_scfg_inside_banded_finite():
    """Banded pair SCFG inside with tight band should give finite result."""
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    x = np.array([0, 1, 2])
    y = np.array([0, 1, 2])

    guide_aln = [(0, 0), (1, 1), (2, 2)]
    lp = pair_scfg_inside(pair_g, x, y, n_chars,
                           guide_alignment=guide_aln, band_width=1)

    assert np.isfinite(lp), f"Banded Inside not finite: {lp}"


def test_pair_scfg_inside_banded_with_indels():
    """Banded pair SCFG inside works with insertions and deletions in guide."""
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    x = np.array([0, 1, 2, 3])
    y = np.array([0, 1, 3])

    # Guide: match 0-0, match 1-1, delete 2, match 3-2
    guide_aln = [(0, 0), (1, 1), (2, None), (3, 2)]
    lp = pair_scfg_inside(pair_g, x, y, n_chars,
                           guide_alignment=guide_aln, band_width=2)

    assert np.isfinite(lp), f"Banded Inside with indels not finite: {lp}"


def test_pair_scfg_inside_banded_empty():
    """Banded pair SCFG inside for empty sequences."""
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    x = np.array([], dtype=np.int32)
    y = np.array([], dtype=np.int32)

    guide_aln = []
    lp = pair_scfg_inside(pair_g, x, y, n_chars,
                           guide_alignment=guide_aln, band_width=1)
    assert np.isfinite(lp)


def test_pair_scfg_inside_wider_band_better():
    """Wider band should give equal or better (higher) log prob."""
    singlet = build_tkf91_singlet_grammar(0.5, 1.0, 4)
    Q, pi = rate_matrix_jc69(4)
    sub = np.array(transition_matrix(Q, 0.5))
    pair_g, n_chars = build_pair_scfg_from_singlet(singlet, sub, np.array(pi))

    x = np.array([0, 1, 2])
    y = np.array([0, 2])

    guide_aln = [(0, 0), (1, None), (2, 1)]

    lp_k1 = pair_scfg_inside(pair_g, x, y, n_chars,
                              guide_alignment=guide_aln, band_width=1)
    lp_k3 = pair_scfg_inside(pair_g, x, y, n_chars,
                              guide_alignment=guide_aln, band_width=3)

    assert lp_k3 >= lp_k1 - 0.01, \
        f"k=3: {lp_k3:.4f} < k=1: {lp_k1:.4f}"


# --- Grammar-to-HMM conversion ---

def test_regular_grammar_to_pair_hmm(jc69):
    """Converting regular grammar to HMM and back gives same probabilities."""
    from tkfmixdom.jax.models.tkf_grammar import (
        regular_grammar_to_pair_hmm, grammar_forward_2d,
        tkf91_forward_logprob,
    )
    Q, pi = jc69
    t = 0.5
    x = np.array([0, 1, 2])
    y = np.array([0, 1])

    grammar = build_tkf91_pair_grammar(0.05, 0.10, t, Q, pi)
    grammar_lp = grammar_forward_2d(grammar, x, y, 4, Q, pi, t)
    direct_lp = tkf91_forward_logprob(x, y, 0.05, 0.10, t, Q, pi)

    assert np.isclose(grammar_lp, direct_lp, atol=0.5), \
        f"Grammar HMM: {grammar_lp:.4f}, Direct: {direct_lp:.4f}"


def test_grammar_em_step(jc69):
    """Grammar EM step runs without error for regular grammar."""
    from tkfmixdom.jax.models.tkf_grammar import grammar_em_step

    Q, pi = jc69
    grammar = build_tkf91_pair_grammar(0.05, 0.10, 0.5, Q, pi)
    x = np.array([0, 1, 2])
    y = np.array([0, 1, 2])

    ins_new, del_new, Q_new, lp = grammar_em_step(
        grammar, x, y, 4, Q, pi, 0.5, 0.05, 0.10)

    assert np.isfinite(lp)
    assert ins_new > 0
    assert del_new > ins_new  # TKF91 constraint: mu > lambda
