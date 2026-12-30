"""An unknown residue in the smaller likelihoods, and at the leaves of a tree.

Each likelihood with a wildcard is the sum of the likelihoods with each residue
it could be, and each posterior is their average.
"""
import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core import ctmc
from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.dp.hmm import safe_log
from tkfmixdom.jax.dp.singlet_forward import singlet_log_prob
from tkfmixdom.jax.models.mixdom import build_nested_trans, state_types
from tkfmixdom.jax.models.tkf_grammar import encode_pair_sequence
from tkfmixdom.jax.train import constrained
from tkfmixdom.jax.tree import ancestor, felsenstein, msa_constrained_viterbi
from tkfmixdom.jax.tree.guide_tree import _match_pairs_to_matrix
from tkfmixdom.jax.tree.progrec_felsenstein import reconstruct_progressive_felsenstein
from tkfmixdom.jax.util.io import parse_newick

A = 20
TREE = parse_newick("((a:0.3,b:0.5):0.2,(c:0.4,d:0.9):0.1);")
Q, PI = rate_matrix_lg()


def _weights(log_likelihoods):
    total = np.logaddexp.reduce(log_likelihoods)
    return total, np.exp(np.asarray(log_likelihoods) - total)


def _column(d):
    return {"a": 3, "b": 3, "c": 7, "d": d}


def test_leaf_table():
    table = felsenstein.leaf_table(4)
    np.testing.assert_array_equal(table[[0, 2]], np.eye(4)[[0, 2]])
    np.testing.assert_array_equal(table[[4, -1]], np.ones((2, 4)))


def test_pruning_and_the_marginal_ancestor():
    each = [felsenstein.felsenstein_pruning(TREE, _column(c), Q, PI) for c in range(A)]
    total, weight = _weights(each)
    posteriors = [ancestor.marginal_ancestor_column(TREE, _column(c), Q, PI) for c in range(A)]
    for unknown in (A, -1):
        got = felsenstein.felsenstein_pruning(TREE, _column(unknown), Q, PI)
        assert got == pytest.approx(total, abs=1e-6)
        np.testing.assert_allclose(
            ancestor.marginal_ancestor_column(TREE, _column(unknown), Q, PI),
            np.tensordot(weight, posteriors, 1), atol=1e-6)


def test_an_x_in_an_alignment_is_not_a_residue():
    x = {"a": "DDX", "b": "DEX", "c": "KRX", "d": "XKX"}
    gap = {k: v.replace("X", "-") for k, v in x.items()}
    # A column of nothing but X has probability 1; one of gaps is skipped.
    assert felsenstein.felsenstein_msa(TREE, x, Q, PI) == pytest.approx(
        felsenstein.felsenstein_msa(TREE, gap, Q, PI), abs=1e-6)


def test_all_columns_at_once():
    columns = {k: np.array([v, v, -1]) for k, v in _column(0).items()}
    columns["d"] = np.array([A, 5, -1])
    ids = {k: i for i, k in enumerate("abcd")}
    obs, all_gap = ancestor._build_leaf_obs_array(columns, ids, 7, 3, A)
    np.testing.assert_array_equal(all_gap, [False, False, True])
    np.testing.assert_array_equal(obs[0, ids["d"]], np.ones(A))
    np.testing.assert_array_equal(obs[1, ids["d"]], np.eye(A)[5])
    np.testing.assert_array_equal(obs[:, 4:], np.ones((3, 3, A)))


def test_emission_scores_along_an_alignment():
    def scores(c):
        leaves = {k: np.array([v]) for k, v in _column(c).items()}
        return np.asarray(msa_constrained_viterbi.felsenstein_emission_scores(
            TREE, leaves, Q, PI))

    np.testing.assert_allclose(scores(A), scores(-1), atol=1e-9)
    assert not np.allclose(scores(A), scores(A - 1))


def test_progressive_reconstruction_takes_a_wildcard():
    leaves = {k: np.array([v, 4, 9, 11]) for k, v in _column(A).items()}
    _, _, root = reconstruct_progressive_felsenstein(TREE, leaves, 0.03, 0.05, 1.0, Q, PI)
    assert len(root) and ((np.asarray(root) >= 0) & (np.asarray(root) < A)).all()


def test_singlet_likelihood():
    r = np.random.default_rng(0)
    args = (np.array([0.5, 0.4]), np.array([[0.6, 0.3], [0.2, 0.7]]), np.array([0.1, 0.1]),
            r.dirichlet(np.ones(5), 2))
    each = [singlet_log_prob([0, b, 2], *args) for b in range(5)]
    assert singlet_log_prob([0, 5, 2], *args) == pytest.approx(np.logaddexp.reduce(each))


@pytest.mark.parametrize("model", ["shared", "per domain", "per class"])
def test_constrained_emissions(model):
    """An unknown descendant of a match leaves only the ancestor's probability,
    and an unknown insertion or deletion leaves nothing."""
    n_dom, n_frag, n_class, n = 2, 2, 3, 5
    r = np.random.default_rng(0)
    pis, subs = r.dirichlet(np.ones(n), n_class), r.dirichlet(np.ones(n), (n_class, n))
    classdist = r.dirichlet(np.ones(n_class), (n_dom, n_frag))
    types = np.asarray(state_types(n_dom, n_frag))
    states = np.array([1, 2, 3, 1])  # M I D M

    def emissions(unknown):
        x, y = np.array([2, 0, unknown, 1]), np.array([unknown, unknown, 0, 3])
        if model == "per class":
            return constrained.mixdom_constrained_emissions_vectorized(
                states, x, y, types, len(types), np.log(subs), np.log(pis), n_frag,
                classdist, np.log(subs), np.log(pis))
        kw = dict(sub_matrices=subs[:n_dom], pis=pis[:n_dom], n_frag=n_frag)
        return np.asarray(constrained.mixdom_constrained_emissions(
            list(states), list(x[states != 2]), list(y[states != 3]), types,
            jnp.asarray(subs[0]), jnp.asarray(pis[0]), len(types),
            **(kw if model == "per domain" else {})))

    want = np.logaddexp.reduce([emissions(b) for b in range(n)])
    got = np.asarray(emissions(n))
    for column, kind in enumerate(states[:3]):  # the last has no unknown
        of_kind = types == kind
        np.testing.assert_allclose(got[column, of_kind], want[column, of_kind], atol=1e-5)
        assert (got[column, ~of_kind] < -1e29).all()


def test_constrained_e_step():
    n, t = 5, 0.7
    r = np.random.default_rng(0)
    pi, sub = r.dirichlet(np.ones(n)), r.dirichlet(np.ones(n), n)
    chi, _ = build_nested_trans(0.05, 0.08, t, jnp.array([0.04, 0.1]), jnp.array([0.07, 0.13]),
                                jnp.array([0.6, 0.4]), jnp.full((2, 2), 0.5),
                                jnp.array([[0.3, 0.6], [0.2, 0.7]]))
    st = state_types(2, 2)

    def log_p(b):
        pair = ("x", "y", np.array([0, 3, -1, 2, 1]), np.array([1, b, 4, -1, 0]))
        return float(constrained.mixdom_constrained_e_step(
            [pair], safe_log(chi), st, jnp.asarray(sub), jnp.asarray(pi), len(st))[0])

    assert log_p(n) == pytest.approx(np.logaddexp.reduce([log_p(b) for b in range(n)]), abs=1e-5)


def test_class_responsibilities():
    r = np.random.default_rng(0)
    u, pis = jnp.asarray([0.5, 0.3, 0.2]), jnp.asarray(r.dirichlet(np.ones(5), 3))
    subs = jnp.asarray(r.dirichlet(np.ones(5), (3, 5)))
    want = np.asarray(u * pis[:, 0])
    np.testing.assert_allclose(ctmc.class_responsibilities(u, pis, subs, 0, 5),
                               want / want.sum(), rtol=1e-6)
    np.testing.assert_allclose(ctmc.class_responsibilities_singlet(u, pis, 5), u, rtol=1e-6)


def test_match_pairs_with_a_wildcard_are_not_substitutions():
    pairs = [(0, 1, 3.0), (2, 2, 4.0)]
    unknown = [(0, 4, 2.0), (4, 1, 2.0), (4, 4, 1.0)]
    np.testing.assert_array_equal(_match_pairs_to_matrix(pairs + unknown, 4),
                                  _match_pairs_to_matrix(pairs, 4))
    pi = jnp.full(4, 0.25)
    rate = ctmc.build_Q_from_S_pi(jnp.ones((4, 4)) - jnp.eye(4), pi)
    np.testing.assert_array_equal(ctmc.m_step_substitution(pairs + unknown, rate, pi, 0.5),
                                  ctmc.m_step_substitution(pairs, rate, pi, 0.5))


def test_a_pair_grammar_refuses_a_wildcard():
    with pytest.raises(ValueError, match="wildcard"):
        encode_pair_sequence([0, 1], [2, 5], [(0, 0), (1, 1)], 5)
