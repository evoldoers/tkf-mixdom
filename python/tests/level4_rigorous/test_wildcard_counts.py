"""Expected counts from every E-step when a residue is unknown.

The Forward sums an unknown descendant of a match out exactly, because each row
of P(t) sums to one, and likewise an unknown inserted or deleted residue. So
the counts given the wildcard must equal the average of the counts given each
residue it could be, weighted by how probable that residue makes the pair. The
check needs no second implementation of any count.

Only counts of the unknown residue itself are exempt: nothing is counted for it.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import build_Q_from_S_pi
from tkfmixdom.jax.core.protein import rate_matrix_lg
from tkfmixdom.jax.models.mixdom import state_types
from tkfmixdom.jax.simulate.msa import alignment_to_states
from tkfmixdom.jax.train import likelihood, mixfrag_svi_bw as mf, vjp
from tkfmixdom.scripts import train_pfam

D, F, C, T = 2, 2, 3, 0.7
PATH = [1, 1, 2, 1, 3, 1, 1, 2, 1, 3]  # M M I M D M M I M D
# The column that holds the unknown residue, by what kind of column it is.
COLUMN = {"match": 5, "insert": 2, "delete": 4}


def _params(A):
    r = np.random.default_rng(3)

    def simplex(*shape):
        return r.dirichlet(np.full(shape[-1], 4.0), size=shape[:-1])

    def exchangeabilities(n):
        S = r.uniform(0.02, 0.12, (n, A, A)) * np.linspace(0.5, 2.5, n)[:, None, None]
        S = S + S.transpose(0, 2, 1)
        return S * (1 - np.eye(A))

    p = dict(main_ins=0.05, main_del=0.08, t=T,
             dom_ins=np.array([0.04, 0.1]), dom_del=np.array([0.07, 0.13]),
             dom_weights=simplex(D), frag_weights=simplex(D, F),
             ext_rates=r.uniform(0.2, 0.7, (D, F)),
             dom_S_exch=exchangeabilities(D), dom_pis=simplex(D, A),
             class_S_exch=exchangeabilities(C), class_pis=simplex(C, A),
             classdist=simplex(D, F, C))
    p["dom_Qs"] = np.array([build_Q_from_S_pi(jnp.asarray(S), jnp.asarray(pi))
                            for S, pi in zip(p["dom_S_exch"], p["dom_pis"])])
    return p


def _columns(A, kind=None, residue=None):
    """Residues by column, with one of them replaced. The sequences are alike,
    so that a model free to leave the columns unmatched does match them."""
    x = np.random.default_rng(5).integers(0, A, len(PATH))
    y = x.copy()
    y[1] = (x[1] + 1) % A
    if kind is not None:
        (x if kind == "delete" else y)[COLUMN[kind]] = residue
    return x, y


def _sequences(x, y):
    path = np.array(PATH)
    return x[path != 2], y[path != 3]


def _check_average(estep, A, kind, same):
    """``estep(x, y)`` gives (log P, counts); ``same`` names the counts that
    must be the average over the residues the wildcard could be."""
    per_residue = [estep(*_columns(A, kind, b)) for b in range(A)]
    log_p, counts = estep(*_columns(A, kind, A))
    each = np.array([lp for lp, _ in per_residue])
    total = np.logaddexp.reduce(each)
    assert log_p == pytest.approx(total, abs=1e-4)
    weight = np.exp(each - total)
    for k in same:
        want = sum(w * np.asarray(c[k]) for w, (_, c) in zip(weight, per_residue))
        np.testing.assert_allclose(counts[k], want, atol=2e-5, err_msg=k)
    # Without this the test could pass on counts that are all zero.
    assert all(np.abs(counts[k]).sum() > 0.1 for k in same)


def _trainer_estep(name, mixdom2, x, y):
    A, p = 20, _params(20)
    st = np.asarray(state_types(D, F))
    Q_lg, pi_lg = rate_matrix_lg()
    anc, desc = _sequences(x, y)
    pair = (anc, desc, PATH, list(anc), list(desc), T)
    kw = dict(dom_Qs=p["dom_Qs"], dom_pis=p["dom_pis"], n_dom=D, n_frag=F)
    classes = {k: p[k] for k in ("classdist", "class_pis", "class_S_exch")} if mixdom2 else None
    if name == "batched":
        d = train_pfam._process_pairs_batched(
            [pair], p, st, Q_lg, pi_lg, len(st), alignment_to_states,
            classdist_params=classes, **kw)
    elif name == "scalar":
        d = train_pfam._process_file_pairs(
            "", [], p, st, Q_lg, pi_lg, len(st), alignment_to_states,
            pre_decoded=[pair], classdist_params=classes, **kw)
    else:
        f = {"unaligned": train_pfam._process_pairs_batched_2d,
             "match-aligned": train_pfam._process_pairs_batched_match_aligned}[name]
        d = f([pair], p, st, Q_lg, pi_lg, len(st), params=p, **kw)
    out = {"transitions": d["agg_n_chi"]}
    for g in ("dom", "class") if mixdom2 else ("dom",):
        match = d[f"{g}_match_counts"]
        assert match.shape[1:] == (A, A)
        out[f"{g} ancestors"] = match.sum(-1) + d[f"{g}_match_wild_counts"]
        out[f"{g} matches"] = match
        out[f"{g} inserts"] = d[f"{g}_insert_counts"]
        out[f"{g} deletes"] = d[f"{g}_delete_counts"]
    if mixdom2:
        out["classdist"] = d["classdist_counts"]
    return d["total_ll"], out


@pytest.mark.parametrize("kind", COLUMN)
@pytest.mark.parametrize("mixdom2", [False, True], ids=["mixdom", "mixdom2"])
@pytest.mark.parametrize("name", ["batched", "scalar"])
def test_aligned_trainer(name, mixdom2, kind):
    groups = ("dom", "class") if mixdom2 else ("dom",)
    same = ["transitions"] + ["classdist"] * mixdom2
    for what, unless in (("ancestors", None), ("matches", "match"),
                         ("inserts", "insert"), ("deletes", "delete")):
        if kind != unless:
            same += [f"{g} {what}" for g in groups]
    _check_average(functools.partial(_trainer_estep, name, mixdom2), 20, kind, same)


@pytest.mark.parametrize("name", ["unaligned", "match-aligned"])
def test_unaligned_trainer(name):
    """An unknown descendant may be matched or inserted here."""
    _check_average(functools.partial(_trainer_estep, name, False), 20, "match",
                   ["transitions", "dom ancestors", "dom deletes"])


@pytest.mark.parametrize("where", ["ancestor", "both"])
def test_the_two_aligned_trainers_agree_on_an_unknown_ancestor(where):
    """The Forward gives this match probability 1 and not pi[b], so it is not
    an average. The class counts are the derivative in the class weights."""
    x, y = _columns(20)
    x[[1, 5]] = 20
    if where == "both":
        y[5] = 20
    (lp, batched), (lp_scalar, scalar) = (_trainer_estep(n, True, x, y)
                                          for n in ("batched", "scalar"))
    assert lp == pytest.approx(lp_scalar, abs=1e-4)
    for k in batched:
        np.testing.assert_allclose(batched[k], scalar[k], atol=2e-5, err_msg=k)
    p = _params(20)
    path = np.array(PATH)

    def log_p(cd):
        return vjp.mixdom2_constrained_log_prob(
            *(jnp.asarray(p[k]) for k in ("main_ins", "main_del", "t", "dom_ins", "dom_del",
                                          "dom_weights", "frag_weights", "ext_rates",
                                          "class_S_exch", "class_pis")),
            cd, jnp.asarray(PATH, jnp.int32), jnp.asarray(np.where(path != 2, x, 0), jnp.int32),
            jnp.asarray(np.where(path != 3, y, 0), jnp.int32), len(PATH))

    value, slope = jax.value_and_grad(log_p)(jnp.asarray(p["classdist"]))
    assert lp == pytest.approx(float(value), abs=1e-4)
    np.testing.assert_allclose(batched["classdist"], p["classdist"] * slope, atol=2e-5)


@pytest.mark.parametrize("mode", ["unaligned", "match_aligned", "path"])
def test_mixfrag_s(mode):
    A, p = 20, _params(20)
    exts, weights = jnp.asarray(p["ext_rates"][0]), jnp.asarray(p["frag_weights"][0])
    fixed = (0.05, 0.08, exts, weights, jnp.asarray(p["dom_Qs"]), jnp.asarray(p["dom_pis"]))
    path = np.array(PATH)
    one = functools.partial(jnp.asarray, dtype=jnp.int32)

    def estep(x, y):
        anc, desc = _sequences(x, y)
        t, Lx, Ly = jnp.array([T]), one([len(anc)]), one([len(desc)])
        if mode == "path":
            bd = mf.estep_batch_mixfrag_s_path(
                one(path[None]), one(np.where(path != 2, x, 0)[None]),
                one(np.where(path != 3, y, 0)[None]), one([len(PATH)]), t, *fixed)
        elif mode == "unaligned":
            bd = mf.estep_batch_mixfrag_s(one(anc[None]), one(desc[None]), t, Lx, Ly, *fixed)
        else:
            i, j = np.cumsum(path != 2) - 1, np.cumsum(path != 3) - 1
            bd = mf.estep_batch_mixfrag_s_match_aligned(
                one(anc[None]), one(desc[None]), t, Lx, Ly,
                one(i[path == 1][None]), one(j[path == 1][None]), *fixed)
        suff = mf._aggregate_chunk_suff_mfs(bd, 1, np.asarray(bd["W"]), np.asarray(bd["U"]))
        # V counts every draw from pi, so take off the inserts, one of which
        # may be the unknown residue.
        return float(bd["log_p"][0]), {"V but inserts": suff["V"] - np.asarray(bd["ins"][0]),
                                       "S": suff["S"], "F_f": suff["F_f"], "E_f": suff["E_f"]}

    _check_average(estep, A, "match", ["V but inserts", "S", "F_f", "E_f"])


def test_likelihood_e_step():
    A, p = 5, _params(5)

    def estep(x, y):
        log_p, transitions, ss = likelihood.e_step("mixdom2", p, *_sequences(x, y))
        return log_p, {"transitions": transitions, "classdist": ss["classdist_counts"],
                       "ancestors": ss["class_match_counts"].sum(-1) + ss["class_match_wild_counts"],
                       "deletes": ss["class_delete_counts"]}

    _check_average(estep, A, "match", ["transitions", "classdist", "ancestors", "deletes"])


def test_the_q_functions_count_the_ancestor_of_a_wildcard():
    r = np.random.default_rng(1)
    pis, wild, singles = r.dirichlet(np.ones(4), 2), r.uniform(size=(2, 4)), np.zeros((2, 4))
    for f in (likelihood._dom_pis_linear_q_term, likelihood._class_pis_linear_q_term):
        got = f(jnp.asarray(pis), jnp.zeros((2, 4, 4)), singles, singles, jnp.asarray(wild))
        assert float(got) == pytest.approx((wild * np.log(pis)).sum())


def test_substitution_counts_leave_wildcards_out():
    A, p = 5, _params(5)
    Q, pi = jnp.asarray(p["dom_Qs"][0]), jnp.asarray(p["dom_pis"][0])
    pairs = [(0, 1, 2.0), (3, 3, 4.0), (2, 4, 1.0)]
    unknown = [(0, A, 2.0), (A, 3, 1.0), (A, A, 1.0), (-1, 2, 1.0)]
    for with_w, without in zip(likelihood.substitution_suffstats(Q, pi, T, pairs + unknown),
                               likelihood.substitution_suffstats(Q, pi, T, pairs)):
        np.testing.assert_array_equal(with_w, without)


@pytest.mark.parametrize('level', ['dom', 'class'])
def test_the_trainer_counts_every_draw_from_pi(level):
    rng = np.random.default_rng(0)
    stats = {f'{level}_match_counts': rng.random((2, 3, 3)),
             f'{level}_match_wild_counts': rng.random((2, 3)),
             f'{level}_insert_counts': rng.random((2, 3)),
             f'{level}_delete_counts': rng.random((2, 3))}
    V = train_pfam._pi_draws(stats, level)
    # One draw per ancestor and per insert; a match's descendant is not one.
    assert V.shape == (2, 3)
    np.testing.assert_allclose(V.sum(), sum(v.sum() for v in stats.values()))
    np.testing.assert_allclose(
        V[1, 2], stats[f'{level}_match_counts'][1, 2].sum()
        + sum(v[1, 2] for v in stats.values() if v.ndim == 2))
    # A trainer that forgets to carry a count must not run on without it.
    for key in stats:
        with pytest.raises(KeyError):
            train_pfam._pi_draws({k: v for k, v in stats.items() if k != key},
                                 level)


def test_a_checkpoint_without_the_count_can_be_resumed():
    saved = train_pfam._zero_suff_stats(5, 2)
    del saved['dom_match_wild_counts']
    saved['dom_match_counts'] = saved['dom_match_counts'] + 1.0
    resumed = train_pfam._resumed_suff_stats(saved, 5, 2)
    assert resumed['dom_match_wild_counts'].shape == (2, 20)
    assert np.all(resumed['dom_match_counts'] == 1.0)
    assert set(train_pfam._resumed_suff_stats(None, 5, 2)) == set(resumed)
