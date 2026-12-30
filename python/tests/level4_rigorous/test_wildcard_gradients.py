"""Gradients of every custom-VJP likelihood when a sequence holds wildcards.

A wildcard (index A, one past the alphabet) is emitted with probability 1 by
every Forward, so it must add nothing to the substitution, equilibrium or
class counts that the VJPs are built from. A flat ``x * A + y`` index gets this
wrong without raising: ``(a, A)`` lands on the cell of ``(a + 1, 0)``.

Each check compares the gradient along a random direction, one parameter at a
time, with a central difference of the likelihood itself. That says nothing if
the likelihood is wrong too, so ``test_the_likelihood_sums_out_a_wildcard``
holds it to the sum over the residues that the wildcard could be.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.train import vjp

A = 5
W = A  # the wildcard
# 9 and 11 residues: neither is a bin size, so the kernels pad.
X = [0, 4, 2, 1, 3, 0, 2, 4, 1]
Y = [1, 4, 2, 0, 3, 3, 1, 2, 0, 4, 1]
STATES = [1, 1, 2, 1, 3, 1, 1, 2, 1, 1]  # M M I M D M M I M M: 8 ancestor, 9 descendant
L_PAD = 14  # the aligned kernels take arrays that are already padded
D, F, C = 2, 2, 3

CASES = {
    "none": ((), ()),
    "descendant": ((), (2, 5)),
    "ancestor": ((1, 4), ()),
    "both, apart": ((1,), (5,)),
    "both, same column": ((3,), (3,)),
    "all": (range(12), range(12)),
}


def _params():
    r = np.random.default_rng(3)
    simplex = lambda *shape: r.dirichlet(np.full(shape[-1], 5.0), size=shape[:-1])
    pi = simplex(A)
    S = r.uniform(0.3, 1.5, (C, A, A))
    S = S + S.transpose(0, 2, 1)
    Q = S[0] * pi
    Q = Q - np.diag(Q.sum(1))
    return {k: jnp.asarray(v) for k, v in dict(
        ins=0.05, dele=0.08, t=0.7, ext=0.4, Q=Q, pi=pi,
        dom_ins=np.array([0.04, 0.1]), dom_del=np.array([0.07, 0.13]),
        dom_weights=simplex(D), frag_weights=simplex(D, F),
        ext_rates=r.uniform(0.2, 0.7, (D, F)),
        class_pis=simplex(C, A), class_S=S, classdist=simplex(D, F, C)).items()}


STRUCTURE = ("ins", "dele", "dom_ins", "dom_del", "dom_weights", "frag_weights", "ext_rates", "t")


def _head(p):
    return tuple(p[k] for k in ("ins", "dele", "t") + STRUCTURE[2:-1])


# name -> (likelihood of (params, sequences), the parameters it differentiates)
PAIR = {
    "tkf91": (lambda p, x, y: vjp.tkf91_log_prob(p["ins"], p["dele"], p["t"], p["Q"], p["pi"], x, y),
              ("ins", "dele", "t", "Q", "pi")),
    "tkf91_cond": (lambda p, x, y: vjp.tkf91_log_prob_cond(p["ins"], p["dele"], p["t"], p["Q"], p["pi"], x, y),
                   ("ins", "dele", "t", "Q", "pi")),
    "tkf92": (lambda p, x, y: vjp.tkf92_log_prob(p["ins"], p["dele"], p["t"], p["ext"], p["Q"], p["pi"], x, y),
              ("ins", "dele", "t", "ext", "Q", "pi")),
    "mixdom": (lambda p, x, y: vjp.mixdom_log_prob(*_head(p), p["Q"], p["pi"], x, y),
               STRUCTURE + ("Q", "pi")),
    "mixdom2": (lambda p, x, y: vjp.mixdom2_log_prob(
        *_head(p), p["class_pis"], p["class_S"], p["classdist"], x, y),
        STRUCTURE + ("class_pis", "class_S", "classdist")),
}
ALIGNED = {
    "tkf91": (lambda p, *a: vjp.tkf91_constrained_log_prob(p["ins"], p["dele"], p["t"], p["Q"], p["pi"], *a, len(STATES)),
              ("ins", "dele", "t", "Q", "pi")),
    "tkf92": (lambda p, *a: vjp.tkf92_constrained_log_prob(
        p["ins"], p["dele"], p["t"], p["ext"], p["Q"], p["pi"], *a, len(STATES)), ("ins", "dele", "t", "ext", "Q", "pi")),
    "mixdom": (lambda p, *a: vjp.mixdom_constrained_log_prob(*_head(p), p["Q"], p["pi"], *a, len(STATES)),
               STRUCTURE + ("Q", "pi")),
    "mixdom2": (lambda p, *a: vjp.mixdom2_constrained_log_prob(
        *_head(p), p["class_S"], p["class_pis"], p["classdist"], *a, len(STATES)),
        STRUCTURE + ("class_pis", "class_S", "classdist")),
}


def _with_wildcards(seq, where):
    return jnp.asarray([W if i in where else c for i, c in enumerate(seq)], jnp.int32)


@functools.lru_cache(maxsize=None)
def _compiled(table, model):
    """One compilation per model: every case has the same shapes."""
    f, names = (PAIR if table == "pair" else ALIGNED)[model]
    grad = jax.jit(lambda p, *seqs: jax.grad(
        lambda q: f({**p, **q}, *seqs))({k: p[k] for k in names}))
    return jax.jit(f), grad, names


def _check(table, model, *seqs):
    f, grad, names = _compiled(table, model)
    p = _params()
    grads = grad(p, *seqs)
    r = np.random.default_rng(11)
    h = 1e-5
    bad = []
    for k in names:
        step = np.asarray(p[k]) * r.uniform(-1, 1, p[k].shape)
        fd = (float(f({**p, k: p[k] + h * step}, *seqs))
              - float(f({**p, k: p[k] - h * step}, *seqs))) / (2 * h)
        got = float(jnp.sum(grads[k] * step))
        if abs(got - fd) > 1e-6 * max(1.0, abs(fd)):
            bad.append(f"{k}: gradient {got:.6f}, finite difference {fd:.6f}")
    assert not bad, "; ".join(bad)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("model", PAIR)
def test_pair_likelihood_gradient(model, case):
    in_x, in_y = CASES[case]
    _check("pair", model, _with_wildcards(X, in_x), _with_wildcards(Y, in_y))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("model", ALIGNED)
def test_aligned_likelihood_gradient(model, case):
    in_anc, in_desc = CASES[case]
    r = np.random.default_rng(5)
    anc, desc = (_with_wildcards(r.integers(0, A, len(STATES)), where)
                 for where in (in_anc, in_desc))
    _check("aligned", model, *_aligned(anc, desc))


def _aligned(anc, desc):
    pad = L_PAD - len(STATES)
    return [jnp.pad(jnp.asarray(a, jnp.int32), (0, pad)) for a in (STATES, anc, desc)]


@pytest.mark.parametrize("table,model", [("pair", m) for m in PAIR] + [("aligned", m) for m in ALIGNED])
def test_the_likelihood_sums_out_a_wildcard(table, model):
    f = _compiled(table, model)[0]

    def log_p(residue):
        if table == "pair":
            return float(f(_params(), jnp.asarray(X, jnp.int32),
                           jnp.asarray(Y[:5] + [residue] + Y[6:], jnp.int32)))
        anc, desc = np.random.default_rng(5).integers(0, A, (2, len(STATES)))
        desc[5] = residue  # the descendant of a match
        return float(f(_params(), *_aligned(anc, desc)))

    assert log_p(W) == pytest.approx(np.logaddexp.reduce([log_p(b) for b in range(A)]), abs=1e-9)


def test_an_unknown_base_coded_minus_one_is_a_wildcard():
    """``seq_to_int`` codes an unknown nucleotide as -1."""
    _, grad, _ = _compiled("pair", "tkf91")
    seqs = [[jnp.asarray([w if i == 2 else c for i, c in enumerate(s)], jnp.int32)
             for s in (X, Y)] for w in (W, -1)]
    for k, g in grad(_params(), *seqs[0]).items():
        np.testing.assert_allclose(grad(_params(), *seqs[1])[k], g, rtol=1e-12, err_msg=k)
