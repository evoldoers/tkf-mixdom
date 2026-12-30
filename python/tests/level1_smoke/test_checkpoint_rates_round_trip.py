"""A fit's indel rates must come back as the fit's own, not as something near them.

convert_bw_checkpoint stored log(rate), which constrain_params reads through a softplus, so every rate came back as
log(1 + rate): 0.6% low at 0.013 and 9% low at 0.2. constrain_params also pushes a deletion rate up to 1e-4 above its
insertion rate, which keeps a fit inside the λ < μ region but is not what a trained file says.
"""
import numpy as np
import pytest

from tkfmixdom.jax.distill.maraschino import load_params


def _checkpoint(path, ins, dele, main_ins, main_del, **more):
    n = len(ins)
    np.savez(path, dom_weights=np.full(n, 1.0 / n), dom_ins=np.array(ins), dom_del=np.array(dele),
             main_ins=main_ins, main_del=main_del, ext_rates=np.full((n, 1), 0.6), frag_weights=np.ones((n, 1)), **more)
    return str(path)


@pytest.mark.parametrize("ins,dele,main_ins,main_del", [
    ([0.0025, 0.0669], [0.0033, 0.1099], 0.01297, 0.01349),        # the released d2f1
    ([0.00054, 0.1046, 0.02611, 0.0477, 0.01305],
     [0.00067, 0.19691, 0.02958, 0.06096, 0.01652], 0.01112, 0.01173),   # the released d5f1
    ([0.0005, 0.1, 0.5, 2.0], [0.00053, 0.2, 0.7, 3.0], 0.0111, 0.01115),  # fast, and μ within 1e-4 of λ
])
def test_rates_come_back_as_stored(tmp_path, ins, dele, main_ins, main_del):
    params, n_dom, _ = load_params(_checkpoint(tmp_path / "c.npz", ins, dele, main_ins, main_del))
    assert n_dom == len(ins)
    for key, want in (("lam", ins), ("mu", dele), ("lam0", main_ins), ("mu0", main_del)):
        np.testing.assert_allclose(np.asarray(params[key], dtype=np.float64), want, rtol=1e-12, err_msg=key)


def test_everything_else_still_comes_back(tmp_path):
    """The rates are read from the file; the rest keeps coming through constrain_params."""
    rng = np.random.RandomState(0)
    pis = rng.dirichlet(np.ones(20), size=2)
    S = rng.gamma(2.0, 1.0, (2, 20, 20))
    path = _checkpoint(tmp_path / "c.npz", [0.01, 0.2], [0.02, 0.3], 0.01, 0.02, dom_pis=pis, dom_S_exch=S)
    params, _, _ = load_params(path)
    np.testing.assert_allclose(params["pi"], pis, rtol=1e-12)
    sym = (S + np.swapaxes(S, 1, 2)) / 2 * (1 - np.eye(20))
    np.testing.assert_allclose(np.asarray(params["S_exch"]) * (1 - np.eye(20)), sym, rtol=1e-12)
    np.testing.assert_allclose(params["v"], [0.5, 0.5], rtol=1e-12)
    np.testing.assert_allclose(params["r"], [0.6, 0.6], rtol=1e-12)


def test_the_released_models_load_as_they_were_fitted():
    """Every model the library ships, read back from its own file."""
    import glob
    import os
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    paths = sorted(glob.glob(os.path.join(here, "tkfmixdom", "models", "*.npz")))
    assert paths, "no released models found"
    for path in paths:
        stored = np.load(path, allow_pickle=True)
        params, _, _ = load_params(path)
        for key, name in (("lam0", "main_ins"), ("mu0", "main_del"), ("lam", "dom_ins"), ("mu", "dom_del")):
            np.testing.assert_allclose(np.asarray(params[key], dtype=np.float64).ravel(),
                                       np.asarray(stored[name], dtype=np.float64).ravel(), rtol=1e-12,
                                       err_msg=f"{os.path.basename(path)} {name}")
