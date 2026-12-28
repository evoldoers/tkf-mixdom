"""Smoke tests for the MixFrag summarised-count EM training entrypoint
(``train_mixfrag_cherry_em.py``): it must aggregate several per-family count
``.npz`` files (built by ``build_mixfrag_cherry_counts``), fit with fixed LG08,
report a held-out validation log-likelihood, and round-trip the result to disk.
"""
import json

import numpy as np
import jax
import pytest

from tkfmixdom.scripts import build_mixfrag_cherry_counts as B
from tkfmixdom.scripts.build_mixfrag_cherry_counts import geom_bin_edges, discretize_tau
from tkfmixdom.scripts.build_tkf92_cherry_counts import AA, TAU_MIN, TAU_MAX
from tkfmixdom.jax.simulate.mixfrag_sim import simulate_mixfrag_cherries
from tkfmixdom.scripts import train_mixfrag_cherry_em as T


@pytest.fixture(autouse=True)
def _clear_jax_caches():
    yield
    jax.clear_caches()


def _write_family_npz(path, cherries, n_bins, family="FAM"):
    """Write one per-family count .npz in the build_mixfrag_cherry_counts format
    from in-memory (row_a, row_b, t) cherries."""
    edges, centers = geom_bin_edges(n_bins, TAU_MIN, TAU_MAX)
    mc = np.zeros((n_bins, AA, AA), np.int64)
    sc = np.zeros((n_bins, AA), np.int64)
    scal = np.zeros((n_bins, 3), np.int64)
    mr, gm, ge = {}, {}, {}
    for sa, sb, t in cherries:
        B.count_cherry_mixfrag(sa, sb, int(discretize_tau(t, edges)),
                               mc, sc, scal, mr, gm, ge)
    mr_idx, mr_val = B._dict_to_coords(mr, 2)
    gm_idx, gm_val = B._dict_to_coords(gm, 3)
    ge_idx, ge_val = B._dict_to_coords(ge, 3)
    np.savez(path, match_counts=mc.astype(np.int32),
             singlet_counts=sc.astype(np.int32), scalars=scal,
             match_run_idx=mr_idx, match_run_val=mr_val,
             gap_to_match_idx=gm_idx, gap_to_match_val=gm_val,
             gap_to_end_idx=ge_idx, gap_to_end_val=ge_val,
             tau_centers=centers.astype(np.float32),
             tau_edges=edges.astype(np.float32),
             n_tau_bins=np.int64(n_bins), n_pairs=np.int64(len(cherries)),
             family=np.array(family))


def _sim_family(rng, n, t, n_bins):
    Q, pi = T._substitution_model("lg")
    sims = simulate_mixfrag_cherries(rng, n, 0.07, 0.10, [0.3, 0.7],
                                     [0.6, 0.4], t, Q, pi)
    return [(s["row_a"], s["row_b"], s["t"]) for s in sims]


def test_train_mixfrag_aggregates_and_fits(tmp_path):
    rng = np.random.default_rng(0)
    n_bins = 32
    _e, centers = geom_bin_edges(n_bins, TAU_MIN, TAU_MAX)
    # Two "families" at different time points -> exercises multi-file aggregation.
    p1 = tmp_path / "FAM1.npz"
    p2 = tmp_path / "FAM2.npz"
    _write_family_npz(p1, _sim_family(rng, 400, float(centers[21]), n_bins), n_bins, "FAM1")
    _write_family_npz(p2, _sim_family(rng, 400, float(centers[23]), n_bins), n_bins, "FAM2")
    pv = tmp_path / "VAL1.npz"
    _write_family_npz(pv, _sim_family(rng, 200, float(centers[22]), n_bins), n_bins, "VAL1")

    out = T.train_mixfrag([str(p1), str(p2)], n_fragtypes=2, substitution="lg",
                          val_paths=[str(pv)], n_iter=40, tol=1e-7,
                          prior_beta=0.0, ext_prior_alpha=1.0, ext_prior_beta=1.0,
                          weight_prior_alpha=1.0, log_fn=lambda *a, **k: None)
    # Sane fitted parameters.
    assert 0 < out["lam"] < out["mu"]                 # kappa < 1
    assert np.all((out["exts"] >= 0) & (out["exts"] <= 1))
    assert abs(float(out["weights"].sum()) - 1.0) < 1e-9
    assert out["n_families"] == 2
    assert out["n_cherries"] == 800
    assert out["substitution"] == "lg"
    # Held-out validation log-likelihood reported and finite.
    assert np.isfinite(out["val_ll"]) and out["val_n_cherries"] == 200
    assert out["val_ll"] == pytest.approx(out["val_indel_ll"] + out["val_sub_ll"])
    # EM is monotone in the (training) total log-likelihood.
    lls = [h["total_ll"] for h in out["history"]]
    assert all(b >= a - 1e-6 for a, b in zip(lls, lls[1:]))


def test_train_mixfrag_save_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    n_bins = 32
    _e, centers = geom_bin_edges(n_bins, TAU_MIN, TAU_MAX)
    p1 = tmp_path / "FAM1.npz"
    _write_family_npz(p1, _sim_family(rng, 300, float(centers[22]), n_bins), n_bins, "FAM1")
    out = T.train_mixfrag([str(p1)], n_fragtypes=2, n_iter=20,
                          log_fn=lambda *a, **k: None)
    res = tmp_path / "fit.npz"
    T._save(str(res), out)
    assert res.exists() and res.with_suffix(".json").exists()
    z = np.load(res, allow_pickle=True)
    np.testing.assert_allclose(z["lam"], out["lam"])
    np.testing.assert_allclose(z["exts"], out["exts"])
    assert int(z["n_fragtypes"]) == 2
    assert z["hist_total_ll"].shape[0] == len(out["history"])
    summary = json.loads(res.with_suffix(".json").read_text())
    assert summary["substitution"] == "lg"
    assert len(summary["exts"]) == 2


def test_resolve_families_from_split(tmp_path):
    (tmp_path / "splits.json").write_text(json.dumps(
        {"train": ["FAM1", "FAM2"], "val": ["VAL1"]}))

    class A:
        families = None
        split = "train"
        split_file = str(tmp_path / "splits.json")
        counts_dir = str(tmp_path)
    assert T._resolve_families(A) == ["FAM1", "FAM2"]
    assert T._resolve_split_families(A.split_file, "val") == ["VAL1"]
    # Missing files are counted, present ones returned.
    (tmp_path / "FAM1.npz").write_text("x")
    paths, missing = T._existing_paths(str(tmp_path), ["FAM1", "FAM2"])
    assert len(paths) == 1 and missing == 1
