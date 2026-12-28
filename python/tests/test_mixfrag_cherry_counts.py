"""Tests for the MixFrag alignment-summary count-tensor builder.

Verifies count_cherry_mixfrag against hand-computed counts (the decomposition of
supplement sec:mixfrag-cherrytrain), the count invariants, cross-consistency of
(n_match, n_insert, n_delete) with the TKF92 builder, and the sparse save/load
round-trip.
"""
import numpy as np
import pytest

from tkfmixdom.scripts.build_mixfrag_cherry_counts import (
    count_cherry_mixfrag, _dict_to_coords, aggregate_counts,
    SC_START, SC_END, SC_EMPTY,
)
from tkfmixdom.scripts.build_tkf92_cherry_counts import AA, count_cherry as count_cherry_tkf92


def _run(seq_a, seq_b, n_bins=1, tb=0):
    mc = np.zeros((n_bins, AA, AA), np.int64)
    sc = np.zeros((n_bins, AA), np.int64)
    scal = np.zeros((n_bins, 3), np.int64)
    mr, gm, ge = {}, {}, {}
    nm, ni, nd = count_cherry_mixfrag(seq_a, seq_b, tb, mc, sc, scal, mr, gm, ge)
    return dict(nm=nm, ni=ni, nd=nd, mc=mc, sc=sc, scal=scal,
                mr=mr, gm=gm, ge=ge)


# --------------------------------------------------------------------------
# Hand-computed decompositions (i = #deletions, j = #insertions).
# --------------------------------------------------------------------------

def test_match_gap_match():
    # cols: M, I, M  -> two M-runs of length 1, one gap (0 del, 1 ins) -> match.
    r = _run("A-C", "AEC")
    assert (r["nm"], r["ni"], r["nd"]) == (2, 1, 0)
    assert r["mr"] == {(0, 1): 2}
    assert r["gm"] == {(0, 0, 1): 1}
    assert r["ge"] == {}
    assert r["scal"][0, SC_START] == 1 and r["scal"][0, SC_END] == 1
    assert r["scal"][0, SC_EMPTY] == 0


def test_trailing_gap():
    # cols: M, M, I  -> one M-run length 2, one gap (0,1) exiting at END.
    r = _run("AC-", "ACE")
    assert (r["nm"], r["ni"], r["nd"]) == (2, 1, 0)
    assert r["mr"] == {(0, 2): 1}
    assert r["gm"] == {}
    assert r["ge"] == {(0, 0, 1): 1}
    assert r["scal"][0, SC_START] == 1 and r["scal"][0, SC_END] == 0


def test_leading_and_trailing_gaps():
    # cols: I, M, D  -> leading gap (0,1)->match, M-run(1), trailing gap (1,0)->end.
    r = _run("-AC", "EA-")
    assert (r["nm"], r["ni"], r["nd"]) == (1, 1, 1)
    assert r["mr"] == {(0, 1): 1}
    assert r["gm"] == {(0, 0, 1): 1}     # leading gap folds into "exit to match"
    assert r["ge"] == {(0, 1, 0): 1}     # trailing gap exits at end
    assert r["scal"][0, SC_START] == 0 and r["scal"][0, SC_END] == 0


def test_match_free_alignment():
    # cols: I, D  -> the whole alignment is one gap (1 del, 1 ins) exiting at END.
    r = _run("-A", "E-")
    assert (r["nm"], r["ni"], r["nd"]) == (0, 1, 1)
    assert r["mr"] == {}
    assert r["gm"] == {}
    assert r["ge"] == {(0, 1, 1): 1}
    assert r["scal"][0].tolist() == [0, 0, 0]


def test_empty_cherry():
    # all-gap columns -> no columns at all -> the bare S->E path.
    r = _run("--", "--")
    assert (r["nm"], r["ni"], r["nd"]) == (0, 0, 0)
    assert r["mr"] == {} and r["gm"] == {} and r["ge"] == {}
    assert r["scal"][0, SC_EMPTY] == 1
    assert r["scal"][0, SC_START] == 0 and r["scal"][0, SC_END] == 0


def test_zigzag_internal_gap():
    # cols: M, M, I, D, I, M -> M-run(2), gap(i=1,j=2)->match, M-run(1).
    r = _run("AC-G-T", "ACE-FT")
    assert (r["nm"], r["ni"], r["nd"]) == (3, 2, 1)
    assert r["mr"] == {(0, 2): 1, (0, 1): 1}
    assert r["gm"] == {(0, 1, 2): 1}
    assert r["ge"] == {}
    assert r["scal"][0, SC_START] == 1 and r["scal"][0, SC_END] == 1


# --------------------------------------------------------------------------
# Invariants + cross-consistency.
# --------------------------------------------------------------------------

def test_count_invariants_random():
    rng = np.random.default_rng(0)
    aas = "ACDEFGHIKLMNPQRSTVWY"
    for _ in range(50):
        L = int(rng.integers(0, 25))
        a = []
        b = []
        for _ in range(L):
            kind = rng.integers(0, 4)  # 0 M, 1 I, 2 D, 3 both-gap (skipped)
            if kind == 0:
                a.append(rng.choice(list(aas))); b.append(rng.choice(list(aas)))
            elif kind == 1:
                a.append("-"); b.append(rng.choice(list(aas)))
            elif kind == 2:
                a.append(rng.choice(list(aas))); b.append("-")
            else:
                a.append("-"); b.append("-")
        r = _run("".join(a), "".join(b))
        # total match columns = sum_k k * N_match(k)
        assert sum(k * v for (_, k), v in r["mr"].items()) == r["nm"]
        # total deletions / insertions across all gaps
        gaps = {**{k: v for k, v in r["gm"].items()},
                **{k: v for k, v in r["ge"].items()}}
        # gm and ge keys may collide only across bins; here single bin, disjoint by exit
        tot_del = sum(i * v for (_, i, _j), v in r["gm"].items()) \
            + sum(i * v for (_, i, _j), v in r["ge"].items())
        tot_ins = sum(j * v for (_, _i, j), v in r["gm"].items()) \
            + sum(j * v for (_, _i, j), v in r["ge"].items())
        assert tot_del == r["nd"]
        assert tot_ins == r["ni"]
        # substitution/singlet totals
        assert int(r["mc"].sum()) == r["nm"]
        assert int(r["sc"].sum()) == r["ni"] + r["nd"]
        # at most one "exit-to-end" gap per alignment (the last segment, if a gap)
        assert sum(r["ge"].values()) <= 1
        # exactly one start and one end accounting unless empty
        if r["nm"] + r["ni"] + r["nd"] == 0:
            assert r["scal"][0, SC_EMPTY] == 1


def test_nmid_matches_tkf92_builder():
    """(n_match, n_insert, n_delete) must agree with the TKF92 cherry counter."""
    rng = np.random.default_rng(1)
    aas = "ACDEFGHIKLMNPQRSTVWY"
    for _ in range(30):
        L = int(rng.integers(1, 30))
        a, b = [], []
        for _ in range(L):
            kind = rng.integers(0, 4)
            if kind == 0:
                a.append(rng.choice(list(aas))); b.append(rng.choice(list(aas)))
            elif kind == 1:
                a.append("-"); b.append(rng.choice(list(aas)))
            elif kind == 2:
                a.append(rng.choice(list(aas))); b.append("-")
            else:
                a.append("-"); b.append("-")
        sa, sb = "".join(a), "".join(b)
        r = _run(sa, sb)
        mc = np.zeros((1, AA, AA), np.int64)
        sc = np.zeros((1, AA), np.int64)
        tc = np.zeros((1, 5, 5), np.int64)
        nm2, ni2, nd2 = count_cherry_tkf92(sa, sb, 0, mc, sc, tc)
        assert (r["nm"], r["ni"], r["nd"]) == (nm2, ni2, nd2)


# --------------------------------------------------------------------------
# Sparse save/load round-trip + aggregation.
# --------------------------------------------------------------------------

def test_sparse_roundtrip_and_aggregate(tmp_path):
    # Build two "families" by direct counting, save sparse, reload, aggregate.
    from tkfmixdom.scripts import build_mixfrag_cherry_counts as B
    fams = [("A-C", "AEC"), ("AC-G-T", "ACE-FT")]
    paths = []
    agg_ref = {"mr": {}, "gm": {}, "ge": {}}
    for n, (sa, sb) in enumerate(fams):
        r = _run(sa, sb)
        for key, dst in (("mr", "match_run"), ("gm", "gap_to_match"), ("ge", "gap_to_end")):
            for k, v in r[key].items():
                agg_ref[key][k] = agg_ref[key].get(k, 0) + v
        mr_idx, mr_val = _dict_to_coords(r["mr"], 2)
        gm_idx, gm_val = _dict_to_coords(r["gm"], 3)
        ge_idx, ge_val = _dict_to_coords(r["ge"], 3)
        p = tmp_path / f"fam{n}.npz"
        np.savez(p, match_counts=r["mc"].astype(np.int32),
                 singlet_counts=r["sc"].astype(np.int32),
                 scalars=r["scal"], match_run_idx=mr_idx, match_run_val=mr_val,
                 gap_to_match_idx=gm_idx, gap_to_match_val=gm_val,
                 gap_to_end_idx=ge_idx, gap_to_end_val=ge_val,
                 tau_centers=np.zeros(1, np.float32), tau_edges=np.zeros(2, np.float32),
                 n_tau_bins=np.int64(1), n_pairs=np.int64(1), family=np.array(f"fam{n}"))
        paths.append(str(p))
        # per-family load round-trips the dicts exactly
        f = B.load_family_counts(str(p))
        assert f["match_run"] == r["mr"]
        assert f["gap_to_match"] == r["gm"]
        assert f["gap_to_end"] == r["ge"]
    agg = aggregate_counts(paths)
    assert agg["match_run"] == agg_ref["mr"]
    assert agg["gap_to_match"] == agg_ref["gm"]
    assert agg["gap_to_end"] == agg_ref["ge"]
    assert agg["n_pairs"] == 2


def test_process_family_end_to_end(tmp_path):
    """Full script path: synthetic Stockholm + Newick -> cherry -> .npz."""
    from tkfmixdom.scripts import build_mixfrag_cherry_counts as B
    msa_dir, tree_dir, out_dir = tmp_path / "msa", tmp_path / "tree", tmp_path / "out"
    for d in (msa_dir, tree_dir, out_dir):
        d.mkdir()
    (msa_dir / "FAM1.sto").write_text(
        "# STOCKHOLM 1.0\nseqA ACDEF\nseqB AC-EF\nseqC A--EF\n//\n")
    (tree_dir / "FAM1.nwk").write_text("((seqA:0.1,seqB:0.15):0.2,seqC:0.3);\n")
    res = B.process_family(("FAM1", str(msa_dir), str(tree_dir), str(out_dir),
                            8, None, False))
    assert res["status"] == "ok", res
    assert res["n_pairs"] == 1
    # (seqA, seqB) = "ACDEF" / "AC-EF" -> columns M M D M M.
    assert (res["n_match"], res["n_insert"], res["n_delete"]) == (4, 0, 1)
    f = B.load_family_counts(str(out_dir / "FAM1.npz"))
    assert sum(k * v for (_, k), v in f["match_run"].items()) == 4   # two M-runs of 2
    assert sum(f["gap_to_match"].values()) == 1                      # one D-gap -> match
    assert not f["gap_to_end"]
    merged = {**f["gap_to_match"], **f["gap_to_end"]}
    assert sum(i * v for (_, i, _j), v in merged.items()) == 1       # one deletion
    assert int(f["scalars"][:, SC_START].sum()) == 1                 # begins with a match
    assert int(f["scalars"][:, SC_END].sum()) == 1                   # ends with a match
